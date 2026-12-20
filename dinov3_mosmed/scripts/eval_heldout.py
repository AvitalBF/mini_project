"""Step 5: held-out evaluation of E7_ls (pre-declared primary, rule = Top-2 Mean) + E0, E3_30ep, E6_30ep, E7_combo
on every study in splits/heldout_test_studies.csv (CT-1..4 = positive, CT-0 = negative).

Run (from dinov3_mosmed/):  OMP_NUM_THREADS=2 nohup nice -n 10 python scripts/eval_heldout.py > step5.log 2>&1
      python scripts/eval_heldout.py --smoke     (equivalence checks + 5 held-out studies, nothing saved)

- Each study is read once; lung slices are preprocessed on the fly with prepare_data.py's own functions/constants
  (TotalSegmentator lobes 10-14, lung area >= MIN_LUNG_PX, square 3D x-y lung box +15% padded with air, window
  [-1350,150] HU, bilinear 256x256, uint8 quantisation exactly as cached) -> ImageNet normalisation. No .npy written.
- PEFT models: one shared backbone (all LayerNorms + LoRA r=4 on blocks 10-11 qkv/proj). Before each fold checkpoint
  is applied, every LayerNorm is reset to its pretrained value and every LoRA B to 0 (=> LoRA inactive), so E3 (no LoRA)
  and E6 (LN only in blocks 10-11) are reproduced exactly. 5 fold models per experiment, sigmoid probs averaged.
- E0: separate bf16 frozen backbone (as run_e0.py); the 5 fold StandardScaler+LogReg models are refit on e0_features.npz
  (deterministic lbfgs), probabilities averaged.
- Thresholds for E7_ls binary metrics are locked on results/oof_preds/E7_ls_oof_preds.csv (scan-level Top-2 of OOF slice probs).

Outputs: results/step5_heldout_scan_preds.csv, results/step5_summary.json,
         step5_e7_ls_slice_preds.csv (root, gitignored: 4.5 MB)
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import prepare_data as pdp
import train_peft as tp
import train_peft_4b as t4

BASE_DIR = Path(__file__).resolve().parent.parent  # dinov3_mosmed/ (scripts live in dinov3_mosmed/scripts/)
SPLITS_DIR = BASE_DIR / "splits"            # train/CV + held-out study lists, slice table
RESULTS_DIR = BASE_DIR / "results"          # summary tables / held-out results
OOF_DIR = RESULTS_DIR / "oof_preds"         # out-of-fold slice predictions per experiment
FIG_DIR = BASE_DIR / "figures"
OUT = BASE_DIR                              # root: gitignored cache_slices/, checkpoints/, *.npz, logs
PEFT_EXPS = ["E3_30ep", "E6_30ep", "E7_combo", "E7_ls"]
MODELS = ["E0"] + PEFT_EXPS
PRIMARY = "E7_ls"
AGGS = ["Top-2", "Max", "Top-3", "Top-5", "MeanPool"]
N_BOOT, BOOT_SEED = 5000, 42
MIN_FREE_GB = 6.0
MEAN = tp.MEAN.cuda() if torch.cuda.is_available() else tp.MEAN
STD = tp.STD.cuda() if torch.cuda.is_available() else tp.STD


# ------------------------------------------------------------------------------------------ preprocessing
def preprocess(ct_path, sid):
    """Exact replica of prepare_data.process_study's image path. Returns z list, lung px, uint8 (n,256,256), flag."""
    ct_img = nib.load(ct_path)
    ts_img = nib.load(pdp.TS_DIR / f"{sid}.nii.gz")
    assert ct_img.shape == ts_img.shape and np.allclose(ct_img.affine, ts_img.affine, atol=1e-3), sid
    reoriented = ""
    codes = nib.aff2axcodes(ct_img.affine)
    if codes != ("L", "A", "S"):  # 2/1110 MosMed studies (study_0551 PLS, study_0707 RPS; both held-out CT-1)
        to_las = nib.orientations.ornt_transform(nib.orientations.io_orientation(ct_img.affine),
                                                 nib.orientations.axcodes2ornt(("L", "A", "S")))
        ct_img, ts_img = ct_img.as_reoriented(to_las), ts_img.as_reoriented(to_las)
        assert nib.aff2axcodes(ct_img.affine) == ("L", "A", "S"), sid
        reoriented = f"reoriented_{''.join(codes)}_to_LAS"
    lung = np.isin(np.asanyarray(ts_img.dataobj), pdp.LUNG_IDS)
    ct = ct_img.get_fdata(dtype=np.float32)
    win = (np.clip(ct, pdp.HU_MIN, pdp.HU_MAX) - pdp.HU_MIN) / (pdp.HU_MAX - pdp.HU_MIN)
    del ct
    nx, ny, nz = ct_img.shape
    lung_px = lung.sum((0, 1))
    flag = ""
    if not lung.any():
        flag = "no_lung"
        zs = np.array([nz // 2])
        box = (0, nx, 0, ny)
    else:
        box = pdp.roi_box(lung.any(2))
        zs = np.where(lung_px >= pdp.MIN_LUNG_PX)[0]
        if len(zs) == 0:  # fallback so the study still gets a score; flagged + logged
            flag = "fallback_max_lung_slice"
            zs = np.array([int(np.argmax(lung_px))])
    box_v = pdp.box_to_view(box, ny)
    imgs = np.stack([np.clip(np.rint(pdp.crop_resize(pdp.to_view(win[:, :, z]), box_v, Image.BILINEAR) * 255.0), 0, 255)
                     .astype(np.uint8) for z in zs])
    flag = ";".join(f for f in (reoriented, flag) if f)
    out = (zs, lung_px[zs], imgs, flag)
    del win, lung
    return out


def to_input(u8):
    x = torch.from_numpy(u8).cuda().float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
    return (x - MEAN) / STD


# --------------------------------------------------------------------------------------------------- models
class PeftBank:
    """One shared backbone; swaps tiny trainable state_dicts (LN + LoRA + head) per fold checkpoint."""

    def __init__(self):
        self.net = t4.build(t4.EXPS["E7_combo"]).cuda().eval()  # all LN + LoRA r=4 (superset of E3/E6/E7)
        params = dict(self.net.named_parameters())
        self.slots = {n: p for n, p in params.items() if p.requires_grad}  # LN (all) + lora_A/B + head
        self.default = {n: (torch.zeros_like(p) if "lora_B" in n else p.detach().clone()) for n, p in self.slots.items()}
        self.ckpts = {}
        for e in PEFT_EXPS:
            for f in range(5):
                ck = torch.load(OUT / "checkpoints" / f"{e}_fold{f}.pt", map_location="cuda", weights_only=False)
                missing = set(ck["trainable_state"]) - set(self.slots)
                assert not missing, (e, f, list(missing)[:3])
                self.ckpts[(e, f)] = ck["trainable_state"]

    @torch.no_grad()
    def load(self, exp, fold):
        for n, p in self.slots.items():
            p.copy_(self.default[n])
        for n, v in self.ckpts[(exp, fold)].items():
            self.slots[n].copy_(v)

    @torch.inference_mode()
    def predict(self, x, exp):
        ps = []
        for f in range(5):
            self.load(exp, f)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ps.append(torch.sigmoid(self.net(x).float()).cpu().numpy())
        return np.stack(ps)  # (5, n_slices)


class E0Model:
    def __init__(self):
        self.bb = timm.create_model(tp.MODEL, pretrained=True, num_classes=0).cuda().to(torch.bfloat16).eval()
        d = np.load(OUT / "e0_features.npz", allow_pickle=True)
        X, y, fold = d["features"], d["label"], d["fold"]
        self.clfs = [make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000))
                     .fit(X[fold != k], y[fold != k]) for k in range(5)]

    @torch.inference_mode()
    def predict(self, x):
        feat = self.bb(x.to(torch.bfloat16)).float().cpu().numpy()
        return np.stack([c.predict_proba(feat)[:, 1] for c in self.clfs])


# -------------------------------------------------------------------------------------------------- metrics
def agg(p, name):
    s = np.sort(p)[::-1]
    return {"Max": s[0], "Top-2": s[:2].mean(), "Top-3": s[:3].mean(), "Top-5": s[:5].mean(), "MeanPool": s.mean()}[name]


def auc_fast(y, s):
    y = np.asarray(y).astype(bool)
    r = rankdata(s)
    npos, nneg = y.sum(), (~y).sum()
    return (r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def boot_auc(y, s, rng_seed=BOOT_SEED, n=N_BOOT):
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    rng = np.random.default_rng(rng_seed)
    res = []
    for start in range(0, n, 500):
        idx = rng.integers(0, len(y), size=(min(500, n - start), len(y)))
        yy, ss = y[idx], s[idx]
        r = rankdata(ss, axis=1)
        npos = yy.sum(1)
        nneg = yy.shape[1] - npos
        ok = (npos > 0) & (nneg > 0)
        a = ((r * yy).sum(1) - npos * (npos + 1) / 2) / np.maximum(npos * nneg, 1)
        res.append(a[ok])
    b = np.concatenate(res)
    return float(auc_fast(y, s)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def binary(y, s, thr):
    y, pred = np.asarray(y).astype(int), (np.asarray(s) >= thr).astype(int)
    tp_, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    tn, fn = int(((pred == 0) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    sens, spec = tp_ / max(tp_ + fn, 1), tn / max(tn + fp, 1)
    prec = tp_ / max(tp_ + fp, 1)
    return {"threshold": float(thr), "sensitivity": sens, "specificity": spec, "balanced_acc": (sens + spec) / 2,
            "f1": 2 * prec * sens / max(prec + sens, 1e-12), "precision": prec, "TP": tp_, "FP": fp, "TN": tn, "FN": fn}


def oof_scan(df, name):
    g = df.groupby("study_id")
    y = (g.source_group.first() == "masked_ct1").astype(int)
    return y, g.prob.agg(lambda p: agg(p.values, name)).loc[y.index]


# ----------------------------------------------------------------------------------------------------- main
def smoke_checks(bank, e0):
    """(1) on-the-fly preprocessing == cached .npy; (2) shared-bank predictions == stored OOF predictions."""
    sl = pd.read_csv(SPLITS_DIR / "train_cv_slices.csv")
    st = pd.read_csv(SPLITS_DIR / "train_cv_studies.csv").set_index("study_id")
    oofs = {"E0": pd.read_csv(OOF_DIR / "e0_oof_preds.csv")} | {e: pd.read_csv(OOF_DIR / f"{e}_oof_preds.csv") for e in PEFT_EXPS}
    sids = [sl[sl.source_group == "masked_ct1"].study_id.iloc[0], sl[sl.source_group == "ct0"].study_id.iloc[0]]
    for sid in sids:
        zs, _, u8, _ = preprocess(st.loc[sid, "ct_path"], sid)
        ref = sl[sl.study_id == sid].sort_values("z_idx")
        keep = np.isin(zs, ref.z_idx.values)  # cached set excludes ambiguous 1-49 px slices
        cached = np.stack([np.load(p) for p in ref.npy_path])
        assert (zs[keep] == ref.z_idx.values).all() and np.array_equal(u8[keep], cached), sid
        x = to_input(u8[keep])
        fold = int(st.loc[sid, "fold"])
        for m in MODELS:
            p = (e0.predict(x) if m == "E0" else bank.predict(x, m))[fold]
            o = oofs[m][oofs[m].study_id == sid].sort_values("z_idx").prob.values
            d = np.abs(p - o).max()
            print(f"  check {sid} fold{fold} {m}: max |prob - stored OOF| = {d:.4f}", flush=True)
            assert d < 0.03, (sid, m, d)
    print("  preprocessing identical to cache; shared-bank/E0 refit reproduce stored OOF predictions", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    free, status = tp.gpu_status()
    if free < MIN_FREE_GB:
        sys.exit(f"STOP: only {free:.1f} GB free VRAM ({status}); need >= {MIN_FREE_GB} GB. GPU not used.")
    print(f"GPU: {status} | threads {torch.get_num_threads()} | lung thr {pdp.MIN_LUNG_PX}", flush=True)

    bank, e0 = PeftBank(), E0Model()
    print(f"models loaded: {len(bank.ckpts)} PEFT fold checkpoints + E0 (5 refit LR) | "
          f"VRAM {torch.cuda.memory_allocated() / 1e9:.2f} GB", flush=True)
    if args.smoke:
        smoke_checks(bank, e0)

    te = pd.read_csv(SPLITS_DIR / "heldout_test_studies.csv")
    assert not set(te.study_id) & set(pd.read_csv(SPLITS_DIR / "train_cv_studies.csv").study_id)
    if args.smoke:
        te = te.groupby("ct_class").head(1).head(5)

    scan_rows, slice_rows = [], []
    for i, r in enumerate(te.itertuples(index=False), 1):
        ct_path = pdp.DATA / "studies" / r.ct_class / f"{r.study_id}.nii.gz"
        zs, lpx, u8, flag = preprocess(ct_path, r.study_id)
        if flag:
            print(f"  NOTE {r.study_id}: {flag} (n_slices={len(zs)})", flush=True)
        x = to_input(u8)
        row = {"study_id": r.study_id, "ct_class": r.ct_class, "label": r.label, "n_slices": len(zs), "flag": flag}
        for m in MODELS:
            pf = e0.predict(x) if m == "E0" else bank.predict(x, m)
            p = pf.mean(0)
            for a in AGGS:
                row[f"{m}_{a}"] = float(agg(p, a))
            if m == PRIMARY:
                for z, lp, pm, *fp in zip(zs, lpx, p, *pf):
                    slice_rows.append({"study_id": r.study_id, "ct_class": r.ct_class, "label": r.label, "z_idx": int(z),
                                       "lung_px": int(lp), "prob": float(pm), **{f"prob_f{k}": float(v) for k, v in enumerate(fp)}})
        scan_rows.append(row)
        del x, u8
        gc.collect()
        if i % 50 == 0 or args.smoke:
            print(f"  [{i}/{len(te)}] {r.study_id} {r.ct_class} n={len(zs)} E7_ls Top-2 {row['E7_ls_Top-2']:.3f} | "
                  f"{time.time() - t0:.0f}s", flush=True)
    sc = pd.DataFrame(scan_rows)
    if args.smoke:
        print(sc[["study_id", "ct_class", "n_slices"] + [f"{m}_Top-2" for m in MODELS]].round(3).to_string(index=False))
        print(f"smoke OK in {time.time() - t0:.0f}s, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        return
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sc.to_csv(RESULTS_DIR / "step5_heldout_scan_preds.csv", index=False)
    pd.DataFrame(slice_rows).to_csv(OUT / "step5_e7_ls_slice_preds.csv", index=False)

    # ---------------------------------------------------------------- metrics
    summary = {"n_studies": len(sc), "class_counts": sc.ct_class.value_counts().sort_index().to_dict(),
               "flagged_studies": sc.loc[sc.flag != "", ["study_id", "flag"]].to_dict("records"),
               "primary": {"model": PRIMARY, "rule": "Top-2"}, "n_boot": N_BOOT, "models": {}}
    y = sc.label.values
    for m in MODELS:
        oof = pd.read_csv(OOF_DIR / ("e0_oof_preds.csv" if m == "E0" else f"{m}_oof_preds.csv"))
        yo, so = oof_scan(oof, "Top-2")
        d = {"cv_top2_auc": float(auc_fast(yo, so)), "heldout": {}, "per_severity_top2": {}}
        for a in AGGS:
            auc_, lo, hi = boot_auc(y, sc[f"{m}_{a}"])
            d["heldout"][a] = {"auc": auc_, "ci95": [lo, hi]}
        for c in ["CT-1", "CT-2", "CT-3", "CT-4"]:
            sub = sc[sc.ct_class.isin(["CT-0", c])]
            auc_, lo, hi = boot_auc(sub.label, sub[f"{m}_Top-2"])
            d["per_severity_top2"][c] = {"auc": auc_, "ci95": [lo, hi], "n_pos": int((sub.ct_class == c).sum())}
        summary["models"][m] = d

    # E7_ls binary metrics with thresholds locked on its CV OOF scan-level Top-2 scores
    oof = pd.read_csv(OOF_DIR / "E7_ls_oof_preds.csv")
    yo, so = oof_scan(oof, "Top-2")
    cand = np.unique(so.values)
    j = [((so >= t) & (yo == 1)).sum() / (yo == 1).sum() + ((so < t) & (yo == 0)).sum() / (yo == 0).sum() - 1 for t in cand]
    thr_j = float(cand[int(np.argmax(j))])
    sens_ok = [t for t in cand if ((so >= t) & (yo == 1)).sum() / (yo == 1).sum() >= 0.90]
    thr_s90 = float(max(sens_ok))
    s7 = sc["E7_ls_Top-2"].values
    summary["E7_ls_binary"] = {"youden_from_oof": binary(y, s7, thr_j), "sens90_from_oof": binary(y, s7, thr_s90),
                               "note": "thresholds locked on single-fold OOF Top-2 scores; held-out scores are 5-fold "
                                       "ensemble averages, so calibration may shift slightly"}
    ws = [auc_fast(g.label, g.prob) for _, g in oof[oof.source_group == "masked_ct1"].groupby("study_id")
          if g.label.nunique() == 2]
    summary["E7_ls_within_scan_slice_auc_cv"] = {"mean": float(np.mean(ws)), "std": float(np.std(ws)), "n_scans": len(ws)}
    summary["runtime_min"] = round((time.time() - t0) / 60, 1)
    json.dump(summary, open(RESULTS_DIR / "step5_summary.json", "w"), indent=2)

    # ---------------------------------------------------------------- compact table
    print(f"\nHeld-out: {len(sc)} studies {summary['class_counts']} | flagged {len(summary['flagged_studies'])} | "
          f"{summary['runtime_min']} min | bootstrap {N_BOOT}x")
    print("| Model | CV Top-2 | **HO Top-2 [95% CI]** | Max | Top-3 | Top-5 | MeanPool | CT-1 | CT-2 | CT-3 | CT-4 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        d = summary["models"][m]
        h = d["heldout"]
        sev = " | ".join(f"{d['per_severity_top2'][c]['auc']:.3f}" for c in ["CT-1", "CT-2", "CT-3", "CT-4"])
        print(f"| {m}{' (primary)' if m == PRIMARY else ''} | {d['cv_top2_auc']:.3f} | **{h['Top-2']['auc']:.3f}** "
              f"[{h['Top-2']['ci95'][0]:.3f}-{h['Top-2']['ci95'][1]:.3f}] | {h['Max']['auc']:.3f} | {h['Top-3']['auc']:.3f} | "
              f"{h['Top-5']['auc']:.3f} | {h['MeanPool']['auc']:.3f} | {sev} |")
    for k, b in summary["E7_ls_binary"].items():
        if k == "note":
            continue
        print(f"E7_ls @ {k} (thr {b['threshold']:.3f}): Sens {b['sensitivity']:.3f} Spec {b['specificity']:.3f} "
              f"BalAcc {b['balanced_acc']:.3f} F1 {b['f1']:.3f} | TP {b['TP']} FP {b['FP']} TN {b['TN']} FN {b['FN']}")
    w = summary["E7_ls_within_scan_slice_auc_cv"]
    print(f"E7_ls within-scan slice AUC (CV, {w['n_scans']} masked scans): {w['mean']:.3f} ± {w['std']:.3f}")


if __name__ == "__main__":
    main()
