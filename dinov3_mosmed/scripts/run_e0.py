"""E0 baseline: frozen DINOv3 ViT-B/16 (timm, LVD-1689M) slice embeddings + 5-fold logistic regression.

Run (from dinov3_mosmed/):  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 python scripts/run_e0.py
Inputs:  splits/train_cv_slices.csv + cache_slices/*.npy (from prepare_data.py)
Outputs: e0_features.npz (root, gitignored), results/oof_preds/e0_oof_preds.csv (out-of-fold slice probabilities)
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

BASE_DIR = Path(__file__).resolve().parent.parent  # dinov3_mosmed/ (scripts live in dinov3_mosmed/scripts/)
SPLITS_DIR = BASE_DIR / "splits"            # train/CV + held-out study lists, slice table
RESULTS_DIR = BASE_DIR / "results"          # summary tables / held-out results
OOF_DIR = RESULTS_DIR / "oof_preds"         # out-of-fold slice predictions per experiment
FIG_DIR = BASE_DIR / "figures"
OUT = BASE_DIR                              # root: gitignored cache_slices/, checkpoints/, *.npz, logs
MODEL = "vit_base_patch16_dinov3.lvd1689m"
BATCH, WORKERS, MIN_FREE_GB = 32, 2, 6.0
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
MID_LO, MID_HI = 0.2, 0.8


def gpu_free_gb():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    tot, used, util = (float(v) for v in q.strip().splitlines()[0].split(","))
    return (tot - used) / 1024, f"{used:.0f}/{tot:.0f} MiB used, util {util:.0f}%"


class SliceDS(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = torch.from_numpy(np.load(self.paths[i])).float().div_(255.0)  # (256, 256) in [0, 1]
        return (x.unsqueeze(0).expand(3, -1, -1) - MEAN) / STD


@torch.no_grad()
def extract(paths):
    model = timm.create_model(MODEL, pretrained=True, num_classes=0).cuda().to(torch.bfloat16).eval()
    dl = DataLoader(SliceDS(paths), batch_size=BATCH, num_workers=WORKERS, shuffle=False, pin_memory=True)
    feats = [model(x.cuda(non_blocking=True).to(torch.bfloat16)).float().cpu() for x in dl]
    peak = torch.cuda.max_memory_allocated() / 1e9
    del model
    torch.cuda.empty_cache()
    return torch.cat(feats).numpy(), peak


def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")


def main():
    t0 = time.time()
    free, status = gpu_free_gb()
    if free < MIN_FREE_GB:
        sys.exit(f"STOP: only {free:.1f} GB free VRAM ({status}); need >= {MIN_FREE_GB} GB. GPU not used.")

    sl = pd.read_csv(SPLITS_DIR / "train_cv_slices.csv")
    feats, peak = extract(sl.npy_path)
    np.savez_compressed(OUT / "e0_features.npz", features=feats.astype(np.float32), study_id=sl.study_id.values,
                        z_idx=sl.z_idx.values, label=sl.label.values, fold=sl.fold.values, model=MODEL)
    t_feat = time.time() - t0

    OOF_DIR.mkdir(parents=True, exist_ok=True)
    sl["prob"] = np.nan
    fold_auc = []
    for k in sorted(sl.fold.unique()):
        tr, va = (sl.fold != k).values, (sl.fold == k).values
        assert not set(sl.study_id[tr]) & set(sl.study_id[va])
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000))
        clf.fit(feats[tr], sl.label[tr])
        sl.loc[va, "prob"] = clf.predict_proba(feats[va])[:, 1]
        fold_auc.append(auc(sl.label[va], sl.prob[va]))
    assert sl.prob.notna().all()
    rel = (sl.z_idx - sl.lung_z_min) / (sl.lung_z_max - sl.lung_z_min).clip(lower=1)
    sl["mid_lung"] = (rel >= MID_LO) & (rel <= MID_HI)
    sl[["study_id", "fold", "z_idx", "label", "source_group", "lung_px", "pathology_px", "mid_lung", "prob"]].to_csv(
        OOF_DIR / "e0_oof_preds.csv", index=False)

    pos = sl.label == 1
    neg_ct0 = (sl.label == 0) & (sl.source_group == "ct0")
    neg_m = (sl.label == 0) & (sl.source_group == "masked_ct1")
    a_all = auc(sl.label, sl.prob)
    a_ct0 = auc(sl.label[pos | neg_ct0], sl.prob[pos | neg_ct0])
    a_m = auc(sl.label[pos | neg_m], sl.prob[pos | neg_m])
    mid = sl[sl.mid_lung]
    a_mid = auc(mid.label, mid.prob)

    def topk(k):
        return lambda p: np.sort(p.values)[::-1][:k].mean()
    g = sl.groupby("study_id")
    y_scan = (g.source_group.first() == "masked_ct1").astype(int)
    scan = {n: auc(y_scan, g.prob.agg(f).loc[y_scan.index]) for n, f in
            [("Max", "max"), ("Top-2", topk(2)), ("Top-3", topk(3))]}

    free2, status2 = gpu_free_gb()
    print(f"GPU before: {status} | peak torch alloc {peak:.2f} GB | after: {status2}")
    print(f"Lung threshold 2500 px | slices {len(sl)}: pos {pos.sum()}, neg_ct0 {neg_ct0.sum()}, "
          f"neg_masked {neg_m.sum()} | emb dim {feats.shape[1]}")
    print(f"E0 OOF slice AUC  (a) overall            {a_all:.4f}   [per-fold {' '.join(f'{x:.3f}' for x in fold_auc)}]")
    print(f"                  (b) pos vs CT-0 negs   {a_ct0:.4f}")
    print(f"                  (c) pos vs masked negs {a_m:.4f}")
    print(f"                  (d) mid-lung 20-80%    {a_mid:.4f}   (n={len(mid)}: pos {(mid.label == 1).sum()}, "
          f"neg {(mid.label == 0).sum()})")
    print(f"E0 OOF scan AUC (50 CT-1 vs 50 CT-0): Max {scan['Max']:.4f} | Top-2 mean {scan['Top-2']:.4f} | "
          f"Top-3 mean {scan['Top-3']:.4f}")
    print(f"Saved e0_features.npz, e0_oof_preds.csv | extract {t_feat:.0f}s, total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
