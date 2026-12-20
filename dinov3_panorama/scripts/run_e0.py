"""E0: frozen DINOv3 ViT-B/16 slice embeddings (2D or 2.5D input) + StandardScaler + LogisticRegression(balanced).

Run (from dinov3_panorama/):  OMP_NUM_THREADS=2 nice -n 10 python scripts/run_e0.py --mode {2d,25d} [--smoke]
Trains on train-split slices with slice_label in {0, 1} (non-PDAC + manual-mask PDAC); reports val slice ROC-AUC;
writes probabilities for every val + test slice (incl. label -1) to results/slice_preds/E0_<mode>.csv.
Embeddings are kept in features_E0_<mode>.npz at the folder root (gitignored).
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import BASE_DIR, MODEL, PREDS_DIR, RESULTS_DIR, auc, load_slices, loader, wait_for_gpu


@torch.no_grad()
def embed(df, mode):
    m = timm.create_model(MODEL, pretrained=True, num_classes=0).cuda().to(torch.bfloat16).eval()
    out = [m(x.cuda(non_blocking=True).to(torch.bfloat16)).float().cpu() for x, _ in
           loader(df, mode, train=False, seed=0, batch=128)]
    del m
    torch.cuda.empty_cache()
    return torch.cat(out).numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["2d", "25d"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    wait_for_gpu()
    sl = load_slices(a.smoke)
    tag = f"E0_{a.mode}" + ("_smoke" if a.smoke else "")
    X = embed(sl, a.mode)
    np.savez(BASE_DIR / f"features_{tag}.npz", X=X.astype(np.float16), study_id=sl.study_id.values, k=sl.k.values)
    t_emb = time.time() - t0

    tr = (sl.slice_label >= 0).values & ((sl.split == "train").values | a.smoke)
    va = (sl.slice_label >= 0).values & ((sl.split == "val").values | a.smoke)
    clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000))
    clf.fit(X[tr], sl.slice_label.values[tr])
    sl["prob"] = clf.predict_proba(X)[:, 1]
    val_auc = auc(sl.slice_label.values[va], sl.prob.values[va])
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    keep = sl.split.isin(["val", "test"]) | a.smoke
    sl.loc[keep, ["study_id", "split", "k", "z_idx", "slice_label", "lesion_px", "prob"]].to_csv(
        PREDS_DIR / f"{tag}.csv", index=False)
    res = {"model": "E0", "mode": a.mode, "val_slice_auc": val_auc, "n_train_slices": int(tr.sum()),
           "n_train_pos": int((sl.slice_label.values[tr] == 1).sum()), "n_val_slices": int(va.sum()),
           "lr_iters": int(clf[-1].n_iter_[0]), "embed_s": round(t_emb), "total_s": round(time.time() - t0)}
    (RESULTS_DIR / f"train_{tag}.json").write_text(json.dumps(res, indent=2))
    print(f"{tag}: val slice AUC {val_auc:.4f} | train {res['n_train_slices']} slices ({res['n_train_pos']} pos) | "
          f"LR iters {res['lr_iters']} | embed {t_emb:.0f}s, total {res['total_s']}s", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
