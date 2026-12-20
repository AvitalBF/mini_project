"""PEFT fine-tuning of DINOv3 ViT-B/16 on pancreas-ROI slices (2D or 2.5D input).

Run (from dinov3_panorama/):
  OMP_NUM_THREADS=2 nice -n 10 python scripts/train_peft.py --exp E3 --mode 2d
  OMP_NUM_THREADS=2 nice -n 10 python scripts/train_peft.py --exp E7_ls --mode auto   # mode chosen by E3 val AUC
  add --smoke for a 1-epoch run on the smoke-cached studies (outputs tagged _smoke)

E3:    all LayerNorms + linear head, weighted BCE.
E7_ls: all LayerNorms + LoRA r=4 (attn.qkv/proj, blocks 10-11) + head dropout 0.3 + label smoothing 0.05 + weighted BCE.
Train set: train-split slices with slice_label in {0,1} (non-PDAC + manual-mask PDAC; automatic-mask PDAC excluded).
Each epoch uses every positive slice + a fresh seeded sample of 3x as many negatives (fast, balanced epochs);
pos_weight = sampled neg/pos. bf16 autocast, batch 64, AdamW (head 1e-3, backbone 1e-4, WD 0.01), cosine LR with
1-epoch warmup, up to 20 epochs, early stopping (patience 5) on val slice ROC-AUC (val slices with label 0/1).
Saves the best trainable weights (checkpoints/<exp>_<mode>.pt), probabilities for all val + test slices
(results/slice_preds/<exp>_<mode>.csv) and results/train_<exp>_<mode>.json. Test predictions are written for
eval_test.py only; nothing here looks at test labels.
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import CKPT, PREDS_DIR, RESULTS_DIR, SEED, auc, build, load_slices, loader, seed_all, wait_for_gpu

EXPS = {"E3": dict(lora_r=0, drop=0.0, ls=0.0), "E7_ls": dict(lora_r=4, drop=0.3, ls=0.05)}
EPOCHS, PATIENCE, WARMUP, NEG_RATIO = 20, 5, 1, 3
LR_HEAD, LR_BB, WD, BATCH = 1e-3, 1e-4, 1e-2, 64


def pick_mode(smoke=False):
    sfx = "_smoke" if smoke else ""
    r = {m: json.loads((RESULTS_DIR / f"train_E3_{m}{sfx}.json").read_text())["val_slice_auc"] for m in ("2d", "25d")}
    win = max(r, key=r.get)
    dec = {"rule": "E3 val slice ROC-AUC (test never used)", "E3_val_slice_auc": r, "winner": win}
    (RESULTS_DIR / f"mode_decision{sfx}.json").write_text(json.dumps(dec, indent=2))
    print(f"MODE DECISION: E3 val slice AUC 2D {r['2d']:.4f} vs 2.5D {r['25d']:.4f} -> E7_ls uses '{win}'", flush=True)
    return win


@torch.no_grad()
def predict(net, df, mode):
    net.eval()
    out = []
    for x, _ in loader(df, mode, train=False, seed=0, batch=128):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(net(x.cuda(non_blocking=True)).float()).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPS))
    ap.add_argument("--mode", required=True, choices=["2d", "25d", "auto"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    t0 = time.time()
    mode = pick_mode(a.smoke) if a.mode == "auto" else a.mode
    cfg = EXPS[a.exp]
    tag = f"{a.exp}_{mode}" + ("_smoke" if a.smoke else "")
    wait_for_gpu()
    seed_all(SEED)

    sl = load_slices(a.smoke)
    lab = sl.slice_label >= 0
    tr = sl[lab & ((sl.split == "train") | a.smoke)].reset_index(drop=True)
    va = sl[lab & ((sl.split == "val") | a.smoke)].reset_index(drop=True)
    pos_idx, neg_idx = np.where(tr.slice_label == 1)[0], np.where(tr.slice_label == 0)[0]
    n_neg_ep = min(len(neg_idx), NEG_RATIO * len(pos_idx))
    epochs = 1 if a.smoke else EPOCHS
    steps_ep = math.ceil((len(pos_idx) + n_neg_ep) / BATCH)
    print(f"{tag}: train {len(tr)} labelled slices ({len(pos_idx)} pos, {len(neg_idx)} neg; per epoch {len(pos_idx)} pos "
          f"+ {n_neg_ep} neg = {steps_ep} steps) | val {len(va)} slices ({int(va.slice_label.sum())} pos)", flush=True)

    net = build(cfg["lora_r"], cfg["drop"]).cuda()
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    bb_p = [p for p in net.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": list(net.head.parameters()), "lr": LR_HEAD},
                             {"params": bb_p, "lr": LR_BB}], weight_decay=WD)
    total, warm = EPOCHS * steps_ep, WARMUP * steps_ep
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / (total - warm)))))
    pos_weight = torch.tensor(n_neg_ep / max(len(pos_idx), 1), device="cuda")
    trainable = [p for p in net.parameters() if p.requires_grad]

    best, bad, hist = {"auc": -1.0, "epoch": -1}, 0, []
    CKPT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    for ep in range(epochs):
        te = time.time()
        ep_df = tr.iloc[np.concatenate([pos_idx, rng.choice(neg_idx, n_neg_ep, replace=False)])]
        net.train()
        loss_sum, n = 0.0, 0
        for x, y in loader(ep_df, mode, train=True, seed=SEED + ep, batch=BATCH):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = net(x)
            t = y * (1 - 2 * cfg["ls"]) + cfg["ls"] if cfg["ls"] else y
            loss = F.binary_cross_entropy_with_logits(logit.float(), t, pos_weight=pos_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in trainable if p.grad is not None]))
            if not torch.isfinite(gn):
                raise FloatingPointError(f"non-finite gradient at epoch {ep}")
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        t_train = time.time() - te
        p = predict(net, va, mode)
        v = auc(va.slice_label.values, p)
        hist.append({"epoch": ep + 1, "loss": loss_sum / n, "val_slice_auc": v, "secs": round(time.time() - te)})
        improved = v > best["auc"]
        if improved:
            best = {"auc": v, "epoch": ep + 1}
            bad = 0
            torch.save({"exp": a.exp, "mode": mode, "epoch": ep + 1, "val_slice_auc": v, "cfg": cfg,
                        "trainable_state": {k: q.detach().cpu() for k, q in net.named_parameters() if q.requires_grad}},
                       CKPT / f"{tag}.pt")
        else:
            bad += 1
        print(f"  {tag} ep{ep + 1:02d} loss {loss_sum / n:.4f} val_slice_auc {v:.4f}{' *' if improved else ''} "
              f"(train {t_train:.0f}s, total {time.time() - te:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB)",
              flush=True)
        if bad >= PATIENCE:
            break

    state = torch.load(CKPT / f"{tag}.pt", weights_only=False)["trainable_state"]
    with torch.no_grad():
        params = dict(net.named_parameters())
        for k, v in state.items():
            params[k].copy_(v.cuda())
    keep = sl[sl.split.isin(["val", "test"]) | a.smoke].reset_index(drop=True)
    keep["prob"] = predict(net, keep, mode)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    keep[["study_id", "split", "k", "z_idx", "slice_label", "lesion_px", "prob"]].to_csv(PREDS_DIR / f"{tag}.csv", index=False)
    res = {"model": a.exp, "mode": mode, "val_slice_auc": best["auc"], "best_epoch": best["epoch"], "trainable_params": n_train,
           "epochs_run": len(hist), "history": hist, "per_epoch_pos": int(len(pos_idx)), "per_epoch_neg": int(n_neg_ep),
           "total_min": round((time.time() - t0) / 60, 1)}
    (RESULTS_DIR / f"train_{tag}.json").write_text(json.dumps(res, indent=2))
    print(f"{tag}: best val slice AUC {best['auc']:.4f} at epoch {best['epoch']} | {n_train:,} trainable | "
          f"{res['total_min']} min", flush=True)


if __name__ == "__main__":
    main()
