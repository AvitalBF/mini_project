"""Step 4B: 30-epoch + regularization sweep (same 5 folds / seed / data / augmentations / eval as train_peft.py).

Run:  OMP_NUM_THREADS=2 nice -n 10 python scripts/train_peft_4b.py --exp all
      python scripts/train_peft_4b.py --exp E7_focal --smoke        (fold 0, 1 epoch, nothing saved; checks finite loss/grads)

Changes vs train_peft.py: max 30 epochs, patience 6 (val slice AUC), cosine LR with 2-epoch warmup, and the
train-fold slice AUC (no augmentation) is recorded at each fold's best epoch to inspect the train-val gap.
Same caveat: best-epoch selection uses the validation fold, so OOF metrics are optimistic.

Experiments (lr: head 1e-3, LN/LoRA 1e-4; weighted BCE with the fold's pos_weight unless noted):
  E3_30ep     all LayerNorms + head                                    WD 0.01
  E6_30ep     LoRA r=4 qkv/proj blocks 10-11 + LN blocks 10-11 + norm  WD 0.01
  E7_combo    all LayerNorms + LoRA r=4 blocks 10-11                   WD 0.01
  E7_drop_wd  E7_combo + Dropout(0.3) before head                      WD 0.05
  E7_l1_enet  E7_combo + Dropout(0.3) + 1e-3 * |head.weight|_1         WD 0.01 (ElasticNet on head)
  E7_ls       E7_combo + Dropout(0.3) + label smoothing 0.05 (targets 0.05/0.95)
  E7_focal    E7_combo + Dropout(0.3) + binary focal loss (gamma 2, alpha = fold neg fraction)

Outputs (new names only; E1-E6 files untouched): checkpoints/{exp}_fold{f}.pt,
results/oof_preds/{exp}_oof_preds.csv, results/peft_4b_results.csv.
"""
import argparse
import math
import sys
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_peft as tp  # dataset, augmentations, loaders, metrics, seeding, prediction helpers

OUT, CKPT = tp.OUT, tp.CKPT
SPLITS_DIR, RESULTS_DIR, OOF_DIR = tp.SPLITS_DIR, tp.RESULTS_DIR, tp.OOF_DIR
SEED = tp.SEED
MAX_EPOCHS, PATIENCE, WARMUP_EPOCHS = 30, 6, 2
LR_HEAD, LR_BACKBONE = 1e-3, 1e-4
MIN_FREE_GB = 8.0

BASE = dict(ln="all", lora_r=4, drop=0.0, wd=0.01, l1=0.0, ls=0.0, focal=False)
EXPS = {
    "E3_30ep": {**BASE, "lora_r": 0},
    "E6_30ep": {**BASE, "ln": "last2"},
    "E7_combo": BASE,
    "E7_drop_wd": {**BASE, "drop": 0.3, "wd": 0.05},
    "E7_l1_enet": {**BASE, "drop": 0.3, "l1": 1e-3},
    "E7_ls": {**BASE, "drop": 0.3, "ls": 0.05},
    "E7_focal": {**BASE, "drop": 0.3, "focal": True},
}
RESULTS = RESULTS_DIR / "peft_4b_results.csv"


class Net(nn.Module):
    def __init__(self, backbone, drop):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(backbone.num_features, 1)

    def forward(self, x):
        return self.head(self.drop(self.backbone(x))).squeeze(1)


def build(cfg):
    bb = timm.create_model(tp.MODEL, pretrained=True, num_classes=0)
    for blk in bb.blocks:  # route qkv through the module so LoRA is not bypassed (see train_peft.build)
        a = blk.attn
        if getattr(a, "q_bias", None) is not None and a.qkv is not None:
            assert a.qkv.bias is None
            a.qkv_bias_separate = True
    if cfg["lora_r"]:
        from peft import LoraConfig, inject_adapter_in_model
        r = cfg["lora_r"]
        bb = inject_adapter_in_model(LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.1, bias="none",
                                                target_modules=r"blocks\.(10|11)\.attn\.(qkv|proj)"), bb)
    for p in bb.parameters():
        p.requires_grad = False
    for n, m in bb.named_modules():
        if isinstance(m, nn.LayerNorm) and (cfg["ln"] == "all" or n.startswith(tp.LAST2) or n == "norm"):
            for p in m.parameters():
                p.requires_grad = True
    for n, p in bb.named_parameters():
        if "lora_" in n:
            p.requires_grad = True
    return Net(bb, cfg["drop"])


def lora_sanity(cfg):
    net = build(cfg).cuda().eval()
    x = torch.randn(2, 3, 256, 256, device="cuda")
    with torch.no_grad():
        y0 = net.backbone(x)
        for n, p in net.backbone.named_parameters():
            if "lora_B" in n:
                p.add_(0.05 * torch.randn_like(p))
        d = (net.backbone(x) - y0).abs().max().item()
    n = sum(1 for k, m in net.backbone.named_modules() if k.endswith(("attn.qkv", "attn.proj")) and hasattr(m, "lora_A"))
    del net
    torch.cuda.empty_cache()
    assert n == 4 and d > 1e-4, (n, d)
    return n, d


def make_loss(cfg, n_pos, n_neg):
    pos_weight = torch.tensor(n_neg / n_pos, device="cuda")
    alpha = n_neg / (n_pos + n_neg)  # weight of the positive (minority) class

    def loss_fn(logit, y):
        if cfg["focal"]:
            bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
            p_t = torch.exp(-bce)
            a_t = alpha * y + (1 - alpha) * (1 - y)
            return (a_t * (1 - p_t) ** 2.0 * bce).mean()
        t = y * (1 - 2 * cfg["ls"]) + cfg["ls"] if cfg["ls"] else y
        return F.binary_cross_entropy_with_logits(logit, t, pos_weight=pos_weight)
    return loss_fn


def run_fold(exp, fold, sl, max_epochs, save=True, log=print):
    cfg = EXPS[exp]
    tp.seed_all(SEED + fold)
    tr, va = sl[sl.fold != fold].reset_index(drop=True), sl[sl.fold == fold].reset_index(drop=True)
    assert not set(tr.study_id) & set(va.study_id)
    net = build(cfg).cuda()
    bb_p = [p for p in net.backbone.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": list(net.head.parameters()), "lr": LR_HEAD},
                             {"params": bb_p, "lr": LR_BACKBONE}], weight_decay=cfg["wd"])
    loss_fn = make_loss(cfg, int(tr.label.sum()), int((tr.label == 0).sum()))

    dl_tr = tp.loader(tr, True, SEED + fold)
    dl_tr_eval, dl_va = tp.loader(tr, False, SEED + fold), tp.loader(va, False, SEED + fold)
    steps_ep = len(dl_tr)
    total, warm = MAX_EPOCHS * steps_ep, WARMUP_EPOCHS * steps_ep
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / (total - warm)))))
    trainable = [p for p in net.parameters() if p.requires_grad]

    best = {"auc": -1.0, "epoch": -1, "prob": None, "train_auc": float("nan")}
    bad, max_gnorm = 0, 0.0
    for ep in range(max_epochs):
        net.train()
        t, loss_sum = time.time(), 0.0
        for x, y in dl_tr:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = net(x)
            loss = loss_fn(logit.float(), y)
            if cfg["l1"]:
                loss = loss + cfg["l1"] * net.head.weight.abs().sum()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{exp} fold {fold} epoch {ep}: non-finite loss {loss.item()}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in trainable if p.grad is not None]))
            if not torch.isfinite(gn):
                raise FloatingPointError(f"{exp} fold {fold} epoch {ep}: non-finite grad norm")
            max_gnorm = max(max_gnorm, gn.item())
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
        prob = tp.predict(net, dl_va)
        a = tp.auc(va.label, prob)
        improved = a > best["auc"]
        if improved:
            tr_auc = tp.auc(tr.label, tp.predict(net, dl_tr_eval))
            best = {"auc": a, "epoch": ep, "prob": prob, "train_auc": tr_auc}
            bad = 0
            if save:
                torch.save({"exp": exp, "fold": fold, "epoch": ep, "val_auc": a, "train_auc": tr_auc, "model": tp.MODEL,
                            "cfg": cfg, "trainable_state": tp.trainable_state(net)}, CKPT / f"{exp}_fold{fold}.pt")
        else:
            bad += 1
        mark = f" * train_auc {best['train_auc']:.4f}" if improved else ""
        log(f"    {exp} f{fold} ep{ep:02d} loss {loss_sum / len(tr):.4f} val_auc {a:.4f}{mark} ({time.time() - t:.0f}s)")
        if bad >= PATIENCE:
            break
    va = va.assign(prob=best["prob"])
    del net, opt, dl_tr, dl_tr_eval, dl_va
    torch.cuda.empty_cache()
    return va, best, max_gnorm


def run_exp(exp, sl, log):
    t0 = time.time()
    net = build(EXPS[exp])
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    del net
    log(f"== {exp} {EXPS[exp]} | trainable params {n_train:,}")
    oof, bests = [], []
    for f in sorted(sl.fold.unique()):
        va, b, _ = run_fold(exp, int(f), sl, MAX_EPOCHS, log=log)
        oof.append(va)
        bests.append(b)
        log(f"  {exp} fold {f}: best epoch {b['epoch']}, train AUC {b['train_auc']:.4f}, val AUC {b['auc']:.4f}")
    oof = pd.concat(oof).sort_values(["study_id", "z_idx"]).reset_index(drop=True)
    assert len(oof) == len(sl) and oof.prob.notna().all()
    oof[["study_id", "fold", "z_idx", "label", "source_group", "lung_px", "pathology_px", "mid_lung", "prob"]].to_csv(
        OOF_DIR / f"{exp}_oof_preds.csv", index=False)
    m = tp.metrics(oof)
    row = {"exp": exp, "trainable_params": n_train,
           "avg_best_epoch": np.mean([b["epoch"] + 1 for b in bests]),  # 1-based epochs
           "train_auc": np.mean([b["train_auc"] for b in bests]),
           "mean_fold_val_auc": np.mean([b["auc"] for b in bests]), **m,
           "fold_val_aucs": " ".join(f"{b['auc']:.4f}" for b in bests),
           "fold_train_aucs": " ".join(f"{b['train_auc']:.4f}" for b in bests),
           "best_epochs_1based": " ".join(str(b["epoch"] + 1) for b in bests),
           "minutes": round((time.time() - t0) / 60, 1)}
    log(f"  {exp} done: " + ", ".join(f"{k} {v:.4f}" for k, v in m.items()) + f" | {row['minutes']} min")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=list(EXPS) + ["all"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    free, status = tp.gpu_status()
    if free < MIN_FREE_GB:
        sys.exit(f"STOP: only {free:.1f} GB free VRAM ({status}); need >= {MIN_FREE_GB} GB. GPU not used.")
    print(f"GPU: {status} | threads {torch.get_num_threads()}", flush=True)

    sl = pd.read_csv(SPLITS_DIR / "train_cv_slices.csv")
    rel = (sl.z_idx - sl.lung_z_min) / (sl.lung_z_max - sl.lung_z_min).clip(lower=1)
    sl["mid_lung"] = (rel >= 0.2) & (rel <= 0.8)
    exps = list(EXPS) if args.exp == "all" else [args.exp]
    for e in exps:
        if EXPS[e]["lora_r"]:
            n, d = lora_sanity(EXPS[e])
            print(f"LoRA sanity {e}: {n} wrapped layers, output delta {d:.3g}", flush=True)
            break

    def log(s):
        print(s, flush=True)

    if args.smoke:
        t = time.time()
        _, b, g = run_fold(exps[0], 0, sl, 1, save=False, log=log)
        print(f"smoke {exps[0]}: loss & grads finite (max grad norm {g:.3g}), val AUC {b['auc']:.4f}, "
              f"train AUC {b['train_auc']:.4f}, {time.time() - t:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        return

    for d in (CKPT, OOF_DIR):
        d.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in exps:
        rows.append(run_exp(e, sl, log))
        prev = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=["exp"])
        prev = prev[~prev.exp.isin([r["exp"] for r in rows])]
        order = {k: i for i, k in enumerate(EXPS)}
        pd.concat([prev, pd.DataFrame(rows)]).sort_values("exp", key=lambda s: s.map(order)).to_csv(RESULTS, index=False)

    res = pd.read_csv(RESULTS)
    print("\n| Exp | Params | Avg Best Ep | Train AUC | Val Slice AUC | Mid-Lung | Scan Max | Scan Top-2 | Scan Top-3 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in res.itertuples():
        print(f"| {r.exp} | {r.trainable_params:,} | {r.avg_best_epoch:.1f} | {r.train_auc:.4f} | {r.slice_auc:.4f} | "
              f"{r.mid_lung_auc:.4f} | {r.scan_max_auc:.4f} | {r.scan_top2_auc:.4f} | {r.scan_top3_auc:.4f} |")


if __name__ == "__main__":
    main()
