"""Step 4: E1-E6 parameter-efficient fine-tuning sweep of DINOv3 ViT-B/16 on cached MosMedData lung slices.

Run:  OMP_NUM_THREADS=2 nice -n 10 python scripts/train_peft.py --exp all          (E1..E6 sequentially)
      python scripts/train_peft.py --exp E5 --smoke                                 (1 fold, 1 epoch, nothing saved)

Experiments (all with a new nn.Linear(768, 1) head):
  E1  frozen backbone, head only
  E2  LayerNorms of blocks.10/11 + final norm
  E3  all LayerNorms of the backbone
  E4-E6  LoRA r=1/2/4 (alpha=2r, dropout 0.1) on attn.qkv + attn.proj of blocks.10/11, + E2's LayerNorms

Uses the fixed folds of splits/train_cv_slices.csv. Early stopping and checkpoint selection use the validation fold's
slice ROC-AUC (the same fold that produces the OOF predictions) -> OOF metrics are optimistically biased
by best-epoch selection; compare experiments to each other, and confirm on the held-out test set.

Outputs: checkpoints/{exp}_fold{f}.pt (trainable params + head only), results/oof_preds/{exp}_oof_preds.csv,
results/peft_results.csv.
"""
import argparse
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

BASE_DIR = Path(__file__).resolve().parent.parent  # dinov3_mosmed/ (scripts live in dinov3_mosmed/scripts/)
SPLITS_DIR = BASE_DIR / "splits"            # train/CV + held-out study lists, slice table
RESULTS_DIR = BASE_DIR / "results"          # summary tables / held-out results
OOF_DIR = RESULTS_DIR / "oof_preds"         # out-of-fold slice predictions per experiment
FIG_DIR = BASE_DIR / "figures"
OUT = BASE_DIR                              # root: gitignored cache_slices/, checkpoints/, *.npz, logs
CKPT = OUT / "checkpoints"
MODEL = "vit_base_patch16_dinov3.lvd1689m"
SEED = 42
BATCH, WORKERS = 32, 2
MAX_EPOCHS, PATIENCE, WARMUP_EPOCHS = 15, 4, 1
LR_HEAD, LR_BACKBONE, WD = 1e-3, 1e-4, 1e-2
MIN_FREE_GB = 8.0
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
LAST2 = ("blocks.10.", "blocks.11.")
EXPS = {
    "E1": dict(ln="none", lora_r=0),
    "E2": dict(ln="last2", lora_r=0),
    "E3": dict(ln="all", lora_r=0),
    "E4": dict(ln="last2", lora_r=1),
    "E5": dict(ln="last2", lora_r=2),
    "E6": dict(ln="last2", lora_r=4),
}


# ----------------------------------------------------------------------------------------------- utils
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def gpu_status():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    tot, used, util = (float(v) for v in q.strip().splitlines()[0].split(","))
    return (tot - used) / 1024, f"{used:.0f}/{tot:.0f} MiB used, util {util:.0f}%"


def auc(y, p):
    y = np.asarray(y)
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")


def metrics(df):
    """Slice AUC, mid-lung AUC and scan-level AUCs (masked CT-1 vs CT-0 studies) from OOF predictions."""
    g = df.groupby("study_id")
    y_scan = (g.source_group.first() == "masked_ct1").astype(int)

    def topk(k):
        return lambda p: np.sort(p.values)[::-1][:k].mean()
    mid = df[df.mid_lung.astype(bool)]
    return {"slice_auc": auc(df.label, df.prob), "mid_lung_auc": auc(mid.label, mid.prob),
            "scan_max_auc": auc(y_scan, g.prob.max().loc[y_scan.index]),
            "scan_top2_auc": auc(y_scan, g.prob.agg(topk(2)).loc[y_scan.index]),
            "scan_top3_auc": auc(y_scan, g.prob.agg(topk(3)).loc[y_scan.index])}


# ------------------------------------------------------------------------------------------------ data
class SliceDS(Dataset):
    def __init__(self, paths, labels, train):
        self.paths, self.labels = list(paths), np.asarray(labels, dtype=np.float32)
        # CT-safe light augmentation on the 1-channel [0,1] image; fill 0 = air (-1350 HU after windowing)
        self.aug = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomAffine(degrees=10, translate=(0.05, 0.05), interpolation=v2.InterpolationMode.BILINEAR, fill=0.0),
            v2.ColorJitter(brightness=0.1, contrast=0.1),
        ]) if train else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = torch.from_numpy(np.load(self.paths[i])).float().div_(255.0).unsqueeze(0)  # (1, 256, 256)
        if self.aug is not None:
            x = self.aug(x).clamp_(0, 1)
        return (x.expand(3, -1, -1) - MEAN) / STD, self.labels[i]


def loader(df, train, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(SliceDS(df.npy_path, df.label, train), batch_size=BATCH, shuffle=train, drop_last=False,
                      num_workers=WORKERS, pin_memory=True, worker_init_fn=seed_worker, generator=g,
                      persistent_workers=True)


# ----------------------------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.num_features, 1)
        self.backbone_frozen = False

    def forward(self, x):
        if self.backbone_frozen:
            with torch.no_grad():
                f = self.backbone(x)
        else:
            f = self.backbone(x)
        return self.head(f).squeeze(1)


def build(exp):
    cfg = EXPS[exp]
    bb = timm.create_model(MODEL, pretrained=True, num_classes=0)
    # Make sure LoRA on attn.qkv is actually used: with separate q/k/v biases, timm's EvaAttention may call
    # F.linear(x, self.qkv.weight, bias) directly (bypassing the module). qkv(x) + bias is mathematically identical.
    for blk in bb.blocks:
        a = blk.attn
        if getattr(a, "q_bias", None) is not None and a.qkv is not None:
            assert a.qkv.bias is None
            a.qkv_bias_separate = True
    if cfg["lora_r"]:
        from peft import LoraConfig, inject_adapter_in_model
        r = cfg["lora_r"]
        lcfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.1, bias="none",
                          target_modules=r"blocks\.(10|11)\.attn\.(qkv|proj)")
        bb = inject_adapter_in_model(lcfg, bb)
    for p in bb.parameters():
        p.requires_grad = False
    for n, m in bb.named_modules():
        is_ln = isinstance(m, nn.LayerNorm)
        if is_ln and (cfg["ln"] == "all" or (cfg["ln"] == "last2" and (n.startswith(LAST2) or n == "norm"))):
            for p in m.parameters():
                p.requires_grad = True
    for n, p in bb.named_parameters():
        if "lora_" in n:
            p.requires_grad = True
    net = Net(bb)
    net.backbone_frozen = not any(p.requires_grad for p in bb.parameters())
    return net


def lora_sanity(exp):
    """Perturbing lora_B must change the output, otherwise LoRA is bypassed."""
    net = build(exp).cuda().eval()
    x = torch.randn(2, 3, 256, 256, device="cuda")
    with torch.no_grad():
        y0 = net.backbone(x)
        for n, p in net.backbone.named_parameters():
            if "lora_B" in n:
                p.add_(0.05 * torch.randn_like(p))
        y1 = net.backbone(x)
    n_lora = sum(1 for n, _ in net.backbone.named_modules() if n.endswith(("attn.qkv", "attn.proj")) and
                 hasattr(_, "lora_A"))
    d = (y1 - y0).abs().max().item()
    del net
    torch.cuda.empty_cache()
    assert n_lora == 4 and d > 1e-4, (n_lora, d)
    return n_lora, d


def trainable_state(net):
    return {n: p.detach().cpu() for n, p in net.named_parameters() if p.requires_grad}


# -------------------------------------------------------------------------------------------- training
@torch.no_grad()
def predict(net, dl):
    net.eval()
    out = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(net(x.cuda(non_blocking=True)).float()).cpu())
    return torch.cat(out).numpy()


def run_fold(exp, fold, sl, max_epochs, save=True, log=print):
    seed_all(SEED + fold)
    tr, va = sl[sl.fold != fold].reset_index(drop=True), sl[sl.fold == fold].reset_index(drop=True)
    assert not set(tr.study_id) & set(va.study_id)
    net = build(exp).cuda()
    head_p = list(net.head.parameters())
    bb_p = [p for p in net.backbone.parameters() if p.requires_grad]
    groups = [{"params": head_p, "lr": LR_HEAD}] + ([{"params": bb_p, "lr": LR_BACKBONE}] if bb_p else [])
    opt = torch.optim.AdamW(groups, weight_decay=WD)
    n_pos, n_neg = int(tr.label.sum()), int((tr.label == 0).sum())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos, device="cuda"))

    dl_tr, dl_va = loader(tr, True, SEED + fold), loader(va, False, SEED + fold)
    steps_ep = len(dl_tr)
    total, warm = MAX_EPOCHS * steps_ep, WARMUP_EPOCHS * steps_ep

    def lr_lambda(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best = {"auc": -1.0, "epoch": -1, "prob": None}
    bad = 0
    for ep in range(max_epochs):
        net.train()
        if net.backbone_frozen:
            net.backbone.eval()
        t, loss_sum = time.time(), 0.0
        for x, y in dl_tr:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = net(x)
            loss = crit(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
        prob = predict(net, dl_va)
        a = auc(va.label, prob)
        improved = a > best["auc"]
        if improved:
            best = {"auc": a, "epoch": ep, "prob": prob}
            bad = 0
            if save:
                torch.save({"exp": exp, "fold": fold, "epoch": ep, "val_auc": a, "model": MODEL, "cfg": EXPS[exp],
                            "trainable_state": trainable_state(net)}, CKPT / f"{exp}_fold{fold}.pt")
        else:
            bad += 1
        log(f"    {exp} f{fold} ep{ep:02d} loss {loss_sum / len(tr):.4f} val_auc {a:.4f}{' *' if improved else ''} "
            f"({time.time() - t:.0f}s)")
        if bad >= PATIENCE:
            break
    va = va.assign(prob=best["prob"])
    del net, opt, dl_tr, dl_va
    torch.cuda.empty_cache()
    return va, best["epoch"], best["auc"]


def run_exp(exp, sl, log):
    t0 = time.time()
    net = build(exp)
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    del net
    log(f"== {exp} {EXPS[exp]} | trainable params {n_train:,}")
    oof, eps, faucs = [], [], []
    for f in sorted(sl.fold.unique()):
        va, ep, a = run_fold(exp, int(f), sl, MAX_EPOCHS, log=log)
        oof.append(va)
        eps.append(ep)
        faucs.append(a)
        log(f"  {exp} fold {f}: best epoch {ep}, val AUC {a:.4f}")
    oof = pd.concat(oof).sort_values(["study_id", "z_idx"]).reset_index(drop=True)
    assert len(oof) == len(sl) and oof.prob.notna().all()
    oof[["study_id", "fold", "z_idx", "label", "source_group", "lung_px", "pathology_px", "mid_lung", "prob"]].to_csv(
        OOF_DIR / f"{exp}_oof_preds.csv", index=False)
    m = metrics(oof)
    row = {"exp": exp, "trainable_params": n_train, **m,
           "fold_aucs": " ".join(f"{x:.4f}" for x in faucs), "best_epochs": " ".join(map(str, eps)),
           "minutes": round((time.time() - t0) / 60, 1)}
    log(f"  {exp} done: " + ", ".join(f"{k} {v:.4f}" for k, v in m.items()) + f" | {row['minutes']} min")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=list(EXPS) + ["all"])
    ap.add_argument("--smoke", action="store_true", help="fold 0, 1 epoch, nothing saved")
    args = ap.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    free, status = gpu_status()
    if free < MIN_FREE_GB:
        sys.exit(f"STOP: only {free:.1f} GB free VRAM ({status}); need >= {MIN_FREE_GB} GB. GPU not used.")
    print(f"GPU: {status} | threads {torch.get_num_threads()}", flush=True)

    sl = pd.read_csv(SPLITS_DIR / "train_cv_slices.csv")
    rel = (sl.z_idx - sl.lung_z_min) / (sl.lung_z_max - sl.lung_z_min).clip(lower=1)
    sl["mid_lung"] = (rel >= 0.2) & (rel <= 0.8)
    exps = list(EXPS) if args.exp == "all" else [args.exp]

    if any(EXPS[e]["lora_r"] for e in exps):
        n, d = lora_sanity(next(e for e in exps if EXPS[e]["lora_r"]))
        print(f"LoRA sanity: {n} wrapped layers, output changes by {d:.3g} when lora_B is perturbed", flush=True)

    def log(s):
        print(s, flush=True)

    if args.smoke:
        t = time.time()
        _, _, a = run_fold(exps[0], 0, sl, 1, save=False, log=log)
        print(f"smoke {exps[0]}: fold 0, 1 epoch, val AUC {a:.4f}, {time.time() - t:.0f}s, "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        return

    for d in (CKPT, OOF_DIR):
        d.mkdir(parents=True, exist_ok=True)
    res_path = RESULTS_DIR / "peft_results.csv"
    rows = []
    for e in exps:
        rows.append(run_exp(e, sl, log))
        prev = pd.read_csv(res_path) if res_path.exists() else pd.DataFrame()
        prev = prev[~prev.exp.isin([r["exp"] for r in rows])] if len(prev) else prev
        pd.concat([prev, pd.DataFrame(rows)]).sort_values("exp").to_csv(res_path, index=False)

    # ---- final comparison table incl. E0 (frozen features + logistic regression)
    e0 = pd.read_csv(OOF_DIR / "e0_oof_preds.csv")
    res = pd.read_csv(res_path)
    table = [{"exp": "E0", "trainable_params": 769, **metrics(e0)}] + res.to_dict("records")
    print("\n| Exp | Trainable Params | Slice AUC | Mid-Lung AUC | Scan Max AUC | Scan Top-2 AUC | Scan Top-3 AUC |")
    print("|---|---|---|---|---|---|---|")
    for r in table:
        print(f"| {r['exp']} | {int(r['trainable_params']):,} | {r['slice_auc']:.4f} | {r['mid_lung_auc']:.4f} | "
              f"{r['scan_max_auc']:.4f} | {r['scan_top2_auc']:.4f} | {r['scan_top3_auc']:.4f} |")


if __name__ == "__main__":
    main()
