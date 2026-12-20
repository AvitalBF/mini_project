"""Shared paths, constants, data, model and metric helpers for the DINOv3 PANORAMA (PDAC) experiment."""
import math
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata

BASE_DIR = Path(__file__).resolve().parent.parent  # dinov3_panorama/
SPLITS_DIR = BASE_DIR / "splits"
RESULTS_DIR = BASE_DIR / "results"
PREDS_DIR = RESULTS_DIR / "slice_preds"
FIG_DIR = BASE_DIR / "figures"
CACHE = BASE_DIR / "cache_slices"   # one (N, 256, 256) uint8 .npy per study (gitignored)
META = BASE_DIR / "cache_meta"      # one .json per study (resume marker + per-study info)
CKPT = BASE_DIR / "checkpoints"

PANO = Path("/mnt/nas/CT_project_datasets/PANORAMA")  # read-only NAS
LABELS = PANO / "panorama_labels"
TS_DIR = Path("/workspace/totalseg_outputs/PANORAMA")
PANCREAS_ID = 7          # TotalSegmentator 'total' class id for pancreas
LESION_ID = 1            # PANORAMA label legend: 1 = PDAC lesion

SEED = 42
MODEL = "vit_base_patch16_dinov3.lvd1689m"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
MODES = {"2d": (0, 0, 0), "25d": (-1, 0, 1)}  # channel offsets in z
AGGS = ["Max", "Top-2", "Top-3", "Top-5", "MeanPool", "GeMPool"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gpu_free_gb():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    tot, used, util = (float(v) for v in q.strip().splitlines()[0].split(","))
    return (tot - used) / 1024, f"{used:.0f}/{tot:.0f} MiB used, util {util:.0f}%"


def wait_for_gpu(min_free_gb=8.0, max_wait_min=120, poll_s=300):
    """Shared server: wait (up to max_wait_min) until >= min_free_gb VRAM is free, else exit non-zero."""
    import sys
    import time
    t0 = time.time()
    while True:
        free, status = gpu_free_gb()
        if free >= min_free_gb:
            print(f"GPU ok: {free:.1f} GB free ({status})", flush=True)
            return
        if time.time() - t0 > max_wait_min * 60:
            sys.exit(f"STOP: only {free:.1f} GB VRAM free after waiting {max_wait_min} min ({status})")
        print(f"GPU busy: {free:.1f} GB free ({status}); waiting {poll_s}s", flush=True)
        time.sleep(poll_s)


def load_slices(smoke=False):
    """Slice table; in smoke mode only studies already cached (and train/val/test all = those studies)."""
    p = SPLITS_DIR / ("panorama_slices_smoke.csv" if smoke else "panorama_slices.csv")
    return pd.read_csv(p)


# ------------------------------------------------------------------------------------------------ data
class SliceStackDS(torch.utils.data.Dataset):
    """Rows of the slice table -> 3-channel image: 2d = [k,k,k], 25d = [k-1,k,k+1] (clamped inside the stored stack)."""

    def __init__(self, df, mode, train=False):
        self.sid = df.study_id.values
        self.k = df.k.values.astype(int)
        self.n = df.n_slices.values.astype(int)
        self.y = df.slice_label.values.astype(np.float32)
        self.offsets = MODES[mode]
        self.aug = None
        if train:
            from torchvision.transforms import v2
            # CT-safe light augmentation; no left-right flip (pancreas anatomy is asymmetric). fill 0 = -125 HU.
            self.aug = v2.Compose([
                v2.RandomAffine(degrees=10, translate=(0.05, 0.05), interpolation=v2.InterpolationMode.BILINEAR, fill=0.0),
                v2.ColorJitter(brightness=0.1, contrast=0.1)])
        self._mm = {}

    def __len__(self):
        return len(self.k)

    def stack(self, sid):
        a = self._mm.get(sid)
        if a is None:
            a = np.load(CACHE / f"{sid}.npy", mmap_mode="r")
            if len(self._mm) > 256:
                self._mm.clear()
            self._mm[sid] = a
        return a

    def __getitem__(self, i):
        a = self.stack(self.sid[i])
        ks = [min(max(self.k[i] + o, 0), self.n[i] - 1) for o in self.offsets]
        x = torch.from_numpy(np.stack([a[k] for k in ks])).float().div_(255.0)  # (3, 256, 256)
        if self.aug is not None:
            x = self.aug(x).clamp_(0, 1)
        return (x - MEAN) / STD, self.y[i]


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def loader(df, mode, train, seed, batch=64, workers=4):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(SliceStackDS(df, mode, train), batch_size=batch, shuffle=train,
                                       num_workers=workers, pin_memory=True, worker_init_fn=seed_worker, generator=g,
                                       persistent_workers=False)


# ----------------------------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, backbone, drop):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(backbone.num_features, 1)

    def forward(self, x):
        return self.head(self.drop(self.backbone(x))).squeeze(1)


def build(lora_r=0, drop=0.0):
    """All LayerNorms trainable (+ optional LoRA on blocks 10-11 attn.qkv/proj) + linear head."""
    import timm
    bb = timm.create_model(MODEL, pretrained=True, num_classes=0)
    for blk in bb.blocks:  # route qkv through the nn.Linear so LoRA is not bypassed (timm Eva q/k/v-bias path)
        a = blk.attn
        if getattr(a, "q_bias", None) is not None and a.qkv is not None:
            assert a.qkv.bias is None
            a.qkv_bias_separate = True
    if lora_r:
        from peft import LoraConfig, inject_adapter_in_model
        bb = inject_adapter_in_model(LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.1, bias="none",
                                                target_modules=r"blocks\.(10|11)\.attn\.(qkv|proj)"), bb)
    for p in bb.parameters():
        p.requires_grad = False
    for m in bb.modules():
        if isinstance(m, nn.LayerNorm):
            for p in m.parameters():
                p.requires_grad = True
    for n, p in bb.named_parameters():
        if "lora_" in n:
            p.requires_grad = True
    return Net(bb, drop)


# --------------------------------------------------------------------------------------------- metrics
def auc(y, s):
    y = np.asarray(y).astype(bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def aggregate(p, rule):
    s = np.sort(np.asarray(p, dtype=float))[::-1]
    if rule == "Max":
        return s[0]
    if rule.startswith("Top-"):
        return s[:int(rule[4:])].mean()
    if rule == "MeanPool":
        return s.mean()
    if rule == "GeMPool":  # generalized mean, p = 3
        return float(np.mean(s ** 3) ** (1 / 3))
    raise ValueError(rule)


def scan_scores(sl_preds, studies):
    """sl_preds: slice rows with study_id, prob. Returns DataFrame indexed like studies with one column per rule."""
    g = sl_preds.groupby("study_id").prob
    out = studies[["study_id", "patient", "split", "scan_label", "mask_type"]].copy()
    for r in AGGS:
        out[r] = out.study_id.map(g.agg(lambda p, r=r: aggregate(p.values, r)))
    return out


def bootstrap_ci(stat_fn, groups, n=5000, seed=SEED):
    """Percentile CI by resampling unique groups (patients / studies) with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_of = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        v = stat_fn(np.concatenate([idx_of[g] for g in pick]))
        if not math.isnan(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
