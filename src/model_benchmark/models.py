"""Per-model preprocessing + embedding, imported unchanged from extract_ct_fm.py / extract_tap_ct.py.

CT-FM  (project-lighter/ct_fm_feature_extractor), extract_ct_fm.py defaults (pretraining pipeline):
    LoadImage -> EnsureChannelFirst -> float32 -> Orientation(SPL) -> Spacing(3,1,1 mm, bilinear)
    -> CropForeground(raw HU > 0) -> ScaleIntensityRange(-1024..2048 -> 0..1, clip) -> DivisiblePad(16, 0)
    CPU preprocessing, fp16 autocast on CUDA, last feature map -> global avg pool -> 512-d.
TAP-CT (fomofo/tap-ct-b-3d @7694ac2), extract_tap_ct.py defaults:
    SimpleITK ReadImage -> DICOMOrient(LPS) -> array -> float32 -> GPU -> TAPCTProcessor
    (resize HxW to 224, pad z to x4 with -1024, clip [-1008, 822], z-score), fp32, SDPA attention, CLS 768-d.

MRI (PI-CAI): only the intensity step changes. Per-volume 0.5 / 99.5 percentiles are computed on the raw
loaded voxels (as SPECTRE's ScaleIntensityRangePercentiles does) and mapped into each model's expected range:
    CT-FM : clip((v - p0.5) / (p99.5 - p0.5), 0, 1) -> [0, 1] (its post-scaling range); applied right after
            loading, so CropForeground(> 0) keeps voxels above the 0.5th percentile; the rest of the chain
            (SPL, 3x1x1 mm, crop, pad 16) is unchanged.
    TAP-CT: the same [0, 1] value mapped linearly onto its HU clip window [-1008, 822], then the unchanged
            processor (its clip is a no-op, z-score -> [-2.86, 2.82] exactly like CT; z-padding at -1024
            clips to -1008 = the 0.5th-percentile floor).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from monai.transforms import (Compose, CropForeground, DivisiblePad, EnsureChannelFirst, EnsureType, LoadImage,
                              Orientation, ScaleIntensityRangePercentiles, Spacing)

import extract_ct_fm as ecf
import extract_tap_ct as etp  # sets XFORMERS_DISABLED

CTFM_SPACING = (3.0, 1.0, 1.0)  # extract_ct_fm.py default --spacing
TAP_POOL = "cls"                # extract_tap_ct.py default --pool
TAP_CLIP = (-1008.0, 822.0)     # TAPCTProcessor clip window (see extract_tap_ct.py docstring)
MRI_TAG = "_mri_pct0.5_99.5"

CTFM_ID, TAP_ID = ecf.MODEL_ID, etp.MODEL_ID
MODELS = {"ct_fm": "CT-FM", "tap_ct": "TAP-CT"}


def ctfm_preprocess(intensity: str) -> Compose:
    if intensity == "hu":
        return ecf.build_preprocess(card=False, spacing=CTFM_SPACING)  # exact original chain
    return Compose([
        LoadImage(image_only=True), EnsureChannelFirst(), EnsureType(dtype=torch.float32),
        ScaleIntensityRangePercentiles(lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True),
        Orientation(axcodes="SPL"), Spacing(pixdim=CTFM_SPACING, mode="bilinear"),
        CropForeground(allow_smaller=True), DivisiblePad(k=16, value=0.0),
    ])


def tap_volume(path: Path, intensity: str) -> np.ndarray:
    """Raw LPS (D, H, W) array (original dtype for CT, float32 HU-equivalent for MRI). CPU only."""
    v = etp.load_volume(path)
    if intensity == "hu":
        return v
    # All arithmetic on float64 arrays with float64 scalars (no mixed-dtype promotion): this numpy build
    # evaluates float32-array op float64-scalar in float32 inside worker threads but in float64 on the main
    # thread, which made prefetched MRI inputs differ by 1 ulp. Pure float64 is thread-invariant.
    v = v.astype(np.float64)
    lo, hi = (np.float64(q) for q in np.percentile(v, [0.5, 99.5]))
    u = np.clip((v - lo) / np.float64(max(hi - lo, 1e-8)), np.float64(0.0), np.float64(1.0))
    return (np.float64(TAP_CLIP[0]) + u * np.float64(TAP_CLIP[1] - TAP_CLIP[0])).astype(np.float32)


def prep_tags(intensity: str) -> dict[str, str]:
    sfx = "" if intensity == "hu" else MRI_TAG
    return {"ct_fm": ecf.prep_tag(SimpleNamespace(card_preprocessing=False, spacing=list(CTFM_SPACING))) + sfx,
            "tap_ct": etp.prep_tag(SimpleNamespace(pool=TAP_POOL)) + sfx}


class Models:
    """Both models resident on the GPU; one call embeds one scan with each."""

    def __init__(self, device: torch.device):
        self.device = device
        self.ctfm = ecf.load_model(device)
        self.tap, self.proc = etp.load_model_and_processor(device)  # SDPA-patched, fp32
        self.fp16 = device.type == "cuda"  # extract_ct_fm.py default (no --no-fp16)

    @torch.inference_mode()
    def embed_ctfm(self, x: torch.Tensor) -> np.ndarray:
        return ecf.embed(self.ctfm, x, self.device, self.fp16).cpu().numpy()

    @torch.inference_mode()
    def embed_tap(self, vol: np.ndarray) -> tuple[np.ndarray, tuple]:
        v = torch.from_numpy(vol.astype(np.float32))[None, None].to(self.device)  # as in extract_tap_ct.main
        x = self.proc(v)["pixel_values"]
        e = etp.embed(self.tap, x, None, TAP_POOL).cpu().numpy()  # amp=None -> fp32
        return e, tuple(x.shape[2:])
