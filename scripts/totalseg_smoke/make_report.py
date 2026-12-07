import json
from pathlib import Path
from statistics import mean
RES = Path(__file__).resolve().parents[2] / "results" / "totalseg_qc" / "smoke_test"
R = json.loads((RES / "results.json").read_text())
N = {"MosMedData": (1063, "NIfTI .nii.gz (on NAS, CT-0/1/2 only)"),
     "RSNA_CSF": (2019, "DICOM series in zip"), "PANORAMA": (2238, "NIfTI .nii.gz in 4 zips")}
TGT = {"MosMedData": "lungs (5 lobes)", "RSNA_CSF": "C1–C7", "PANORAMA": "pancreas"}
L = ["# TotalSegmentator smoke test (`--ml`; fast = 3 mm, full = 1.5 mm)", "",
     "TotalSegmentator 2.18.0 · torch 2.15.0+cu132 · RTX 5090. NAS read-only, scratch deleted.", "",
     "| Dataset | Format | Scans | Avg s/scan fast (n=3) | Avg s/scan full (n=1) | MB/scan fast | MB/scan full | Est. hours fast | Est. hours full | Est. GB fast | Est. GB full | Target detected fast | Target detected full |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for ds, (n, fmt) in N.items():
    f = [r for r in R if r["dataset"] == ds and r["mode"] == "fast"]
    u = [r for r in R if r["dataset"] == ds and r["mode"] == "full"]
    tf, tu = mean(r["total_s"] for r in f), mean(r["total_s"] for r in u)
    sf, su = mean(r["size_mb"] for r in f), mean(r["size_mb"] for r in u)
    ok = lambda rs: f"{sum(all(v > 0 for v in r['target_ml'].values()) for r in rs)}/{len(rs)} ({TGT[ds]})"
    L.append(f"| {ds} | {fmt} | {n} | {tf:.1f} (I/O {mean(r['io_s'] for r in f):.1f}) | {tu:.1f} (I/O {mean(r['io_s'] for r in u):.1f}) "
             f"| {sf:.2f} | {su:.2f} | {n*tf/3600:.1f} | {n*tu/3600:.1f} | {n*sf/1024:.2f} | {n*su/1024:.2f} | {ok(f)} | {ok(u)} |")
L += ["", "## Per-scan detail (target volumes in mL)", "",
      "| Dataset | Case | Mode | Shape | I/O s | Seg s | Total s | MB | #labels | Target volumes |", "|---|---|---|---|---|---|---|---|---|---|"]
for r in R:
    tv = ", ".join(f"{k.replace('vertebrae_','').replace('lung_','')}={v}" for k, v in r["target_ml"].items())
    L.append(f"| {r['dataset']} | {r['case']} | {r['mode']} | {r['shape']} | {r['io_s']} | {r['seg_s']} | {r['total_s']} | {r['size_mb']} | {r['n_labels']} | {tv} |")
L += ["", "Notes:",
      "- I/O = reading the scan off the NAS (zip extraction + DICOM→NIfTI for RSNA_CSF); Seg = TotalSegmentator call (resample + model load + inference + write). Sequential, one scan at a time.",
      "- The first fast MosMed scan (9.9 s) includes CUDA warm-up, so the MosMed fast average is slightly pessimistic.",
      "- Full-res estimates come from a single scan per dataset, so treat them as rough (±50%).",
      "- MosMed: the NAS copy has 1,063 scans (CT-0/1/2); the local /workspace/mosmed_full_data copy has CT-0..CT-4 (1,110).",
      "- Fast vs full target volumes agree within ~1% for lungs and pancreas; full-res C-spine volumes are ~15–45% larger than fast (3 mm under-segments thin bone)."]
txt = "\n".join(L) + "\n"
(RES / "report.md").write_text(txt); print(txt)
