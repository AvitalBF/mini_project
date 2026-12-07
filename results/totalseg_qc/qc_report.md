# TotalSegmentator overnight QC report

Generated 2026-12-07 19:48 by `qc_check.py` (read-only scan of 3347 masks, 167s). Per-mask numbers: `qc_stats.csv`.

| Dataset | Target | Masks | Disk | Unread | Empty | Detected | Median ml | IQR ml | Range ml | Anomalies |
|---|---|---|---|---|---|---|---|---|---|---|
| MosMedData | lungs (5 lobes) | 1110/1110 | 216.5 MB | 0 | 0 | 1110/1110 (100.0%) | 5034 | 4269–5916 | 1996.6–10645 | 0 |
| PANORAMA | pancreas | 2237/2238 | 3.1 GB | 0 | 0 | 2231/2237 (99.7%) | 72 | 56–88 | 0.0–192 | 67 |

Leftover `*.partial.nii.gz` files: 0

## MosMedData — target: lungs (5 lobes)

- Label IDs (from `class_map['total']`): 10=lung_upper_lobe_left, 11=lung_lower_lobe_left, 12=lung_upper_lobe_right, 13=lung_middle_lobe_right, 14=lung_lower_lobe_right
- Masks found: 1110 / 1110 expected; disk usage 216.5 MB (mean 199.8 KB per mask)
- Unreadable: 0; empty: 0; other errors: 0
- Target detected: 1110/1110; volume (ml) mean 5156.2 ± 1329.3, p5 3242.3, median 5034.4, p95 7611.7, min 1996.6, max 10645.0
- Small-volume threshold: < 25% of median = 1258.6 ml
- Scans with all 5 lobes present: 1110/1110
  - lung_upper_lobe_left: present in 1110, median 1154 ml
  - lung_lower_lobe_left: present in 1110, median 1195 ml
  - lung_upper_lobe_right: present in 1110, median 953 ml
  - lung_middle_lobe_right: present in 1110, median 419 ml
  - lung_lower_lobe_right: present in 1110, median 1276 ml
- Failed in overnight run (no mask): 0

### Anomalies: 0 total (top 10 shown, most severe first)

| # | case | target ml | parts | labels | issue |
|---|---|---|---|---|---|
| – | none | | | | |

## PANORAMA — target: pancreas

- Label IDs (from `class_map['total']`): 7=pancreas
- Masks found: 2237 / 2238 expected; disk usage 3.1 GB (mean 1.4 MB per mask)
- Unreadable: 0; empty: 0; other errors: 0
- Target detected: 2231/2237; volume (ml) mean 72.3 ± 26.6, p5 28.6, median 71.9, p95 116.7, min 0.0, max 192.1
- Small-volume threshold: < 25% of median = 18.0 ml
- Failed in overnight run (no mask): 1
  - `100189_00001`: error('Error -3 while decompressing data: invalid code lengths set')

### Anomalies: 67 total (top 10 shown, most severe first)

| # | case | target ml | parts | labels | issue |
|---|---|---|---|---|---|
| 1 | 100002_00001 | 0.0 | 0/1 | 84 | target organ missing |
| 2 | 100113_00001 | 0.0 | 0/1 | 57 | target organ missing |
| 3 | 101865_00001 | 0.0 | 0/1 | 62 | target organ missing |
| 4 | 101952_00001 | 0.0 | 0/1 | 59 | target organ missing |
| 5 | 102031_00001 | 0.0 | 0/1 | 39 | target organ missing |
| 6 | 102093_00001 | 0.0 | 0/1 | 59 | target organ missing |
| 7 | 100315_00001 | 0.0 | 1/1 | 81 | small target volume (0.0 ml < 18.0 ml) |
| 8 | 101258_00001 | 0.1 | 1/1 | 88 | small target volume (0.1 ml < 18.0 ml) |
| 9 | 101841_00001 | 0.3 | 1/1 | 66 | small target volume (0.3 ml < 18.0 ml) |
| 10 | 101916_00001 | 0.4 | 1/1 | 62 | small target volume (0.4 ml < 18.0 ml) |
