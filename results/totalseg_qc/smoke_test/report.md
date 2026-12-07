# TotalSegmentator smoke test (`--ml`; fast = 3 mm, full = 1.5 mm)

TotalSegmentator 2.18.0 · torch 2.15.0+cu132 · RTX 5090. NAS read-only, scratch deleted.

| Dataset | Format | Scans | Avg s/scan fast (n=3) | Avg s/scan full (n=1) | MB/scan fast | MB/scan full | Est. hours fast | Est. hours full | Est. GB fast | Est. GB full | Target detected fast | Target detected full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MosMedData | NIfTI .nii.gz (on NAS, CT-0/1/2 only) | 1063 | 7.1 (I/O 0.0) | 28.2 (I/O 0.0) | 0.21 | 0.25 | 2.1 | 8.3 | 0.22 | 0.26 | 3/3 (lungs (5 lobes)) | 1/1 (lungs (5 lobes)) |
| RSNA_CSF | DICOM series in zip | 2019 | 16.6 (I/O 11.8) | 33.5 (I/O 15.4) | 1.23 | 1.20 | 9.3 | 18.8 | 2.43 | 2.37 | 3/3 (C1–C7) | 1/1 (C1–C7) |
| PANORAMA | NIfTI .nii.gz in 4 zips | 2238 | 8.4 (I/O 3.2) | 25.5 (I/O 2.1) | 0.60 | 0.47 | 5.2 | 15.9 | 1.30 | 1.03 | 3/3 (pancreas) | 1/1 (pancreas) |

## Per-scan detail (target volumes in mL)

| Dataset | Case | Mode | Shape | I/O s | Seg s | Total s | MB | #labels | Target volumes |
|---|---|---|---|---|---|---|---|---|---|
| MosMedData | study_0001 | fast | [512, 512, 43] | 0.0 | 9.9 | 9.9 | 0.22 | 86 | upper_lobe_left=1199.0, lower_lobe_left=893.0, upper_lobe_right=1051.7, middle_lobe_right=358.8, lower_lobe_right=1395.3 |
| MosMedData | study_0001 | full | [512, 512, 43] | 0.0 | 28.2 | 28.2 | 0.25 | 88 | upper_lobe_left=1196.1, lower_lobe_left=895.5, upper_lobe_right=1052.5, middle_lobe_right=358.6, lower_lobe_right=1390.9 |
| MosMedData | study_0532 | fast | [512, 512, 39] | 0.0 | 6.4 | 6.4 | 0.19 | 84 | upper_lobe_left=1446.8, lower_lobe_left=1926.5, upper_lobe_right=1198.0, middle_lobe_right=703.5, lower_lobe_right=1597.8 |
| MosMedData | study_1063 | fast | [512, 512, 38] | 0.0 | 5.1 | 5.1 | 0.22 | 81 | upper_lobe_left=1198.4, lower_lobe_left=1038.2, upper_lobe_right=952.1, middle_lobe_right=404.3, lower_lobe_right=1296.0 |
| RSNA_CSF | 1.2.826.0.1.3680043.6200 | fast | [512, 512, 243] | 15.4 | 4.5 | 19.9 | 0.99 | 55 | C1=7.6, C2=11.0, C3=5.4, C4=6.0, C5=8.2, C6=7.4, C7=11.0 |
| RSNA_CSF | 1.2.826.0.1.3680043.6200 | full | [512, 512, 243] | 15.4 | 18.1 | 33.5 | 1.2 | 57 | C1=9.9, C2=14.9, C3=7.8, C4=7.9, C5=9.8, C6=8.8, C7=12.7 |
| RSNA_CSF | 1.2.826.0.1.3680043.11901 | fast | [512, 512, 292] | 7.3 | 4.8 | 12.1 | 1.06 | 52 | C1=15.6, C2=22.0, C3=14.7, C4=14.9, C5=16.5, C6=18.1, C7=21.6 |
| RSNA_CSF | 1.2.826.0.1.3680043.18786 | fast | [512, 512, 466] | 12.6 | 5.3 | 17.9 | 1.65 | 33 | C1=10.4, C2=15.1, C3=9.1, C4=9.7, C5=10.7, C6=11.0, C7=12.5 |
| PANORAMA | 100000_00001 | fast | [512, 512, 90] | 2.1 | 4.7 | 6.9 | 0.43 | 54 | pancreas=77.6 |
| PANORAMA | 100000_00001 | full | [512, 512, 90] | 2.1 | 23.4 | 25.5 | 0.47 | 54 | pancreas=77.9 |
| PANORAMA | 101108_00001 | fast | [512, 512, 205] | 5.1 | 5.8 | 10.8 | 0.91 | 37 | pancreas=59.9 |
| PANORAMA | 102223_00001 | fast | [512, 512, 85] | 2.3 | 5.0 | 7.4 | 0.45 | 58 | pancreas=80.3 |

Notes:
- I/O = reading the scan off the NAS (zip extraction + DICOM→NIfTI for RSNA_CSF); Seg = TotalSegmentator call (resample + model load + inference + write). Sequential, one scan at a time.
- The first fast MosMed scan (9.9 s) includes CUDA warm-up, so the MosMed fast average is slightly pessimistic.
- Full-res estimates come from a single scan per dataset, so treat them as rough (±50%).
- MosMed: the NAS copy has 1,063 scans (CT-0/1/2); the local /workspace/mosmed_full_data copy has CT-0..CT-4 (1,110).
- Fast vs full target volumes agree within ~1% for lungs and pancreas; full-res C-spine volumes are ~15–45% larger than fast (3 mm under-segments thin bone).
