"""SPECTRE-only (no fusion) embedding extraction + linear-probe evaluation on external datasets.

Reuses the exact MosMedData pipeline from src/extract_spectre.py (model, preprocessing, CLS embedding)
and the metrics/models from src/evaluate_embeddings.py. Neither file is modified.

    python -m spectre_benchmark.run --dataset PANORAMA --limit 5 --resume
"""
