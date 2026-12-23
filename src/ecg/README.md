# ECG (Intern 1)

**Owner:** Swastika Ghosh — original repo:
[`swastikaghosh19/Echopulse`](https://github.com/swastikaghosh19/Echopulse).

## What's actually here

Early-stage signal-preprocessing scripts against a single MIT-BIH Arrhythmia
record (`data/mit-bih/raw/100`, included), corresponding to Task 1.1–1.2 of
the ECG track:

| Script | What it does |
|---|---|
| `test_heart.py` | Loads record 100 via `wfdb`, plots the raw signal — a sanity check that the data loads. |
| `filter_ecg.py` | Bandpass filter (0.5–40 Hz, Butterworth order 4) on the raw 360 Hz signal. |
| `resample_100.py` | Resamples 360 Hz → 500 Hz (`resample_poly`), then applies the order-4 bandpass. |
| `notch_filter.py` | Adds a 60 Hz notch filter (powerline interference removal) on top of resample + bandpass. |
| `preprocess_100.py` | Full chain: resample → baseline-wander removal (median filter) → bandpass → notch → Z-score normalization. This is the most complete pipeline of the five. |
| `detect_peaks_100.py` | **(2026-12-23)** Runs the same cleaning chain on the **full** record (not just a 3s slice), then does scipy-based R-peak detection (`find_peaks`), per-beat HR/RMSSD/SDNN feature extraction, and validates detected peaks against record 100's real MIT-BIH ground-truth annotations. Result: precision/recall/F1 ≈ 0.9996. Writes `results/ecg/record_100_rpeak_detection.json`. Covered by `tests/test_ecg_rpeak_detection.py`. |

## What's honestly missing

Signal-cleaning + R-peak detection now exist, validated on **one record**.
There is still no:
- multi-record batch processing across the full MIT-BIH set (or other ECG
  datasets like PTB-XL/MIMIC-IV-ECG — not downloaded in this environment),
- label harmonization across records/datasets,
- HRV/morphology-based feature use in a trained model,
- or any trained classifier (e.g. ResNet-1D) using these features.

No training code for an ECG model has been produced by anyone on this
project as of this writing — see `docs/STATUS.md` and `CONTRIBUTORS.md`.
This module is included as-is, verbatim (plus the 2026-12-23 addition),
rather than silently omitted.
