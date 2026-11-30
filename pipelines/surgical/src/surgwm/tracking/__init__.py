"""Instrument tracking on real and generated video, and the metrics built on the tracks.

    tracker      SAM 2.1 video predictor, ground-truth mask seeding, JPEG frame folders
    calibration  SAM 2 calibration on real clips and the gate that admits a clip
    persistence  per-clip persistence, disappearance and reappearance counts
    trajectory   EWMBench trajectory scores (HSD, nDTW, DYN) on instrument centroids
    ewmbench     EWMBench's trajectory helpers, vendored
    detector     SAM 3 concept detector, a mock detector, and their calibration scoring

SAM 2 and SAM 3 run in their own environment (Python 3.11, ``sam2==1.1.0``, ``sam3==0.1.4``; see
the README), so these modules import them, and torch, only inside functions.
"""
