"""Discrete overall survival with one set of training-derived time boundaries."""
import numpy as np
import pandas as pd


def outcomes(frame):
    times = pd.to_numeric(frame["OS_time"], errors="coerce").to_numpy(dtype=float)
    events = pd.to_numeric(frame["OS_status"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(times).all() or (times < 0).any():
        raise ValueError("OS_time must be finite and nonnegative.")
    if not np.isin(events, (0, 1)).all():
        raise ValueError("OS_status must be 1 for death or 0 for censoring.")
    return times, events


def training_cutpoints(times, events):
    observed = times[events == 1]
    if len(observed) < 4:
        raise ValueError("At least four observed events are required for four intervals.")
    cuts = np.quantile(observed, [0.25, 0.5, 0.75])
    if np.any(np.diff(cuts) <= 0):
        raise ValueError("Tied event times prevent four distinct survival intervals.")
    return cuts


def assign_intervals(times, cuts):
    return np.searchsorted(cuts, times, side="right")
