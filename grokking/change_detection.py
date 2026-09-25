"""
change_detection.py
===================
Change-point / onset detection methods for grokking trajectory signals.

All functions take:
    epochs : array-like  – epoch numbers (monotonically increasing)
    signal : array-like  – signal values at each epoch

All functions return:
    int   – epoch number where the event is detected
    None  – if no event is detected

Public API
----------
detect_threshold      – first epoch signal exceeds a fixed threshold
detect_trough         – epoch of the global minimum (trough before a rise)
detect_slope          – first epoch the rolling slope exceeds a threshold
detect_inflection     – epoch of steepest rise or fall (max |slope|)
detect_cusum          – CUSUM change-point detector
detect_drop_from_peak – first epoch after peak where signal drops by a fraction
"""

import numpy as np
from typing import Optional


# ── helpers ───────────────────────────────────────────────────────────────────

def _prep(epochs, signal):
    return np.asarray(epochs), np.asarray(signal, dtype=float)


def _rolling_slope(epochs, signal, window):
    """
    Finite-difference slope at each point using a symmetric window.
    Returns array of same length as signal (edges use one-sided differences).
    """
    n = len(signal)
    slopes = np.empty(n)
    for i in range(n):
        lo = max(0, i - window // 2)
        hi = min(n - 1, i + window // 2)
        if epochs[hi] == epochs[lo]:
            slopes[i] = 0.0
        else:
            slopes[i] = (signal[hi] - signal[lo]) / (epochs[hi] - epochs[lo])
    return slopes


# ── detection functions ───────────────────────────────────────────────────────

def detect_threshold(epochs, signal, threshold: float) -> Optional[int]:
    """
    First epoch where signal exceeds `threshold`.

    Usage
    -----
    Acc↑:  detect_threshold(epochs_arr, val_acc, threshold=0.02)
           → first epoch val accuracy > 2 %
    """
    epochs, signal = _prep(epochs, signal)
    for i, v in enumerate(signal):
        if v > threshold:
            return int(epochs[i])
    return None


def detect_trough(epochs, signal, skip_frac: float = 0.05) -> Optional[int]:
    """
    Epoch of the global minimum after skipping the first `skip_frac` fraction.

    The trough marks the last point before a sustained rise — useful for
    detecting the onset of an increasing signal (e.g. MP ratio before grokking).

    Usage
    -----
    ℛ↑:  detect_trough(sub_epochs, val_mp_mean)
    """
    epochs, signal = _prep(epochs, signal)
    n     = len(signal)
    start = max(1, int(n * skip_frac))
    idx   = start + int(np.argmin(signal[start:]))
    return int(epochs[idx])


def detect_slope(
        epochs,
        signal,
        window:    int   = 5,
        min_slope: Optional[float] = None,
        skip_frac: float = 0.05,
        direction: str   = 'rise',
) -> Optional[int]:
    """
    First epoch (after skip) where the rolling finite-difference slope
    exceeds `min_slope` in the specified direction.

    Parameters
    ----------
    window     : number of steps used for the finite-difference slope
    min_slope  : slope threshold. If None, auto-set to
                 0.01 * |max-min| / (epochs[-1] - epochs[0])
    skip_frac  : fraction of signal to skip at the start
    direction  : 'rise' (positive slope) or 'fall' (negative slope)

    Usage
    -----
    Acc↑ alternative:  detect_slope(epochs_arr, val_acc, direction='rise')
    κ↓  alternative:   detect_slope(_fl_ep, _fl, direction='fall')
    """
    epochs, signal = _prep(epochs, signal)
    n     = len(signal)
    start = max(1, int(n * skip_frac))

    if min_slope is None:
        span  = float(epochs[-1] - epochs[0]) if epochs[-1] != epochs[0] else 1.0
        min_slope = 0.01 * abs(signal.max() - signal.min()) / span

    slopes = _rolling_slope(epochs, signal, window)

    for i in range(start, n):
        if direction == 'rise' and slopes[i] > min_slope:
            return int(epochs[i])
        if direction == 'fall' and slopes[i] < -min_slope:
            return int(epochs[i])
    return None


def detect_inflection(
        epochs,
        signal,
        skip_frac: float = 0.05,
        direction: str   = 'rise',
        window:    int   = 5,
) -> Optional[int]:
    """
    Epoch of the steepest rise or fall — the inflection point of a
    sigmoidal transition.

    Parameters
    ----------
    direction : 'rise' → argmax(slope)   'fall' → argmin(slope)
    window    : finite-difference window for slope computation

    Usage
    -----
    Acc↑ alternative:  detect_inflection(epochs_arr, val_acc, direction='rise')
    κ↓  alternative:   detect_inflection(_fl_ep, _fl, direction='fall')
    """
    epochs, signal = _prep(epochs, signal)
    n     = len(signal)
    start = max(1, int(n * skip_frac))

    slopes = _rolling_slope(epochs, signal, window)

    if direction == 'rise':
        idx = start + int(np.argmax(slopes[start:]))
    else:
        idx = start + int(np.argmin(slopes[start:]))
    return int(epochs[idx])


def detect_cusum(
        epochs,
        signal,
        skip_frac: float = 0.10,
        k:         float = 0.5,
        h:         float = 5.0,
        direction: str   = 'rise',
) -> Optional[int]:
    """
    CUSUM (cumulative sum) change-point detector.

    Baseline mean and std are estimated from the first `skip_frac` portion.
    Detects the first epoch where the cumulative deviation from baseline
    exceeds `h` standard deviations.

    Parameters
    ----------
    skip_frac : fraction of signal used to estimate the baseline
    k         : slack parameter (fraction of std added to allowance)
    h         : detection threshold in units of baseline std
    direction : 'rise' or 'fall'

    Usage
    -----
    Robust alternative for any signal:
        detect_cusum(epochs_arr, val_acc, direction='rise')
        detect_cusum(_fl_ep, _fl, direction='fall')
    """
    epochs, signal = _prep(epochs, signal)
    n        = len(signal)
    base_end = max(2, int(n * skip_frac))

    baseline      = signal[:base_end]
    base_mean     = float(baseline.mean())
    base_std      = float(baseline.std()) + 1e-12
    threshold     = h * base_std

    cusum = 0.0
    for i in range(base_end, n):
        if direction == 'rise':
            cusum = max(0.0, cusum + (signal[i] - base_mean) - k * base_std)
        else:
            cusum = max(0.0, cusum - (signal[i] - base_mean) - k * base_std)
        if cusum > threshold:
            return int(epochs[i])
    return None


def detect_drop_from_peak(
        epochs,
        signal,
        frac:      float = 0.50,
        skip_frac: float = 0.0,
) -> Optional[int]:
    """
    First epoch after the global peak where the signal has dropped by
    `frac` of the way from peak to floor.

        threshold = peak - frac * (peak - floor)

    where floor = median of the last quarter of the signal.

    Parameters
    ----------
    frac      : fraction of peak-to-floor drop to trigger on (default 0.50 = halfway)
    skip_frac : fraction of signal to skip before searching for the peak

    Usage
    -----
    κ↓:  detect_drop_from_peak(np.array(_fl_ep), np.array(_fl), frac=0.50)
    """
    epochs, signal = _prep(epochs, signal)
    n     = len(signal)
    start = max(0, int(n * skip_frac))

    peak_idx  = start + int(np.argmax(signal[start:]))
    peak      = float(signal[peak_idx])
    floor     = float(np.median(signal[n * 3 // 4:]) if n * 3 // 4 < n else signal[-1])
    threshold = peak - frac * (peak - floor)

    for i in range(peak_idx, n):
        if signal[i] <= threshold:
            return int(epochs[i])
    return None
