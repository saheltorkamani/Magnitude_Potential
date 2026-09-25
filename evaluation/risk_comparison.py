"""
risk_comparison.py
==================
Compare two sample ranking score arrays.

Functions
---------
compare_by_top_percentages  – sort both score arrays, compute index overlap at each percentile
"""

import numpy as np


def compare_by_top_percentages(scores_a, scores_mp, descending_a=True, descending_mp=True):
    """
    Sort both score arrays into ranked index lists, then for each percentile
    p in 1%..100% compute the fraction of the top-p% indices from scores_a
    that also appear in the top-p% MP ratio indices.

    Parameters
    ----------
    scores_a      : array-like [N]  – first score (e.g. confidence, memorization)
    scores_mp     : array-like [N]  – raw MP ratio score per sample
    descending_a  : bool – sort scores_a descending
    descending_mp : bool – sort MP scores descending

    Returns
    -------
    dict {float p: float overlap_fraction}
    """
    scores_a  = np.asarray(scores_a)
    scores_mp = np.asarray(scores_mp)

    ranked_a  = np.argsort(scores_a) [::-1 if descending_a  else 1].tolist()
    ranked_mp = np.argsort(scores_mp)[::-1 if descending_mp else 1].tolist()

    results     = {}
    percentages = [i / 100 for i in range(1, 101)]
    for p in percentages:
        top_n      = max(int(p * len(ranked_a)), 1)
        top_a_idx  = set(ranked_a [:top_n])
        top_mp_idx = set(ranked_mp[:top_n])
        results[p] = len(top_a_idx & top_mp_idx) / top_n
    return results
