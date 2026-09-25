"""
rank_comparison.py
==================
Standard functions to compare how similar two score-induced rankings are.

All functions take two 1-D array-like inputs (a, b) of length N and return
a scalar summarising agreement between the orderings they induce.

Public API
----------
spearman_rho        – Pearson correlation of rank positions (global, symmetric)
kendall_tau         – fraction of concordant minus discordant pairs (robust)
top_k_jaccard       – |top-k(a) ∩ top-k(b)| / |top-k(a) ∪ top-k(b)|
rank_biased_overlap – geometrically top-weighted overlap (RBO)
ndcg                – normalised discounted cumulative gain (asymmetric)
compare_all         – run all five and return a summary dict

Notes
-----
spearman_rho and kendall_tau are symmetric: swap a and b → same value.
rank_biased_overlap and ndcg are asymmetric: a is treated as the reference.
top_k_jaccard is symmetric.
"""

import numpy as np
from scipy.stats import spearmanr, kendalltau as _kendalltau


# ── 1. Spearman ρ ─────────────────────────────────────────────────────────────

def spearman_rho(a, b):
    """
    Pearson correlation of the rank positions induced by a and b.

    ρ ∈ [−1, 1]:
      +1  perfect rank agreement
       0  no monotone relationship
      −1  perfectly reversed rankings

    Ties are handled by averaging ranks (scipy default).

    Parameters
    ----------
    a, b : array-like [N] – score vectors (higher = more important)

    Returns
    -------
    float – Spearman ρ
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    rho, _ = spearmanr(a, b)
    return float(rho)


# ── 2. Kendall τ ──────────────────────────────────────────────────────────────

def kendall_tau(a, b):
    """
    Fraction of concordant pairs minus discordant pairs.

    τ ∈ [−1, 1]:
      +1  all pairs ordered the same way in a and b
       0  as many concordant as discordant pairs (random agreement)
      −1  all pairs reversed

    More interpretable than Spearman:
        τ = 0.6  →  80 % of pairs are in the same order.
    Robust to outliers; handles ties via the tau-b formula.

    Parameters
    ----------
    a, b : array-like [N]

    Returns
    -------
    float – Kendall τ_b
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    tau, _ = _kendalltau(a, b)
    return float(tau)


# ── 3. Top-k Jaccard ──────────────────────────────────────────────────────────

def top_k_jaccard(a, b, k, descending_a=True, descending_b=True):
    """
    Jaccard similarity of the top-k sets induced by a and b.

    J(k) = |top_k(a) ∩ top_k(b)| / |top_k(a) ∪ top_k(b)|

    J ∈ [0, 1]: 1 means identical top-k sets, 0 means disjoint.

    Symmetric: swapping a and b gives the same result.
    Focuses only on the extremes — samples outside the top-k are ignored.

    Parameters
    ----------
    a, b         : array-like [N]
    k            : int – how many top items to compare
    descending_a : bool – True means higher a values are "top"
    descending_b : bool – True means higher b values are "top"

    Returns
    -------
    float – Jaccard similarity at k
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx_a = set(np.argsort(a)[::-1 if descending_a else 1][:k])
    idx_b = set(np.argsort(b)[::-1 if descending_b else 1][:k])
    return len(idx_a & idx_b) / len(idx_a | idx_b)


# ── 4. Rank-Biased Overlap ────────────────────────────────────────────────────

def rank_biased_overlap(a, b, p=0.9, descending_a=True, descending_b=True):
    """
    Rank-Biased Overlap (RBO) between rankings induced by a and b.

    RBO geometrically discounts agreement at deeper ranks: position 1 counts
    most, position 2 less, and so on.  The persistence parameter p ∈ (0, 1)
    controls the decay rate:
        p = 0.9 → top-10 positions account for ~86 % of the score
        p = 0.98 → top-50 positions account for ~64 % of the score

    RBO ∈ [0, 1]: 1 = identical rankings (at all depths), 0 = no overlap.

    Useful when: agreement at the very top of the ranking matters more than
    agreement over the full list.  E.g. comparing which samples the MP ratio
    and confidence score both flag as "most anomalous".

    Reference: Webber et al., "A Similarity Measure for Indefinite Rankings",
    ACM TOIS 2010.

    Parameters
    ----------
    a, b         : array-like [N]
    p            : float – persistence parameter ∈ (0, 1)
    descending_a : bool
    descending_b : bool

    Returns
    -------
    float – RBO score
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    rank_a = np.argsort(a)[::-1 if descending_a else 1]
    rank_b = np.argsort(b)[::-1 if descending_b else 1]
    N = len(a)

    rbo = 0.0
    set_a, set_b = set(), set()
    for d in range(1, N + 1):
        set_a.add(rank_a[d - 1])
        set_b.add(rank_b[d - 1])
        overlap = len(set_a & set_b) / d
        rbo += (p ** (d - 1)) * overlap

    return float((1 - p) * rbo)


# ── 5. NDCG ───────────────────────────────────────────────────────────────────

def ndcg(relevance, scores, k=None, descending_scores=True):
    """
    Normalised Discounted Cumulative Gain.

    Treats `relevance` as ground-truth importance and `scores` as the
    predicted ranking.  Measures how well scores recovers the relevance
    ordering, applying a log-position discount so that errors near the top
    are penalised more heavily.

    NDCG ∈ [0, 1]: 1 = scores perfectly recovers the relevance ranking.

    Asymmetric: swap relevance ↔ scores and you get a different value.

    Typical use: "Does high MP ratio correctly identify the high-memorization
    samples?" → ndcg(relevance=mem_scores, scores=mp_ratio_scores)

    Parameters
    ----------
    relevance        : array-like [N] – ground-truth importance scores
    scores           : array-like [N] – predicted ranking scores
    k                : int or None – truncate at top-k (None = full list)
    descending_scores: bool – True means higher score = predicted relevant

    Returns
    -------
    float – NDCG@k (or NDCG over full list if k is None)
    """
    relevance = np.asarray(relevance, float)
    scores    = np.asarray(scores,    float)
    N = len(relevance)
    if k is None:
        k = N

    # Shift relevance to non-negative so NDCG ∈ [0, 1] for any input scale.
    rel_min = relevance.min()
    if rel_min < 0:
        relevance = relevance - rel_min

    # Predicted order: rank by scores
    pred_order  = np.argsort(scores)[::-1 if descending_scores else 1][:k]
    # Ideal order: rank by relevance (descending)
    ideal_order = np.argsort(relevance)[::-1][:k]

    discounts = 1.0 / np.log2(np.arange(2, k + 2))   # 1/log2(2), 1/log2(3), ...

    dcg  = np.sum(relevance[pred_order]  * discounts)
    idcg = np.sum(relevance[ideal_order] * discounts)

    if idcg == 0:
        return 0.0
    return float(dcg / idcg)


# ── Summary ───────────────────────────────────────────────────────────────────

def compare_all(a, b, k_jaccard=None, rbo_p=0.9,
                descending_a=True, descending_b=True):
    """
    Run all five comparison metrics and return a summary dict.

    Parameters
    ----------
    a, b         : array-like [N] – score vectors to compare
    k_jaccard    : int or None – k for top-k Jaccard; default = N // 10
    rbo_p        : float – RBO persistence parameter
    descending_a : bool – True means higher a = more important
    descending_b : bool – True means higher b = more important

    Returns
    -------
    dict with keys:
        spearman_rho, kendall_tau, top_k_jaccard, rbo, ndcg_a_b, ndcg_b_a
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    N = len(a)
    if k_jaccard is None:
        k_jaccard = max(1, N // 10)

    return {
        'spearman_rho' : spearman_rho(a, b),
        'kendall_tau'  : kendall_tau(a, b),
        'top_k_jaccard': top_k_jaccard(a, b, k=k_jaccard,
                                        descending_a=descending_a,
                                        descending_b=descending_b),
        'rbo'          : rank_biased_overlap(a, b, p=rbo_p,
                                              descending_a=descending_a,
                                              descending_b=descending_b),
        'ndcg_a_b'     : ndcg(relevance=a, scores=b,
                               descending_scores=descending_b),
        'ndcg_b_a'     : ndcg(relevance=b, scores=a,
                               descending_scores=descending_a),
    }


# ── Notebook helper ────────────────────────────────────────────────────────────

def print_ranking_comparison(mp_scores_per_t,
                              conf_scores=None,
                              data_maps=None,
                              mem_scores=None):
    """
    Print a formatted ranking comparison table for every t value.

    MP Ratio is the estimation in all NDCG calls; the other metric is relevance.

    Direction column (as MP Ratio increases low → high):
      ↑  the other metric also increases  (low = anomalous for both)
      ↓  the other metric decreases       (high = anomalous for the other metric)

    Metric directions
    -----------------
    Confidence (softmax)  ↑  lower conf   = more anomalous  (same dir as MP ratio)
    DM Variability        ↓  higher var   = more anomalous  (opposite dir)
    DM Confidence         ↑  lower dm-conf= more anomalous  (same dir)
    Memorization          ↓  higher mem   = more anomalous  (opposite dir)

    Parameters
    ----------
    mp_scores_per_t : dict {t (float): array-like [N]}
    conf_scores     : array-like [N] or None
    data_maps       : dict with keys 'variability', 'confidence' or None
    mem_scores      : array-like [N] or None
    """
    W = 78

    def _row(label, direction, ref, mp, descending_ref):
        # For ↓ metrics (high ref = anomalous, low mp = anomalous), negate ref
        # so the convention is uniform: lower value = more anomalous for both.
        # All metrics are then computed with descending_a=False, descending_b=False.
        ref_arr = np.asarray(ref, float)
        if descending_ref:
            ref_arr = -ref_arr
        r = compare_all(ref_arr, mp, descending_a=False, descending_b=False)
        print(f"  {label:<26} {direction}   "
              f"ρ={r['spearman_rho']:+.3f}  τ={r['kendall_tau']:+.3f}  "
              f"RBO={r['rbo']:.3f}  NDCG={r['ndcg_a_b']:.3f}")

    print('=' * W)
    print('Ranking Comparison  (MP Ratio: ↑ increasing  |  NDCG: mp ratio = estimation)')
    print(f"  {'Metric':<26} {'Dir'}   {'ρ':>7}  {'τ':>7}  {'RBO':>7}  {'NDCG':>7}")
    print('-' * W)

    for t, mp in sorted(mp_scores_per_t.items()):
        print(f'\n── t = {t} ──')
        if conf_scores is not None:
            _row('Confidence (softmax)', '↑', conf_scores,              mp, False)
        if data_maps is not None:
            _row('DM Variability',       '↓', data_maps['variability'], mp, True)
            _row('DM Confidence',        '↑', data_maps['confidence'],  mp, False)
        if mem_scores is not None:
            _row('Memorization',         '↓', mem_scores,               mp, True)

    print('=' * W)
