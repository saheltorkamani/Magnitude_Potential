"""
magnitude_potential.py
======================
MagnitudePotential: per-class and global magnitude potential on a labelled
point cloud.

Public API
----------
MagnitudePotential        – potential and LOO ratio for training points
FittedMagnitudePotential  – precomputed weights for efficient test-set evaluation
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from magnitude import similarity_vector, weightof_points, similarity_vector_fp32, weightof_points_fp32


class MagnitudePotential:
    """
    Magnitude potential and per-class ratio for a labelled point cloud.

    Parameters
    ----------
    X       : torch.Tensor [N, D]  – training points (will be moved to device)
    device  : torch.device or str
    classes : torch.Tensor [N], long, or None
    """

    def __init__(self, X, device, classes=None):
        self.device  = torch.device(device) if isinstance(device, str) else device
        self.X       = X.to(self.device)
        self.classes = classes.to(self.device) if classes is not None else None

    # ── internal helpers ──────────────────────────────────────────────────────

    def __get_points(self, class_label=None, class_label_to_exclude=None):
        """Return the reference set: all points, or those belonging to class_label."""
        if class_label is None and class_label_to_exclude is None:
            return self.X
        if class_label_to_exclude is not None:
            return self.X[self.classes != class_label_to_exclude]
        return self.X[self.classes == class_label]

    def _get_points_loo(self, point, class_label=None):
        """
        Leave-one-out: return the reference set with point removed.

        Removes the first row that exactly matches point (row-wise comparison),
        so duplicate training points are handled correctly.

        point : [D]  (1-D tensor, already on device)
        """
        dataset = self.__get_points(class_label)
        matches = (dataset == point.unsqueeze(0)).all(dim=1)
        idx     = matches.nonzero(as_tuple=True)[0]
        if idx.numel() > 0:
            keep         = torch.ones(len(dataset), dtype=torch.bool, device=self.device)
            keep[idx[0]] = False
            return dataset[keep]
        return dataset

    def _get_pts(self, point, class_label=None, class_label_to_exclude=None):
        """
        Return the reference set for a single query point with LOO applied.

        Four cases:
          class_label=c,   exclude=None  → in-class set  minus point
          class_label=None, exclude=None → full dataset  minus point
          class_label=None, exclude=c   → out-class set (point's class is
                                          already absent, no removal needed)
        """
        if class_label is not None and class_label_to_exclude is not None:
            raise ValueError("Cannot specify both class_label and class_label_to_exclude.")
        if class_label is not None:
            return self._get_points_loo(point, class_label=class_label)
        if class_label_to_exclude is None:
            return self._get_points_loo(point, class_label=None)
        return self.__get_points(class_label_to_exclude=class_label_to_exclude)

    def _weights(self, dataset, t):
        return weightof_points(dataset, self.device, t=t)

    @staticmethod
    def _eval_potential(query, points, w, t):
        """
        Σ_i  w_i · exp(-t · ‖points_i − query_j‖)  for each query j.

        query  : [M, D]
        points : [N, D]
        w      : [N]
        Returns: Tensor [M]
        """
        sim = similarity_vector(points, query, t=t)   # [N, M]
        return w.to(torch.float64) @ sim              # [M]

    # ── public API ────────────────────────────────────────────────────────────

    def magnitude_potential(self, point, t, class_label=None, class_label_to_exclude=None,
                            loo=True):
        """
        Magnitude potential at query point(s) w.r.t. class_label (or globally).

        loo=True  (default): each query point is removed from its own reference
            set before computing weights — correct for training-set evaluation.
            For M>1 this loops over each point individually (slower but exact).
        loo=False: full reference set is used for all query points — intended
            for grid / held-out queries that are never in the training data.

        point : [M, D] or [D]
        Returns: Tensor [M]
        """
        if class_label is not None and class_label_to_exclude is not None:
            raise ValueError("Cannot specify both class_label and class_label_to_exclude.")

        point = point.to(self.device)
        if point.dim() == 1:
            point = point.unsqueeze(0)

        if not loo:
            pts = self.__get_points(class_label, class_label_to_exclude)
            w   = self._weights(pts, t)
            return self._eval_potential(point, pts, w, t)

        results = []
        for i in range(point.shape[0]):
            pts_i = self._get_pts(point[i], class_label, class_label_to_exclude)
            w_i   = self._weights(pts_i, t)
            results.append(self._eval_potential(point[i:i+1], pts_i, w_i, t))
        return torch.cat(results)

    def magnitude_potential_inclass_to_global_ratio(self, point, class_label, t=1.0,
                                                     loo=True):
        """
        In-class potential / global potential at each query.

        ~ 0 : point is in a globally dense region but sparse within its class
              (boundary / overlap)
        ~ 1 : point is as dense in-class as it is globally  (typical member)

        point : [M, D] or [D]
        Returns: Tensor [M]
        """
        point = point.to(self.device)
        if point.dim() == 1:
            point = point.unsqueeze(0)

        pot_in  = self.magnitude_potential(point=point, t=t, class_label=class_label,
                                           loo=loo)
        pot_all = self.magnitude_potential(point=point, t=t, class_label=None,
                                           class_label_to_exclude=None, loo=loo)
        return pot_in / (pot_all + 1e-8)

    def magnitude_potential_inclass_to_outclass_ratio(self, point, class_label, t=1.0,
                                                       loo=True):
        """
        In-class potential / out-of-class potential at each query.

        ~ 0 : surrounded more by other classes than its own  (boundary / overlap)
        ~ 1 : as dense in-class as out-of-class
        > 1 : denser in-class than out-of-class  (well-separated class member)

        point : [M, D] or [D]
        Returns: Tensor [M]
        """
        point = point.to(self.device)
        if point.dim() == 1:
            point = point.unsqueeze(0)

        pot_in  = self.magnitude_potential(point=point, t=t, class_label=class_label,
                                           loo=loo)
        pot_out = self.magnitude_potential(point=point, t=t,
                                           class_label_to_exclude=class_label, loo=loo)
        return pot_in / (pot_out + 1e-8)

    def magnitude_potential_ratio(self, point, class_label, t=1.0,
                                   mode='global_ratio', loo=True):
        """
        Dispatcher for per-class potential ratios.

        mode='global_ratio'   (default):
            in-class / global        — how typical is the point within its class
                                       relative to the full dataset?
        mode='outclass_ratio':
            in-class / out-of-class  — how dominant is the class locally?
        mode='additive_ratio':
            average of both ratios.

        loo=True  (default): leave-one-out applied per query point.
        loo=False: batch mode for grid evaluation (no LOO).

        point : [M, D] or [D]
        Returns: Tensor [M]
        """
        if mode == 'global_ratio':
            return self.magnitude_potential_inclass_to_global_ratio(
                point=point, class_label=class_label, t=t, loo=loo)
        elif mode == 'outclass_ratio':
            return self.magnitude_potential_inclass_to_outclass_ratio(
                point=point, class_label=class_label, t=t, loo=loo)
        elif mode == 'additive_ratio':
            pot_in  = self.magnitude_potential(point=point, t=t,
                                               class_label=class_label, loo=loo)
            pot_out = self.magnitude_potential(point=point, t=t,
                                               class_label_to_exclude=class_label, loo=loo)
            pot_all = self.magnitude_potential(point=point, t=t, loo=loo)
            return ((pot_in / (pot_out + 1e-8)) + (pot_in / (pot_all + 1e-8))) / 2
        else:
            raise ValueError(
                f"Invalid mode: {mode}. Choose 'global_ratio', 'outclass_ratio', or 'additive_ratio'."
            )


class FittedMagnitudePotential:
    """
    Stores training data and computes all three weight sets (global, in-class,
    out-class) via an explicit fit() call.

    Intended for evaluating held-out (test) points: since test points are never
    in the training set no LOO is needed.  Weights are computed once and reused
    for any number of queries.

    Public API
    ----------
    fit(t)              – compute and store all three weight sets
    mp_ratio_for_point  – MP ratio for a single query point [D]
    mp_ratio_for_set    – MP ratio for a batch of points   [M, D]
    save(path)          – persist weights to .pt file
    load(path, device)  – class method, restore from .pt file
    """

    def __init__(self, mp: 'MagnitudePotential'):
        self._mp        = mp
        self.device     = mp.device
        self.t          = None
        self.X_global   = mp.X
        self.w_global   = None
        self.X_inclass  = {}
        self.w_inclass  = {}
        self.X_outclass = {}
        self.w_outclass = {}

    # ── fit ───────────────────────────────────────────────────────────────────

    def fit(self, t: float):
        """
        Compute and store all three weight sets for the given t.

        After calling fit(), the following attributes are populated:

          w_global       [N]     – weights over the full training set
          w_inclass[c]   [N_c]   – weights over class-c training points
          w_outclass[c]  [N-N_c] – weights over all-but-class-c points

        Returns self (allows chaining: fmp.fit(t=1.0))
        """
        self.t  = t
        mp      = self._mp
        classes = torch.unique(mp.classes).tolist()

        self.w_global   = mp._weights(mp.X, t)
        self.X_inclass  = {}
        self.w_inclass  = {}
        self.X_outclass = {}
        self.w_outclass = {}

        for c in classes:
            mask_c  = mp.classes == c
            X_c     = mp.X[mask_c]
            X_out_c = mp.X[~mask_c]

            self.X_inclass[c]  = X_c
            self.w_inclass[c]  = mp._weights(X_c,     t)
            self.X_outclass[c] = X_out_c
            self.w_outclass[c] = mp._weights(X_out_c, t)

        return self

    def fit_from_inverses(self, t, S_inv_inclass, S_inv_global, S_inv_outclass):
        """
        Populate weights from pre-computed similarity-matrix inverses.

        Avoids re-inversion: weights are row-sums of the inverse,
        w_X(x_r) = sum_j [S_X^{-1}]_{rj}.

        Use this instead of fit() when S_inv matrices have already been
        computed for the LOO formula — each matrix is then inverted only once.
        """
        self.t  = t
        mp      = self._mp
        classes = list(S_inv_inclass.keys())

        self.w_global   = S_inv_global.sum(dim=1).float()
        self.X_inclass  = {}
        self.w_inclass  = {}
        self.X_outclass = {}
        self.w_outclass = {}

        for c in classes:
            mask_c = mp.classes == c
            self.X_inclass[c]  = mp.X[mask_c]
            self.X_outclass[c] = mp.X[~mask_c]
            self.w_inclass[c]  = S_inv_inclass[c].sum(dim=1).float()
            self.w_outclass[c] = S_inv_outclass[c].sum(dim=1).float()

        return self

    # ── single-point query ────────────────────────────────────────────────────

    def mp_ratio_for_point(self, x, class_label: int, mode: str = 'global_ratio'):
        """
        MP ratio for a single query point using precomputed weights.

        Parameters
        ----------
        x           : Tensor [D]
        class_label : int  – true class of the query point
        mode        : 'global_ratio' | 'outclass_ratio'

        Returns float scalar tensor.
        """
        x       = x.to(self.device).unsqueeze(0)
        phi_in  = self._eval_potential(
            x, self.X_inclass[class_label],
            self.w_inclass[class_label], self.t)
        phi_den = self._denominator(x, class_label, mode)
        return (phi_in / (phi_den + 1e-8)).squeeze()

    # ── batch query ───────────────────────────────────────────────────────────

    def mp_ratio_for_set(self, X, y, mode: str = 'global_ratio'):
        """
        MP ratio for a batch of query points.

        Groups by class so each weight set is applied in a single matrix
        operation rather than point-by-point.

        Parameters
        ----------
        X    : Tensor [M, D]
        y    : Tensor [M], long – true class labels
        mode : 'global_ratio' | 'outclass_ratio'

        Returns Tensor [M].
        """
        X      = X.to(self.device)
        y      = y.to(self.device)
        scores = torch.zeros(len(y), device=self.device)

        for c in torch.unique(y).tolist():
            idx    = (y == c).nonzero(as_tuple=True)[0]
            X_c    = X[idx]
            phi_in = self._eval_potential(
                X_c, self.X_inclass[c], self.w_inclass[c], self.t)
            phi_den = self._denominator(X_c, c, mode)
            scores[idx] = (phi_in / (phi_den + 1e-8)).float()

        return scores

    # ── fast LOO helper ───────────────────────────────────────────────────────

    @staticmethod
    def loo_potentials_from_inverse(S_inv):
        """
        LOO magnitude potential for all N training points in O(N) given the
        pre-computed N×N similarity inverse.

        Derivation (requires S_{rr} = 1, i.e. exp(-t·d(x,x)) = 1):

            phi_loo(x_r | X\\{x_r}) = 1 - w_X(x_r) / [S_X^{-1}]_{rr}

        where  w_X(x_r) = sum_j [S_X^{-1}]_{rj}.  Follows from the
        Sherman-Morrison block-inversion identity applied to the (N-1)×(N-1)
        LOO system.

        Parameters
        ----------
        S_inv : Tensor [N, N]  – inverse of the similarity matrix S_X

        Returns phi_loo : Tensor [N]
        """
        S_inv = S_inv.to(torch.float64)
        w     = S_inv.sum(dim=1)
        diag  = S_inv.diagonal()
        return (1.0 - (w / (diag + 1e-12))).float()

    # ── potential evaluation (overridable for fp32 subclass) ─────────────────

    @staticmethod
    def _eval_potential(query, points, w, t):
        sim = similarity_vector(points, query, t=t)
        return w.to(torch.float64) @ sim

    def _denominator(self, X_q, class_label, mode):
        if mode == 'global_ratio':
            return self._eval_potential(
                X_q, self.X_global, self.w_global, self.t)
        elif mode == 'outclass_ratio':
            return self._eval_potential(
                X_q, self.X_outclass[class_label],
                self.w_outclass[class_label], self.t)
        else:
            raise ValueError(
                f"mode must be 'global_ratio' or 'outclass_ratio', got {mode!r}")

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path):
        torch.save({
            't':          self.t,
            'X_global':   self.X_global.cpu(),
            'w_global':   self.w_global.cpu(),
            'X_inclass':  {c: v.cpu() for c, v in self.X_inclass.items()},
            'w_inclass':  {c: v.cpu() for c, v in self.w_inclass.items()},
            'X_outclass': {c: v.cpu() for c, v in self.X_outclass.items()},
            'w_outclass': {c: v.cpu() for c, v in self.w_outclass.items()},
        }, path)

    @classmethod
    def load(cls, path, device):
        data           = torch.load(path, map_location=device)
        obj            = cls.__new__(cls)
        obj._mp        = None
        obj.t          = data['t']
        obj.device     = torch.device(device)
        obj.X_global   = data['X_global'].to(device)
        obj.w_global   = data['w_global'].to(device)
        obj.X_inclass  = {c: v.to(device) for c, v in data['X_inclass'].items()}
        obj.w_inclass  = {c: v.to(device) for c, v in data['w_inclass'].items()}
        obj.X_outclass = {c: v.to(device) for c, v in data['X_outclass'].items()}
        obj.w_outclass = {c: v.to(device) for c, v in data['w_outclass'].items()}
        return obj


class FittedMagnitudePotentialFP32(FittedMagnitudePotential):
    """
    float32 variant of FittedMagnitudePotential.

    Halves VRAM usage during both fit() and query evaluation.
    Pass a MagnitudePotentialFP32 instance so fit() also uses fp32.
    """

    @staticmethod
    def _eval_potential(query, points, w, t):
        sim = similarity_vector_fp32(points, query, t=t)
        return w.float() @ sim


class MagnitudePotentialFP32(MagnitudePotential):
    """
    float32 variant of MagnitudePotential.

    Recommended for t ≤ 1 on large datasets (e.g. full MNIST).
    Uses half the VRAM of the default float64 version.
    """

    def _weights(self, dataset, t):
        return weightof_points_fp32(dataset, self.device, t=t)

    @staticmethod
    def _eval_potential(query, points, w, t):
        sim = similarity_vector_fp32(points, query, t=t)
        return w.float() @ sim
