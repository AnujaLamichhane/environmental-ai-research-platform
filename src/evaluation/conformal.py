"""Split Conformal and Adaptive Conformal Inference (ACI) for quantile intervals.

Implements conformalized quantile regression (Romano et al., 2019) and
online Adaptive Conformal Inference (Gibbs & Candes, 2021) with strict
24-hour target-realization delay.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConformalTracker:
    """Tracks static split-conformal and online ACI interval adjustments."""

    alpha: float = 0.10
    gamma: float = 0.05
    cal_window: int = 90
    initial_scores: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.alpha_t: float = self.alpha
        self.scores: deque[float] = deque(self.initial_scores[-self.cal_window :], maxlen=self.cal_window)
        self.static_adj: float = self._compute_quantile(self.scores, 1.0 - self.alpha)

    @staticmethod
    def _compute_quantile(scores: deque[float] | list[float], level: float) -> float:
        if not scores:
            return 0.0
        arr = np.asarray(scores, dtype=float)
        lvl = float(np.clip(level, 0.0, 1.0))
        # Finite-sample conservative conformal quantile
        n = len(arr)
        q_idx = min(1.0, lvl * (1.0 + 1.0 / n))
        return float(np.quantile(arr, q_idx))

    def predict_intervals(self, q05: float, q95: float) -> dict[str, float]:
        """Produce raw, static-conformal, and ACI-adjusted intervals."""
        # Static CQR
        s_lo = max(0.0, q05 - self.static_adj)
        s_hi = max(s_lo, q95 + self.static_adj)

        # Online ACI CQR
        aci_adj = self._compute_quantile(self.scores, 1.0 - self.alpha_t)
        a_lo = max(0.0, q05 - aci_adj)
        a_hi = max(a_lo, q95 + aci_adj)

        return {
            "static_lower": float(s_lo),
            "static_upper": float(s_hi),
            "aci_lower": float(a_lo),
            "aci_upper": float(a_hi),
            "alpha_t": float(self.alpha_t),
            "aci_adj": float(aci_adj),
        }

    def update(self, y_true: float, q05: float, q95: float, aci_lower: float, aci_upper: float) -> None:
        """Update ACI alpha_t and rolling calibration scores once y_true is observed."""
        if np.isnan(y_true):
            return
        err = 1.0 if (y_true < aci_lower or y_true > aci_upper) else 0.0
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.alpha - err), 0.001, 0.999))
        score = float(max(q05 - y_true, y_true - q95))
        self.scores.append(score)
