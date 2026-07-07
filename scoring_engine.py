"""
SIQ Suite — Scoring Engine
============================
Mathematical framework for the Scientific Insight Quotient (SIQ).

─────────────────────────────────────────────────────────────────────────────
MODEL OVERVIEW
─────────────────────────────────────────────────────────────────────────────

Raw axis scores r_i ∈ [0, 100] are evaluated by an LLM on a structured rubric.
Each axis has a weight w_i (see config.py).  The weighted composite is:

    C = Σ_i  w_i · r_i      (weighted composite raw score, ∈ [0, 100])

We then map C onto an IQ-like scale (mean=100, std=15) using a z-score
relative to a reference population:

    z   = (C − μ_pop) / σ_pop      (z-score vs. population)
    SIQ = μ_SIQ + σ_SIQ · z        (= 100 + 15·z)

where μ_pop = 40.0, σ_pop = 18.0 are calibrated against the reference
anchor dataset of ~20 historical figures (see config.py).

Uncertainty estimate: Bayesian credible interval assumes ±10 LLM score noise
on each axis, propagated through the weighted sum.

─────────────────────────────────────────────────────────────────────────────
CALIBRATION LOGIC
─────────────────────────────────────────────────────────────────────────────

Historical anchors are assumed to have composite raw scores near 90–99.
A "typical educated adult who writes clearly but originates little" scores
roughly 35–45 raw → SIQ ≈ 95–105.

The percentile of a given SIQ score is:
    P(SIQ) = Φ((SIQ − 100) / 15)     where Φ = normal CDF

scipy is optional — if not installed, an erf-based fallback is used.
"""

import numpy as np
from typing import Optional

# Use scipy if available; fall back to a pure-numpy normal CDF (erf-based)
try:
    from scipy.stats import norm as _scipy_norm
    def _norm_cdf(x: float) -> float:
        """Normal CDF using scipy."""
        return float(_scipy_norm.cdf(x))
except ImportError:
    from math import erf, sqrt
    def _norm_cdf(x: float) -> float:
        """Normal CDF via error function: Φ(x) = (1 + erf(x/√2)) / 2."""
        return (1.0 + erf(x / sqrt(2.0))) / 2.0
from config import AXIS_WEIGHTS, SIQ_MEAN, SIQ_STD, POPULATION_MEAN_RAW, POPULATION_STD_RAW, REFERENCE_ANCHORS


# ─────────────────────────────────────────────────────────────────────────────
class SIQScore:
    """Container for a complete SIQ evaluation result."""

    def __init__(
        self,
        axis_scores:   dict,          # {axis_name: float ∈ [0, 100]}
        composite_raw: float,
        siq:           float,
        percentile:    float,
        siq_ci_low:    float,
        siq_ci_high:   float,
        llm_reasoning: dict,          # {axis_name: explanation string}
    ):
        self.axis_scores   = axis_scores
        self.composite_raw = composite_raw
        self.siq           = siq
        self.percentile    = percentile
        self.siq_ci_low    = siq_ci_low
        self.siq_ci_high   = siq_ci_high
        self.llm_reasoning = llm_reasoning

    def label(self) -> str:
        """Descriptive category label for the SIQ score."""
        s = self.siq
        if s >= 160: return "Transcendent — once-per-century insight"
        if s >= 145: return "Exceptional — paradigm-shifting originality"
        if s >= 130: return "Very Superior — strong novel contribution"
        if s >= 120: return "Superior — significant creative depth"
        if s >= 110: return "High Average — above-baseline originality"
        if s >= 90:  return "Average — competent but derivative"
        if s >= 80:  return "Below Average — limited novelty"
        return                "Low — primarily reproduces known ideas"

    def nearest_historical(self, n: int = 3) -> list:
        """Return the n nearest historical anchors by SIQ distance."""
        anchors_with_siq = [(name, era, field, raw_composite_to_siq(raw), notes)
                            for name, era, field, raw, notes in REFERENCE_ANCHORS]
        return sorted(anchors_with_siq, key=lambda x: abs(x[3] - self.siq))[:n]

    def to_dict(self) -> dict:
        return {
            "axis_scores":   self.axis_scores,
            "composite_raw": round(self.composite_raw, 2),
            "siq":           round(self.siq, 1),
            "percentile":    round(self.percentile, 2),
            "ci_low":        round(self.siq_ci_low, 1),
            "ci_high":       round(self.siq_ci_high, 1),
            "label":         self.label(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Core math functions
# ─────────────────────────────────────────────────────────────────────────────

def weighted_composite(axis_scores: dict) -> float:
    """
    Compute the weighted composite raw score.

        C = Σ_i  w_i · r_i

    axis_scores: dict mapping axis name → score ∈ [0, 100]
    Returns C ∈ [0, 100].
    """
    C = 0.0
    total_w = 0.0
    for axis, w in AXIS_WEIGHTS.items():
        score = axis_scores.get(axis, 0.0)
        C      += w * float(score)
        total_w += w
    # Normalize in case weights don't exactly sum to 1 (defensive)
    return C / total_w if total_w > 0 else C


def raw_composite_to_siq(raw: float) -> float:
    """
    Map a raw composite score to the SIQ scale.

        z   = (raw − μ_pop) / σ_pop
        SIQ = 100 + 15 · z

    This is a linear z-score transformation that maps:
      - raw = μ_pop (40)  →  SIQ = 100
      - raw = μ_pop + σ_pop (58) → SIQ = 115
      - raw = 97.5  → SIQ ≈ 155  (Von Neumann territory)
    """
    z   = (raw - POPULATION_MEAN_RAW) / POPULATION_STD_RAW
    siq = SIQ_MEAN + SIQ_STD * z
    return float(siq)


def siq_percentile(siq: float) -> float:
    """
    Percentile of a given SIQ score in the normal distribution N(100, 15²).

        P = Φ((SIQ − 100) / 15) × 100

    Returns a percentage [0, 100].
    """
    return _norm_cdf((siq - SIQ_MEAN) / SIQ_STD) * 100.0


def confidence_interval(axis_scores: dict, llm_noise_per_axis: float = 10.0) -> tuple:
    """
    Bayesian credible interval for SIQ, assuming LLM scoring noise.

    Each axis score has Gaussian noise σ_noise = llm_noise_per_axis.
    The composite variance propagates as:

        Var(C) = Σ_i  (w_i · σ_noise)²

    Then the SIQ variance is:

        Var(SIQ) = (σ_SIQ / σ_pop)² · Var(C)

    Returns (siq_low, siq_high) as ±1 standard deviation interval.
    """
    var_C = sum((w * llm_noise_per_axis) ** 2 for w in AXIS_WEIGHTS.values())
    sd_C  = np.sqrt(var_C)

    # Propagate through the linear SIQ transform: dSIQ/dC = σ_SIQ / σ_pop
    scale   = SIQ_STD / POPULATION_STD_RAW
    sd_SIQ  = scale * sd_C

    raw = weighted_composite(axis_scores)
    siq = raw_composite_to_siq(raw)
    return siq - sd_SIQ, siq + sd_SIQ


def compute_siq(axis_scores: dict, llm_reasoning: Optional[dict] = None) -> SIQScore:
    """
    Full SIQ computation from a dict of axis scores.

    Parameters
    ----------
    axis_scores   : dict of {axis_name: float ∈ [0, 100]}
    llm_reasoning : dict of {axis_name: explanation_string}  (optional)

    Returns
    -------
    SIQScore object with all derived quantities.
    """
    raw = weighted_composite(axis_scores)
    siq = raw_composite_to_siq(raw)
    pct = siq_percentile(siq)
    lo, hi = confidence_interval(axis_scores)

    return SIQScore(
        axis_scores   = axis_scores,
        composite_raw = raw,
        siq           = siq,
        percentile    = pct,
        siq_ci_low    = lo,
        siq_ci_high   = hi,
        llm_reasoning = llm_reasoning or {},
    )


# ─────────────────────────────────────────────────────────────────────────────
# Reference calibration utilities
# ─────────────────────────────────────────────────────────────────────────────

def get_reference_siq_table() -> list:
    """
    Return the full reference anchor table with computed SIQ values.
    Each row: (name, era, field, raw_composite, siq, percentile, notes)
    """
    rows = []
    for name, era, field, raw, notes in REFERENCE_ANCHORS:
        siq = raw_composite_to_siq(raw)
        pct = siq_percentile(siq)
        rows.append((name, era, field, raw, round(siq, 1), round(pct, 3), notes))
    return sorted(rows, key=lambda x: x[4], reverse=True)


def describe_axis(axis_name: str) -> str:
    """Return a human-readable description of what each axis measures."""
    descriptions = {
        "Novelty": (
            "Novelty measures how unprecedented or original the idea is relative to "
            "the current state of the field. A score of 100 means the idea is entirely "
            "uncharted — no prior work anticipated it. 50 means a creative extension of "
            "existing ideas. Below 30 indicates mainly reproductive or derivative work."
        ),
        "Depth": (
            "Depth measures the rigor and completeness of reasoning. A high score "
            "requires formal derivations, consistent logical structure, anticipation "
            "of objections, and quantitative predictions. It is not about word count — "
            "Dirac's one-page derivation of the Dirac equation scores near 100."
        ),
        "Synthesis": (
            "Synthesis measures the ability to connect ideas across domains that are "
            "normally separate. Feynman's path-integral approach (linking classical "
            "mechanics, optics, and quantum probability) or Turing's paper (logic + "
            "computation + biology) exemplify high synthesis."
        ),
        "Predictive_Power": (
            "Predictive power measures whether the work generates concrete, falsifiable "
            "predictions — not just a narrative or framework. Einstein's prediction of "
            "light bending, Dirac's prediction of the positron, or any claim that "
            "specifies an observable outcome in advance, with quantitative precision."
        ),
    }
    return descriptions.get(axis_name, "No description available.")
