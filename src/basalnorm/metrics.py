"""Purpose: Evaluate selective retrieval by confidence ranking with exact uniform tie averaging.
Key parameters: correct is the native winner hit mask; scores are confidence values.
"""
import numpy as np


def _tie_curve(correct, scores):
    """Return tie-averaged per-sample hit rates, ranks, and cumulative accuracy curve."""
    n = len(correct)
    order = np.argsort(-scores, kind="stable")
    start = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    sizes = np.diff(np.r_[start, n])
    hits = np.add.reduceat(correct[order].astype(float), start)
    h = np.repeat(hits / sizes, sizes)
    t = np.arange(1, n + 1, dtype=float)
    return h, t, h.cumsum() / t


def aurc(correct, scores):
    """Compute Area Under the Risk-Coverage curve (AURC)."""
    _, _, curve = _tie_curve(correct, scores)
    return float(1.0 - curve.mean())


def five_metrics(correct, scores):
    """Return AUROC, AURC, E-AURC, Acc@20%, and Acc@50% from a single sort."""
    n = len(correct)
    h, t, curve = _tie_curve(correct, scores)
    good = h.sum()
    risk = float(1.0 - curve.mean())
    optimal = float(np.minimum(1.0, good / t).mean())
    den = good * (n - good)
    auc = float(((h * (n - t)).sum() - good * (good - 1.0) / 2.0) / den) if den > 0 else np.nan
    return auc, risk, risk + optimal - 1.0, float(curve[max(1, n // 5) - 1]), float(curve[max(1, n // 2) - 1])


def acceptance(scores, coverage):
    """Split acceptance probability uniformly across boundary ties at a fixed coverage."""
    count = max(1, int(len(scores) * coverage))
    threshold = np.sort(scores)[-count]
    above = scores > threshold
    tied = scores == threshold
    return above + tied * ((count - above.sum()) / tied.sum())
