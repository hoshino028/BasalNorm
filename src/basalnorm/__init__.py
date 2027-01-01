"""Online confidence for a frozen decoder. Reset between sessions."""
from collections import deque
import numpy as np

ALPHA, TAU, POWER, WINDOW, EPS = 1.5, 8., 2, 128, 1e-8


class BasalNorm:
    """Score the original winner using only the preceding history."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.count = 0; self.peak = 0.
        self.sd_sum = 0.0
        self.num = None
        self.den = None
        self.buf = deque()

    def step(self, row: np.ndarray, pred_idx: int) -> float:
        x = np.asarray(row, dtype=np.float64)
        if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
            raise ValueError("expected at least two finite similarities")
        if not isinstance(pred_idx, (int, np.integer)) or not 0 <= pred_idx < x.size:
            raise ValueError("invalid frozen prediction")
        if self.num is not None and x.size != self.num.size:
            raise ValueError("reset before changing the gallery")
        m = x.shape[0]
        if self.num is None:
            self.num = np.zeros(m, dtype=np.float64)
            self.den = np.zeros(m, dtype=np.float64)
        z = x - x.mean()
        sd = float(np.sqrt(np.mean(z * z)))
        scale = sd if self.count == 0 else self.sd_sum / self.count
        r = ALPHA * z / max(scale, EPS)
        b = (self.num + TAU / m) / (self.den + TAU)
        gamma = min(4.,1+2*max(0.,self.peak/self.count-np.sqrt(2*np.log(m)))) if self.count else 1.
        self.peak += z.max()/max(sd,EPS)
        logits = gamma*r - np.log(b)
        logits -= logits.max()
        score = float(logits[pred_idx] - np.log(np.exp(logits).sum()))
        # Update the rolling background after scoring.
        er = np.exp(r - r.max())
        p = er / er.sum()
        top2 = np.partition(p, -2)[-2:]
        g = float((top2[0] / top2[1]) ** (POWER*gamma))
        wp = p.copy()
        wp[pred_idx] *= g
        self.num += wp
        self.den += 1.0
        self.den[pred_idx] += g - 1.0
        self.buf.append((wp, int(pred_idx), g))
        if len(self.buf) > WINDOW:
            old_wp, old_idx, old_g = self.buf.popleft()
            self.num -= old_wp
            self.den -= 1.0
            self.den[old_idx] -= old_g - 1.0
        self.count += 1
        self.sd_sum += sd
        return score

