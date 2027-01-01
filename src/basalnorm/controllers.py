from bisect import insort, bisect_left
import numpy as np

WINDOW = 128
TARGETS = (.5, .8)
GAMMA = .05

def decide_static(z: np.ndarray, targets=TARGETS):
    """Strictly causal sliding-window static quantile controller; accepts query 0 by default."""
    history = []
    out = np.ones((len(z), len(targets)), dtype=bool)
    for i, s in enumerate(z):
        if i:
            for j, c in enumerate(targets):
                pos = (len(history) - 1) * (1.0 - c)
                l = int(pos)
                h = min(l + 1, len(history) - 1)
                f = pos - l
                diff = history[h] - history[l]
                q = history[l] + diff * f if f < 0.5 else history[h] - diff * (1.0 - f)
                out[i, j] = s >= q
        insort(history, float(s))
        if len(history) > WINDOW:
            history.pop(bisect_left(history, float(z[i - WINDOW])))
    return out

def decide_adaptive(z: np.ndarray, c: float, gamma: float = GAMMA):
    """Strictly causal Adaptive-Q controller; accepts query 0 by default."""
    q = float(c)
    history = []
    out = np.ones(len(z), dtype=bool)
    for i, s in enumerate(z):
        if i:
            pos = (len(history) - 1) * (1.0 - q)
            l = int(pos)
            h = min(l + 1, len(history) - 1)
            f = pos - l
            d = history[h] - history[l]
            thr = history[l] + d * f if f < 0.5 else history[h] - d * (1.0 - f)
            out[i] = s >= thr
        q = min(1.0, max(0.0, q + gamma * (c - int(out[i]))))
        insort(history, float(s))
        if len(history) > WINDOW:
            history.pop(bisect_left(history, float(z[i - WINDOW])))
    return out
