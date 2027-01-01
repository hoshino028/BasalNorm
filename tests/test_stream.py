import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from basalnorm import BasalNorm
from basalnorm.metrics import aurc

class StreamTest(unittest.TestCase):
    def test_prefix(self):
        x = np.random.default_rng(43).normal(size=(270, 16))
        x[8] = 0
        x[45, :2] = 5
        model = BasalNorm()
        history = []
        peaks = []
        scales = []
        for row in x:
            j = row.argmax()
            z = row - row.mean()
            scale = np.mean(scales) if scales else row.std()
            r = 1.5*z/max(scale,1e-8)
            gamma = min(4, 1+2*max(0,np.mean(peaks)-np.sqrt(2*np.log(len(row))))) if peaks else 1
            b = (8/len(row)+sum(p*w for p,w in history))/(8+sum(w for _,w in history))
            logits = gamma*r-np.log(b)
            expected = logits[j]-np.logaddexp.reduce(logits)
            self.assertAlmostEqual(model.step(row,j),expected,places=11)
            w = np.ones_like(row)
            w[j] = np.exp(-2*gamma*np.diff(np.sort(r)[-2:])[0])
            history = (history+[(np.exp(r-np.logaddexp.reduce(r)), w)])[-128:]
            scales.append(row.std())
            peaks.append(z.max()/max(row.std(),1e-8))
        model.reset()
        self.assertAlmostEqual(model.step(np.ones(3),2), -np.log(3))

    def test_ties(self):
        self.assertAlmostEqual(aurc(np.array([1,0]),np.ones(2)),.5)
        with self.assertRaises(ValueError):
            BasalNorm().step([0,np.nan],0)

if __name__ == "__main__":
    unittest.main()
