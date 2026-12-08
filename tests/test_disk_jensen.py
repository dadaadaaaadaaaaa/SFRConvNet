import unittest

import numpy as np
import pandas as pd

from VisualScripts.DataAnalysis.analyze_disk_jensen import K, terms, predict_from_baseline


class JensenTests(unittest.TestCase):
    def decompose(self, densities, temperatures, volumes):
        r, t, v = [np.array(x, dtype=float)[None, :] for x in (densities, temperatures, volumes)]
        e = t*r/93.
        mean = lambda x: np.array([[np.sum(v*x)/v.sum()]])
        return terms(r, e, v, mean(r), mean(e))

    def test_volume_weighted_eligible_cells(self):
        _, a, b, within, hf, lf, _ = self.decompose([2,8], [100,100], [3,1])
        expected=K*(3*2**1.5+8**1.5-4*3.5**1.5)
        np.testing.assert_allclose([a.item(),within.item(),(hf-lf).item()],expected)
        self.assertEqual(b.item(),0.)

    def test_uniform_density_and_threshold_false_negative(self):
        _, a, b, within, hf, lf, _ = self.decompose([2,2], [100,1e5], [1,1])
        np.testing.assert_allclose([a.item(),within.item(),lf.item()],0,atol=1e-12)
        np.testing.assert_allclose([b.item(),hf.item()],K*2**1.5)

    def test_threshold_false_positive_contribution_is_negative(self):
        _, a, b, within, hf, lf, gate = self.decompose([4,.5], [100,100], [1,1])
        self.assertTrue(gate.item())
        self.assertGreater(a.item(),0)
        self.assertLess(b.item(),0)
        np.testing.assert_allclose(within,0,atol=1e-12)
        np.testing.assert_allclose(a+b,hf-lf)

    def test_heldout_target_does_not_set_slope(self):
        rows = [dict(run=run,time=i*.00125,baseline=float(i),A=slope*i,delta=slope*i)
                for run,slope in [('train1',2),('train2',2),('hold',7)] for i in (1,2,3)]
        result=predict_from_baseline(pd.DataFrame(rows)).set_index('run')
        self.assertAlmostEqual(result.loc['hold','slope'],2.)
