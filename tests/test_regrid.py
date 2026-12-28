import unittest

import numpy as np

from NEMO_nc_slevel_viewer_lib_regrid import regrid_2nd


class Regrid2ndTests(unittest.TestCase):
    def test_bilinear_does_not_mutate_stored_weights(self):
        # 2x2 source grid, one output point built from all four corners
        jj = np.array([[[0]], [[0]], [[1]], [[1]]])
        ii = np.array([[[0]], [[1]], [[0]], [[1]]])
        wgt = np.ma.array(np.full((4, 1, 1), 0.25), mask=np.zeros((4, 1, 1), bool))
        params = (jj, ii, wgt, jj[0], ii[0])
        thd = {1: {'x0': 0, 'y0': 0}}
        configd = {1: 'amm15', 2: 'amm7'}

        deep = np.ma.array(np.ones((2, 2)), mask=[[True, False], [False, False]])
        regrid_2nd(params, 2, thd, configd, 2, deep)
        self.assertFalse(wgt.mask.any())

        shallow = np.ma.array(np.full((2, 2), 2.0))
        out = regrid_2nd(params, 2, thd, configd, 2, shallow)
        self.assertFalse(np.ma.getmaskarray(out).any())
        self.assertAlmostEqual(float(out.squeeze()), 2.0)


if __name__ == '__main__':
    unittest.main()
