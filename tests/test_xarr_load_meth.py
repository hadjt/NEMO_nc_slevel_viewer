import os, tempfile, unittest
import numpy as np
import xarray as xr
from NEMO_nc_slevel_viewer_lib_nc_io import _open_mfdataset_with_method


class TestLoadMeth(unittest.TestCase):
    def _files(self, d, order):
        out = []
        for i, t in enumerate(order):
            f = os.path.join(d, 'f%d.nc' % i)
            xr.Dataset({'v': (('time_counter', 'x'), np.full((1, 2), float(t)))},
                       coords={'time_counter': [t]}).to_netcdf(f)
            out.append(f)
        return out

    def test_methods_agree_and_gap_kept(self):
        with tempfile.TemporaryDirectory() as d:
            fs = self._files(d, [0, 1, 3])
            a = _open_mfdataset_with_method(fs, 'nested')
            b = _open_mfdataset_with_method(fs, 'by_coords')
            self.assertEqual(list(a.time_counter.values), [0, 1, 3])
            self.assertTrue((a.v.values == b.v.values).all())

    def test_unordered_falls_back(self):
        with tempfile.TemporaryDirectory() as d:
            fs = self._files(d, [2, 0, 1])
            a = _open_mfdataset_with_method(fs, 'nested')
            self.assertEqual(list(a.time_counter.values), [0, 1, 2])

    def test_bad_method(self):
        with self.assertRaises(ValueError):
            _open_mfdataset_with_method(['x'], 'bogus')


if __name__ == '__main__':
    unittest.main()
