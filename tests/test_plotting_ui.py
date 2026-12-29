import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from NEMO_nc_slevel_viewer_lib_plotting_ui import indices_from_ginput_ax, shared_percentile_clim


class ClickIndicesTests(unittest.TestCase):
    def setUp(self):
        self.fig = plt.figure()
        self.addCleanup(plt.close, self.fig)
        self.axes = [
            self.fig.add_axes([0.0625 + i * 0.125, 0.25, 0.0625, 0.5])
            for i in range(6)
        ]
        for ax in self.axes:
            ax.set_xlim(10, 30)
            ax.set_ylim(100, 0)
        self.context = dict(
            configd={1: 'amm7'}, xypos_dict={}, lon_d={}, lat_d={},
            rot_dict={}, domsize={1: (3, 4)},
            time_datetime_since_1970=np.array([10., 19., 30.]),
        )
        self.thd = {1: {'x0': 0, 'y0': 0}}

    def click(self, panel):
        return indices_from_ginput_ax(
            self.axes, 0.09375 + panel * 0.125, 0.375, self.thd,
            ew_line_x=np.array([10., 20., 30.]),
            ns_line_y=np.array([10., 20., 30.]), **self.context,
        )

    def test_map_passes_grid_context_and_clips_to_domain(self):
        with patch(
            'NEMO_nc_slevel_viewer_lib_plotting_ui.ind_from_lon_lat',
            return_value=(8, 9, None),
        ) as convert:
            self.assertEqual(self.click(0), (0, 3, 2, None, None, 20., 25.))
        convert.assert_called_once_with(
            'Dataset 1', self.context['configd'], self.context['xypos_dict'],
            self.context['lon_d'], self.context['lat_d'], self.thd,
            self.context['rot_dict'], 20., 25.,
        )

    def test_section_depth_and_time_selections(self):
        for panel, expected in (
            (1, (1, 1, None, None, 75, 20., 25.)),
            (2, (2, None, 1, None, 75, 20., 25.)),
            (3, (3, None, None, None, 75, 20., 25.)),
            (4, (4, None, None, 1, None, 20., 25.)),
            (5, (5, None, None, None, 75, 20., 25.)),
        ):
            with self.subTest(panel=panel):
                self.assertEqual(self.click(panel), expected)
        self.context['time_datetime_since_1970'] = np.array([0., 5., 20.])
        self.assertEqual(self.click(4)[3], 2)

    def test_click_outside_panels_has_no_selection(self):
        self.assertEqual(
            indices_from_ginput_ax(self.axes, 0., 0., self.thd, **self.context),
            (None,) * 7,
        )


class SharedPercentileClimTests(unittest.TestCase):
    def test_combines_per_dataset_percentiles_not_pooled_values(self):
        limits = shared_percentile_clim([[0, 10, 20], [100, 110, 120]])
        np.testing.assert_allclose(limits, [1, 119])

    def test_scalar_false_mask_keeps_all_values(self):
        values = np.ma.array([[0, 10], [20, 30]])
        np.testing.assert_allclose(shared_percentile_clim([values]), [1.5, 28.5])

    def test_excludes_masked_and_nonfinite_values(self):
        values = np.ma.array(
            [0, 10, 20, 1000, np.nan, np.inf, -np.inf],
            mask=[False, False, False, True, False, False, False],
        )
        np.testing.assert_allclose(shared_percentile_clim([values]), [1, 19])

    def test_symmetric_limits_use_largest_absolute_endpoint(self):
        np.testing.assert_allclose(
            shared_percentile_clim([[-30, -20, -10], [0, 10, 20]], sym=True),
            [-29, 29],
        )

    def test_requires_three_usable_values_per_dataset(self):
        for arrays in (
            [],
            [np.array([])],
            [np.ma.masked_all((2, 3))],
            [[np.nan, np.inf, -np.inf]],
            [[0, 1], [2, 3]],
            [np.ma.array([1, 2, 3], mask=[False, False, True])],
        ):
            with self.subTest(arrays=arrays):
                self.assertIsNone(shared_percentile_clim(arrays))
        np.testing.assert_allclose(
            shared_percentile_clim([[1000, 2000], [0, 10, 20]]),
            [1, 19],
        )


if __name__ == "__main__":
    unittest.main()
