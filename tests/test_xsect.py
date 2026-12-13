import unittest

import numpy as np

from NEMO_nc_slevel_viewer_lib_xsect import (
    build_xsect_master_path,
    deduplicate_xsect_index_samples,
    predicted_median_grid_spacing_by_dataset,
)


class XsectGeometryTests(unittest.TestCase):
    def test_grid_spacing_is_calculated_for_each_dataset_grid(self):
        lon_1 = np.tile(np.arange(3, dtype=float), (3, 1))
        lat_1 = np.tile(np.arange(3, dtype=float)[:, np.newaxis], (1, 3))
        lon_2 = lon_1 * 2
        lat_2 = lat_1 * 3

        spacing = predicted_median_grid_spacing_by_dataset(
            ["Dataset 1", "Dataset 2"],
            {1: lon_1, 2: lon_2},
            {1: lat_1, 2: lat_2},
        )

        self.assertAlmostEqual(spacing["Dataset 1"], np.sqrt(2))
        self.assertAlmostEqual(spacing["Dataset 2"], np.sqrt(13))

    def test_master_path_preserves_segment_and_cumulative_distances(self):
        path = build_xsect_master_path([(0, 0), (2, 0), (2, 2)], 1)

        np.testing.assert_array_equal(path["xsect_lon_pnt_mat"], [0, 2, 2])
        np.testing.assert_array_equal(path["xsect_lat_pnt_mat"], [0, 0, 2])
        self.assertEqual(path["xsect_jjii_npnt"], 3)
        self.assertEqual(path["xsect_psmast_lon_mat"].size, 8)
        self.assertEqual(path["xsect_psmast_lat_mat"].size, 8)
        np.testing.assert_allclose(path["xsect_dist_pnt_mat"], [0, 2, 4])
        self.assertAlmostEqual(path["xsect_psmast_dist_mat"][-1], 4)

    def test_deduplicates_consecutive_grid_cells_and_keeps_aligned_fields(self):
        raw_indices = {
            "Dataset 1": {
                "ii": [1, 1, 2, 2],
                "jj": [3, 3, 3, 4],
                "valid": [True, True, False, True],
                "lon_target": [10, 11, 12, 13],
                "lat_target": [20, 21, 22, 23],
                "lon": [100, 100, 101, 101],
                "lat": [50, 50, 51, 52],
                "dist": [0, 1, 2, 3],
            }
        }

        cleaned = deduplicate_xsect_index_samples(
            raw_indices, ["Dataset 1"], sample_count=4
        )["Dataset 1"]

        np.testing.assert_array_equal(cleaned["ii"], [1, 2, 2])
        np.testing.assert_array_equal(cleaned["jj"], [3, 3, 4])
        np.testing.assert_array_equal(cleaned["valid"], [True, False, True])
        np.testing.assert_array_equal(cleaned["dist"], [0, 2, 3])
        self.assertIsInstance(cleaned["ii"], np.ma.MaskedArray)


if __name__ == "__main__":
    unittest.main()
