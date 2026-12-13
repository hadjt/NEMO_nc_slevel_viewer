import unittest
from unittest.mock import call, patch

import numpy as np
import matplotlib.pyplot as plt

from NEMO_nc_slevel_viewer_lib_xsect import (
    build_xsect_grid_indices,
    build_xsect_master_path,
    create_xsect_figure,
    deduplicate_xsect_index_samples,
    extract_xsect_data,
    predicted_median_grid_spacing_by_dataset,
)


class XsectPlottingTests(unittest.TestCase):
    def test_section_layouts_render_with_locator_map_and_optional_mld(self):
        for configs, dimension, panel_count, height in (
            ({1: "amm7"}, 4, 1, 4.8),
            ({1: "amm7", 2: "amm7"}, 4, 3, 12),
            ({1: "amm7", 2: "amm15"}, 4, 2, 8),
            ({1: "amm7", 2: "amm15"}, 3, 1, 4.8),
        ):
            for with_mld in (False, True):
                with self.subTest(configs=configs, dimension=dimension, with_mld=with_mld):
                    datasets = ["Dataset %i" % index for index in configs]
                    section_x = {name: np.arange(4.) for name in datasets}
                    section_z = {name: np.tile(np.array([0., 10., 20.])[:, None], (1, 4)) for name in datasets}
                    section_data = {
                        name: np.ma.array(np.arange(12.).reshape(3, 4) + index * 100,
                                          mask=np.zeros((3, 4), dtype=bool))
                        for index, name in enumerate(datasets)
                    }
                    if dimension == 3:
                        section_data = {name: data[0] for name, data in section_data.items()}
                    lon, lat = np.meshgrid(np.arange(4.), np.arange(4.) + 50)
                    map_data = {}
                    for name in datasets:
                        field = np.ma.array(np.ones((4, 4)), mask=np.eye(4, dtype=bool))
                        map_data[name] = field if dimension == 3 else field[None, :, :]
                    figure = create_xsect_figure(
                        datasets, configs, dimension, "Temperature",
                        {name: name for name in datasets}, datasets[0], section_x,
                        section_z, section_data,
                        {name: np.ones(4) * 5 for name in datasets}, with_mld,
                        {index: lon for index in configs}, {index: lat for index in configs},
                        map_data, np.array([0., 3.]), np.array([50., 53.]),
                        np.array([0., 3.]), np.arange(4.), np.arange(4.) + 50,
                    )
                    try:
                        figure.canvas.draw()
                        np.testing.assert_allclose(figure.get_size_inches(), [12, height])
                        self.assertEqual(figure._suptitle.get_text(), "Cross-section: Temperature")
                        colorbar_count = panel_count if dimension == 4 else 0
                        self.assertEqual(len(figure.axes), panel_count + colorbar_count + 1)
                        for index in range(panel_count):
                            section = figure.axes[index]
                            if dimension == 4:
                                self.assertTrue(section.yaxis_inverted())
                                expected_data = (
                                    section_data[datasets[1]] - section_data[datasets[0]]
                                    if index == 2 else section_data[datasets[index]]
                                )
                                np.testing.assert_array_equal(
                                    section.collections[0].get_array().ravel(), expected_data.ravel()
                                )
                                if with_mld and index < len(datasets):
                                    np.testing.assert_array_equal(section.lines[0].get_ydata(), np.ones(4) * 5)
                            else:
                                self.assertEqual(
                                    [text.get_text() for text in section.get_legend().get_texts()],
                                    datasets,
                                )
                        locator = figure.axes[-1]
                        np.testing.assert_array_equal(locator.lines[0].get_xdata(), np.arange(4.))
                        np.testing.assert_array_equal(locator.lines[0].get_ydata(), np.arange(4.) + 50)
                    finally:
                        plt.close(figure)


class XsectSamplingTests(unittest.TestCase):
    def test_depth_fields_and_optional_mld_on_different_grids(self):
        datasets = ["Dataset 1", "Dataset 2"]
        fields = {
            datasets[0]: np.ma.array(np.arange(12).reshape(2, 2, 3)),
            datasets[1]: np.ma.array(np.arange(24).reshape(3, 2, 4)),
        }
        fields[datasets[0]][1, 1, 2] = np.ma.masked
        grids = {
            name: {"gdept": np.arange(field.size).reshape(field.shape) + 100}
            for name, field in fields.items()
        }
        jj = {name: np.array([0, 1]) for name in datasets}
        ii = {datasets[0]: np.array([1, 2]), datasets[1]: np.array([3, 0])}
        valid = {name: np.array([True, False]) for name in datasets}
        distances = {name: np.array([0., 2.]) for name in datasets}
        mld = {
            name: np.ma.array(np.arange(field.shape[1] * field.shape[2]).reshape(field.shape[1:]))
            for name, field in fields.items()
        }
        for with_mld in (False, True):
            with self.subTest(with_mld=with_mld):
                x, z, data, sampled_mld = extract_xsect_data(
                    datasets, 4, fields, grids, jj, ii, valid, distances,
                    mld_data=mld if with_mld else None,
                )
                for name in datasets:
                    expected = fields[name][:, jj[name], ii[name]]
                    self.assertEqual(data[name].shape, (fields[name].shape[0], 2))
                    np.testing.assert_array_equal(data[name].data, expected.data)
                    np.testing.assert_array_equal(
                        np.ma.getmaskarray(data[name]), np.ma.getmaskarray(expected)
                    )
                    np.testing.assert_array_equal(z[name], grids[name]["gdept"][:, jj[name], ii[name]])
                    np.testing.assert_array_equal(x[name], distances[name])
                    if with_mld:
                        np.testing.assert_array_equal(sampled_mld[name], mld[name][jj[name], ii[name]])
                if not with_mld:
                    self.assertEqual(sampled_mld, {})

    def test_surface_field_keeps_single_point_shape_and_masks_invalid_samples(self):
        name = "Dataset 1"
        for valid_point in (True, False):
            with self.subTest(valid_point=valid_point):
                x, z, data, mld = extract_xsect_data(
                    [name], 3, {name: np.ma.array([[1, 2], [3, 4]])}, {},
                    {name: np.array([1])}, {name: np.array([0])},
                    {name: np.array([valid_point])}, {name: np.array([0.])},
                )
                self.assertEqual(data[name].shape, (1,))
                np.testing.assert_array_equal(data[name].data, [3])
                np.testing.assert_array_equal(np.ma.getmaskarray(data[name]), [not valid_point])
                np.testing.assert_array_equal(x[name], [0.])
                self.assertEqual(z, {})
                self.assertEqual(mld, {})


class XsectGeometryTests(unittest.TestCase):
    def test_grid_indices_use_each_grid_and_preserve_invalid_samples(self):
        dataset_lst = ["Dataset 1", "Dataset 10"]
        configd, xypos_dict, thd, rot_dict = {}, {}, {}, {}
        lon_d = {1: np.array([[0, 1], [2, 3]]), 10: np.array([[10, 11], [12, 13]])}
        lat_d = {key: values + 50 for key, values in lon_d.items()}
        path_lon, path_lat, path_dist = np.array([0, 1]), np.array([50, 51]), np.array([0, 1])
        lookups = [
            (np.array([0, 1]), np.array([1, 0]), np.array([True, False])),
            (np.array([1, 0]), np.array([1, 0]), np.array([False, True])),
        ]
        with patch(
            "NEMO_nc_slevel_viewer_lib_xsect.ind_from_lon_lat", side_effect=lookups
        ) as lookup:
            indices = build_xsect_grid_indices(
                dataset_lst, configd, xypos_dict, lon_d, lat_d, thd, rot_dict,
                path_lon, path_lat, path_dist,
            )

        self.assertEqual(lookup.call_args_list, [
            call(name, configd, xypos_dict, lon_d, lat_d, thd, rot_dict,
                 path_lon, path_lat, XYPOS_ind_extended_NN=True, verbose=True)
            for name in dataset_lst
        ])
        for name, grid_index, (jj, ii, valid) in zip(dataset_lst, [1, 10], lookups):
            with self.subTest(dataset=name):
                result = indices[name]
                self.assertEqual(set(result), {
                    "jj", "ii", "valid", "lon", "lat", "dist", "lon_target", "lat_target"
                })
                np.testing.assert_array_equal(result["jj"], jj)
                np.testing.assert_array_equal(result["ii"], ii)
                np.testing.assert_array_equal(result["valid"], valid)
                np.testing.assert_array_equal(result["lon"], lon_d[grid_index][jj, ii])
                np.testing.assert_array_equal(result["lat"], lat_d[grid_index][jj, ii])
                np.testing.assert_array_equal(result["dist"], path_dist)
                np.testing.assert_array_equal(result["lon_target"], path_lon)
                np.testing.assert_array_equal(result["lat_target"], path_lat)

    def test_grid_lookup_errors_propagate(self):
        with patch(
            "NEMO_nc_slevel_viewer_lib_xsect.ind_from_lon_lat",
            side_effect=ValueError("invalid coordinates"),
        ):
            with self.assertRaisesRegex(ValueError, "invalid coordinates"):
                build_xsect_grid_indices(
                    ["Dataset 1"], {}, {}, {}, {}, {}, {}, np.array([0]),
                    np.array([0]), np.array([0]),
                )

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
