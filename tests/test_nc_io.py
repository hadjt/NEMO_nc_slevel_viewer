import unittest
from unittest.mock import patch

import numpy as np
import xarray as xr

import NEMO_nc_slevel_viewer_lib_nc_io as nc_io


class ConnectToFilesWithXarrayTests(unittest.TestCase):
    @staticmethod
    def make_dataset(time_dimension):
        dimensions = (time_dimension, "deptht", "y", "x")
        shape = (2, 1, 2, 2)
        return xr.Dataset(
            {"temp": (dimensions, np.ones(shape))},
        )

    def test_standard_grid_adds_missing_time_dimension_and_catalogues_renamed_var(self):
        fname_dict = {"Dataset 1": {"T": ["surface.nc"]}}
        xarr_dict = nc_io.create_xarr_dict(fname_dict)
        dataset = xr.Dataset(
            {"temp": (("deptht", "y", "x"), np.ones((1, 2, 2)))}
        )

        with patch.object(nc_io.xarray, "open_mfdataset", return_value=dataset):
            var_d, var_dim, var_grid, ncvar_d, ncdim_d, _ = (
                nc_io.connect_to_files_with_xarray(
                    ["Dataset 1"],
                    fname_dict,
                    xarr_dict,
                    0,
                    None,
                    None,
                    "time_counter",
                    xarr_rename_master_dict={"temp": "votemper"},
                )
            )

        loaded = xarr_dict["Dataset 1"]["T"][0]
        self.assertIn("time_counter", loaded.dims)
        self.assertEqual(loaded.sizes["time_counter"], 1)
        self.assertIn("votemper", loaded.data_vars)
        self.assertNotIn("temp", loaded.data_vars)
        self.assertIn("votemper", var_d[1]["T"])
        self.assertEqual(var_dim["votemper"], 4)
        self.assertIn("votemper", var_grid["Dataset 1"])
        self.assertIn("votemper", ncvar_d["Dataset 1"]["T"])
        self.assertEqual(ncdim_d["Dataset 1"]["T"]["t"], "time_counter")

    def test_increment_grid_uses_and_applies_extracted_time_coordinates(self):
        fname_dict = {
            "Dataset 1": {
                "T": ["temperature.nc"],
                "I": ["increment_1.nc", "increment_2.nc"],
            }
        }
        xarr_dict = nc_io.create_xarr_dict(fname_dict)
        datasets = {
            "temperature.nc": self.make_dataset("time_counter"),
            "increment_1.nc": self.make_dataset("t"),
        }
        expected_times = np.array(
            ["2001-01-01", "2001-01-02"], dtype="datetime64[ns]"
        )
        expected_seconds = np.array([978307200, 978393600])

        def open_dataset(files, **_kwargs):
            return datasets[files[0]].copy()

        with patch.object(
            nc_io.xarray, "open_mfdataset", side_effect=open_dataset
        ), patch.object(
            nc_io,
            "extract_time_from_xarr",
            return_value=(expected_times, expected_seconds, 2, 1, "greg"),
        ) as extract_time:
            nc_io.connect_to_files_with_xarray(
                ["Dataset 1"],
                fname_dict,
                xarr_dict,
                0,
                None,
                None,
                "time_counter",
                define_time_dict={"Dataset 1": {"T": [None, 24]}},
            )

        increment = xarr_dict["Dataset 1"]["I"][0]
        np.testing.assert_array_equal(increment.coords["t"].values, expected_times)
        self.assertEqual(
            extract_time.call_args[1]["curr_define_time_dict"],
            [None, 24],
        )

    def test_increment_grid_allows_default_time_definition(self):
        fname_dict = {
            "Dataset 1": {
                "T": ["temperature.nc"],
                "I": ["increment_1.nc", "increment_2.nc"],
            }
        }
        xarr_dict = nc_io.create_xarr_dict(fname_dict)
        datasets = {
            "temperature.nc": self.make_dataset("time_counter"),
            "increment_1.nc": self.make_dataset("t"),
        }
        expected_times = np.array(
            ["2001-01-01", "2001-01-02"], dtype="datetime64[ns]"
        )

        def open_dataset(files, **_kwargs):
            return datasets[files[0]].copy()

        with patch.object(
            nc_io.xarray, "open_mfdataset", side_effect=open_dataset
        ), patch.object(
            nc_io,
            "extract_time_from_xarr",
            return_value=(expected_times, np.array([0, 86400]), 2, 1, "greg"),
        ) as extract_time:
            nc_io.connect_to_files_with_xarray(
                ["Dataset 1"],
                fname_dict,
                xarr_dict,
                0,
                None,
                None,
                "time_counter",
            )

        self.assertIsNone(
            extract_time.call_args[1]["curr_define_time_dict"]
        )
        np.testing.assert_array_equal(
            xarr_dict["Dataset 1"]["I"][0].coords["t"].values, expected_times
        )


if __name__ == "__main__":
    unittest.main()
