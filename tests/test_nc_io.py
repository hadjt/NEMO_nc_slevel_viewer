import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import xarray as xr

import NEMO_nc_slevel_viewer_lib_argument_processing as arg_processing
import NEMO_nc_slevel_viewer_lib_nc_io as nc_io


class ConnectToFilesWithXarrayTests(unittest.TestCase):
    @staticmethod
    def make_dataset(time_dimension):
        dimensions = (time_dimension, "deptht", "y", "x")
        shape = (2, 1, 2, 2)
        return xr.Dataset(
            {"temp": (dimensions, np.ones(shape))},
        )

    def load_increment_dataset(self, increment_dataset, define_time_dict=None):
        fname_dict = {
            "Dataset 1": {
                "T": ["temperature.nc"],
                "I": ["increment_1.nc", "increment_2.nc"],
            }
        }
        xarr_dict = nc_io.create_xarr_dict(fname_dict)
        datasets = {
            "temperature.nc": self.make_dataset("time_counter"),
            "increment_1.nc": increment_dataset,
        }

        def open_dataset(files, **_kwargs):
            return datasets[files[0]].copy()

        with patch.object(
            nc_io.xarray, "open_mfdataset", side_effect=open_dataset
        ):
            result = nc_io.connect_to_files_with_xarray(
                ["Dataset 1"],
                fname_dict,
                xarr_dict,
                0,
                None,
                None,
                "time_counter",
                define_time_dict=define_time_dict,
            )

        return xarr_dict, result

    @staticmethod
    def make_increment_dataset(time_values):
        count = len(time_values)
        return xr.Dataset(
            {
                "temp": (
                    ("t", "deptht", "y", "x"),
                    np.ones((count, 1, 2, 2)),
                ),
                "time_counter": (("t",), np.zeros(count)),
                "time": (("t",), time_values),
            }
        )

    @staticmethod
    def load_ww3_dataset(lead_time_label):
        fname_dict = {"Dataset 1": {"WW3": ["waves.nc"]}}
        xarr_dict = nc_io.create_xarr_dict(fname_dict)
        time_values = np.arange(180)
        dataset = xr.Dataset(
            {
                "hs": (
                    ("time", "seapoint"),
                    np.tile(time_values[:, np.newaxis], (1, 2)),
                )
            },
            coords={"time": time_values, "seapoint": np.arange(2)},
        )

        def open_dataset(_files, **kwargs):
            return kwargs["preprocess"](dataset.copy())

        with patch.object(
            nc_io.xarray, "open_mfdataset", side_effect=open_dataset
        ):
            result = nc_io.connect_to_files_with_xarray(
                ["Dataset 1"],
                fname_dict,
                xarr_dict,
                1,
                np.array([0]),
                np.array([lead_time_label]),
                "time",
            )

        return xarr_dict["Dataset 1"]["WW3"][0], result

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

    def test_increment_grid_uses_valid_yyyymmdd_time_values(self):
        increment_dataset = self.make_increment_dataset([20261205, 20261206])

        xarr_dict, result = self.load_increment_dataset(increment_dataset)

        expected_times = np.array(
            ["2026-12-05", "2026-12-06"], dtype="datetime64[ns]"
        )
        np.testing.assert_array_equal(
            xarr_dict["Dataset 1"]["I"][0].coords["t"].values,
            expected_times,
        )
        self.assertEqual(
            list(result[5]["Dataset 1"]["I"]["datetime"]),
            [datetime(2026, 12, 5), datetime(2026, 12, 6)],
        )

    def test_increment_grid_reads_scalar_yyyymmdd_values_from_files(self):
        with TemporaryDirectory() as directory:
            temp_dir = Path(directory)
            temperature_path = temp_dir / "temperature.nc"
            self.make_dataset("time_counter").to_netcdf(temperature_path)

            increment_paths = []
            for index, date_value in enumerate((20261205, 20261206)):
                dataset = xr.Dataset(
                    {
                        "temp": (
                            ("t", "deptht", "y", "x"),
                            np.ones((1, 1, 2, 2)),
                        ),
                        "time_counter": (("t",), [0.0]),
                        "time": xr.DataArray(date_value),
                    }
                )
                increment_path = temp_dir / f"increment_{index}.nc"
                dataset.to_netcdf(increment_path)
                dataset.close()
                increment_paths.append(str(increment_path))

            fname_dict = {
                "Dataset 1": {
                    "T": [str(temperature_path)],
                    "I": increment_paths,
                }
            }
            xarr_dict = nc_io.create_xarr_dict(fname_dict)
            nc_io.connect_to_files_with_xarray(
                ["Dataset 1"],
                fname_dict,
                xarr_dict,
                0,
                None,
                None,
                "time_counter",
            )
            loaded = xarr_dict["Dataset 1"]["I"][0]

            expected_times = np.array(
                ["2026-12-05", "2026-12-06"], dtype="datetime64[ns]"
            )
            np.testing.assert_array_equal(
                loaded.coords["t"].values, expected_times
            )
            dates, days_since_1970, count, ti, calendar = (
                nc_io.extract_time_from_xarr(
                    [loaded],
                    increment_paths[0],
                    "time_counter",
                    "t",
                    "20261206",
                    "%Y%m%d",
                    0,
                    False,
                )
            )
            self.assertEqual(
                list(dates), [datetime(2026, 12, 5), datetime(2026, 12, 6)]
            )
            np.testing.assert_array_equal(
                days_since_1970,
                (expected_times - np.datetime64("1970-01-01"))
                / np.timedelta64(1, "D"),
            )
            self.assertEqual((count, ti, calendar), (2, 1, "greg"))
            loaded.close()
            xarr_dict["Dataset 1"]["T"][0].close()

    def test_increment_grid_uses_define_time_when_yyyymmdd_values_are_invalid(self):
        increment_dataset = self.make_increment_dataset([20261305, 20261306])
        fname_dict = {
            "Dataset 1": {
                "T": ["temperature.nc"],
                "I": ["increment_1.nc", "increment_2.nc"],
            }
        }
        args = SimpleNamespace(
            define_time=[["1", "T", "20261201000000", "12"]]
        )
        define_time_dict = arg_processing.process_argparse_define_time(
            args, ["Dataset 1"], fname_dict
        )

        xarr_dict, _ = self.load_increment_dataset(
            increment_dataset, define_time_dict
        )

        expected_times = np.array(
            ["2026-12-01T00", "2026-12-01T12"], dtype="datetime64[ns]"
        )
        np.testing.assert_array_equal(
            xarr_dict["Dataset 1"]["I"][0].coords["t"].values,
            expected_times,
        )
        dates, _, count, _, _ = nc_io.extract_time_from_xarr(
            xarr_dict["Dataset 1"]["I"],
            "increment_1.nc",
            "time_counter",
            "t",
            None,
            "%Y%m%d",
            0,
            False,
        )
        self.assertEqual(
            list(dates),
            [datetime(2026, 12, 1), datetime(2026, 12, 1, 12)],
        )
        self.assertEqual(count, 2)

    def test_ww3_lead_time_labels_select_expected_time_slices(self):
        expected_slices = {
            "-12": (1, 25),
            "-36": (1, 25),
            "012": (26, 50),
            "036": (50, 74),
            "060": (74, 98),
            "084": (99, 123),
            "108": (123, 147),
            "132": (147, 171),
        }

        for label, (start, stop) in expected_slices.items():
            with self.subTest(lead_time_label=label):
                loaded, result = self.load_ww3_dataset(label)
                np.testing.assert_array_equal(
                    loaded.time.values, np.arange(start, stop)
                )
                self.assertIn("hs", result[0][1]["WW3"])
                self.assertEqual(result[1]["hs"], 3)

    def test_ww3_removes_shared_midnight_before_combining_daily_files(self):
        first_day_times = np.arange(
            np.datetime64("2001-01-01T00"),
            np.datetime64("2001-01-02T01"),
            np.timedelta64(1, "h"),
        )
        second_day_times = np.arange(
            np.datetime64("2001-01-02T00"),
            np.datetime64("2001-01-03T01"),
            np.timedelta64(1, "h"),
        )

        with TemporaryDirectory() as directory:
            file_paths = []
            for index, times in enumerate((first_day_times, second_day_times)):
                dataset = xr.Dataset(
                    {
                        "hs": (
                            ("time", "seapoint"),
                            np.ones((times.size, 2)),
                        )
                    },
                    coords={"time": times, "seapoint": np.arange(2)},
                )
                file_path = Path(directory) / f"ww3_day_{index}.nc"
                dataset.to_netcdf(file_path)
                dataset.close()
                file_paths.append(str(file_path))

            fname_dict = {"Dataset 1": {"WW3": file_paths}}
            xarr_dict = nc_io.create_xarr_dict(fname_dict)
            nc_io.connect_to_files_with_xarray(
                ["Dataset 1"],
                fname_dict,
                xarr_dict,
                0,
                None,
                None,
                "time",
            )
            loaded = xarr_dict["Dataset 1"]["WW3"][0]

            expected_times = np.concatenate(
                (first_day_times[1:], second_day_times[1:])
            )
            np.testing.assert_array_equal(loaded.time.values, expected_times)
            self.assertEqual(
                np.count_nonzero(
                    loaded.time.values == np.datetime64("2001-01-02T00")
                ),
                1,
            )
            loaded.close()

    def test_ww3_unsupported_lead_time_label_raises_without_debugger(self):
        with patch.object(nc_io.pdb, "set_trace") as set_trace:
            with self.assertRaisesRegex(
                ValueError, "Unsupported WW3 lead-time label: '024'"
            ):
                self.load_ww3_dataset("024")

        set_trace.assert_not_called()


if __name__ == "__main__":
    unittest.main()
