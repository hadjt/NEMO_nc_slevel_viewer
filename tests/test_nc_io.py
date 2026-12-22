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
from NEMO_nc_slevel_viewer_lib_plotting_ui import load_nemo_slice_zlev_helptext


class ConnectToFilesWithXarrayTests(unittest.TestCase):
    def test_cli_help_formats_date_directives(self):
        parser = arg_processing.load_NEMO_nc_viewer_parser(
            load_nemo_slice_zlev_helptext()
        )
        help_text = parser.format_help()
        self.assertIn("%Y%m%d", help_text)
        self.assertIn("%Y%m%d%H%M%S", help_text)
        self.assertIn("--files", help_text)
        self.assertIn("--find_cutout", help_text)

    def test_find_cutout_flag_is_opt_in(self):
        parser = arg_processing.load_NEMO_nc_viewer_parser(
            load_nemo_slice_zlev_helptext()
        )
        self.assertFalse(parser.parse_args(["AMM7", "input.nc"]).find_cutout)
        self.assertTrue(
            parser.parse_args(["AMM7", "input.nc", "--find_cutout"]).find_cutout
        )

    def test_th_cutout_accepts_none_end_and_later_dataset_override(self):
        parser = arg_processing.load_NEMO_nc_viewer_parser(
            load_nemo_slice_zlev_helptext()
        )
        args = parser.parse_args(
            [
                "ORCA12", "input.nc",
                "--th", "1", "cutx0", "0",
                "--th", "1", "cutx1", "None",
                "--th", "1", "cuty0", "0",
                "--th", "1", "cuty1", "None",
                "--th", "2", "cutx0", "100",
                "--th", "2", "cutx1", "200",
            ]
        )

        thd = arg_processing.process_argparse_thd(
            args, {1: "ORCA12", 2: "ORCA12"},
            ["Dataset 1", "Dataset 2"], 2,
        )

        self.assertEqual(
            (thd[1]["cutx0"], thd[1]["cutx1"], thd[1]["cuty0"], thd[1]["cuty1"]),
            (0, None, 0, None),
        )
        self.assertEqual((thd[2]["cutx0"], thd[2]["cutx1"]), (100, 200))
        self.assertEqual((thd[2]["cuty0"], thd[2]["cuty1"]), (0, None))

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
        time_values = np.arange(267)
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

    def test_find_cutout_indices_enclose_data_extent(self):
        mesh_lon = np.tile(np.arange(8, dtype=float) + 10, (6, 1))
        mesh_lat = np.tile((np.arange(6, dtype=float) + 50)[:, np.newaxis], (1, 8))

        cutout = nc_io.find_cutout_indices(
            np.arange(2, 6, dtype=float) + 10,
            np.arange(1, 5, dtype=float) + 50,
            mesh_lon,
            mesh_lat,
        )

        self.assertEqual(cutout, (2, 6, 1, 5))

    def test_find_cutout_indices_matches_2d_grid_samples_not_bounding_box(self):
        mesh_lon = np.tile(np.arange(10, dtype=float) + 10, (8, 1))
        mesh_lat = np.tile(np.arange(8, dtype=float)[:, np.newaxis], (1, 10))
        mesh_lat[6] = 3.5
        data_lon = mesh_lon[2:5, 3:7]
        data_lat = mesh_lat[2:5, 3:7]

        cutout = nc_io.find_cutout_indices(
            data_lon, data_lat, mesh_lon, mesh_lat
        )

        self.assertEqual(cutout, (3, 7, 2, 5))

    def test_find_cutout_indices_returns_none_for_full_grid_edges(self):
        mesh_lon = np.tile(np.arange(4, dtype=float), (3, 1))
        mesh_lat = np.tile(np.arange(3, dtype=float)[:, np.newaxis], (1, 4))

        cutout = nc_io.find_cutout_indices(
            np.arange(4, dtype=float),
            np.arange(3, dtype=float),
            mesh_lon,
            mesh_lat,
        )

        self.assertEqual(cutout, (0, None, 0, None))

    def test_find_cutout_indices_handles_longitude_wrap(self):
        mesh_lon = np.tile(np.array([358.0, 359.0, 0.0, 1.0]), (3, 1))
        mesh_lat = np.tile(np.arange(3, dtype=float)[:, np.newaxis], (1, 4))

        cutout = nc_io.find_cutout_indices(
            np.array([359.0, 0.0]),
            np.array([1.0, 2.0]),
            mesh_lon,
            mesh_lat,
        )

        self.assertEqual(cutout, (1, 3, 1, 3))

    def test_find_cutout_indices_from_netcdf_uses_common_coordinate_names(self):
        with TemporaryDirectory() as temp_dir:
            data_file = Path(temp_dir) / "data.nc"
            mesh_file = Path(temp_dir) / "mesh.nc"

            with nc_io.Dataset(data_file, "w") as data_nc:
                data_nc.createDimension("latitude", 2)
                data_nc.createDimension("longitude", 2)
                longitude = data_nc.createVariable(
                    "longitude", "f4", ("longitude",)
                )
                latitude = data_nc.createVariable("latitude", "f4", ("latitude",))
                longitude[:] = [11.0, 12.0]
                latitude[:] = [51.0, 52.0]

            with nc_io.Dataset(mesh_file, "w") as mesh_nc:
                mesh_nc.createDimension("time", 2)
                mesh_nc.createDimension("y", 4)
                mesh_nc.createDimension("x", 5)
                mesh_lon = mesh_nc.createVariable("glamt", "f4", ("time", "y", "x"))
                mesh_lat = mesh_nc.createVariable("gphit", "f4", ("time", "y", "x"))
                mesh_lon[0] = np.tile(np.arange(10, 15, dtype=float), (4, 1))
                mesh_lat[0] = np.tile(
                    np.arange(50, 54, dtype=float)[:, np.newaxis], (1, 5)
                )
                mesh_lon[1] = -999
                mesh_lat[1] = -999

            cutout = nc_io.find_cutout_indices_from_netcdf(data_file, mesh_file)

        self.assertEqual(cutout, (1, 3, 1, 3))

    def test_invalid_lead_time_lists_raise_before_opening_files(self):
        cases = [
            (None, ["012"], "must both be provided"),
            ([0], None, "must both be provided"),
            ([], [], "must not be empty"),
            ([0, 1], ["012"], "must have the same length"),
            ([0], ["012", "036"], "must have the same length"),
        ]
        for indices, labels, message in cases:
            with self.subTest(indices=indices, labels=labels):
                fname_dict = {"Dataset 1": {"T": ["forecast.nc"]}}
                xarr_dict = nc_io.create_xarr_dict(fname_dict)
                with patch.object(nc_io.xarray, "open_mfdataset") as open_files:
                    with self.assertRaisesRegex(ValueError, message):
                        nc_io.connect_to_files_with_xarray(
                            ["Dataset 1"], fname_dict, xarr_dict,
                            2, indices, labels, "time_counter",
                        )
                open_files.assert_not_called()
                self.assertEqual(xarr_dict["Dataset 1"]["T"], [])

    def test_variable_renaming_applies_to_every_lead_time(self):
        fname_dict = {"Dataset 1": {"T": ["forecast.nc"]}}
        xarr_dict = nc_io.create_xarr_dict(fname_dict)
        dataset = self.make_dataset("time_counter")
        dataset["temp"].values[1] = 2
        dataset = dataset.assign_coords(time_counter=[0, 1])

        with patch.object(
            nc_io.xarray, "open_mfdataset",
            side_effect=lambda files, **kwargs: kwargs["preprocess"](dataset.copy()),
        ), patch.object(nc_io.pdb, "set_trace") as set_trace:
            var_d, var_dim, var_grid, ncvar_d, _, _ = (
                nc_io.connect_to_files_with_xarray(
                    ["Dataset 1"], fname_dict, xarr_dict,
                    2, [0, 1], ["012", "036"], "time_counter",
                    xarr_rename_master_dict={
                        "temp": "votemper", "absent_variable": "unused",
                    },
                )
            )

        self.assertEqual(len(xarr_dict["Dataset 1"]["T"]), 2)
        for index, loaded in enumerate(xarr_dict["Dataset 1"]["T"]):
            with self.subTest(lead_time=index):
                self.assertIn("votemper", loaded.data_vars)
                self.assertNotIn("temp", loaded.data_vars)
                self.assertNotIn("unused", loaded.data_vars)
                xr.testing.assert_equal(
                    loaded["votemper"],
                    dataset["temp"].isel(time_counter=slice(index, index + 1)).rename("votemper"),
                )
        np.testing.assert_array_equal(var_d[1]["T"], ["votemper"])
        self.assertEqual(var_dim, {"votemper": 4})
        self.assertEqual(var_grid["Dataset 1"], {"votemper": ["T"]})
        self.assertIn("votemper", ncvar_d["Dataset 1"]["T"])
        self.assertNotIn("temp", ncvar_d["Dataset 1"]["T"])
        set_trace.assert_not_called()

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

    def test_forced_dimensions_apply_only_to_selected_dataset_and_grid(self):
        fname_dict = {
            "Dataset 1": {"T": ["temperature.nc"], "U": ["velocity.nc"]},
            "Dataset 2": {"U": ["other_velocity.nc"]},
        }
        xarr_dict = nc_io.create_xarr_dict(fname_dict)
        datasets = {
            "temperature.nc": self.make_dataset("time_counter"),
            "velocity.nc": self.make_dataset("time_counter").rename(
                {"x": "custom_x", "y": "custom_y", "deptht": "custom_z"}
            ),
            "other_velocity.nc": self.make_dataset("time_counter"),
        }

        with patch.object(
            nc_io.xarray, "open_mfdataset",
            side_effect=lambda files, **kwargs: datasets[files[0]].copy(),
        ):
            var_d, var_dim, var_grid, ncvar_d, ncdim_d, _ = (
                nc_io.connect_to_files_with_xarray(
                    list(fname_dict), fname_dict, xarr_dict,
                    0, None, None, "time_counter",
                    force_dim_d={
                        1: {"U": {
                            "x": "custom_x", "y": "custom_y", "z": "custom_z",
                        }}
                    },
                )
            )

        self.assertEqual(
            ncdim_d["Dataset 1"]["U"],
            {"x": "custom_x", "y": "custom_y", "z": "custom_z", "t": "time_counter"},
        )
        for dataset, grid in (("Dataset 1", "T"), ("Dataset 2", "U")):
            self.assertEqual(
                ncdim_d[dataset][grid],
                {"x": "x", "y": "y", "z": "deptht", "t": "time_counter"},
            )
        np.testing.assert_array_equal(var_d[1]["U"], ["temp"])
        self.assertEqual(var_dim["temp"], 4)
        self.assertIn("temp", ncvar_d["Dataset 1"]["U"])
        self.assertEqual(var_grid["Dataset 1"]["temp"], ["T", "U"])

    def test_invalid_forced_dimensions_raise_without_debugger(self):
        fname_dict = {"Dataset 1": {"T": ["temperature.nc"]}}
        xarr_dict = nc_io.create_xarr_dict(fname_dict)
        with patch.object(
            nc_io.xarray, "open_mfdataset",
            return_value=self.make_dataset("time_counter"),
        ), patch.object(nc_io.pdb, "set_trace") as set_trace:
            with self.assertRaisesRegex(
                ValueError, "Dataset 1; Grid: T.*missing_x"
            ) as error:
                nc_io.connect_to_files_with_xarray(
                    ["Dataset 1"], fname_dict, xarr_dict,
                    0, None, None, "time_counter",
                    force_dim_d={1: {"T": {"x": "missing_x"}}},
                )
        self.assertIn("original dims:", str(error.exception))
        self.assertIn("--forced_dim", str(error.exception))
        set_trace.assert_not_called()

    def test_forced_dimensions_on_another_grid_do_not_trigger_debugger(self):
        dataset = xr.Dataset(
            {"hs": (("time", "seapoint"), np.ones((25, 2)))},
            coords={"time": np.arange(25), "seapoint": np.arange(2)},
        )
        with patch.object(nc_io.pdb, "set_trace") as set_trace:
            _, _, names, _ = nc_io._catalogue_grid(
                dataset, "Dataset 1", "WW3",
                force_dim_d={1: {"T": {"x": "custom_x"}}},
            )
        self.assertEqual(names, ["hs"])
        set_trace.assert_not_called()

    def test_ww3_forced_time_dimension_uses_wave_catalogue(self):
        dataset = xr.Dataset(
            {"hs": (("forecast_time", "seapoint"), np.ones((25, 2)))},
        )
        with patch.object(nc_io.pdb, "set_trace") as set_trace:
            _, dimensions, names, _ = nc_io._catalogue_grid(
                dataset, "Dataset 1", "WW3",
                force_dim_d={1: {"WW3": {"t": "forecast_time"}}},
            )
        self.assertEqual(dimensions["t"], "forecast_time")
        self.assertEqual(names, ["hs"])
        set_trace.assert_not_called()

    def test_shared_variables_keep_grid_order_and_combined_catalogue(self):
        fname_dict = {"Dataset 1": {"T": ["temperature.nc"], "U": ["velocity.nc"]}}
        xarr_dict = nc_io.create_xarr_dict(fname_dict)
        temperature = self.make_dataset("time_counter")
        velocity = temperature.assign(
            current=(("time_counter", "y", "x"), np.ones((2, 2, 2)))
        )
        with patch.object(
            nc_io.xarray, "open_mfdataset", side_effect=[temperature, velocity]
        ):
            var_d, var_dim, var_grid, _, _, _ = nc_io.connect_to_files_with_xarray(
                ["Dataset 1"], fname_dict, xarr_dict,
                0, None, None, "time_counter",
            )

        self.assertEqual(
            var_grid["Dataset 1"], {"temp": ["T", "U"], "current": ["U"]}
        )
        np.testing.assert_array_equal(var_d[1]["mat"], ["temp", "temp", "current"])
        self.assertEqual(var_dim, {"temp": 4, "current": 3})

    def test_ww3_catalogue_filters_variables_unless_all_requested(self):
        dataset = xr.Dataset(
            {
                name: (("time", "seapoint"), np.ones((25, 2)))
                for name in ("hs", "tp", "extra_wave")
            },
            coords={"time": np.arange(25), "seapoint": np.arange(2)},
        )
        for include_all in (False, True):
            with self.subTest(do_all_WW3=include_all):
                fname_dict = {"Dataset 1": {"WW3": ["waves.nc"]}}
                xarr_dict = nc_io.create_xarr_dict(fname_dict)
                with patch.object(
                    nc_io.xarray, "open_mfdataset",
                    side_effect=lambda files, **kwargs: kwargs["preprocess"](dataset),
                ):
                    var_d, var_dim, var_grid, ncvar_d, ncdim_d, _ = (
                        nc_io.connect_to_files_with_xarray(
                            ["Dataset 1"], fname_dict, xarr_dict,
                            0, None, None, "time",
                            do_all_WW3=include_all,
                        )
                    )
                expected = ["hs", "tp", "extra_wave"] if include_all else ["hs", "tp"]
                self.assertEqual(var_d[1]["WW3"], expected)
                np.testing.assert_array_equal(var_d[1]["mat"], expected)
                self.assertEqual(var_grid["Dataset 1"], {name: ["WW3"] for name in expected})
                self.assertIn("extra_wave", ncvar_d["Dataset 1"]["WW3"])
                self.assertEqual(var_dim, {"hs": 3, "tp": 3, "extra_wave": 3})
                self.assertEqual(ncdim_d["Dataset 1"]["WW3"]["t"], "time")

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

    def test_missing_time_variable_raises_descriptive_error_without_debugger(self):
        dataset = self.make_dataset("t")
        for time_name in ("time_counter", None):
            with self.subTest(time_name=time_name):
                with patch.object(
                    nc_io.pdb, "set_trace",
                    side_effect=AssertionError("Unexpected debugger entry"),
                ) as set_trace:
                    with self.assertRaisesRegex(
                        ValueError, "increment.nc.*time variable"
                    ) as error:
                        nc_io.extract_time_from_xarr(
                            [dataset], "increment.nc", time_name, "t",
                            None, "%Y%m%d", 0, False,
                        )
                self.assertIn(repr(time_name), str(error.exception))
                self.assertIn("temp", str(error.exception))
                set_trace.assert_not_called()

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
            "156": (171, 195),
            "180": (195, 219),
            "204": (219, 243),
            "228": (243, 267),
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
