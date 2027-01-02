import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import xarray as xr
import dask
import matplotlib.pyplot as plt

import NEMO_nc_slevel_viewer_lib_argument_processing as arg_processing
import NEMO_nc_slevel_viewer_lib_nc_io as nc_io
from NEMO_nc_slevel_viewer_lib_plotting_ui import load_nemo_slice_zlev_helptext
from NEMO_nc_slevel_viewer_lib_input_modes import (
    prepare_input_mode, group_forecast_filenames, time_dict_for_lead,
    time_index_for_lead, pack_forecast_series,
)


class InputModeTests(unittest.TestCase):
    def test_wildcard_split_keeps_gridww3_out_of_native_forecast_grid(self):
        files = [
            '/tmp/prodm_op_am-dm.gridT_2d_20260603_00.-36.nc',
            '/tmp/prodm_op_am-dm.gridWW3_2d_20260603_00.-36.nc',
        ]
        split = arg_processing.split_files_by_grid(files, 'T')
        self.assertEqual(len(split['T']), 1)
        self.assertEqual(split['T'][0], files[0])
        self.assertEqual(split['WW3'], [files[1]])

    def test_large_forecast_collection_prompts_before_bulk_open_or_full_header_scan(self):
        files = []
        for day in range(90):
            run = datetime(2026, 6, 3) + timedelta(days=day)
            for lead in (-36, -12, 12, 36, 60, 84, 108, 132, 156):
                files.append('gridT_%s.%03i.nc' % (run.strftime('%Y%m%d_00'), lead))
        files.sort()

        def file_times(path, time_variable):
            run, lead, suffix = Path(path).name[len('gridT_'):].split('.')
            return np.array([datetime.strptime(run, '%Y%m%d_%H') + timedelta(hours=int(lead))])

        chooser = unittest.mock.Mock(return_value=None)
        with patch.object(nc_io, '_open_mfdataset_with_method',
                          side_effect=AssertionError('Bulk open before asking about overlapping inputs')), \
                patch('NEMO_nc_slevel_viewer_lib_input_modes._read_times',
                      side_effect=file_times) as read_times, redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, 'cancelled'):
                prepare_input_mode({'Dataset 1': {'T': files}}, choose_mode=chooser)
        chooser.assert_called_once()
        self.assertLessEqual(read_times.call_count, 4)
        self.assertEqual(chooser.call_args.kwargs['choices'], ['first-lead', 'filename-leads'])
        self.assertEqual(chooser.call_args.kwargs['filename_leads'],
                         [-36, -12, 12, 36, 60, 84, 108, 132, 156])

        # Explicit filename grouping needs no separate per-file metadata pass.
        with patch('NEMO_nc_slevel_viewer_lib_input_modes._read_times') as read_times:
            with redirect_stdout(StringIO()):
                options = prepare_input_mode({'Dataset 1': {'T': files}}, 'filename-leads')
            read_times.assert_not_called()
        self.assertEqual(len(options['labels']), 9)
        self.assertEqual(sum(map(len, options['file_groups']['Dataset 1']['T'])), 810)
        chooser.return_value = 'first-lead'
        with patch.object(nc_io, '_open_mfdataset_with_method',
                          side_effect=AssertionError('Bulk open before choosing a mode')), \
                patch('NEMO_nc_slevel_viewer_lib_input_modes._read_times', side_effect=file_times), \
                redirect_stdout(StringIO()):
            options = prepare_input_mode({'Dataset 1': {'T': files}}, choose_mode=chooser)
        self.assertEqual(options['mode'], 'first-lead')
        self.assertEqual(options['labels'], ['-36'])
        self.assertEqual(len(options['file_groups']['Dataset 1']['T']), 1)
        self.assertEqual(len(options['file_groups']['Dataset 1']['T'][0]), 90)
        self.assertTrue(all(path.endswith('.-36.nc')
                            for path in options['file_groups']['Dataset 1']['T'][0]))
        for lead in (-36, -12, 12, 36, 60, 84, 108, 132, 156):
            with self.subTest(lead=lead), patch.object(
                    nc_io, '_open_mfdataset_with_method',
                    side_effect=AssertionError('Bulk open before choosing a mode')), \
                    patch('NEMO_nc_slevel_viewer_lib_input_modes._read_times',
                          side_effect=file_times) as read_times, redirect_stdout(StringIO()):
                chooser.return_value = ('filename-leads', lead)
                options = prepare_input_mode({'Dataset 1': {'T': files}}, choose_mode=chooser)
                self.assertLessEqual(read_times.call_count, 4)
                self.assertEqual(options['labels'], [str(lead)])
                selected = options['file_groups']['Dataset 1']['T']
                self.assertEqual(len(selected), 1)
                self.assertEqual(len(selected[0]), 90)
                self.assertTrue(all(path.endswith('.%03i.nc' % lead) for path in selected[0]))

    @staticmethod
    def make_file(directory, name, start, count, step_hours=24, base=0):
        path = str(Path(directory) / name)
        dates = np.datetime64(start) + np.arange(count) * np.timedelta64(step_hours, 'h')
        xr.Dataset(
            {'sst': (('time_counter', 'y', 'x'),
                     np.broadcast_to(np.arange(count)[:, None, None] + base, (count, 2, 2)))},
            coords={'time_counter': dates},
        ).to_netcdf(path)
        return path

    def load(self, files, mode=None, chooser=None, method='nested', filename_lead=None):
        filenames = {'Dataset 1': {'T': files}}
        with redirect_stdout(StringIO()), dask.config.set(scheduler='synchronous'):
            options = prepare_input_mode(filenames, mode, choose_mode=chooser,
                                         filename_lead=filename_lead)
            arrays = nc_io.create_xarr_dict(filenames)
            count = len(options['labels'])
            try:
                nc_io.connect_to_files_with_xarray(
                    list(filenames), filenames, arrays, count,
                    list(range(count)) if count else None, options['labels'] if count else None,
                    'time_counter', input_options=options, xarr_load_meth=method,
                )
                return options, [array.load() for array in arrays['Dataset 1']['T']]
            finally:
                for array in arrays['Dataset 1']['T']:
                    array.close()

    def test_hourly_analysis_keeps_all_records_without_prompt(self):
        with TemporaryDirectory() as directory:
            files = [self.make_file(directory, '%i.nc' % day,
                                    '2001-01-0%iT00:30' % day, 24, 1)
                     for day in (1, 2)]
            chooser = unittest.mock.Mock()
            with patch.object(nc_io.xarray, 'open_mfdataset',
                              wraps=nc_io.xarray.open_mfdataset) as open_files:
                options, arrays = self.load(files, chooser=chooser)
                self.assertEqual(open_files.call_count, 1)
            self.assertEqual(options['mode'], 'series')
            self.assertEqual(arrays[0].sizes['time_counter'], 48)
            np.testing.assert_array_equal(np.diff(arrays[0].time_counter.values),
                                          np.full(47, np.timedelta64(1, 'h')))
            chooser.assert_not_called()
            _, reordered = self.load(files[::-1], 'series', method='by_coords')
            np.testing.assert_array_equal(reordered[0].time_counter, arrays[0].time_counter)
            # Explicit series avoids the separate metadata scan.
            with patch('NEMO_nc_slevel_viewer_lib_input_modes._read_times') as read_times:
                self.load(files, 'series')
                read_times.assert_not_called()
            _, first_day = self.load(files, 'first-day', chooser)
            self.assertEqual(first_day[0].sizes['time_counter'], 48)
            chooser.assert_not_called()

    def test_filename_hints_do_not_override_actual_non_overlapping_times(self):
        with TemporaryDirectory() as directory:
            files = [
                self.make_file(directory, 'gridT_20010101_00.036.nc', '2001-01-01', 1, base=101),
                self.make_file(directory, 'gridT_20010102_00.012.nc', '2001-01-02', 1, base=202),
            ]
            chooser = unittest.mock.Mock()
            options, arrays = self.load(files, chooser=chooser)
            chooser.assert_not_called()
            self.assertEqual(options['mode'], 'series')
            np.testing.assert_array_equal(arrays[0].sst.values[:, 0, 0], [101, 202])

    def test_first_lead_opens_only_the_earliest_filename_group(self):
        for first_lead in (-36, -12):
            with TemporaryDirectory() as directory:
                files = []
                for day in (3, 4):
                    for lead in (first_lead, first_lead + 24, first_lead + 48):
                        start = str(np.datetime64('2001-01-0%i' % day) + np.timedelta64(lead, 'h'))
                        files.append(self.make_file(
                            directory, 'gridT_2001010%i_00.%03i.nc' % (day, lead),
                            start, 1, base=day * 100 + lead))
                for mode in ('first-lead', None):
                    with self.subTest(mode=mode, first_lead=first_lead), \
                            patch.object(nc_io.xarray, 'open_mfdataset',
                                         wraps=nc_io.xarray.open_mfdataset) as open_files:
                        chooser = unittest.mock.Mock(return_value='first-lead')
                        options, arrays = self.load(sorted(files), mode, chooser)
                    self.assertEqual(options['labels'], [str(first_lead)])
                    self.assertEqual(len(arrays), 1)
                    np.testing.assert_array_equal(arrays[0].sst.values[:, 0, 0],
                                                  [300 + first_lead, 400 + first_lead])
                    self.assertEqual(arrays[0].time_counter.values[0],
                                     np.datetime64('2001-01-03') + np.timedelta64(first_lead, 'h'))
                    open_files.assert_called_once()
                    opened_paths = open_files.call_args.args[0]
                    self.assertEqual(len(opened_paths), 2)
                    self.assertTrue(all(path.endswith('.%03i.nc' % first_lead) for path in opened_paths))

    def test_any_filename_lead_opens_only_its_group(self):
        with TemporaryDirectory() as directory:
            files = []
            for day in (3, 4):
                for lead in (-36, -12, 0, 12, 36):
                    start = str(np.datetime64('2001-01-0%i' % day) + np.timedelta64(lead, 'h'))
                    files.append(self.make_file(
                        directory, 'gridT_2001010%i_00.%03i.nc' % (day, lead),
                        start, 1, base=day * 100 + lead))
            for lead in (-36, -12, 0, 12, 36):
                for mode in (None, 'filename-leads'):
                    with self.subTest(lead=lead, mode=mode), patch.object(
                            nc_io.xarray, 'open_mfdataset',
                            wraps=nc_io.xarray.open_mfdataset) as open_files:
                        chooser = unittest.mock.Mock(return_value=('filename-leads', lead))
                        options, arrays = self.load(
                            sorted(files), mode, chooser,
                            filename_lead=lead if mode else None)
                        self.assertEqual(options['filename_lead'], lead)
                        self.assertEqual(options['labels'], [str(lead)])
                        self.assertEqual(len(arrays), 1)
                        np.testing.assert_array_equal(arrays[0].sst.values[:, 0, 0],
                                                      [300 + lead, 400 + lead])
                        np.testing.assert_array_equal(
                            arrays[0].time_counter.values,
                            np.array(['2001-01-03', '2001-01-04'], dtype='datetime64[h]')
                            + np.timedelta64(lead, 'h'))
                        open_files.assert_called_once()
                        self.assertEqual(len(open_files.call_args.args[0]), 2)
                        self.assertTrue(all(path.endswith('.%03i.nc' % lead)
                                            for path in open_files.call_args.args[0]))
            with self.assertRaisesRegex(ValueError, '48 h.*not available'):
                self.load(sorted(files), 'filename-leads', filename_lead=48)
            for mode in (None, 'series', 'first-lead', 'record-leads'):
                with self.subTest(invalid_mode=mode), self.assertRaisesRegex(
                        ValueError, 'filename_lead requires.*filename-leads'):
                    self.load(sorted(files), mode, filename_lead=12)
            with self.assertRaisesRegex(ValueError, '48 h.*not available'):
                self.load(sorted(files), chooser=unittest.mock.Mock(
                    return_value=('filename-leads', 48)))
            with self.assertRaisesRegex(ValueError, 'Dataset 2/T.*12 h.*not available'):
                prepare_input_mode(
                    {'Dataset 1': {'T': sorted(files)},
                     'Dataset 2': {'T': [path for path in files if path.endswith('.-12.nc')]}},
                    'filename-leads', filename_lead=12)

    def test_overlap_prompts_only_without_an_explicit_mode_and_can_cancel(self):
        with TemporaryDirectory() as directory:
            files = [self.make_file(directory, '%i.nc' % day,
                                    '2001-01-0%iT12:00' % day, 9)
                     for day in (1, 2)]
            chooser = unittest.mock.Mock(return_value='first-record')
            options, arrays = self.load(files, chooser=chooser)
            self.assertEqual(options['mode'], 'first-record')
            self.assertEqual(arrays[0].sizes['time_counter'], 2)
            chooser.assert_called_once()
            chooser.reset_mock()
            self.load(files, 'first-record', chooser)
            chooser.assert_not_called()
            for callback, message in ((None, 'explicit mode'), (lambda message, **kwargs: None, 'cancelled')):
                with self.assertRaisesRegex(ValueError, message):
                    self.load(files, chooser=callback)
            with self.assertRaisesRegex(ValueError, 'will not be silently deduplicated'):
                self.load(files, 'series')
            with self.assertRaisesRegex(ValueError, 'duplicate valid times'):
                self.load(files, 'series', method='by_coords')

    def test_first_day_uses_elapsed_hours_not_a_fixed_number_of_records(self):
        with TemporaryDirectory() as directory:
            files = [self.make_file(directory, '%i.nc' % day,
                                    '2001-01-0%iT03:00' % day, 12, 6)
                     for day in (1, 2)]
            _, arrays = self.load(files, 'first-day')
            self.assertEqual(arrays[0].sizes['time_counter'], 8)
            np.testing.assert_array_equal(arrays[0].sst.values[:, 0, 0],
                                          [0, 1, 2, 3, 0, 1, 2, 3])
            # A 24-hour window is still ambiguous for runs only six hours apart.
            files[1] = self.make_file(directory, 'short-run.nc', '2001-01-01T09:00', 12, 6)
            with self.assertRaisesRegex(ValueError, 'still gives overlapping'):
                self.load(files, 'first-day')

    def test_record_leads_keep_all_nine_records_and_their_valid_dates(self):
        with TemporaryDirectory() as directory:
            files = [self.make_file(directory, '%i.nc' % day,
                                    '2001-01-0%iT12:00' % day, 9, base=day * 100)
                     for day in (1, 2)]
            options, arrays = self.load(files, 'record-leads')
            self.assertEqual(options['labels'], ['r%i' % index for index in range(9)])
            for index, array in enumerate(arrays):
                np.testing.assert_array_equal(array.sst.values[:, 0, 0], [100 + index, 200 + index])
                self.assertEqual(array.time_counter.values[0],
                                 np.datetime64('2001-01-01T12:00') + np.timedelta64(index, 'D'))
            np.testing.assert_array_equal(arrays[0]._nslv_run_key, arrays[8]._nslv_run_key)
            # A missing record must not silently change what a record index means.
            files[1] = self.make_file(directory, 'short.nc', '2001-01-02T12:00', 8)
            with self.assertRaisesRegex(ValueError, 'matching record counts'):
                self.load(files, 'record-leads')

    def test_mersea_record_labels_use_run_folder_dates_not_time_units_epoch(self):
        for first_hour, step_hours in ((-36, 24), (-12, 24), (-36, 6), (-12.5, 6)):
            with self.subTest(first_hour=first_hour, step_hours=step_hours), \
                    TemporaryDirectory() as directory:
                files = []
                for day in (3, 4):
                    folder = Path(directory) / ('run_2001010%i' % day)
                    folder.mkdir()
                    start = str(np.datetime64('2001-01-0%i' % day)
                                + np.timedelta64(int(first_hour * 60), 'm'))
                    path = self.make_file(folder, 'amm7vx.mersea.grid_T.nc',
                                          start, 9, step_hours, base=day * 100)
                    files.append(path)
                options, arrays = self.load(files, 'record-leads')
                self.assertEqual(options['labels'],
                                 ['%g' % (first_hour + step_hours * i) for i in range(9)])
                for index, array in enumerate(arrays):
                    np.testing.assert_array_equal(array.sst.values[:, 0, 0],
                                                  [300 + index, 400 + index])
                    self.assertEqual(
                        array.time_counter.values[0],
                        np.datetime64('2001-01-03')
                        + np.timedelta64(int(first_hour * 60) + index * step_hours * 60, 'm'))

    def test_mersea_record_labels_fall_back_when_run_reference_is_uncertain(self):
        for second_folder, second_name in (
                ('unknown', 'amm7vx.mersea.grid_T.nc'),
                ('run_20010104', 'other.grid_T.nc'),
                ('run_20010105', 'amm7vx.mersea.grid_T.nc'),
                ('run_20010230', 'amm7vx.mersea.grid_T.nc')):
            with self.subTest(folder=second_folder, name=second_name), \
                    TemporaryDirectory() as directory:
                first = Path(directory) / 'run_20010103'
                second = Path(directory) / second_folder
                first.mkdir()
                second.mkdir()
                files = [self.make_file(first, 'amm7vx.mersea.grid_T.nc', '2001-01-01T12', 9),
                         self.make_file(second, second_name, '2001-01-02T12', 9)]
                with redirect_stdout(StringIO()) as output:
                    options = prepare_input_mode({'Dataset 1': {'T': files}}, 'record-leads')
                self.assertEqual(options['labels'], ['r%i' % index for index in range(9)])
                self.assertIn('using record-position labels', output.getvalue())

    def test_filename_leads_preserve_overlapping_forecasts_and_missing_runs(self):
        with TemporaryDirectory() as directory:
            files = []
            for day in (1, 2, 3):
                for lead in (12, 36):
                    if day == 2 and lead == 36:
                        continue
                    start = str(np.datetime64('2001-01-0%i' % day) + np.timedelta64(lead, 'h'))
                    files.append(self.make_file(
                        directory, 'gridT_2001010%i_00.%03i.nc' % (day, lead),
                        start, 1, base=day * 100 + lead))
            options, arrays = self.load(files[::-1], 'filename-leads')
            self.assertEqual(options['labels'], ['12', '36'])
            self.assertEqual([array.sizes['time_counter'] for array in arrays], [3, 2])
            # Same valid date, different run/lead: retain both values.
            self.assertEqual(arrays[0].time_counter.values[1], arrays[1].time_counter.values[0])
            self.assertEqual(arrays[0].sst.values[1, 0, 0], 212)
            self.assertEqual(arrays[1].sst.values[0, 0, 0], 136)
            dates, values = pack_forecast_series(
                [array.time_counter.values for array in arrays],
                [{'Dataset 1': array.sst.values[:, 0, 0]} for array in arrays],
                [array._nslv_run_key.values for array in arrays],
            )
            self.assertEqual(values['Dataset 1'].shape, (2, 3))
            self.assertTrue(values['Dataset 1'].mask[1, 1])
            self.assertTrue(dates.mask[1, 1])
            self.assertEqual(dates[1, 0], arrays[1].time_counter.values[0])
            self.assertEqual(values['Dataset 1'][1, 2], 336)
            fig, axis = plt.subplots()
            try:
                axis.plot(dates, values['Dataset 1'], '0.5')
                fig.canvas.draw()
            finally:
                plt.close(fig)
        with self.assertRaisesRegex(ValueError, 'duplicate run/lead'):
            group_forecast_filenames(['a20010101_00.012.nc', 'b20010101_00.12.nc'])
        with self.assertRaisesRegex(ValueError, 'requires'):
            group_forecast_filenames(['ordinary.nc'])

    def test_filename_leads_validate_records_and_duplicates_during_open(self):
        with TemporaryDirectory() as directory:
            path = self.make_file(directory, 'gridT_20010101_00.012.nc', '2001-01-01T12:00', 2)
            with self.assertRaisesRegex(ValueError, 'requires one time record'):
                self.load([path], 'filename-leads')
            first = self.make_file(directory, 'gridT_20010102_00.012.nc', '2001-01-02T12:00', 1)
            duplicate = self.make_file(directory, 'gridT_20010103_00.012.nc', '2001-01-02T12:00', 1)
            with self.assertRaisesRegex(ValueError, 'duplicate valid times'):
                self.load([first, duplicate], 'filename-leads')

    def test_lead_switch_uses_cached_dates_and_keeps_source_run_not_valid_date(self):
        axes = [
            {'datetime': np.array([1, 2, 3]), 'run_keys': np.array([10, 20, 30])},
            {'datetime': np.array([2, 4]), 'run_keys': np.array([10, 30])},
        ]
        cache = {'Dataset 1': {'T': {'leads': axes}, 'I': {'leads': [axes[0]]}}}
        active = time_dict_for_lead(cache, 1)
        np.testing.assert_array_equal(active['Dataset 1']['T']['datetime'], [2, 4])
        np.testing.assert_array_equal(active['Dataset 1']['I']['datetime'], [1, 2, 3])
        self.assertEqual(time_index_for_lead(axes[0], axes[1], 2), 1)
        self.assertNotIn('datetime', cache['Dataset 1']['T'])


class ConfigDetectionTests(unittest.TestCase):
    @staticmethod
    def make_header(directory, name, dimensions):
        path = str(Path(directory) / name)
        with nc_io.Dataset(path, 'w') as dataset:
            for dimension, size in dimensions.items():
                dataset.createDimension(dimension, size)
        return path

    def test_explicit_and_optional_config_syntax(self):
        parser = arg_processing.load_NEMO_nc_viewer_parser('')
        for arguments, expected in (
            (['amm15', '*.nc'], 'amm15'),
            (['*.nc'], None),
            (['*.nc', '--configs', '1', 'AMM15'], None),
        ):
            with self.subTest(arguments=arguments):
                args = parser.parse_args(arguments)
                self.assertEqual(args.config, expected)
                self.assertEqual(args.fname_lst, '*.nc')

    def test_header_only_detection_and_co9p2_assumption(self):
        cases = [
            ({'x': 297, 'y': 375}, 'AMM7'),
            ({'x': 1458, 'y': 1345}, 'CO9P2'),
            ({'ni': 1442, 'nj': 1207}, 'ORCA025'),
            ({'x': 4322, 'y': 3606}, 'ORCA12'),
            ({'nx': 958, 'ny': 1240}, 'CMEMSNWS'),
            ({'nx': 297, 'ny': 375, 'nz': 24}, 'CMEMSNWSLR'),
        ]
        with TemporaryDirectory() as directory:
            for index, (dimensions, expected) in enumerate(cases):
                with self.subTest(config=expected):
                    path = self.make_header(directory, '%i.nc' % index, dimensions)
                    output = StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(nc_io.detect_config_from_netcdf(path), expected)
                    if expected == 'CO9P2':
                        self.assertIn('assuming CO9P2', output.getvalue())
                        self.assertIn('AMM15 explicitly', output.getvalue())

    def test_unknown_cutout_requires_config_but_ww3_seapoints_assume_co9p2(self):
        with TemporaryDirectory() as directory:
            path = self.make_header(directory, 'cutout.nc', {'x': 10, 'y': 20})
            with self.assertRaisesRegex(ValueError, 'Supply CONFIG explicitly'):
                nc_io.detect_config_from_netcdf(path)
            path = self.make_header(directory, 'ww3.nc', {'seapoint': 675403})
            with redirect_stdout(StringIO()):
                self.assertEqual(nc_io.detect_config_from_netcdf(path), 'CO9P2')

    def test_dataset_detection_and_explicit_overrides(self):
        parser = arg_processing.load_NEMO_nc_viewer_parser('')
        with TemporaryDirectory() as directory:
            first = self.make_header(directory, 'first.nc', {'x': 297, 'y': 375})
            second = self.make_header(directory, 'second.nc', {'x': 1458, 'y': 1345})
            files = {'Dataset 1': {'U': [first]}, 'Dataset 2': {'T': [second]}}
            with redirect_stdout(StringIO()):
                detected = arg_processing.process_argparse_configd(
                    parser.parse_args([first]), list(files), files
                )
            self.assertEqual(detected, {1: 'AMM7', 2: 'CO9P2'})
            for arguments in (
                ['amm7', first, '--configs', '2', 'amm15'],
                [first, '--configs', '1', 'amm7', '--configs', '2', 'amm15'],
            ):
                with patch.object(nc_io, 'detect_config_from_netcdf') as detect:
                    explicit = arg_processing.process_argparse_configd(
                        parser.parse_args(arguments), list(files), files
                    )
                self.assertEqual(explicit, {1: 'AMM7', 2: 'AMM15'})
                detect.assert_not_called()
            with patch.object(nc_io, 'detect_config_from_netcdf') as detect:
                inherited = arg_processing.process_argparse_configd(
                    parser.parse_args(['amm15', first]), list(files), files
                )
            self.assertEqual(inherited, {1: 'AMM15', 2: 'AMM15'})
            detect.assert_not_called()

    def test_main_accepts_both_forms_and_explicit_lbc_override(self):
        import NEMO_nc_slevel_viewer as viewer

        with TemporaryDirectory() as directory:
            path = self.make_header(directory, 'input.nc', {'x': 1458, 'y': 1345})
            cases = [
                (['Nslv', path], 'CO9P2', 'T'),
                (['Nslv', 'amm15', path], 'AMM15', 'T'),
                (['Nslv', path, '--configs', '1', 'co9p2_lbc'], 'CO9P2_LBC', 'T_1'),
                (['Nslv', 'amm15', path, '--input_mode', 'filename-leads', '--lead_index', '2'],
                 'AMM15', 'T'),
            ]
            for arguments, config, grid in cases:
                with self.subTest(arguments=arguments), \
                        patch.object(viewer.sys, 'argv', arguments), \
                        patch.object(viewer, 'nemo_slice_zlev') as run_viewer, \
                        redirect_stdout(StringIO()), self.assertRaises(SystemExit):
                    viewer.main()
                self.assertEqual(run_viewer.call_args.kwargs['configd'], {1: config})
                self.assertEqual(run_viewer.call_args.kwargs['gr_1st'], grid)
                if '--input_mode' in arguments:
                    self.assertEqual(run_viewer.call_args.kwargs['input_mode'], 'filename-leads')
                    self.assertEqual(run_viewer.call_args.kwargs['lead_index'], 2)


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

    def test_find_cutout_uses_contiguous_crop_despite_duplicate_coordinate(self):
        mesh_lon = np.tile(np.arange(10, dtype=float) + 10, (12, 1))
        mesh_lat = np.tile(np.arange(12, dtype=float)[:, None], (1, 10))
        data_lon = mesh_lon[2:5, 3:7].copy()
        data_lat = mesh_lat[2:5, 3:7].copy()
        mesh_lon[0, 3] = data_lon[0, 0]
        mesh_lat[0, 3] = data_lat[0, 0]
        self.assertEqual(nc_io.find_cutout_indices(
            data_lon, data_lat, mesh_lon, mesh_lat), (3, 7, 2, 5))

        # A mismatch between the representative samples must also be caught.
        data_lat[1, 1] += 0.1
        with self.assertRaisesRegex(
                ValueError, r'0 matching contiguous mesh crops.*'
                r'Closest candidate starts at mesh \(x=3, y=2\).*'
                r'1/12 finite coordinate pairs mismatch.*'
                r'First mismatch at input \(x=1, y=1\)'):
            nc_io.find_cutout_indices(data_lon, data_lat, mesh_lon, mesh_lat)

    def test_find_cutout_ignores_repeated_missing_pairs_in_boundary_coordinates(self):
        mesh_lon = np.tile(np.arange(10, dtype=float) + 10, (12, 1))
        mesh_lat = np.tile(np.arange(12, dtype=float)[:, None] + 30, (1, 10))
        for missing_value in (0, -1):
            with self.subTest(missing_value=missing_value):
                data_lon = mesh_lon[2:7, 3:8].copy()
                data_lat = mesh_lat[2:7, 3:8].copy()
                data_lon[::2, ::2] = missing_value
                data_lat[::2, ::2] = missing_value
                with redirect_stdout(StringIO()) as output:
                    self.assertEqual(nc_io.find_cutout_indices(
                        data_lon, data_lat, mesh_lon, mesh_lat), (3, 8, 2, 7))
                self.assertIn('Ignoring 9 repeated (%i, %i)'
                              % (missing_value, missing_value), output.getvalue())
                with self.assertRaisesRegex(ValueError, 'no finite coordinates'):
                    nc_io.find_cutout_indices(
                        np.full((3, 3), missing_value),
                        np.full((3, 3), missing_value), mesh_lon, mesh_lat)

    def test_find_cutout_preserves_single_genuine_zero_coordinate_pair(self):
        mesh_lon, mesh_lat = np.meshgrid(
            np.arange(-2, 3, dtype=float), np.arange(-2, 3, dtype=float))
        self.assertEqual(nc_io.find_cutout_indices(
            mesh_lon[1:4, 1:4], mesh_lat[1:4, 1:4], mesh_lon, mesh_lat),
            (1, 4, 1, 4))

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


class WW3LeadSelectionTests(unittest.TestCase):
    def test_weights_swap_by_seapoint_count_but_not_for_explicit_files(self):
        with TemporaryDirectory() as tmp:
            paths = {}
            for config, count in (('AMM15', 4), ('CO9P2', 7)):
                path = str(Path(tmp) / (config + '.nc'))
                # The new file records the full count even if some points
                # are not used by this particular target grid.
                attrs = {'n_seapoint': count} if config == 'CO9P2' else {}
                indices = [[0, 2]] if attrs else [[0, count - 1]]
                xr.Dataset(
                    {'NWS_WW3_nn_ind': (('y', 'x'), indices),
                     'AMM15_mask': (('y', 'x'), [[1, 0]])},
                    attrs=attrs,
                ).to_netcdf(path)
                paths[config] = path
            for config, count, expected in (
                    ('AMM15', 7, [[0, 2]]), ('CO9P2', 4, [[0, 3]])):
                inputs = {'Dataset 1': {'WW3': [
                    xr.Dataset(coords={'seapoint': np.arange(count)})]}}
                with redirect_stdout(StringIO()) as output:
                    result = nc_io.load_WW3_weights(paths, config, inputs)
                np.testing.assert_array_equal(result['NWS_WW3_nn_ind'], expected)
                self.assertIn('using', output.getvalue())
                with self.assertRaisesRegex(ValueError, 'do not match'):
                    nc_io.load_WW3_weights(
                        paths, config, inputs, weights_file=paths[config])
            inputs = {'Dataset 1': {'WW3': [
                xr.Dataset(coords={'seapoint': np.arange(9)})]}}
            with self.assertRaisesRegex(ValueError, 'do not match'):
                nc_io.load_WW3_weights(paths, 'AMM15', inputs)
            inputs['Dataset 1']['WW3'].append(
                xr.Dataset(coords={'seapoint': np.arange(4)}))
            with self.assertRaisesRegex(ValueError, 'different sea-point counts'):
                nc_io.load_WW3_weights(paths, 'AMM15', inputs)

    def test_catalogues_operational_gridxy_wave_variables(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'prodm_op_am-hr.gridWW3_2d_20260703_00.-36.nc'
            xr.Dataset(
                {'hs': (('time_counter', 'y', 'x'), np.zeros((24, 2, 3))),
                 'ucur': (('time_counter', 'y', 'x'), np.zeros((24, 2, 3)))},
                coords={'time_counter': np.arange(24),
                        'y': np.arange(2), 'x': np.arange(3)},
            ).to_netcdf(path)
            ds = xr.open_dataset(path)
            ncvar_names, dimensions, selectable, var_dimensions = nc_io._catalogue_grid(
                ds, 'Dataset 1', 'WW3')
            ds.close()

            self.assertIn('hs', selectable)
            self.assertIn('ucur', selectable)
            self.assertEqual(var_dimensions['hs'], 3)
            self.assertIn('hs', ncvar_names)

    def test_lead_selects_file_by_range_and_hourly_records_after_midnight(self):
        with TemporaryDirectory() as tmp:
            run = datetime(2026, 8, 29)
            paths = []
            # (filename lead part, first hour, last hour) relative to the run, midnight to midnight
            for name, first, last in (('-36', -48, -24), ('-12', -24, 0),
                                      ('012_060', 0, 72), ('084_156', 72, 168)):
                times = [run + timedelta(hours=h) for h in range(first, last + 1)]
                path = Path(tmp) / ('20260829_amm15w.out_grd.00.%s.nc' % name)
                xr.Dataset({'hs': ('time', np.arange(len(times), dtype=float))},
                           coords={'time': times}).to_netcdf(path)
                paths.append(str(path))

            for label, start in (('-36', -47), ('012', 1), ('036', 25), ('156', 145)):
                ds = nc_io._open_ww3_mfdataset(paths, lead_time_label=label)
                expected = [np.datetime64(run + timedelta(hours=start + h)) for h in range(24)]
                np.testing.assert_array_equal(ds.time.values, expected)

            with self.assertRaisesRegex(ValueError, 'No WW3 files cover lead'):
                nc_io._open_ww3_mfdataset(paths, lead_time_label='300')

    def test_native_ww3_time_counter_reuses_its_only_available_lead(self):
        with TemporaryDirectory() as tmp:
            run = datetime(2026, 7, 3)
            times = [run + timedelta(hours=h) for h in range(-47, -23)]
            path = Path(tmp) / 'prodm_op_am-hr.gridWW3_2d_20260703_00.-36.nc'
            xr.Dataset(
                {'hs': ('time_counter', np.arange(len(times), dtype=float))},
                coords={'time_counter': times},
            ).to_netcdf(path)

            ds = nc_io._open_ww3_mfdataset([str(path)], lead_time_label='156')

            expected = [np.datetime64(time) for time in times]
            np.testing.assert_array_equal(ds.time_counter.values, expected)
            self.assertNotIn('time', ds.dims)

    def test_ww3_only_leads_follow_input_mode(self):
        from NEMO_nc_slevel_viewer_lib_input_modes import prepare_input_mode
        names = ['20260829_amm15w.out_grd.00.-36.nc', '20260829_amm15w.out_grd.00.012_060.nc',
                 '20260829_amm15w.out_grd.00.084_156.nc']
        fnames = {'Dataset 1': {'WW3': names}}

        first = prepare_input_mode(fnames, 'first-lead')
        self.assertEqual(first['labels'], ['-36'])
        every = prepare_input_mode(fnames, 'filename-leads')
        self.assertEqual(every['labels'], ['-36', '12', '36', '60', '84', '108', '132', '156'])
        one = prepare_input_mode(fnames, 'filename-leads', filename_lead=36)
        self.assertEqual(one['labels'], ['36'])
        with self.assertRaisesRegex(ValueError, 'explicit mode is required'):
            prepare_input_mode(fnames)
        # A single lead needs no question; existing WW3 loading is kept
        single = prepare_input_mode({'Dataset 1': {'WW3': names[:1]}})
        self.assertEqual(single['mode'], 'series')


if __name__ == "__main__":
    unittest.main()
