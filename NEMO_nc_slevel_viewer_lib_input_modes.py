"""Explicit interpretations of native NEMO analysis and forecast file lists.

Only small time coordinates and filenames are inspected here, never model
fields. Overlapping times are evidence of ambiguity, not proof of forecasts.
"""

import os
import re
from datetime import datetime, timedelta

import numpy as np
import cftime
from netCDF4 import Dataset, num2date


INPUT_MODES = ('series', 'first-record', 'first-day', 'record-leads', 'first-lead', 'filename-leads')
_SPECIAL_GRIDS = ('I', 'In', 'Ic', 'WW3')
_FORECAST_NAME = re.compile(r'(?P<run>\d{8}_\d{2})\.(?P<lead>[+-]?\d+)\.nc$')


def _ranges_overlap(entries):
    ranges = sorted((times[0], times[-1]) for times in entries)
    return any(start <= previous_end
               for (_, previous_end), (start, _) in zip(ranges[:-1], ranges[1:]))


def _read_times(path, time_variable):
    """Return decoded CF times, or None when existing time fallbacks are needed."""
    with Dataset(path) as dataset:
        name = next((name for name in (time_variable, 'time_counter', 'time', 't')
                     if name in dataset.variables), None)
        if name is None:
            return None
        variable = dataset.variables[name]
        if variable.ndim != 1 or not hasattr(variable, 'units'):
            return None
        values = variable[:]
        if values.size == 0 or np.ma.getmaskarray(values).any():
            raise ValueError('%s: empty or missing time coordinates.' % path)
        times = np.asarray(num2date(
            values, variable.units, calendar=getattr(variable, 'calendar', 'standard'),
            only_use_cftime_datetimes=False,
        ))
        if any(b <= a for a, b in zip(times[:-1], times[1:])):
            raise ValueError('%s: times within a file must be strictly increasing.' % path)
        return times


def group_forecast_filenames(filenames):
    """Group declared ``*YYYYMMDD_HH.LEAD.nc`` files by integer lead hours.

    The run and lead come from this explicitly selected filename convention,
    not from the CF time-units epoch. Missing runs remain gaps; duplicate
    (run, lead) pairs are errors, never silently discarded.
    """
    groups = {}
    seen = set()
    for path in filenames:
        match = _FORECAST_NAME.search(os.path.basename(path))
        if match is None:
            raise ValueError('%s: filename-leads requires *YYYYMMDD_HH.LEAD.nc.' % path)
        run = datetime.strptime(match['run'], '%Y%m%d_%H')
        lead = int(match['lead'])
        if (run, lead) in seen:
            raise ValueError('%s: duplicate run/lead pair %s, %s h.' % (path, run, lead))
        seen.add((run, lead))
        groups.setdefault(lead, []).append((run, path))
    return {lead: [path for run, path in sorted(entries)]
            for lead, entries in sorted(groups.items())}


def _overlap_probe_files(files):
    """Choose at most four files to check, never interpreting their contents.

    Filename dates/offsets only help locate a promising pair. Actual decoded
    file times must confirm an overlap before any loading question is asked.
    """
    probes = list(files[:2])
    possible_dates = {}
    for path in files:
        match = _FORECAST_NAME.search(os.path.basename(path))
        if match is None:
            continue
        try:
            date = datetime.strptime(match['run'], '%Y%m%d_%H') + timedelta(hours=int(match['lead']))
        except (ValueError, OverflowError):
            # Arbitrary input filenames need not contain valid run dates.
            continue
        if date in possible_dates:
            probes.extend([possible_dates[date], path])
            break
        possible_dates[date] = path
    return list(dict.fromkeys(probes))


def _choose_overlap_mode(description, entries, files, choose_mode):
    """Offer only modes that are not already ruled out by inspected times."""
    choices = []
    filename_leads = []
    if not _ranges_overlap([times[:1] for times in entries]):
        choices.append('first-record')
    windows = [times[times < times[0] + timedelta(hours=24)] for times in entries]
    if not _ranges_overlap(windows):
        choices.append('first-day')
    offsets = [tuple(time - times[0] for time in times) for times in entries]
    if all(offset == offsets[0] for offset in offsets) and all(
            not _ranges_overlap([times[index:index + 1] for times in entries])
            for index in range(len(entries[0]))):
        choices.append('record-leads')
    if all(len(times) == 1 for times in entries) and all(
            _FORECAST_NAME.search(os.path.basename(path)) for path in files):
        filename_leads = sorted({int(_FORECAST_NAME.search(os.path.basename(path))['lead'])
                                 for path in files})
        choices.extend(['first-lead', 'filename-leads'])
    message = ('Overlapping file time ranges in %s. This does not establish that '
               'the files are forecasts.' % description)
    if all(len(times) == 1 for times in entries):
        message += (' The overlapping sampled files each have one record; first-record '
                    'and first-day cannot separate them.')
    if not choices:
        raise ValueError(message + ' Narrow the file pattern or supply an explicit interpretation.')
    message += ' Choose --input_mode from: %s.' % ', '.join(choices)
    if filename_leads:
        message += (' Select any filename lead (%s h), or load all leads.'
                    % ', '.join(map(str, filename_leads)))
    print(message, flush=True)
    if choose_mode is None:
        raise ValueError(message + ' An explicit mode is required without an interactive chooser.')
    selection = choose_mode(message, choices=choices, filename_leads=filename_leads)
    if selection is None:
        raise ValueError('Input loading cancelled; no records were selected.')
    mode, filename_lead = selection if isinstance(selection, tuple) else (selection, None)
    if mode not in choices:
        raise ValueError('%s cannot resolve the inspected overlaps. Choose %s.'
                         % (mode, ', '.join(choices)))
    if filename_lead is not None and mode != 'filename-leads':
        raise ValueError('A filename lead selection requires filename-leads mode.')
    return mode, filename_lead


def _require_native_grids(fname_dict, native_files):
    if not native_files:
        raise ValueError('New run-file modes currently support native NEMO grids only; '
                         'use existing loading/--ld_lst options for WW3 and increments.')


def _filename_lead_options(fname_dict, native_files, mode, filename_lead=None):
    """Group filenames, optionally selecting one lead before any bulk opening.

    Lead hours come from the supplied filenames, never from model/configuration
    names or an assumed analysis length. Unselected groups are not opened.
    """
    _require_native_grids(fname_dict, native_files)
    labels = []
    file_groups = {}
    for dataset, grid, files in native_files:
        grouped = group_forecast_filenames(files)
        if mode == 'first-lead':
            first_lead = min(grouped)
            grouped = {first_lead: grouped[first_lead]}
        elif filename_lead is not None:
            if filename_lead not in grouped:
                raise ValueError('%s/%s: filename lead %s h is not available; choose from %s.'
                                 % (dataset, grid, filename_lead, ', '.join(map(str, grouped))))
            grouped = {filename_lead: grouped[filename_lead]}
        current_labels = [str(lead) for lead in grouped]
        if labels and current_labels != labels:
            raise ValueError('Filename-based modes require the same selected lead hours across datasets/grids.')
        labels = current_labels
        file_groups.setdefault(dataset, {})[grid] = list(grouped.values())
        selected_count = sum(len(group) for group in grouped.values())
        print('%s/%s: selected %i of %i files in %i filename leads; '
              'file records and dates will be checked while opening.'
              % (dataset, grid, selected_count, len(files), len(labels)), flush=True)
    print('Input mode: %s; leads: %s' % (mode, ', '.join(labels)), flush=True)
    return {'mode': mode, 'labels': labels, 'file_groups': file_groups,
            'filename_lead': filename_lead}


def _mersea_record_lead_labels(native_files, inspected):
    """Derive hours from the Mersea ``run_YYYYMMDD/*.mersea.*`` convention.

    The directory date is the run reference at midnight. CF time-unit origins
    are not run dates. Use hour labels only if every supplied file/grid agrees.
    """
    reference_hours = None
    for dataset, grid, files in native_files:
        for path, times in zip(files, inspected[dataset, grid]):
            folder = os.path.basename(os.path.dirname(path))
            if '.mersea.' not in os.path.basename(path) or not re.fullmatch(r'run_\d{8}', folder):
                print('%s: no recognised Mersea run-date path; using record-position labels.' % path)
                return None
            try:
                run_date = datetime.strptime(folder, 'run_%Y%m%d')
            except ValueError:
                print('%s: invalid Mersea run-directory date; using record-position labels.' % path)
                return None
            hours = np.asarray(cftime.date2num(
                times, 'hours since ' + run_date.strftime('%Y-%m-%d 00:00:00'),
                calendar=getattr(times[0], 'calendar', 'standard'),
            ))
            if reference_hours is None:
                reference_hours = hours
            elif not np.array_equal(hours, reference_hours):
                print('%s: Mersea run-relative hours differ between files/grids; '
                      'using record-position labels.' % path)
                return None
    return ['%g' % hour for hour in reference_hours] if reference_hours is not None else None


def _ww3_filename_leads(files):
    """Forecast-day leads (hours) offered by WW3 filenames, or None if names don't follow the convention.

    A name such as 20260829_amm15w.out_grd.00.012_060.nc covers leads 12, 36 and 60 (one day
    each, 24 h apart); 20260829_amm15w.out_grd.00.-36.nc covers the single lead -36.
    """
    from NEMO_nc_slevel_viewer_lib_nc_io import _WW3_NAME

    leads = set()
    for path in files:
        match = _WW3_NAME.search(os.path.basename(path))
        if match is None:
            return None
        lo = int(match['lo'])
        hi = int(match['hi']) if match['hi'] is not None else lo
        leads.update(range(lo, hi + 1, 24))
    return sorted(leads)


def _ww3_lead_options(ww3_files, mode, filename_lead, choose_mode):
    """Resolve first-lead / filename-leads for datasets that hold only WW3 files.

    Returns None when the existing WW3 loading should be used unchanged (not WW3 filenames,
    or only one lead). WW3 files are opened per lead later, with times chosen from the files.
    """
    leads = _ww3_filename_leads([path for files in ww3_files for path in files])
    if leads is None or (mode is None and len(leads) == 1):
        return None
    if mode is None:
        message = ('WW3 files for several forecast leads (%s h) are mixed together. '
                   'Choose --input_mode first-lead or filename-leads.' % ', '.join(map(str, leads)))
        print(message, flush=True)
        if choose_mode is None:
            raise ValueError(message + ' An explicit mode is required without an interactive chooser.')
        selection = choose_mode(message, choices=['first-lead', 'filename-leads'], filename_leads=leads)
        if selection is None:
            raise ValueError('Input loading cancelled; no records were selected.')
        mode, filename_lead = selection if isinstance(selection, tuple) else (selection, None)
    if mode == 'first-lead':
        leads = leads[:1]
    elif mode == 'filename-leads':
        if filename_lead is not None:
            if filename_lead not in leads:
                raise ValueError('WW3 filename lead %s h is not available; choose from %s.'
                                 % (filename_lead, ', '.join(map(str, leads))))
            leads = [filename_lead]
    else:
        raise ValueError('WW3-only input supports series, first-lead and filename-leads, not %s.' % mode)
    print('Input mode: %s; WW3 leads: %s' % (mode, ', '.join(map(str, leads))), flush=True)
    return {'mode': mode, 'labels': [str(lead) for lead in leads], 'file_groups': {},
            'filename_lead': filename_lead}


def prepare_input_mode(fname_dict, mode=None, time_variable='time_counter', choose_mode=None,
                       xarr_load_meth='nested', filename_lead=None):
    """Resolve a loading mode before opening model data.

    ``choose_mode(message, choices=..., filename_leads=...)`` is called only if no
    mode was supplied and files have overlapping time ranges. With no callback (e.g. batch plotting), such
    inputs require an explicit mode. The returned dictionary contains the
    resolved mode, lead labels and per-dataset/grid file groups for the loader.
    Unambiguous default series also return opened_datasets for reuse; the
    caller owns these xarray datasets and must close them with its other inputs.

    A mode applies to all supplied native grids. Record-lead inputs must have
    matching record counts and offsets; filename-lead inputs must have the same
    available leads across grids/datasets. Missing runs within a lead are allowed.
    first-lead selects only the lowest numeric filename lead before opening files.
    filename_lead selects one physical hour tag in filename-leads mode. The chooser
    returns either a mode string or ('filename-leads', hour) for a single lead.
    Existing increment and WW3 loading is left alone in ordinary series mode.
    """
    if mode is not None and mode not in INPUT_MODES:
        raise ValueError('Unknown input mode %r; choose %s.' % (mode, ', '.join(INPUT_MODES)))
    if filename_lead is not None and mode != 'filename-leads':
        raise ValueError('--filename_lead requires --input_mode filename-leads.')
    native_files = [(dataset, grid, files)
                    for dataset, grids in fname_dict.items()
                    for grid, files in grids.items()
                    if files and grid not in _SPECIAL_GRIDS]
    if not native_files and mode != 'series':
        ww3_files = [files for grids in fname_dict.values() for grid, files in grids.items()
                     if files and grid == 'WW3']
        ww3_options = _ww3_lead_options(ww3_files, mode, filename_lead, choose_mode) if ww3_files else None
        if ww3_options is not None:
            return ww3_options
    if mode == 'series':
        print('Input mode: series (checking the combined time axis, without a separate header scan)')
        return {'mode': mode, 'labels': [], 'file_groups': {}}
    time_cache = {}
    if mode is None:
        for dataset, grid, files in native_files:
            print('Checking input layout: %s/%s (%i files)' % (dataset, grid, len(files)), flush=True)
            samples = []
            for path in _overlap_probe_files(files):
                if path not in time_cache:
                    time_cache[path] = _read_times(path, time_variable)
                if time_cache[path] is not None:
                    samples.append(time_cache[path])
            if samples and _ranges_overlap(samples):
                mode, filename_lead = _choose_overlap_mode(
                    '%s/%s' % (dataset, grid), samples, files, choose_mode)
                break
    if mode in ('first-lead', 'filename-leads'):
        return _filename_lead_options(fname_dict, native_files, mode, filename_lead)
    if mode is None and xarr_load_meth == 'nested':
        # Reuse the normal lazy open for unambiguous series. Only ambiguous
        # inputs need a separate per-file time scan and a second open.
        from NEMO_nc_slevel_viewer_lib_nc_io import _open_mfdataset_with_method

        opened = {}
        keep_open = False
        try:
            for dataset, grid, files in native_files:
                print('Opening %s/%s (%i files) to check time ordering...'
                      % (dataset, grid, len(files)), flush=True)
                combined = _open_mfdataset_with_method(files, inspect_only=True)
                opened[dataset, grid] = combined
                name = next((name for name in (time_variable, 'time_counter', 'time', 't')
                             if name in combined.variables and combined[name].ndim == 1), None)
                if name is not None:
                    times = combined[name].values
                    if len(times) > 1 and not np.all(times[1:] > times[:-1]):
                        break
            else:
                keep_open = True
                print('Input mode: series (all records; reusing the normal lazy file connection)')
                return {'mode': 'series', 'labels': [], 'file_groups': {}, 'opened_datasets': opened}
        finally:
            if not keep_open:
                for combined in opened.values():
                    combined.close()
    inspected = {}
    overlapping = []
    for dataset, grid, files in native_files:
        print('Checking file time coordinates: %s/%s (%i files)'
              % (dataset, grid, len(files)), flush=True)
        entries = []
        for path in files:
            if path not in time_cache:
                time_cache[path] = _read_times(path, time_variable)
            entries.append(time_cache[path])
            if len(entries) % 25 == 0:
                print('  Checked %i/%i files' % (len(entries), len(files)), flush=True)
        inspected[dataset, grid] = entries
        if any(times is None for times in entries):
            if mode not in (None, 'series'):
                raise ValueError('%s/%s: %s requires decoded CF time coordinates.'
                                 % (dataset, grid, mode))
            print('%s/%s: overlap check unavailable for files without CF time coordinates; '
                  'retaining existing time handling.' % (dataset, grid))
            continue
        if _ranges_overlap(entries):
            overlapping.append('%s/%s' % (dataset, grid))

    if mode is None:
        if overlapping:
            dataset, grid, files = next(
                (dataset, grid, files) for dataset, grid, files in native_files
                if '%s/%s' % (dataset, grid) in overlapping)
            mode, filename_lead = _choose_overlap_mode(
                ', '.join(overlapping), inspected[dataset, grid], files, choose_mode)
            if mode in ('first-lead', 'filename-leads'):
                return _filename_lead_options(fname_dict, native_files, mode, filename_lead)
        else:
            mode = 'series'
    if mode == 'series' and overlapping:
        raise ValueError('Series loading requires non-overlapping file time ranges. '
                         'Choose first-record, first-day, record-leads or filename-leads; '
                         'records will not be silently deduplicated.')
    if mode != 'series':
        _require_native_grids(fname_dict, native_files)
        if any(times is None for entries in inspected.values() for times in entries):
            raise ValueError('%s requires decoded CF time coordinates.' % mode)

    labels = []
    file_groups = {}
    reference_offsets = None
    for dataset, grid, files in native_files:
        entries = inspected[dataset, grid]
        groups = [files]
        if mode == 'record-leads':
            for times in entries:
                offsets = tuple(time - times[0] for time in times)
                if reference_offsets is None:
                    reference_offsets = offsets
                if offsets != reference_offsets:
                    raise ValueError('%s/%s: record-leads requires matching record counts and '
                                     'time offsets in every file. Use --ld_lst for a known common selection.'
                                     % (dataset, grid))
            labels = ['r%i' % index for index in range(len(reference_offsets))]
            groups = [files] * len(labels)
        if mode != 'series':
            by_path = dict(zip(files, entries))
            for lead_index, group in enumerate(groups):
                selected_times = []
                for path in group:
                    times = by_path[path]
                    if mode == 'first-record':
                        times = times[:1]
                    elif mode == 'first-day':
                        times = times[times < times[0] + timedelta(hours=24)]
                    elif mode == 'record-leads':
                        times = times[lead_index:lead_index + 1]
                    selected_times.append(times)
                if _ranges_overlap(selected_times):
                    raise ValueError('%s/%s: %s still gives overlapping times within a lead/series. '
                                     'Choose a shorter window or a different input interpretation.'
                                     % (dataset, grid, mode))
        file_groups.setdefault(dataset, {})[grid] = groups
    if mode == 'record-leads':
        hour_labels = _mersea_record_lead_labels(native_files, inspected)
        if hour_labels is not None:
            labels = hour_labels
            print('Mersea lead labels are hours from the run_YYYYMMDD directory date, '
                  'checked across all files/grids.')
        else:
            print('r0, r1, ... identify record positions, not forecast hours; '
                  'plotted dates come from the files.')
    print('Input mode: %s%s' % (mode, '; leads: ' + ', '.join(labels) if labels else ''))
    return {'mode': mode, 'labels': labels, 'file_groups': file_groups}


def select_input_records(dataset, mode, lead_index, time_variable):
    """Select records lazily, preserving every field's original time coordinate.

    ``first-day`` means the half-open 24-hour window beginning at the first
    timestamp, not one record or an assumed number of samples per day.
    """
    name = next((name for name in (time_variable, 'time_counter', 'time', 't')
                 if name in dataset.variables and dataset[name].ndim == 1), None)
    if name is None:
        raise ValueError('%s: no one-dimensional time coordinate found.' % mode)
    dimension = dataset[name].dims[0]
    if mode == 'first-record':
        return dataset.isel({dimension: slice(0, 1)})
    if mode == 'record-leads':
        return dataset.isel({dimension: slice(lead_index, lead_index + 1)}).assign_coords(
            _nslv_run_key=(dimension, dataset[name].values[:1]))
    if mode == 'first-day':
        times = dataset[name].values
        end = times[0] + (np.timedelta64(24, 'h') if np.issubdtype(times.dtype, np.datetime64)
                          else timedelta(hours=24))
        return dataset.isel({dimension: np.flatnonzero(times < end)})
    if mode in ('first-lead', 'filename-leads'):
        path = dataset.encoding['source']
        times = dataset[name].values
        if len(times) != 1:
            raise ValueError('%s: filename-leads requires one time record per file.' % path)
        if not isinstance(times[0], (np.datetime64, datetime, cftime.datetime)):
            raise ValueError('%s: filename-leads requires decoded CF time coordinates.' % path)
        if isinstance(times[0], np.datetime64) and np.isnat(times[0]):
            raise ValueError('%s: missing time coordinate.' % path)
        match = _FORECAST_NAME.search(os.path.basename(path))
        run = np.datetime64(datetime.strptime(match['run'], '%Y%m%d_%H'))
        return dataset.assign_coords(_nslv_run_key=(dimension, [run]))
    return dataset


def time_dict_for_lead(time_dict, lead_index):
    """Return each grid's cached active dates, leaving single-list grids unchanged."""
    selected = {}
    for dataset, grids in time_dict.items():
        selected[dataset] = {}
        for grid, values in grids.items():
            axes = values['leads']
            if not axes:
                selected[dataset][grid] = values
                continue
            active = axes[lead_index if len(axes) > 1 else 0]
            selected[dataset][grid] = dict(values, **active)
    return selected


def time_index_for_lead(previous_axis, next_axis, time_index):
    """Keep the same run when switching leads, or bound the existing position.

    Run keys identify the source run, not the valid date. In record-leads mode
    the key is the file's first timestamp, not a claimed forecast reference time.
    """
    if 'run_keys' in previous_axis and 'run_keys' in next_axis:
        key = previous_axis['run_keys'][time_index]
        keys = next_axis['run_keys']
        if key not in keys:
            print('Selected run is unavailable at this lead; using the nearest available run.')
        return int(np.abs(keys - key).argmin())
    return min(time_index, len(next_axis['datetime']) - 1)


def pack_forecast_series(times, values, run_keys):
    """Align diagnostic columns by source run, masking missing run/lead pairs.

    Inputs are one list entry per lead; values is a list of dataset-to-series
    dictionaries. Returned dates and per-dataset arrays have shape (lead, run).
    """
    runs = sorted(set(key for keys in run_keys for key in keys))
    columns = {key: index for index, key in enumerate(runs)}
    shape = (len(times), len(runs))
    dates = np.ma.masked_all(shape, dtype=object)
    data = {dataset: np.ma.masked_all(shape) for dataset in values[0]}
    for lead, (lead_times, lead_values, keys) in enumerate(zip(times, values, run_keys)):
        indices = [columns[key] for key in keys]
        dates[lead, indices] = list(lead_times)
        for dataset, series in lead_values.items():
            data[dataset][lead, indices] = series
    return dates, data
