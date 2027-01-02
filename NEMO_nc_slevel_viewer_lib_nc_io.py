
import pdb,sys,os,re,cftime,socket

from datetime import datetime, timedelta

from netCDF4 import Dataset,num2date,stringtochar, chartostring

import numpy as np

import xarray
import csv

import matplotlib.pyplot as plt


from matplotlib.colors import LinearSegmentedColormap, ListedColormap

import glob,argparse,textwrap

computername = socket.gethostname()
comp = 'linux'
if computername in ['xcel00','xcfl00']: comp = 'hpc'

from scipy.interpolate import griddata
from scipy.spatial import cKDTree


RotNPole_lon = 177.5
RotNPole_lat = 37.5
RotSPole_lon = RotNPole_lon-180
RotSPole_lat = RotNPole_lat*-1
NP_coor = np.array([RotNPole_lon,RotNPole_lat])
SP_coor = np.array([RotSPole_lon,RotSPole_lat])

try:
    from .NEMO_nc_slevel_viewer_lib_grid_coordinates import rotated_grid_to_amm15
except ImportError:
    from NEMO_nc_slevel_viewer_lib_grid_coordinates import rotated_grid_to_amm15


def load_nc_dims(tmp_data):
    """
    Identify the names of the x, y, depth and time dimensions in an open dataset.

    The dimension names are matched against lists of commonly used names (e.g.
    'x', 'ni', 'x_grid_T' for x; 'deptht', 'z', 'nav_lev' for depth;
    'time_counter', 'time', 't' for time). Defaults are 'x', 'y', 'deptht' and
    'time_counter' if none match.

    Parameters
    ----------
    tmp_data : xarray.Dataset or netCDF4.Dataset
        Dataset whose dimensions are examined.

    Returns
    -------
    x_dim, y_dim, z_dim, t_dim : str
        Names of the x, y, depth and time dimensions.

    Example
    -------
    >>> x_dim, y_dim, z_dim, t_dim = load_nc_dims(xarr_dict['Dataset 1']['T'][0])
    """
    # Find out the name of the lat, lon, depth and time dimension.
    # If a new model is used with a different dimension, you may need to add it here



    x_dim = 'x'
    y_dim = 'y'
    z_dim = 'deptht'
    t_dim = 'time_counter'
    #pdb.set_trace()

    '''	
    x_grid_T = 1238 ;
	y_grid_T = 1046 ;
	x_grid_U = 1238 ;
	y_grid_U = 1046 ;
	x_grid_V = 1238 ;
	y_grid_V = 1046 ;
	x_grid_T_inner = 1238 ;
	y_grid_T_inner = 1046 ;


    '''
    
    nc_dims = list(tmp_data.dimensions if isinstance(tmp_data, Dataset) else tmp_data.sizes)

    poss_zdims = ['depth','deptht','depthu','depthv','depthw','z','nz', 'nc','nav_lev']
    poss_tdims = ['time_counter','time','t']
    poss_xdims = ['x','X','nx','lon','ni','x_grid_T','x_grid_U','x_grid_V', 'lon','longitude','xbt','xbT','xbU','xbV','xb']
    poss_ydims = ['y','Y','ny','lat','nj','y_grid_T','y_grid_U','y_grid_V', 'lat','latitude','yb']


    '''
    WW3 doesn't have the right dimension, so needs a nemo grid first

    ncdump -h /data/scratch/frwave/wave_rolling_archive/amm15/amm15_2025062000.nc |head
    netcdf amm15_2025062000 {
    dimensions:
        time = UNLIMITED ; // (169 currently)
        seapoint = 394316 ;
    variables:

    
    '''
    
    if x_dim not in nc_dims: 
        x_dim_lst = [i for i in nc_dims if i in poss_xdims]
        if len(x_dim_lst)>0: 
            x_dim = x_dim_lst[0]
        else:
            x_dim = ''
    if y_dim not in nc_dims: 
        y_dim_lst = [i for i in nc_dims if i in poss_ydims]
        if len(y_dim_lst)>0: 
            y_dim = y_dim_lst[0]
        else:
            y_dim = ''
    if z_dim not in nc_dims: 
        z_dim_lst = [i for i in nc_dims if i in poss_zdims]
        if len(z_dim_lst)>0: 
            z_dim = z_dim_lst[0]
        else:
            z_dim = ''
    if t_dim not in nc_dims: 
        t_dim_lst = [i for i in nc_dims if i in poss_tdims]
        if len(t_dim_lst)>0: 
            t_dim = t_dim_lst[0]
        else:
            t_dim = ''
    return x_dim, y_dim, z_dim,t_dim


def detect_config_from_netcdf(data_file):
    """Infer a canonical full-grid configuration from netCDF dimension lengths.

    Only the file header is read; scientific arrays and reference meshes are
    not loaded. Sizes are (x, y), matching the configured full-grid meshes.
    AMM15 and CO9P2 share a size: assume CO9P2 and report that assumption.
    Specialist variants, cutouts and unstructured WW3 files may need an
    explicit configuration instead.

    Returns the uppercase configuration name. Raises ValueError for unsupported
    dimensions and propagates file-opening errors to the command-line caller.
    """
    grid_configs = {
        (297, 375): 'AMM7',
        (1458, 1345): 'CO9P2',
        (1442, 1207): 'ORCA025',
        (1440, 1205): 'ORCA025ICE',
        (4322, 3606): 'ORCA12',
        (4320, 3604): 'ORCA12ICE',
        (584, 432): 'GULF18',
        (902, 777): 'GCOAST',
        (1238, 1046): 'BALMFCORIG',
        (958, 1240): 'CMEMSNWS',
        (763, 774): 'CMEMSBAL',
        (591, 261): 'CMEMSBS',
        (4320, 2041): 'CMEMSGLO',
        (871, 1078): 'CMEMSIBI',
        (1287, 380): 'CMEMSMED',
        (2880, 1440): 'CMEMSSLTAC',
    }
    with Dataset(data_file) as dataset:
        x_dim, y_dim, z_dim, _ = load_nc_dims(dataset)
        if 'seapoint' in dataset.dimensions and (not x_dim or not y_dim):
            # Unstructured WW3 files carry no x/y; they are mapped onto the AMM15/CO9P2 grid.
            print('WW3 file (seapoint dimension): assuming CO9P2. Supply AMM15 explicitly to override.')
            return 'CO9P2'
        if not x_dim or not y_dim:
            raise ValueError(
                'Cannot detect configuration from %s: no recognised x/y '
                'dimensions. Supply CONFIG explicitly.' % data_file
            )
        shape = (len(dataset.dimensions[x_dim]), len(dataset.dimensions[y_dim]))
        config = grid_configs.get(shape)
        if shape == (297, 375) and z_dim and len(dataset.dimensions[z_dim]) == 24:
            config = 'CMEMSNWSLR'
        if config is None:
            raise ValueError(
                'Cannot detect configuration from %s: %s=%i, %s=%i. '
                'Supply CONFIG explicitly for this grid or cutout.'
                % (data_file, x_dim, shape[0], y_dim, shape[1])
            )
    if shape == (1458, 1345):
        print('AMM15 and CO9P2 share dimensions 1458 x 1345; assuming CO9P2. '
              'Supply AMM15 explicitly to override.')
    return config


def load_nc_var_name_list(tmp_data,x_dim, y_dim, z_dim,t_dim,tide_harm_d=None):
    """
    List the 4D (time, depth, y, x) and 3D (time, y, x) variables in an open dataset.

    Parameters
    ----------
    tmp_data : xarray.Dataset
        Dataset to examine.
    x_dim, y_dim, z_dim, t_dim : str
        Dimension names (see load_nc_dims).
    tide_harm_d : dict, optional
        Tidal harmonic options (see process_argparse_tide_harm_dict); if tidal
        harmonics are requested, extra variables are added.

    Returns
    -------
    var_4d_mat, var_3d_mat, var_mat : numpy.ndarray
        Names of the 4D variables, 3D variables and all of them.
    nvar4d, nvar3d, nvar : int
        Number of variables in each.
    var_dim : dict
        {variable name: number of dimensions (3 or 4)}.

    Example
    -------
    >>> var_4d_mat, var_3d_mat, var_mat, nvar4d, nvar3d, nvar, var_dim = load_nc_var_name_list(
    ...     tmp_data, x_dim, y_dim, z_dim, t_dim)
    """


    do_addtimedim = False
    # what are the4d variable names, and how many are there?
    #var_4d_mat = np.array([ss for ss in tmp_data.variables.keys() if len(tmp_data.variables[ss].dims) == 4])
    #pdb.set_trace()


    '''
    for ss in tmp_data.variables.keys(): ss,tmp_data.variables[ss].dims,t_dim, z_dim,y_dim, x_dim
    
    '''


    

    var_4d_lst = [ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (t_dim, z_dim,y_dim, x_dim)]
    var_3d_lst = [ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (t_dim, y_dim, x_dim)]
    
    if tide_harm_d is None:
        do_addtideharm = False
    else:
        do_addtideharm = tide_harm_d['do_addtideharm']
        tide_dim = tide_harm_d['dim']

    if do_addtideharm:
        var_4d_tide_lst = [ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (t_dim,tide_dim, z_dim,y_dim, x_dim)]
        var_3d_tide_lst = [ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (t_dim,tide_dim, y_dim, x_dim)]
    else:
        var_4d_tide_lst = []
        var_3d_tide_lst = []

    if do_addtimedim:
        var_3d_lst_notime = np.array([ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (y_dim, x_dim)])
        var_4d_lst_notime = [ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (z_dim,y_dim, x_dim)]
    else:
        var_3d_lst_notime = []
        var_4d_lst_notime = []

    var_4d_mat = np.array(var_4d_lst + var_4d_lst_notime + var_4d_tide_lst)
    var_3d_mat = np.array(var_3d_lst + var_3d_lst_notime + var_3d_tide_lst)
    '''
    if do_addtimedim:
        var_4d_lst_notime = [ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (z_dim,y_dim, x_dim)]
        var_4d_mat = np.array(var_4d_lst + var_4d_lst_notime)
    else:
        var_4d_mat = np.array(var_4d_lst)
    '''
    nvar4d = var_4d_mat.size
    #pdb.set_trace()
    #var_3d_mat = np.array([ss for ss in tmp_data.variables.keys() if len(tmp_data.variables[ss].dims) == 3])
    #var_3d_lst = np.array([ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (t_dim, y_dim, x_dim)])
    '''
    var_3d_lst = [ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (t_dim, y_dim, x_dim)]
    if do_addtimedim:
        var_3d_lst_notime = np.array([ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (y_dim, x_dim)])
        var_3d_mat = np.array(var_3d_lst + var_3d_lst_notime)
    else:
        var_3d_mat = np.array(var_3d_lst)
    '''
    nvar3d = var_3d_mat.size

    var_mat = np.append(var_4d_mat, var_3d_mat)
    nvar = var_mat.size

    
    var_dim = {}
    for vi,var_dat in enumerate(var_4d_mat): var_dim[var_dat] = 4
    for vi,var_dat in enumerate(var_3d_mat): var_dim[var_dat] = 3

    return var_4d_mat, var_3d_mat, var_mat, nvar4d, nvar3d, nvar, var_dim


def load_nc_var_name_list_WW3(tmp_data, sp_dim, t_dim, y_dim=None, x_dim=None):
    """
    List variables in WAVEWATCH III datasets using either sea-point or y/x grids.

    Parameters
    ----------
    tmp_data : xarray.Dataset
        WW3 dataset.
    sp_dim, t_dim : str
        Names of the spatial point and time dimensions.

    Returns
    -------
    var_mat : numpy.ndarray
        Names of the variables with dimensions (t_dim, sp_dim).
    nvar : int
        Number of variables.
    var_dim : dict
        {variable name: 3}, so they are treated as 3D (time, y, x) variables.

    Example
    -------
    >>> var_mat, nvar, var_dim = load_nc_var_name_list_WW3(tmp_data, sp_dim, t_dim)
    """

    # what are the4d variable names, and how many are there?
    #var_4d_mat = np.array([ss for ss in tmp_data.variables.keys() if len(tmp_data.variables[ss].dims) == 4])
    #var_4d_mat = np.array([ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (t_dim, z_dim,y_dim, x_dim)])
    #nvar4d = var_4d_mat.size
    #pdb.set_trace()
    #var_3d_mat = np.array([ss for ss in tmp_data.variables.keys() if len(tmp_data.variables[ss].dims) == 3])
    # Operational files use (time, y, x); classic WW3 files use (time, seapoint).
    expected_layouts = [(t_dim, sp_dim)]
    if y_dim is not None and x_dim is not None:
        expected_layouts.extend(((t_dim, y_dim, x_dim),
                                 (t_dim, x_dim, y_dim)))
    var_mat = np.array([
        name for name in tmp_data.variables
        if tmp_data.variables[name].dims in expected_layouts
    ])
    #pdb.set_trace()
    #nvar3d = var_mat.size

    #var_mat = var_3d_mat
    nvar = var_mat.size


    var_dim = {}
    for vi,var_dat in enumerate(var_mat): var_dim[var_dat] = 3

    return  var_mat,  nvar, var_dim


def load_WW3_weights(weights_by_config, config, xarr_dict, weights_file=None):
    """Choose weights by config, then by the input sea-point count.

    Explicit weights are never replaced. Older reference files have no
    n_seapoint attribute; their highest index plus one supplies the count.
    Regular y/x WW3 inputs have no sea-point count to validate.
    """
    counts = {
        ds.sizes['seapoint']
        for grids in xarr_dict.values()
        for ds in grids.get('WW3', [])
        if 'seapoint' in ds.sizes
    }
    if len(counts) > 1:
        raise ValueError('WW3 inputs have different sea-point counts (%s); '
                         'one shared weights file cannot serve them.'
                         % ', '.join(map(str, sorted(counts))))
    input_count = next(iter(counts)) if counts else None
    preferred = weights_by_config.get(str(config).upper(), weights_by_config['AMM15'])
    candidates = ([weights_file] if weights_file is not None else
                  list(dict.fromkeys([preferred, *weights_by_config.values()])))
    mismatches = []
    for path in candidates:
        with Dataset(path, 'r') as rootgrp:
            indices = rootgrp.variables['NWS_WW3_nn_ind'][:, :]
            index_count = int(np.max(indices)) + 1
            weight_count = int(getattr(rootgrp, 'n_seapoint', index_count))
            if weight_count <= 0 or index_count > weight_count or np.min(indices) < 0:
                raise ValueError('Invalid WW3 sea-point indices/count in %s.' % path)
            if input_count is not None and weight_count != input_count:
                mismatches.append('%s (%i sea points)' % (path, weight_count))
                continue
            mask = rootgrp.variables['AMM15_mask'][:, :].astype(bool)
        if weights_file is None and path != preferred:
            print('WW3 weights for config %s do not match %i sea points; '
                  'using %s instead.' % (config, input_count, path), flush=True)
        return {'NWS_WW3_nn_ind': indices, 'AMM15_mask': mask}
    raise ValueError('WW3 files have %i sea points, but the weights do not match: %s. '
                     'Supply matching weights with --WW3_weights.'
                     % (input_count, '; '.join(mismatches)))


def load_nn_amm15_amm7_wgt(tmpfname_out_amm15_amm7):
    """
    Load nearest neighbour weights for regridding from the AMM15 to the AMM7 grid.

    Parameters
    ----------
    tmpfname_out_amm15_amm7 : str
        netCDF file containing amm15_amm7_ii, _jj, _dd and _am.

    Returns
    -------
    dict
        Keys 'amm15_amm7_ii', 'amm15_amm7_jj', 'amm15_amm7_dd', 'amm15_amm7_am'
        (indices, distances and mask for the nearest neighbours).

    Example
    -------
    >>> amm15_amm7_dict = load_nn_amm15_amm7_wgt('amm15_amm7_weights.nc')
    """
    
    amm15_amm7_dict = {}
    rootgrp = Dataset(tmpfname_out_amm15_amm7, 'r')
    amm15_amm7_dict['amm15_amm7_ii'] = rootgrp.variables['amm15_amm7_ii'][:]
    amm15_amm7_dict['amm15_amm7_jj'] = rootgrp.variables['amm15_amm7_jj'][:]
    amm15_amm7_dict['amm15_amm7_dd'] = rootgrp.variables['amm15_amm7_dd'][:]
    amm15_amm7_dict['amm15_amm7_am'] = rootgrp.variables['amm15_amm7_am'][:]
    rootgrp.close()
    
    return amm15_amm7_dict


def load_nn_amm7_amm15_wgt(tmpfname_out_amm7_amm15):
    """
    Load nearest neighbour weights for regridding from the AMM7 to the AMM15 grid.

    Parameters
    ----------
    tmpfname_out_amm7_amm15 : str
        netCDF file containing amm7_amm15_ii, _jj, _dd and _am.

    Returns
    -------
    dict
        Keys 'amm7_amm15_ii', 'amm7_amm15_jj', 'amm7_amm15_dd', 'amm7_amm15_am'
        (indices, distances and mask for the nearest neighbours).

    Example
    -------
    >>> amm7_amm15_dict = load_nn_amm7_amm15_wgt('amm7_amm15_weights.nc')
    """
    
    amm7_amm15_dict = {}
    rootgrp = Dataset(tmpfname_out_amm7_amm15, 'r')
    amm7_amm15_dict['amm7_amm15_ii'] = rootgrp.variables['amm7_amm15_ii'][:]
    amm7_amm15_dict['amm7_amm15_jj'] = rootgrp.variables['amm7_amm15_jj'][:]
    amm7_amm15_dict['amm7_amm15_dd'] = rootgrp.variables['amm7_amm15_dd'][:]
    amm7_amm15_dict['amm7_amm15_am'] = rootgrp.variables['amm7_amm15_am'][:]
    rootgrp.close()
    
    return amm7_amm15_dict


def _ww3_lead_time_slice(lead_time_label):
    """Return the positional time slice through the tenth WW3 forecast day."""
    slices = {
        '-12': (1, 25),
        '-36': (1, 25),
        '012': (26, 50),
        '036': (50, 74),
        '060': (74, 98),
        '084': (99, 123),
        '108': (123, 147),
        '132': (147, 171),
        '156': (171, 195),
        '180': (195, 219),
        '204': (219, 243),
        '228': (243, 267),
    }
    label = str(lead_time_label)
    try:
        start, stop = slices[label]
    except KeyError:
        raise ValueError(
            f"Unsupported WW3 lead-time label: {label!r}"
        ) from None
    return slice(start, stop)


# Supports 20260829_amm15w.out_grd.00.012_060.nc and the operational
# prodm_op_am-hr.gridWW3_2d_20260829_00.012.nc naming convention.
_WW3_NAME = re.compile(
    r'(?P<run>\d{8})(?:_.*)?[._](?P<hh>\d{2})\.(?P<lo>[+-]?\d+)(?:_(?P<hi>[+-]?\d+))?\.nc$'
)


def _ww3_files_for_lead(file_names, lead_hours):
    """Return (path, run_datetime) for files whose filename lead range holds the lead.

    Returns None if any filename does not follow the WW3 run/lead convention.
    """
    selected = []
    for path in file_names:
        match = _WW3_NAME.search(os.path.basename(path))
        if match is None:
            return None
        lo = int(match['lo'])
        hi = int(match['hi']) if match['hi'] is not None else lo
        if lo <= lead_hours <= hi:
            run = datetime.strptime(match['run'], '%Y%m%d') + timedelta(hours=int(match['hh']))
            selected.append((path, run))
    return selected


def _ww3_time_dimension(ds):
    """Return the time dimension used by native or operational WW3 files."""
    for name in ('time', 'time_counter'):
        if name in ds.dims:
            return name
    candidates = [name for name in ds.dims if 'time' in name.lower()]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        "Cannot identify the WW3 time dimension; expected 'time' or "
        "'time_counter', found %s." % ', '.join(map(str, ds.dims))
    )


def _open_ww3_mfdataset(file_names, lead_time_label=None):
    """Open WW3 files after removing overlapping midnight records.

    WW3 files hold hourly records from midnight to midnight, so consecutive files
    share a midnight. A lead label is the middle hour of a forecast day relative
    to the run date (lead 12 = 12:00 on the run day), and its 24 records run from
    01:00 to the following midnight, like the hourly NEMO files. When the filenames
    follow the WW3 convention the records are chosen from the file times; otherwise
    the older positional table is used.
    """
    if lead_time_label is None:
        filename_leads = set()
        for path in file_names:
            match = _WW3_NAME.search(os.path.basename(path))
            if match is None:
                filename_leads = set()
                break
            lo = int(match['lo'])
            hi = int(match['hi']) if match['hi'] is not None else lo
            filename_leads.update(range(lo, hi + 1, 24))
        if len(filename_leads) == 1:
            lead_time_label = str(next(iter(filename_leads)))

    if lead_time_label is not None:
        try:
            lead_hours = int(str(lead_time_label))
        except ValueError:
            lead_hours = None
        selected = None if lead_hours is None else _ww3_files_for_lead(file_names, lead_hours)
        if selected is not None:
            if not selected:
                available_leads = set()
                for path in file_names:
                    match = _WW3_NAME.search(os.path.basename(path))
                    if match is not None:
                        lo = int(match['lo'])
                        hi = int(match['hi']) if match['hi'] is not None else lo
                        available_leads.update(range(lo, hi + 1, 24))
                if len(available_leads) != 1:
                    raise ValueError('No WW3 files cover lead %s h.' % lead_time_label)
                available_lead = next(iter(available_leads))
                print('WW3 has only lead %s h; reusing it for requested lead %s h.'
                      % (available_lead, lead_time_label), flush=True)
                lead_hours = available_lead
                selected = _ww3_files_for_lead(file_names, lead_hours)
            # open_mfdataset reports absolute sources, so match on absolute paths
            runs = {os.path.abspath(path): run for path, run in selected}

            def select_day(ds):
                run = runs[os.path.abspath(ds.encoding['source'])]
                start = np.datetime64(run + timedelta(hours=lead_hours - 11))
                end = np.datetime64(run + timedelta(hours=lead_hours + 12))
                return ds.sel(**{_ww3_time_dimension(ds): slice(start, end)})

            return xarray.open_mfdataset(
                list(runs), combine='by_coords', parallel=True, preprocess=select_day)
    time_slice = (
        slice(1, 25)
        if lead_time_label is None
        else _ww3_lead_time_slice(lead_time_label)
    )
    return xarray.open_mfdataset(
        file_names,
        combine='by_coords',
        parallel=True,
        preprocess=lambda ds: ds[{'%s' % _ww3_time_dimension(ds): time_slice}],
    )


def _parse_increment_dates(xarr_data, expected_count):
    """Parse per-file scalar YYYYMMDD time values, if all are valid."""
    if 'time' not in xarr_data.variables:
        return None

    time_values = np.asarray(xarr_data['time'].to_numpy()).reshape(-1)
    if time_values.size != expected_count:
        return None

    dates = []
    for value in time_values:
        try:
            numeric_value = float(value)
            integer_value = int(numeric_value)
            if numeric_value != integer_value:
                return None
            dates.append(datetime.strptime(str(integer_value), '%Y%m%d'))
        except (OverflowError, TypeError, ValueError):
            return None

    return np.array(dates)


def _open_increment_mfdataset(file_names, reference_file, define_time):
    """Open increment files and attach their resolved dates to dimension `t`."""
    xarr_data = xarray.open_mfdataset(
        file_names,
        combine='nested',
        concat_dim='t',
        parallel=True,
        data_vars='all',
    )
    dates = _parse_increment_dates(xarr_data, len(file_names))

    if dates is None:
        (
            extracted_dates,
            extracted_days_since_1970,
            ntime,
            ti,
            nctime_calendar_type,
        ) = extract_time_from_xarr(
            [xarr_data],
            reference_file,
            'time_counter',
            'time_counter',
            None,
            '%Y%m%d',
            1,
            False,
            curr_define_time_dict=define_time,
        )
        if extracted_dates.size == len(file_names):
            dates = extracted_dates
            days_since_1970 = extracted_days_since_1970
        else:
            dates = [
                extracted_dates[0] + timedelta(days=index)
                for index in range(len(file_names))
            ]
            days_since_1970 = [
                extracted_days_since_1970[0] + index * 86400
                for index in range(len(file_names))
            ]
    else:
        days_since_1970 = np.array([
            (date - datetime(1970, 1, 1)).total_seconds() / 86400
            for date in dates
        ])

    xarr_data = xarr_data.assign_coords(t=dates)
    return xarr_data, np.array(dates), np.array(days_since_1970)


def _catalogue_grid(xarr_data, dataset_name, grid, force_dim_d=None,
                    do_all_WW3=False, tide_harm_d=None):
    """Catalogue one open grid without changing its data or time coordinates.

    Return all netCDF names, resolved dimensions, selectable variables and
    variable dimensionalities. Forced dimensions are scoped by dataset and grid.
    """
    ncvar_names = list(xarr_data.variables)
    x_dim, y_dim, z_dim, t_dim = load_nc_dims(xarr_data)
    forced_dims = {}
    if force_dim_d is not None:
        dataset_index = int(dataset_name[8:])
        forced_dims = force_dim_d.get(dataset_index, {}).get(grid, {})
        x_dim = forced_dims.get('x', x_dim)
        y_dim = forced_dims.get('y', y_dim)
        z_dim = forced_dims.get('z', z_dim)
        t_dim = forced_dims.get('t', t_dim)

    var_names = load_nc_var_name_list(
        xarr_data, x_dim, y_dim, z_dim, t_dim, tide_harm_d=tide_harm_d,
    )
    dimensions = {'t': t_dim, 'z': z_dim, 'y': y_dim, 'x': x_dim}
    selectable_vars = var_names[2]
    candidate_vars = selectable_vars
    var_dimensions = var_names[6]
    if grid == 'WW3':
        wave_vars, _, var_dimensions = load_nc_var_name_list_WW3(
            xarr_data, 'seapoint', t_dim, y_dim=y_dim, x_dim=x_dim,
        )
        candidate_vars = wave_vars
        standard_vars = ['hs', 'tp', 't0m1', 'dp', 'spr', 'uwnd', 'vwnd', 'ucur', 'vcur']
        selectable_vars = [
            name for name in wave_vars if do_all_WW3 or name in standard_vars
        ]

    if forced_dims and len(candidate_vars) == 0:
        raise ValueError(
            f"{dataset_name}; Grid: {grid}: no variables found with --forced_dim. "
            f"original dims: {load_nc_dims(xarr_data)!r}; "
            f"forced dims: {(x_dim, y_dim, z_dim, t_dim)!r}. "
            "Check the dimension names and scope --forced_dim to the intended "
            "dataset and grid, e.g. --forced_dim 1 U x x_grid_U y y_grid_U."
        )

    return ncvar_names, dimensions, selectable_vars, var_dimensions


def _open_mfdataset_with_method(fnames, xarr_load_meth='nested', preprocess=None,
                              check_series=False, inspect_only=False):
    """
    Open files with xarray.open_mfdataset using the chosen combine method.

    'nested' concatenates the files in the order given (sorted filenames)
    along the time dimension, and skips coordinate/metadata comparison
    (data_vars/coords='minimal', compat='override'), which is much faster
    for many large files. It falls back to 'by_coords' (with a message) if no
    time dimension is found or the resulting time axis is not increasing.
    'by_coords' orders the files by their coordinates: slower but robust.
    A preprocess function can select records lazily. check_series prevents
    by_coords from silently dropping duplicate samples. inspect_only returns
    the unsorted concatenation so input-mode discovery can inspect and reuse it.
    """
    import xarray
    if xarr_load_meth not in ('nested', 'by_coords'):
        raise ValueError("xarr_load_meth must be 'nested' or 'by_coords', not %r" % (xarr_load_meth,))

    if xarr_load_meth == 'nested':
        try:
            with xarray.open_dataset(fnames[0]) as first:
                tdim = next((d for d in ('time_counter', 'time', 't') if d in first.dims), None)
        except (OSError, ValueError):
            tdim = None  # by_coords below reports any genuine file problem
        if tdim is None:
            print("xarr_load_meth='nested': no time dimension found, using 'by_coords'")
        else:
            ds = xarray.open_mfdataset(
                fnames, combine='nested', concat_dim=tdim, parallel=True,
                data_vars='minimal', coords='minimal', compat='override',
                preprocess=preprocess,
                drop_variables=_DROP_TIME_VARS)
            tvals = ds[tdim].values if tdim in ds.coords else None
            if inspect_only or tvals is None or len(tvals) < 2 or bool(np.all(tvals[1:] > tvals[:-1])):
                return ds
            ds.close()
            if check_series and len(np.unique(tvals)) != len(tvals):
                raise ValueError('Series contains duplicate valid times. Choose '
                                 '--input_mode first-record, first-day, record-leads or filename-leads '
                                 'for overlapping inputs. Records will not be silently deduplicated.')
            print("xarr_load_meth='nested': time axis not increasing (file order?), "
                  "falling back to 'by_coords'")

    if check_series:
        # Check the concatenated samples before by_coords can discard overlaps.
        with xarray.open_dataset(fnames[0]) as first:
            dimension = next((name for name in ('time_counter', 'time', 't')
                              if name in first.dims), None)
        expected_count = None
        if dimension is not None:
            with xarray.open_mfdataset(
                    fnames, combine='nested', concat_dim=dimension, parallel=True,
                    preprocess=preprocess, data_vars='minimal', coords='minimal',
                    compat='override', drop_variables=_DROP_TIME_VARS) as probe:
                if dimension not in probe.coords:
                    raise ValueError('Series time dimension has no coordinate; check --define_time.')
                values = probe[dimension].values
                if len(np.unique(values)) != len(values):
                    raise ValueError('Series contains duplicate valid times; choose a run-file input mode.')
                expected_count = len(values)
    result = xarray.open_mfdataset(fnames, combine='by_coords', parallel=True,
                                  preprocess=preprocess, drop_variables=_DROP_TIME_VARS)
    if check_series and expected_count is not None:
        values = result[dimension].values
        if len(values) != expected_count or not np.all(values[1:] > values[:-1]):
            result.close()
            raise ValueError('Combining series would lose records or retain overlapping times; '
                             'choose an explicit run-file input mode.')
    return result


# NEMO time_centered (and its bounds) are not used; the viewer uses time_counter.
# Dropping them avoids concat errors when files don't all contain them.
_DROP_TIME_VARS = ['time_centered', 'time_centered_bounds']


def connect_to_files_with_xarray(Dataset_lst,fname_dict,xarr_dict,nldi,ldi_ind_mat, ld_lab_mat,ld_nctvar,
        force_dim_d = None,
        xarr_rename_master_dict=None,
        gr_1st = 'T',
        do_addtimedim = None,
        do_all_WW3 = False,
        define_time_dict = None,
        tide_harm_d = None,
        xarr_load_meth = 'nested',
        input_options = None):
    """
    Open the input files with xarray and catalogue their variables, dimensions and times.

    For every dataset and grid in fname_dict the files are opened (appended to
    xarr_dict), the dimension names and variables are identified, and the
    dictionaries describing them are built. WAVEWATCH III files are handled
    separately. Variable names can be renamed, dimensions forced, and times
    defined by the user.

    Parameters
    ----------
    Dataset_lst : list of str
        Dataset names.
    fname_dict : dict
        File names, fname_dict['Dataset N'][grid] (see process_argparse_fname_dict).
    xarr_dict : dict
        Empty xarray lists, xarr_dict['Dataset N'][grid] (see create_xarr_dict);
        filled in place.
    nldi, ldi_ind_mat, ld_lab_mat, ld_nctvar
        Options for loading the files in a given way (index/label of the
        variables and the time variable to use). When nldi is nonzero and
        non-increment grids are loaded, index and label lists must both be
        provided, nonempty and of equal length.
    force_dim_d : dict, optional
        Forced dimension names (see process_argparse_forced_dim).
    xarr_rename_master_dict : dict, optional
        Variable renaming applied to every loaded lead time
        (see process_argparse_rename_var).
    gr_1st : str
        Grid of the first dataset, default 'T'.
    do_addtimedim : bool, optional
        Add a time dimension to files lacking one.
    do_all_WW3 : bool
        If True, include all WW3 variables rather than a standard subset.
    define_time_dict : dict, optional
        User defined times (see process_argparse_define_time).
    tide_harm_d : dict, optional
        Tidal harmonic options (see process_argparse_tide_harm_dict).

    xarr_load_meth : str
        How xarray combines the files when a single lead time is loaded:
        'nested' (default, fast) concatenates the files in sorted filename
        order along the time dimension, without comparing coordinates;
        'by_coords' (slower, robust) sorts the files by their coordinate
        values. Use 'by_coords' if file names do not sort chronologically.
    input_options : dict, optional
        Explicit native input interpretation from prepare_input_mode. Existing
        --ld_lst loading is retained when this is None.

    Returns
    -------
    var_d : dict
        Variable names per dataset number and grid.
    var_dim : dict
        {variable: number of dimensions}.
    var_grid : dict
        var_grid['Dataset N'][variable] = list of grids containing it.
    ncvar_d, ncdim_d : dict
        netCDF variable names and dimension names per dataset and grid.
    time_d : dict
        Time information per dataset and grid.

    Raises
    ------
    ValueError
        Lead-time index or label lists are missing, empty or unequal in length
        when selection is required, or explicitly forced dimensions yield no
        matching variables for the selected dataset and grid.

    Example
    -------
    >>> var_d, var_dim, var_grid, ncvar_d, ncdim_d, time_d = connect_to_files_with_xarray(
    ...     Dataset_lst, fname_dict, xarr_dict, nldi, ldi_ind_mat, ld_lab_mat, ld_nctvar,
    ...     force_dim_d=force_dim_d, xarr_rename_master_dict=xarr_rename_master_dict,
    ...     gr_1st=gr_1st, define_time_dict=define_time_dict, tide_harm_d=tide_harm_d)
    """
    if nldi != 0 and any(
        grid not in ('I', 'In', 'Ic')
        for dataset_name in Dataset_lst
        for grid in xarr_dict[dataset_name]
    ):
        if ldi_ind_mat is None or ld_lab_mat is None:
            raise ValueError(
                "Lead-time index and label lists must both be provided when selecting lead times."
            )
        if len(ldi_ind_mat) != len(ld_lab_mat):
            raise ValueError("Lead-time index and label lists must have the same length.")
        if len(ldi_ind_mat) == 0:
            raise ValueError("Lead-time index and label lists must not be empty.")

    # connect to files with xarray, and create dictionaries with vars, dims, grids, time etc. 

    do_addtimedim = True

    # NB xarr_dict is not passed back.
    
    import xarray

    #from dask.distributed import Client
    #client = Client(n_workers=20, threads_per_worker=2, memory_limit='7.5GB')

    var_d = {}
    var_d['d'] = []
    var_dim = {}
    var_grid = {}
    ncvar_d = {}
    ncdim_d = {}
    time_d = {}
    init_timer = []
    # open file list with xarray
    #xarr_dict = {}

    
    init_timer.append((datetime.now(),'xarray open_mfdataset connecting'))
    print ('xarray open_mfdataset connecting',datetime.now())

    for tmp_datstr in Dataset_lst: # xarr_dict.keys():
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        
        var_d[th_d_ind] = {}
        var_d[th_d_ind]['mat'] = np.array([])
        var_grid[tmp_datstr] = {}
        ncvar_d[tmp_datstr] = {}
        ncdim_d[tmp_datstr] = {}
        time_d[tmp_datstr] = {}
        #xarr_dict[tmp_datstr] = {}
        for tmpgrid in xarr_dict[tmp_datstr].keys():
            time_d[tmp_datstr][tmpgrid] = {}
            # Increments don't have multiple lead times like other grids.
            if tmpgrid not in  ['I','In','Ic']:
                prepared = None if input_options is None else input_options.get(
                    'opened_datasets', {}).get((tmp_datstr, tmpgrid))
                if prepared is not None:
                    xarr_dict[tmp_datstr][tmpgrid].append(prepared)
                elif (input_options is not None and input_options['mode'] != 'series'
                      and tmpgrid in input_options['file_groups'].get(tmp_datstr, {})):
                    from functools import partial
                    from NEMO_nc_slevel_viewer_lib_input_modes import select_input_records

                    for lead_index, files in enumerate(input_options['file_groups'][tmp_datstr][tmpgrid]):
                        label = input_options['labels'][lead_index] if input_options['labels'] else input_options['mode']
                        print('%s Opening %s/%s, lead %s h: %i files...'
                              % (datetime.now(), tmp_datstr, tmpgrid, label, len(files)),
                              flush=True)
                        select_records = partial(
                            select_input_records, mode=input_options['mode'],
                            lead_index=lead_index, time_variable=ld_nctvar,
                        )
                        xarr_dict[tmp_datstr][tmpgrid].append(
                            _open_mfdataset_with_method(
                                files, xarr_load_meth, preprocess=select_records, check_series=True))
                elif (tmpgrid == 'WW3' and input_options is not None
                      and input_options['mode'] in ('first-lead', 'filename-leads')):
                    # One WW3 dataset per lead selected for the native grids.
                    for lead_label in input_options['labels']:
                        xarr_dict[tmp_datstr][tmpgrid].append(
                            _open_ww3_mfdataset(fname_dict[tmp_datstr][tmpgrid], lead_time_label=lead_label))
                elif (nldi == 0) : # If only loading one lead time:
                    if tmpgrid == 'WW3':
                        xarr_dict[tmp_datstr][tmpgrid].append(
                            _open_ww3_mfdataset(fname_dict[tmp_datstr][tmpgrid])
                        )
                    else:
                        xarr_dict[tmp_datstr][tmpgrid].append(
                            _open_mfdataset_with_method(
                                fname_dict[tmp_datstr][tmpgrid], xarr_load_meth,
                                check_series=input_options is not None))

                else: # if loading different lead times. 
                    for li,(ldi,ldilab) in enumerate(zip(ldi_ind_mat, ld_lab_mat)): 
                        if tmpgrid == 'WW3':
                            xarr_dict[tmp_datstr][tmpgrid].append(
                                _open_ww3_mfdataset(
                                    fname_dict[tmp_datstr][tmpgrid],
                                    lead_time_label=ldilab,
                                )
                            )
                        else:
                            xarr_dict[tmp_datstr][tmpgrid].append(
                                xarray.open_mfdataset(fname_dict[tmp_datstr][tmpgrid], 
                                combine='by_coords',parallel = True, preprocess=lambda ds: ds[{ld_nctvar:slice(ldi,ldi+1)}]))   

            else:
                curr_define_time_dict = None
                if define_time_dict is not None:
                    curr_define_time_dict = define_time_dict.get(
                        'Dataset 1', {}
                    ).get(gr_1st)
                (
                    tmp_xarr_data,
                    inc_T_time_datetime,
                    inc_T_time_datetime_since_1970,
                ) = _open_increment_mfdataset(
                    fname_dict[tmp_datstr][tmpgrid],
                    fname_dict['Dataset 1'][gr_1st][0],
                    curr_define_time_dict,
                )

                time_d[tmp_datstr][tmpgrid]['datetime'] = np.array(inc_T_time_datetime)
                time_d[tmp_datstr][tmpgrid]['datetime_since_1970'] = np.array(inc_T_time_datetime_since_1970)
                
                xarr_dict[tmp_datstr][tmpgrid].append(tmp_xarr_data)

            if do_addtimedim:
                for tmpldi in range(len(xarr_dict[tmp_datstr][tmpgrid])):
                    # You could be comparing a file with a time dimension with one that doesn't have one,
                    # so check if this dataset has a time dimension - don't add if already there
                    poss_tdims = ['time_counter','time','t']
                    tmp_addtimedim = True
                    for ss in xarr_dict[tmp_datstr][tmpgrid][tmpldi].sizes:
                        if ss.lower() in poss_tdims:
                            tmp_addtimedim = False
                    if tmp_addtimedim:
                        xarr_dict[tmp_datstr][tmpgrid][tmpldi] = xarr_dict[tmp_datstr][tmpgrid][tmpldi].expand_dims(dim={"time_counter": 1})
                        xarr_dict[tmp_datstr][tmpgrid][tmpldi]["time_counter"]=(['time_counter'],  [0.])
                        xarr_dict[tmp_datstr][tmpgrid][tmpldi]["time_counter"].attrs = {'standard_name':"time",'long_name':"Time axis",'calendar':"gregorian",'units':"seconds since  2025-01-01 00:00:00",'time_origin':" 2025-01-01 00:00:00"}

            # When comparing files/models, only variables that are common to both Datasets are shown. 
            # If comparing models with different names for the same variables, they won't be shown, 
            # as temperature and votemper will be considered different.
            #
            # We can use xarray to rename the variables as they are loaded to overcome this, using a rename_dictionary.
            # i.e. rename any variables called tmperature or temp to votemper etc.
            # to do this, we use the following command line arguments:
            # --rename_var votemper temperature temp --rename_var vosaline salinity sal 
            # where each variable has its own instance, and the first entry is what it will be renamed too, 
            # and the remaining entries are renamed. 

            if xarr_rename_master_dict is not None:
                for tmpldi, dataset in enumerate(xarr_dict[tmp_datstr][tmpgrid]):
                    xarr_rename_dict = {
                        name: xarr_rename_master_dict[name]
                        for name in dataset.variables
                        if name in xarr_rename_master_dict
                    }
                    if xarr_rename_dict:
                        xarr_dict[tmp_datstr][tmpgrid][tmpldi] = dataset.rename(
                            xarr_rename_dict
                        )

            
            init_timer.append((datetime.now(),'xarray open_mfdataset %s %s connected'%(tmp_datstr,tmpgrid)))
            print ('xarray open_mfdataset %s %s, Loaded'%(tmp_datstr,tmpgrid),datetime.now())
            (
                ncvar_d[tmp_datstr][tmpgrid],
                ncdim_d[tmp_datstr][tmpgrid],
                var_d[th_d_ind][tmpgrid],
                tmp_var_dim,
            ) = _catalogue_grid(
                xarr_dict[tmp_datstr][tmpgrid][0],
                tmp_datstr,
                tmpgrid,
                force_dim_d=force_dim_d,
                do_all_WW3=do_all_WW3,
                tide_harm_d=tide_harm_d,
            )
            var_dim.update(tmp_var_dim)
            var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'] , var_d[th_d_ind][tmpgrid])
    
    
    #pdb.set_trace()
    '''
    for ss in var_d[1]:
        for tmpgrid in var_d[1].keys():
            for ss in var_d[1][tmpgrid]: var_grid['Dataset 1'][ss] = tmpgrid
    '''
    for tmp_datstr in Dataset_lst: # xarr_dict.keys():
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        
        #for ss in var_d[th_d_ind]:  #['mat', 'T', 'U', 'V']  or ['mat', 'T', 'T_bt_1', 'U_bt_1', 'V_bt_1']
        #pdb.set_trace()
        for tmpgrid in var_d[th_d_ind].keys():
            for ss in var_d[th_d_ind][tmpgrid]: 

                #var_grid[tmp_datstr][ss] = tmpgrid


                if tmpgrid == 'mat': continue
                if ss in var_grid[tmp_datstr].keys():
                    var_grid[tmp_datstr][ss].append(tmpgrid)
                else:    
                    var_grid[tmp_datstr][ss] = [tmpgrid]

    
    #pdb.set_trace()

        
    #pdb.set_trace()
    return var_d,var_dim,var_grid,ncvar_d,ncdim_d,time_d


def remove_extra_end_file_dict(fname_dict):
    """
    Make every dataset have the same number of files per grid, by dropping extra files at the end.

    If the numbers differ, a message is printed and the debugger is entered
    (press c to continue).

    Parameters
    ----------
    fname_dict : dict
        fname_dict['Dataset N'][grid] = list of file names.

    Returns
    -------
    dict
        The same dictionary, with file lists cut to the shortest length.

    Example
    -------
    >>> fname_dict = remove_extra_end_file_dict(fname_dict)
    """
    # For a given grid, if some datasets have more files than others, 
    # remove the additional end files from the longer dataset.
    # Often the operational system has only run AMM7 before AMM15, 
    # so there are more amm7 files avaialble. this causes issues.

    for tmpgrid in fname_dict['Dataset 1'].keys():
        nfliles_per_grid_lst = []
        for tmp_datstr in fname_dict.keys():
            nfliles_per_grid_lst.append(len(fname_dict[tmp_datstr][tmpgrid]))
        nfliles_per_grid_mat = np.array(nfliles_per_grid_lst)

        #if nfliles_per_grid_mat.ptp()>0:
        if np.ptp(nfliles_per_grid_mat)>0:
            print('\n\nDiffering number of files between dataset, for grid %s.\nRemoving extra end files.\n\nPress c to continue'%tmpgrid)
            pdb.set_trace()
            first_nfiles = nfliles_per_grid_mat.min()
            for tmp_datstr in fname_dict.keys():
                fname_dict[tmp_datstr][tmpgrid] = fname_dict[tmp_datstr][tmpgrid][:first_nfiles]


    return fname_dict


def trim_file_dict(fname_dict,thd):
    """
    Thin the file lists for each dataset, using the file start, stop and step in thd.

    Parameters
    ----------
    fname_dict : dict
        fname_dict['Dataset N'][grid] = list of file names.
    thd : dict
        Thinning options (see create_empty_thd); uses 'f0', 'f1' and 'df' for each
        dataset number.

    Returns
    -------
    dict
        fname_dict with each list sliced as [f0:f1:df].

    Example
    -------
    >>> fname_dict = trim_file_dict(fname_dict, thd)
    """
    #pdb.set_trace()
    for tmp_datstr in fname_dict.keys():
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        for tmpgrid in fname_dict[tmp_datstr].keys():
            #pdb.set_trace()
            fname_dict[tmp_datstr][tmpgrid] = fname_dict[tmp_datstr][tmpgrid][  thd[th_d_ind]['f0']:thd[th_d_ind]['f1']:thd[th_d_ind]['df']]
    return fname_dict


def create_col_lst(nDataset,tmpdataset_oper_lst):
    """
    Create the colours and line styles used to plot each dataset, and each dataset difference.

    More colours are added from the matplotlib CSS4 and XKCD colour lists if there
    are more datasets than the default colours.

    Parameters
    ----------
    nDataset : int
        Number of datasets.
    tmpdataset_oper_lst : list
        Difference methods in use (e.g. dataset_diff_oper_dict['oper_lst']); only its length is used.

    Returns
    -------
    Dataset_col : list
        Colour for each dataset.
    Dataset_col_diff : list
        Colours for the differences between datasets.
    linestyle_str : list
        Matplotlib line styles.

    Example
    -------
    >>> Dataset_col, Dataset_col_diff, linestyle_str = create_col_lst(nDataset, dataset_diff_oper_dict['oper_lst'])
    """
    #create a set of lists of standard colours, colours for differences, and linestyles.
    

    #number of differenceing methods
    ndiffmeth = len(tmpdataset_oper_lst)
    Dataset_col = ['r','b','g','c','m','y']
    Dataset_col_diff = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:gray', 'tab:olive', 'tab:cyan']
    #https://matplotlib.org/3.3.3/gallery/lines_bars_and_markers/linestyles.html
    linestyle_str = [ 'solid', 'dotted','dashed','dashdot','loosely dotted',  (0, (1, 10)), (0, (5, 10)),   (0, (5, 1)), (0, (3, 10, 1, 10)) , (0, (3, 1, 1, 1)) , (0, (3, 5, 1, 5, 1, 5))  ,(0, (3, 10, 1, 10, 1, 10))  , (0, (3, 1, 1, 1, 1, 1))  ]
    
    # if need more 
    if nDataset>len(Dataset_col):
        import matplotlib.colors as mcolors
        CSS4_COLORS = np.array([ss for ss in mcolors.CSS4_COLORS.keys()])
        
        for ii in range(nDataset-len(Dataset_col)):Dataset_col.append(CSS4_COLORS[ii])

    if ((nDataset**2)*ndiffmeth)>len(Dataset_col):
        import matplotlib.colors as mcolors
        XKCD_COLORS = np.array([ss for ss in mcolors.XKCD_COLORS.keys()])
        for ii in range(((nDataset**2)*ndiffmeth)-len(Dataset_col_diff)):Dataset_col_diff.append(XKCD_COLORS[ii])
    #print (nDataset,len(Dataset_col),len(Dataset_col_diff),len(linestyle_str))
    return Dataset_col,Dataset_col_diff,linestyle_str


def create_xarr_dict(fname_dict):
    """
    Create an empty dictionary matching fname_dict, to be filled with xarray datasets.

    Parameters
    ----------
    fname_dict : dict
        fname_dict['Dataset N'][grid] = list of file names.

    Returns
    -------
    dict
        xarr_dict['Dataset N'][grid] = [] (filled by connect_to_files_with_xarray).

    Example
    -------
    >>> xarr_dict = create_xarr_dict(fname_dict)
    """
    #create an empty dictionary with correct datasets and grids

   
    xarr_dict = {}
    for tmp_datstr in fname_dict.keys():
        xarr_dict[tmp_datstr] = {}
        for tmpgrid in fname_dict[tmp_datstr].keys():
            xarr_dict[tmp_datstr][tmpgrid] = []

    return xarr_dict


def create_Dataset_lst(fname_dict):
    """
    Return the list of dataset names and how many there are.

    Parameters
    ----------
    fname_dict : dict
        fname_dict['Dataset N'][grid] = list of file names.

    Returns
    -------
    Dataset_lst : list of str
        e.g. ['Dataset 1', 'Dataset 2'].
    nDataset : int
        Number of datasets.

    Example
    -------
    >>> Dataset_lst, nDataset = create_Dataset_lst(fname_dict)
    """


    Dataset_lst = []

    for tmp_datstr in fname_dict.keys():
        Dataset_lst.append(tmp_datstr)
    nDataset = len(Dataset_lst)


    return Dataset_lst,nDataset


def load_grid_dict(Dataset_lst, rootgrp_gdept_dict, thd, nce1t,nce2t,nce3t,configd, config_fnames_dict, cutout_d, do_mask_dict):
    """
    Load the grid metrics (e1t, e2t, e3t, gdept and optionally tmask) for each dataset from its mesh file.

    The fields are thinned according to thd, or cut out according to cutout_d.

    Parameters
    ----------
    Dataset_lst : list of str
        Dataset names.
    rootgrp_gdept_dict : dict
        Open mesh files per dataset (see create_rootgrp_gdept_dict).
    thd : dict
        Thinning options (see create_empty_thd).
    nce1t, nce2t, nce3t : str
        Variable names of the grid scale factors (see create_gdept_ncvarnames).
    configd : dict
        Configuration per dataset number.
    config_fnames_dict : dict
        Configuration file settings (see create_config_fnames_dict); gives the depth variable name.
    cutout_d : dict
        Cut-out options per dataset number ('do_cutout', 'cutxind', 'cutyind').
    do_mask_dict : dict
        {dataset: bool}, whether to also load tmask.

    Returns
    -------
    grid_dict : dict
        grid_dict['Dataset N'] with keys 'e1t', 'e2t', 'e3t', 'gdept' and 'tmask'.
    nz : int
        Number of depth levels.

    Example
    -------
    >>> grid_dict, nz = load_grid_dict(Dataset_lst, rootgrp_gdept_dict, thd, nce1t, nce2t, nce3t,
    ...                                configd, config_fnames_dict, cutout_d, do_mask_dict)
    """
    grid_dict = {}
    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])

        do_mask = do_mask_dict[tmp_datstr]


        cutxind,cutyind,cutout_data = cutout_d[th_d_ind]['cutxind'],cutout_d[th_d_ind]['cutyind'],cutout_d[th_d_ind]['do_cutout']

        grid_dict[tmp_datstr] = {}
        if cutout_data:
            #pdb.set_trace()
            grid_dict[tmp_datstr]['e1t'] = rootgrp_gdept_dict[tmp_datstr].variables[nce1t][0,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
            grid_dict[tmp_datstr]['e2t'] = rootgrp_gdept_dict[tmp_datstr].variables[nce2t][0,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
            grid_dict[tmp_datstr]['e3t'] = rootgrp_gdept_dict[tmp_datstr].variables[nce3t][0,:,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]][:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
            tmp_configd = configd[th_d_ind]
            if tmp_configd is None:tmp_configd = configd[1]
            grid_dict[tmp_datstr]['gdept'] = rootgrp_gdept_dict[tmp_datstr].variables[config_fnames_dict[tmp_configd]['ncgdept']][0,:,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]][:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
            if do_mask:
                grid_dict[tmp_datstr]['tmask'] = rootgrp_gdept_dict[tmp_datstr].variables['tmask'][0,:,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]][:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
                
        else:
            grid_dict[tmp_datstr]['e1t'] = rootgrp_gdept_dict[tmp_datstr].variables[nce1t][0,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
            grid_dict[tmp_datstr]['e2t'] = rootgrp_gdept_dict[tmp_datstr].variables[nce2t][0,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
            grid_dict[tmp_datstr]['e3t'] = rootgrp_gdept_dict[tmp_datstr].variables[nce3t][0,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
            tmp_configd = configd[th_d_ind]
            if tmp_configd is None:tmp_configd = configd[1]
            grid_dict[tmp_datstr]['gdept'] = rootgrp_gdept_dict[tmp_datstr].variables[config_fnames_dict[tmp_configd]['ncgdept']][0,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
            if do_mask:
                grid_dict[tmp_datstr]['tmask'] = rootgrp_gdept_dict[tmp_datstr].variables['tmask'][0,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
            
    nz = grid_dict[Dataset_lst[0]]['gdept'].shape[0]



    return grid_dict,nz


def create_config_fnames_dict(configd,Dataset_lst,script_dir):
    """
    Read the configuration file for each dataset's configuration (e.g. AMM15, ORCA025).

    Reads script_dir + 'NEMO_nc_slevel_viewer_config_<CONFIG>.csv', whose rows are
    key,value pairs (e.g. 'mesh_file', plus optional variable names such as 'ncgdept').

    Parameters
    ----------
    configd : dict
        Configuration per dataset number (see process_argparse_configd).
    Dataset_lst : list of str
        Dataset names.
    script_dir : str
        Directory (with trailing '/') containing the config csv files.

    Returns
    -------
    dict
        config_fnames_dict[configuration][key] = value.

    Example
    -------
    >>> config_fnames_dict = create_config_fnames_dict(configd, Dataset_lst, script_dir)
    """
    
    # create a dictionary with all the config info in it

    config_fnames_dict = {}
    #config_fnames_dict[configd[1]] = {}

    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        config_fnames_dict[configd[th_d_ind]] = {}
        config_csv_fname = script_dir + 'NEMO_nc_slevel_viewer_config_%s.csv'%configd[th_d_ind].upper()
        with open(config_csv_fname, mode='r') as infile:           
            reader = csv.reader(infile)
            #pdb.set_trace()
            for rows in reader :config_fnames_dict[configd[th_d_ind]][rows[0]] = rows[1]


    return config_fnames_dict


def create_rootgrp_gdept_dict(config_fnames_dict,Dataset_lst,configd,use_xarray_gdept = False):
    """
    Open the mesh (grid) file for each dataset.

    Parameters
    ----------
    config_fnames_dict : dict
        Configuration settings; must contain 'mesh_file' (see create_config_fnames_dict).
    Dataset_lst : list of str
        Dataset names.
    configd : dict
        Configuration per dataset number.
    use_xarray_gdept : bool
        Open with xarray rather than netCDF4.

    Returns
    -------
    dict
        {dataset name: open netCDF4.Dataset (or xarray.Dataset)}.

    Example
    -------
    >>> rootgrp_gdept_dict = create_rootgrp_gdept_dict(config_fnames_dict, Dataset_lst, configd)
    """
    # create dictionary with mesh files handles

    #rootgrp_gdept = None
    rootgrp_gdept_dict = {}

    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        if use_xarray_gdept:
            rootgrp_gdept_dict[tmp_datstr] = xarray.open_dataset(config_fnames_dict[configd[th_d_ind]]['mesh_file'])
        else:
            rootgrp_gdept_dict[tmp_datstr] = Dataset(config_fnames_dict[configd[th_d_ind]]['mesh_file'], 'r', format='NETCDF4')


    return rootgrp_gdept_dict


def create_gdept_ncvarnames(config_fnames_dict,configd):
    """
    Return the names of the mesh file variables for depth, scale factors and coordinates.

    Defaults are gdept_0, e1t, e2t, e3t_0, glamt and gphit, which can be
    overridden by the configuration file of the first dataset.

    Parameters
    ----------
    config_fnames_dict : dict
        Configuration settings (see create_config_fnames_dict).
    configd : dict
        Configuration per dataset number; dataset 1 is used.

    Returns
    -------
    ncgdept, nce1t, nce2t, nce3t, ncglamt, ncgphit : str
        Variable names.

    Example
    -------
    >>> ncgdept, nce1t, nce2t, nce3t, ncglamt, ncgphit = create_gdept_ncvarnames(config_fnames_dict, configd)
    """
    #set ncvariable names for mesh files from info in config file, via config_fnames_dict
    ncgdept = 'gdept_0'
    nce1t = 'e1t'
    nce2t = 'e2t'
    nce3t = 'e3t_0'
    ncglamt = 'glamt'
    ncgphit = 'gphit'

    if 'ncgdept' in config_fnames_dict[configd[1]].keys():ncgdept = config_fnames_dict[configd[1]]['ncgdept']
    if 'nce1t' in config_fnames_dict[configd[1]].keys():nce1t = config_fnames_dict[configd[1]]['nce1t']
    if 'nce2t' in config_fnames_dict[configd[1]].keys():nce2t = config_fnames_dict[configd[1]]['nce2t']
    if 'nce3t' in config_fnames_dict[configd[1]].keys():nce3t = config_fnames_dict[configd[1]]['nce3t']
    if 'ncglamt' in config_fnames_dict[configd[1]].keys():ncglamt = config_fnames_dict[configd[1]]['ncglamt']
    if 'ncgphit' in config_fnames_dict[configd[1]].keys():ncgphit = config_fnames_dict[configd[1]]['ncgphit']

    return ncgdept,nce1t,nce2t,nce3t,ncglamt,ncgphit


def create_ncvar_lon_lat_time_dict(ncvar_d,gr_1st = None,check_var_name_present = True):
    """
    Identify the longitude, latitude and time variable names used in each dataset and grid.

    Names are matched (ignoring case) against common choices, e.g. nav_lon, lon,
    longitude, TLON; nav_lat, lat, latitude, TLAT; time_counter, time, t, time_instant.

    Parameters
    ----------
    ncvar_d : dict
        netCDF variable names per dataset and grid (from connect_to_files_with_xarray).
    gr_1st : str, optional
        Grid of the first dataset.
    check_var_name_present : bool
        Check that the names were found.

    Returns
    -------
    nav_lon_varname_dict, nav_lat_varname_dict : dict
        Longitude / latitude variable name per dataset.
    time_varname_dict : dict
        time_varname_dict['Dataset N'][grid] = time variable name.
    nav_lon_var_mat, nav_lat_var_mat, time_varname_mat : list of str
        The candidate names that were searched.

    Example
    -------
    >>> (nav_lon_varname_dict, nav_lat_varname_dict, time_varname_dict, nav_lon_var_mat,
    ...  nav_lat_var_mat, time_varname_mat) = create_ncvar_lon_lat_time_dict(
    ...     ncvar_d, gr_1st=gr_1st, check_var_name_present=check_var_name_present)
    """

    #do_addtimedim = True

    nav_lon_var_mat = ['nav_lon'.upper(),'lon'.upper(),'longitude'.upper(),'TLON'.upper(),'nav_lon_grid_T'.upper(),'nav_lon_grid_U'.upper(),'nav_lon_grid_V'.upper()]
    nav_lat_var_mat = ['nav_lat'.upper(),'lat'.upper(),'latitude'.upper(),'TLAT'.upper(),'nav_lat_grid_T'.upper(),'nav_lat_grid_U'.upper(),'nav_lat_grid_V'.upper()]
    time_varname_mat = ['time_counter'.upper(),'time'.upper(),'t'.upper(),'time_instant'.upper()]
        # match def resample_xarray() to time_varname_mat, until generalised. 

    nav_lon_varname,nav_lat_varname,time_varname = None, None, None
    # check name of lon and lat ncvar in data.
    # cycle through variables and if it is a possibn le varibable name, use it

    nav_lon_varname_dict = {}
    nav_lat_varname_dict = {}
    time_varname_dict = {}
    

    for tmp_datstr in ncvar_d.keys():#Dataset_lst:              
        #nav_lon_varname_dict[tmp_datstr] = {}            
        #nav_lat_varname_dict[tmp_datstr] = {}            
        time_varname_dict[tmp_datstr] = {}


        nav_lon_varname_dict[tmp_datstr] = None
        nav_lat_varname_dict[tmp_datstr] = None
 
        for tmpgrid in ncvar_d[tmp_datstr].keys():   
            #pdb.set_trace()
            #for ncvar in ncvar_d[tmp_datstr]['T']: 
            for ncvar in ncvar_d[tmp_datstr][tmpgrid]: 
                if ncvar.upper() in nav_lon_var_mat: nav_lon_varname = ncvar
                if ncvar.upper() in nav_lat_var_mat: nav_lat_varname = ncvar
                if ncvar.upper() in time_varname_mat: time_varname = ncvar

            
            #if nav_lon_varname not in ncvar_d['Dataset 1']['T']:
            #    pdb.set_trace()

            #nav_lon_varname_dict[tmp_datstr][tmpgrid] = nav_lon_varname
            #nav_lat_varname_dict[tmp_datstr][tmpgrid] = nav_lat_varname
            time_varname_dict[tmp_datstr][tmpgrid] = time_varname
            #if tmpgrid in ['T','T_1']:

            '''
            if tmpgrid == gr_1st:
                nav_lon_varname_dict[tmp_datstr] = nav_lon_varname
                nav_lat_varname_dict[tmp_datstr] = nav_lat_varname
            '''

            update_lon_lat = False
            if gr_1st is None:
                if tmpgrid in ['T','T_1']:
                    update_lon_lat = True
                    #nav_lon_varname_dict[tmp_datstr] = nav_lon_varname
                    #nav_lat_varname_dict[tmp_datstr] = nav_lat_varname
            else:
                if tmpgrid == gr_1st:
                    update_lon_lat = True
                    #nav_lon_varname_dict[tmp_datstr] = nav_lon_varname
                    #nav_lat_varname_dict[tmp_datstr] = nav_lat_varname

            # if LBC is the first config,  
            #if (update_lon_lat == False)&(nav_lon_varname_dict[tmp_datstr] is None):
            #    update_lon_lat = False


            if update_lon_lat == True:
                nav_lon_varname_dict[tmp_datstr] = nav_lon_varname
                nav_lat_varname_dict[tmp_datstr] = nav_lat_varname


            if check_var_name_present:
                if nav_lon_varname is None:
                    print('\ncreate_ncvar_lon_lat_time_dict: nav_lon_varname is None,%s,%s\n\n'%(tmp_datstr,tmpgrid))
                    pdb.set_trace()
                if nav_lat_varname is None:
                    print('\ncreate_ncvar_lon_lat_time_dict: nav_lat_varname is None,%s,%s\n\n'%(tmp_datstr,tmpgrid))
                    pdb.set_trace()
                #if  not do_addtimedim:
                if time_varname is None:
                    print('\ncreate_ncvar_lon_lat_time_dict: time_varname is None,%s,%s\n\n'%(tmp_datstr,tmpgrid))
                    pdb.set_trace()
    

    if check_var_name_present:
        if nav_lon_varname is None:
            print('\ncreate_ncvar_lon_lat_time_dict: nav_lon_varname is None\n\n')
            pdb.set_trace()
        if nav_lat_varname is None:
            print('\ncreate_ncvar_lon_lat_time_dict: nav_lat_varname is None\n\n')
            pdb.set_trace()
        #if  not do_addtimedim:
        if time_varname is None:
            print('\ncreate_ncvar_lon_lat_time_dict: time_varname is None\n\n')
            pdb.set_trace()
    
    #pdb.set_trace()

    #for tmp_datstr in ncvar_d.keys():#Dataset_lst:   
    #    if nav_lon_varname_dict[tmp_datstr] is None: pdb.set_trace()

    return nav_lon_varname_dict,nav_lat_varname_dict,time_varname_dict,nav_lon_var_mat,nav_lat_var_mat,time_varname_mat


def find_cutout_indices(data_lon, data_lat, mesh_lon, mesh_lat):
    """Find the mesh-grid rectangle corresponding to the input coordinates.

    Longitudes are compared circularly, so coordinates on either side of 0/360
    are handled together. Representative points from the input grid are
    matched to the mesh rather than using a geographic bounding box, which can
    include unrelated points on a curvilinear grid. For 2D inputs, sample matches
    propose contiguous crops of the input shape; all finite input coordinate
    pairs must match a unique crop, avoiding unrelated duplicate mesh points.
    Returned indices refer to
    the full mesh and use Python's end-exclusive slice convention.

    Parameters
    ----------
    data_lon, data_lat : array-like
        Input-file longitude and latitude coordinates. Each may be 1D or 2D.
    mesh_lon, mesh_lat : array-like
        Matching 2D longitude and latitude arrays from the configured mesh.

    Returns
    -------
    tuple
        ``(cutx0, cutx1, cuty0, cuty1)`` for slicing the mesh as
        ``mesh[cuty0:cuty1, cutx0:cutx1]``. An end index is ``None`` when the
        selection reaches that full-grid edge.

    Raises
    ------
    ValueError
        If coordinate dimensions are invalid, data coordinates are empty, or
        representative input coordinates cannot be matched to the mesh.
    """
    data_lon = np.ma.asarray(data_lon, dtype=float).filled(np.nan)
    data_lat = np.ma.asarray(data_lat, dtype=float).filled(np.nan)
    mesh_lon = np.ma.asarray(mesh_lon, dtype=float).filled(np.nan)
    mesh_lat = np.ma.asarray(mesh_lat, dtype=float).filled(np.nan)

    if data_lon.ndim not in (1, 2) or data_lat.ndim not in (1, 2):
        raise ValueError('Data longitude and latitude must be 1D or 2D coordinates')
    if data_lon.ndim != data_lat.ndim:
        raise ValueError('Data longitude and latitude must have matching dimensions')
    if data_lon.ndim == 2 and data_lon.shape != data_lat.shape:
        raise ValueError('2D data longitude and latitude coordinates must have matching shapes')
    if mesh_lon.ndim != 2 or mesh_lon.shape != mesh_lat.shape:
        raise ValueError('Mesh longitude and latitude must be matching 2D arrays')

    if data_lon.ndim == 2:
        # ORCA boundary files use repeated (0, 0) or (-1, -1) pairs for missing
        # coordinates without declaring a fill value. Single real pairs stay valid.
        for missing_value in (0, -1):
            missing_pairs = (data_lon == missing_value) & (data_lat == missing_value)
            missing_count = np.count_nonzero(missing_pairs)
            if missing_count > 1:
                print('Ignoring %i repeated (%i, %i) input coordinate pairs.'
                      % (missing_count, missing_value, missing_value), flush=True)
                data_lon = np.where(missing_pairs, np.nan, data_lon)
                data_lat = np.where(missing_pairs, np.nan, data_lat)

    finite_data_lon = data_lon[np.isfinite(data_lon)]
    finite_data_lat = data_lat[np.isfinite(data_lat)]
    if finite_data_lon.size == 0 or finite_data_lat.size == 0:
        raise ValueError('Data longitude and latitude contain no finite coordinates')

    # Compare longitudes around the data's circular mean to handle grids crossing 0/360.
    lon_radians = np.deg2rad(finite_data_lon)
    lon_centre = np.rad2deg(np.arctan2(np.sin(lon_radians).mean(),
                                      np.cos(lon_radians).mean()))
    data_lon_offset = (finite_data_lon - lon_centre + 180) % 360 - 180
    mesh_lon_offset = (mesh_lon - lon_centre + 180) % 360 - 180
    lon_min, lon_max = data_lon_offset.min(), data_lon_offset.max()
    lat_min, lat_max = finite_data_lat.min(), finite_data_lat.max()

    coordinate_tolerance = 1e-3
    valid_mesh = np.isfinite(mesh_lon_offset) & np.isfinite(mesh_lat)
    in_data_bounds = (
        valid_mesh
        & (mesh_lon_offset >= lon_min - coordinate_tolerance)
        & (mesh_lon_offset <= lon_max + coordinate_tolerance)
        & (mesh_lat >= lat_min - coordinate_tolerance)
        & (mesh_lat <= lat_max + coordinate_tolerance)
    )
    candidate_y, candidate_x = np.where(in_data_bounds)
    if candidate_x.size == 0:
        raise ValueError('No mesh coordinates fall within the data longitude/latitude bounds')

    if data_lon.ndim == 2:
        data_lon_2d_offset = (data_lon - lon_centre + 180) % 360 - 180
        sample_y = np.unique([0, data_lon.shape[0] // 2, data_lon.shape[0] - 1])
        sample_x = np.unique([0, data_lon.shape[1] // 2, data_lon.shape[1] - 1])
        sample_yy, sample_xx = np.meshgrid(sample_y, sample_x, indexing='ij')
        sample_lon = data_lon_2d_offset[sample_yy, sample_xx]
        sample_lat = data_lat[sample_yy, sample_xx]
        valid_samples = np.isfinite(sample_lon) & np.isfinite(sample_lat)
        sample_yy = sample_yy[valid_samples]
        sample_xx = sample_xx[valid_samples]
        if sample_yy.size == 0:
            finite_y, finite_x = np.where(np.isfinite(data_lon) & np.isfinite(data_lat))
            if finite_y.size == 0:
                raise ValueError('Data contain no finite longitude/latitude coordinate pairs')
            positions = np.unique(np.linspace(0, finite_y.size - 1, 9, dtype=int))
            sample_yy, sample_xx = finite_y[positions], finite_x[positions]
        sample_lon = data_lon_2d_offset[sample_yy, sample_xx]
        sample_lat = data_lat[sample_yy, sample_xx]
    else:
        sample_y = np.unique([0, data_lat.size // 2, data_lat.size - 1])
        sample_x = np.unique([0, data_lon.size // 2, data_lon.size - 1])
        data_lon_1d_offset = (data_lon - lon_centre + 180) % 360 - 180
        sample_lon, sample_lat = np.meshgrid(
            data_lon_1d_offset[sample_x], data_lat[sample_y]
        )

    valid_samples = np.isfinite(sample_lon) & np.isfinite(sample_lat)
    if not valid_samples.all():
        raise ValueError('Representative data longitude/latitude coordinates are not finite')

    lon_scale = max(abs(np.cos(np.deg2rad(finite_data_lat.mean()))), 1e-3)
    mesh_points = np.column_stack((
        mesh_lon_offset[candidate_y, candidate_x] * lon_scale,
        mesh_lat[candidate_y, candidate_x],
    ))
    data_points = np.column_stack((
        sample_lon.ravel() * lon_scale,
        sample_lat.ravel(),
    ))
    nearest_distance, nearest_index = cKDTree(mesh_points).query(data_points)
    if nearest_distance.max() > coordinate_tolerance:
        raise ValueError(
            'Representative input coordinates do not match the mesh closely enough '
            '(maximum distance %.6g degrees; tolerance %.6g)'
            % (nearest_distance.max(), coordinate_tolerance)
        )
    y_indices = candidate_y[nearest_index]
    x_indices = candidate_x[nearest_index]

    if data_lon.ndim == 2:
        # Duplicate coordinates (e.g. ORCA folds/halos) can send individual
        # samples to unrelated rows. A cutout must be one contiguous rectangle.
        ny, nx = data_lon.shape
        origins = set(zip(y_indices - sample_yy.ravel(),
                          x_indices - sample_xx.ravel()))
        valid_data = np.isfinite(data_lon) & np.isfinite(data_lat)
        matching_origins = []
        closest_crop = None
        for y0, x0 in sorted(origins):
            if y0 < 0 or x0 < 0 or y0 + ny > mesh_lon.shape[0] or x0 + nx > mesh_lon.shape[1]:
                continue
            crop_lon = mesh_lon[y0:y0 + ny, x0:x0 + nx]
            crop_lat = mesh_lat[y0:y0 + ny, x0:x0 + nx]
            lon_difference = (crop_lon - data_lon + 180) % 360 - 180
            distance = np.hypot(lon_difference * lon_scale, crop_lat - data_lat)
            mismatching = valid_data & ~(distance <= coordinate_tolerance)
            mismatch_count = int(np.count_nonzero(mismatching))
            if mismatch_count == 0:
                matching_origins.append((int(y0), int(x0)))
            elif closest_crop is None or mismatch_count < closest_crop[0]:
                bad_y, bad_x = np.argwhere(mismatching)[0]
                closest_crop = (
                    mismatch_count,
                    'Closest candidate starts at mesh (x=%i, y=%i): '
                    '%i/%i finite coordinate pairs mismatch (tolerance %g degrees). '
                    'First mismatch at input (x=%i, y=%i): '
                    'input lon/lat=(%.9g, %.9g), mesh lon/lat=(%.9g, %.9g).'
                    % (x0, y0, mismatch_count, np.count_nonzero(valid_data),
                       coordinate_tolerance, bad_x, bad_y,
                       data_lon[bad_y, bad_x], data_lat[bad_y, bad_x],
                       crop_lon[bad_y, bad_x], crop_lat[bad_y, bad_x])
                )
        if len(matching_origins) != 1:
            detail = ''
            if closest_crop is not None:
                detail = ' ' + closest_crop[1]
            elif not matching_origins:
                detail = ' All proposed origins are outside the mesh: %s.' % sorted(origins)
            raise ValueError(
                'Coordinate matching found %i matching contiguous mesh crops '
                'for input shape %s; cannot determine a unique cut-out.%s'
                % (len(matching_origins), data_lon.shape, detail)
            )
        cuty0, cutx0 = matching_origins[0]
        cutx1, cuty1 = cutx0 + nx, cuty0 + ny
    else:
        cutx0, cutx1 = int(x_indices.min()), int(x_indices.max()) + 1
        cuty0, cuty1 = int(y_indices.min()), int(y_indices.max()) + 1
    if cutx0 == 0 and cutx1 == mesh_lon.shape[1]:
        cutx1 = None
    if cuty0 == 0 and cuty1 == mesh_lon.shape[0]:
        cuty1 = None
    return cutx0, cutx1, cuty0, cuty1


def find_cutout_indices_from_netcdf(data_file, mesh_file, mesh_lon_name='glamt',
                                    mesh_lat_name='gphit', mesh_cache=None):
    """Read coordinates from two NetCDF files and find the corresponding cutout.

    The input file's first matching longitude/latitude variables are selected
    from ``nav_lon``/``lon``/``longitude``/``tlon`` and their latitude
    equivalents. For coordinate variables with more than two dimensions, the
    first index of each leading dimension is used. Only coordinate variables
    are read, but the mesh coordinate arrays may be large. For 2D source
    coordinates, representative points propose contiguous mesh crops, whose
    coordinates and dimensions are checked against the source grid.

    Parameters
    ----------
    data_file, mesh_file : str or path-like
        Input data file and the configured mesh file.
    mesh_lon_name, mesh_lat_name : str, optional
        Longitude and latitude variable names in the mesh (default ``glamt``
        and ``gphit``).
    mesh_cache : dict, optional
        Cache for the most recently read mesh coordinates, to avoid loading a
        shared mesh repeatedly when checking several datasets.

    Returns
    -------
    tuple
        ``(cutx0, cutx1, cuty0, cuty1)`` using full-grid,
        end-exclusive indices. ``cutx1`` or ``cuty1`` is ``None`` when the
        selection reaches that full-grid edge.

    Raises
    ------
    ValueError
        If coordinate variables are missing/invalid, source points cannot be
        matched to the mesh, or the resulting crop dimensions do not match the
        source coordinate grid.
    """
    lon_candidates = ('nav_lon', 'lon', 'longitude', 'tlon')
    lat_candidates = ('nav_lat', 'lat', 'latitude', 'tlat')

    def read_coordinate(nc_file, var_name, label):
        if var_name not in nc_file.variables:
            raise ValueError('Coordinate variable %r is missing from %s' % (var_name, label))
        variable = nc_file.variables[var_name]
        if variable.ndim > 2:
            selection = (0,) * (variable.ndim - 2) + (slice(None), slice(None))
        else:
            selection = (slice(None),) * variable.ndim
        coordinate = np.ma.asarray(variable[selection], dtype=float)
        if coordinate.ndim not in (1, 2):
            raise ValueError(
                'Coordinate variable %r in %s must have 1D/2D values, got shape %s'
                % (var_name, label, coordinate.shape)
            )
        return coordinate

    with Dataset(data_file, 'r') as data_nc:
        data_names = {name.lower(): name for name in data_nc.variables}
        data_lon_name = next((data_names[name] for name in lon_candidates if name in data_names), None)
        data_lat_name = next((data_names[name] for name in lat_candidates if name in data_names), None)
        if data_lon_name is None or data_lat_name is None:
            raise ValueError(
                'Could not identify longitude and latitude variables in %s' % data_file
            )
        data_lon = read_coordinate(data_nc, data_lon_name, data_file)
        data_lat = read_coordinate(data_nc, data_lat_name, data_file)

    mesh_cache_key = (os.path.abspath(os.fspath(mesh_file)), mesh_lon_name, mesh_lat_name)
    if mesh_cache is not None and mesh_cache_key in mesh_cache:
        mesh_lon, mesh_lat = mesh_cache[mesh_cache_key]
    else:
        with Dataset(mesh_file, 'r') as mesh_nc:
            mesh_lon = read_coordinate(mesh_nc, mesh_lon_name, mesh_file)
            mesh_lat = read_coordinate(mesh_nc, mesh_lat_name, mesh_file)
        if mesh_cache is not None:
            mesh_cache.clear()
            mesh_cache[mesh_cache_key] = mesh_lon, mesh_lat

    cutx0, cutx1, cuty0, cuty1 = find_cutout_indices(
        data_lon, data_lat, mesh_lon, mesh_lat
    )
    expected_x = data_lon.shape[-1] if data_lon.ndim == 2 else data_lon.size
    expected_y = data_lat.shape[-2] if data_lat.ndim == 2 else data_lat.size
    actual_x = (mesh_lon.shape[1] if cutx1 is None else cutx1) - cutx0
    actual_y = (mesh_lon.shape[0] if cuty1 is None else cuty1) - cuty0
    if (actual_y, actual_x) != (expected_y, expected_x):
        raise ValueError(
            'Coordinate matching selects a mesh crop of shape %s, but the '
            'input coordinate grid shape is %s; cannot determine a matching cut-out'
            % ((actual_y, actual_x), (expected_y, expected_x))
        )
    return cutx0, cutx1, cuty0, cuty1


def create_lon_lat_dict(Dataset_lst,configd,thd,rootgrp_gdept_dict,xarr_dict,ncglamt,ncgphit,nav_lon_varname_dict,nav_lat_varname_dict,ncdim_d,cutout_d,gr_1st = 'T'):
    """
    Create the 2D longitude and latitude arrays for each dataset, thinned or cut out as requested.

    Coordinates come from the mesh file for ORCA configurations (with longitudes
    made continuous), or from the data files otherwise. AMM15 is also converted from its
    rotated grid and the original is kept under the key 'amm15'.

    Parameters
    ----------
    Dataset_lst : list of str
        Dataset names.
    configd : dict
        Configuration per dataset number.
    thd : dict
        Thinning options (see create_empty_thd).
    rootgrp_gdept_dict : dict
        Open mesh files per dataset.
    xarr_dict : dict
        xarray datasets per dataset and grid.
    ncglamt, ncgphit : str
        Mesh file longitude / latitude variable names (see create_gdept_ncvarnames).
    nav_lon_varname_dict, nav_lat_varname_dict : dict
        Coordinate variable names in the data files.
    ncdim_d : dict
        Dimension names per dataset and grid.
    cutout_d : dict
        Cut-out options per dataset number.
    gr_1st : str
        Grid of the first dataset.

    Returns
    -------
    lon_d, lat_d : dict
        2D longitude / latitude arrays keyed by dataset number (and 'amm15').

    Example
    -------
    >>> lon_d, lat_d = create_lon_lat_dict(Dataset_lst, configd, thd, rootgrp_gdept_dict, xarr_dict,
    ...     ncglamt, ncgphit, nav_lon_varname_dict, nav_lat_varname_dict, ncdim_d, cutout_d, gr_1st=gr_1st)
    """

    
    lon_d,lat_d = {},{}

    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        #pdb.set_trace()

        nav_lat_varname = nav_lat_varname_dict[tmp_datstr]
        nav_lon_varname = nav_lon_varname_dict[tmp_datstr]

        tmp_configd = configd[th_d_ind]
        if tmp_configd is None: tmp_configd = configd[1]
        # load nav_lat and nav_lon

        cutxind,cutyind,cutout_data = cutout_d[th_d_ind]['cutxind'],cutout_d[th_d_ind]['cutyind'],cutout_d[th_d_ind]['do_cutout']

        if tmp_configd.upper() in ['ORCA025','ORCA025EXT','ORCA12','ORCA025ICE','ORCA12ICE']: 

            #lon_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncglamt][0])
            #lat_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncgphit][0])
            lon_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncglamt][0,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]])
            lat_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncgphit][0,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]])
            
            # Fix Longitude, to be between -180 and 180.
            fixed_nav_lon = lon_d[th_d_ind].copy()
            for i, start in enumerate(np.argmax(np.abs(np.diff(lon_d[th_d_ind])) > 180, axis=1)):            fixed_nav_lon[i, start+1:] += 360
            fixed_nav_lon -=360
            fixed_nav_lon[fixed_nav_lon<-287.25] +=360
            fixed_nav_lon[fixed_nav_lon>73] -=360
            lon_d[th_d_ind] = fixed_nav_lon.copy()


            #lat_d[th_d_ind] = np.ma.array(lat_d[th_d_ind][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])
            #lon_d[th_d_ind] = np.ma.array(lon_d[th_d_ind][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])
            lat_d[th_d_ind] = np.ma.array(lat_d[th_d_ind][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])
            lon_d[th_d_ind] = np.ma.array(lon_d[th_d_ind][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])


        else:
        #elif tmp_configd.upper() in ['CO9P2','AMM15','AMM7','GULF18','CO9P2_LBC','AMM15_LBC','AMM7_LBC','GULF18_LBC']:
            #elif tmp_configd.upper() in ['CO9P2']: 
            # when loading a year of AMM15 3d Daily Mean files, 7/17mins initialisatoin time is to load lat lons!
            # as was taking them from the data... instead, add amm15 and amm7 to CO9p2 and load from mesh file.

            '''

            before:
            Initialisation time 07 - 08: 0:07:51.438504 - created ncvar lon lat time - created lon lat dict 
            ...

            after:
            Initialisation: total: 0:17:43.025076
            ======================================
            Initialisation time 07 - 08: 0:00:00.269349 - created ncvar lon lat time - created lon lat dict 
            ...
            Initialisation: total: 0:10:48.254651

            
            '''

            #lon_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncglamt][0])
            #lat_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncgphit][0])
            lon_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncglamt][0,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]])
            lat_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncgphit][0,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]])

            if tmp_configd.upper() in ['CO9P2','AMM15']: 
                lat_d['amm15'] = np.ma.array(lat_d[th_d_ind].copy())
                lon_d['amm15'] = np.ma.array(lon_d[th_d_ind].copy())
            

            lat_d[th_d_ind] = np.ma.array(lat_d[th_d_ind][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])
            lon_d[th_d_ind] = np.ma.array(lon_d[th_d_ind][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])

        #Check if any nav_lat or nav_lon have masked values (i.e. using land suppression)
        if ( ((lat_d[th_d_ind] == 0) & (lon_d[th_d_ind] == 0)).sum()>10) |  (lat_d[th_d_ind] == lon_d[th_d_ind]).sum()> 100:
            print('Several points (>10) for 0degN 0degW - suggesting land suppression - use glamt and gphit from mesh')

            #lon_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncglamt][0])
            #lat_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncgphit][0])
            lon_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncglamt][0,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]])
            lat_d[th_d_ind] = np.ma.masked_invalid(rootgrp_gdept_dict[tmp_datstr].variables[ncgphit][0,cutyind[0]:cutyind[1],cutxind[0]:cutxind[1]])

            lat_d[th_d_ind] = np.ma.array(lat_d[th_d_ind][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])
            lon_d[th_d_ind] = np.ma.array(lon_d[th_d_ind][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])


        #pdb.set_trace()
        if (((lat_d[th_d_ind] == 0) & (lon_d[th_d_ind] == 0)).sum()>10) |  (lat_d[th_d_ind] == lon_d[th_d_ind]).sum()> 100:
            # If there are still (0,0) pairs in nav_lat and nav_lon, coming from glamt and gphit, we can approixmate the field analytically
            print('Several points (>10) for 0degN 0degW - suggesting land suppression - calc grid mesh')
            if tmp_configd.upper() in ['AMM7']:
                # as AMM7 is a regular lat and lon grid, with a linear grid, re can use a simple linear equation, and then use mesh grid

                lon_amm7 = np.arange(-19.888889,12.99967+1/9.,1/9.)
                lat_amm7 = np.arange(40.066669,65+1/15.,1/15.)

                lon_d[th_d_ind], lat_d[th_d_ind] = np.meshgrid(lon_amm7,lat_amm7)

                lon_d[th_d_ind] = np.ma.masked_invalid(lon_d[th_d_ind])
                lat_d[th_d_ind] = np.ma.masked_invalid(lat_d[th_d_ind])

                lat_d[th_d_ind] = np.ma.array(lat_d[th_d_ind][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])
                lon_d[th_d_ind] = np.ma.array(lon_d[th_d_ind][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])

            if tmp_configd.upper() in ['AMM15', 'CO9P2']:
                # AMM15 is more complicated, as its on a rotated grid, however once unrotated, it can be treated as AMM7
                
                '''
                
                nav_lon = np.ma.masked_invalid(rootgrp_gdept_dict['Dataset 1'].variables[ncglamt][0])
                nav_lat = np.ma.masked_invalid(rootgrp_gdept_dict['Dataset 1'].variables[ncgphit][0])
                # unrotate the lats and lons, 
                lon_mat_unrot, lat_mat_unrot = reduce_rotamm15_grid(nav_lon,nav_lat)

                # find the linear parameters, 
                dlat_mat_unrot = np.diff(lat_mat_unrot).mean()
                dlon_mat_unrot = np.diff(lon_mat_unrot).mean()

                nlat_mat_unrot, nlon_mat_unrot = lat_mat_unrot.size, lon_mat_unrot.size
                lat_mat_unrot_0, lon_mat_unrot_0 = lat_mat_unrot[0], lon_mat_unrot[0]
                # print them
                print(lat_mat_unrot_0,nlat_mat_unrot,dlat_mat_unrot)
                print(lon_mat_unrot_0,nlon_mat_unrot,dlon_mat_unrot)

                
                lat_mat_unrot_0,nlat_mat_unrot,dlat_mat_unrot = -7.29419849537037, 1345, 0.01349999957739065
                lon_mat_unrot_0,nlon_mat_unrot,dlon_mat_unrot = -10.889596160548328, 1458, 0.013500078257954802
                lat_mat_unrot_0,nlat_mat_unrot,dlat_mat_unrot = -7.2942, 1345, 0.0135 #-7.29419849537037, 1345, 0.01349999957739065
                lon_mat_unrot_0,nlon_mat_unrot,dlon_mat_unrot = -10.889595, 1458, 0.01350#-10.889596160548328, 1458, 0.013500078257954802

                '''
                # set the linear parameters
                lat_mat_unrot_0,nlat_mat_unrot,dlat_mat_unrot = -7.29419849537037, 1345, 0.01349999957739065
                lon_mat_unrot_0,nlon_mat_unrot,dlon_mat_unrot = -10.889596160548328, 1458, 0.013500078257954802
                
                #apply a linear equation
                lat_mat_unrot_arr = lat_mat_unrot_0 + np.arange(nlat_mat_unrot)*dlat_mat_unrot
                lon_mat_unrot_arr = lon_mat_unrot_0 + np.arange(nlon_mat_unrot)*dlon_mat_unrot

                #create a grid mesh
                lon_mat_unrot_mat,lat_mat_unrot_mat = np.meshgrid(lon_mat_unrot_arr,lat_mat_unrot_arr)
                
                #then rotate it
                lon_mat_unrot_mat_rot,lat_mat_unrot_mat_rot = rotated_grid_to_amm15(lon_mat_unrot_mat,lat_mat_unrot_mat)
                lat_d['amm15'] = lat_d[th_d_ind].copy()
                lon_d['amm15'] = lon_d[th_d_ind].copy()

                #thin the lats and lons. 
                lat_d[th_d_ind] = np.ma.array(lat_mat_unrot_mat_rot[thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])
                lon_d[th_d_ind] = np.ma.array(lon_mat_unrot_mat_rot[thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']])


    return lon_d,lat_d


def resample_xarray(xarr_dict,resample_freq,time_varname_dict):
    """
    Resample every xarray dataset in time, using the mean over each period.

    Only coded for time variables named 'time_counter' or 'time'; otherwise the
    debugger is entered.

    Parameters
    ----------
    xarr_dict : dict
        xarr_dict['Dataset N'][grid] = list of xarray datasets.
    resample_freq : str
        Pandas frequency, e.g. '1D', '1M', '3M' or '1Y'. D, M, Q and Y are expected.
    time_varname_dict : dict
        time_varname_dict['Dataset N'][grid] = time variable name.

    Returns
    -------
    dict
        xarr_dict, with each dataset resampled.

    Example
    -------
    >>> xarr_dict = resample_xarray(xarr_dict, '1M', time_varname_dict)
    """
    #e.g. resample_freq = '1m', '5d', requires "DatetimeIndex, TimedeltaIndex or PeriodIndex," , doesn't work with dummy dates (i.e. increments)
    #xarr_dict['Dataset 1']['T'][0] = xarr_dict['Dataset 1']['T'][0].resample(time_counter = '1m').mean()

    #check if resample_freq string:
    # remove digits from resample_freq, so left with the letters - check if they are M, Y, D, Q etc.)
    non_digit_resample_freq = ''.join([ss for ss in resample_freq if not  ss.isdigit() ])

    if non_digit_resample_freq not in ['M', 'Y', 'D', 'Q']:
        print('\n\n%s may not be a valid resampling string. Typically a number with a letter for the number of days, months, quarters or years - D, M, Q, Y'%resample_freq)
        print('Will try proceeding\n\n\n')


    for tmp_datstr in xarr_dict.keys():
        #time_varname = time_varname_dict[tmp_datstr]
        for tmpgrid in xarr_dict[tmp_datstr].keys():
            time_varname = time_varname_dict[tmp_datstr][tmpgrid]
            for xarlii in range(len(xarr_dict[tmp_datstr][tmpgrid])):
                if time_varname == 'time_counter':
                    xarr_dict[tmp_datstr][tmpgrid][xarlii] = xarr_dict[tmp_datstr][tmpgrid][xarlii].resample(time_counter = resample_freq).mean()
                elif time_varname == 'time':
                    #pdb.set_trace()
                    xarr_dict[tmp_datstr][tmpgrid][xarlii] = xarr_dict[tmp_datstr][tmpgrid][xarlii].resample(time = resample_freq).mean()
                else:
                    print('Resample only coded for time_counter and time, needs to be generalised.  Your time var is %s'%time_varname)
                    pdb.set_trace()


    return xarr_dict


def extract_time_from_xarr(xarr_dict_in,ex_fname_in,time_varname_in,t_dim,
                           date_in_ind,date_fmt,ti,verbose_debugging,                      
                           #missing_time_baseline = datetime(*datetime.now().timetuple()[:3]),
                           curr_define_time_dict = None):
    '''
    Extract dates using the resolved time variable.

    Raises ValueError if that variable is absent; numeric placeholder values
    retain the existing configured-time fallback.

    time_datetime,time_datetime_since_1970,ntime = extract_time_from_xarr(xarr_dict['Dataset 1']['T'],fname_dict['Dataset 1']['T'][0],date_in_ind,date_fmt,verbose_debugging)
    '''
    #pdb.set_trace()
    '''
    missing_time_baseline = datetime(*datetime.now().timetuple()[:3])  
    missing_time_freq_hr = 24

    
    '''
    if curr_define_time_dict is None:
        missing_time_baseline = datetime(*datetime.now().timetuple()[:3])  
        missing_time_freq_hr = 24
    else:
        missing_time_baseline = curr_define_time_dict[0]
        missing_time_freq_hr = curr_define_time_dict[1]
    #print ('xarray start reading nctime',datetime.now())



    # Increment loading resolves dates onto t; time_counter may still be zeros.
    if (
        t_dim == 't'
        and t_dim in xarr_dict_in[0].coords
        and np.issubdtype(xarr_dict_in[0].coords[t_dim].dtype, np.datetime64)
    ):
        time_varname = t_dim
    elif ('time' in xarr_dict_in[0].variables.keys()) & ('time_counter' in xarr_dict_in[0].variables.keys()):
        time_varname = 'time_counter'
    else:
        time_varname = time_varname_in
    #pdb.set_trace()
    # Extract time variable (with attributes) from xarray


    

    try:
        nctime = xarr_dict_in[0].variables[time_varname]
    except KeyError as error:
        raise ValueError(
            f"{ex_fname_in}: time variable {time_varname!r} was not found. "
            f"Available variables: {list(xarr_dict_in[0].variables)!r}. "
            "Check the selected grid and time-variable name."
        ) from error


    try:

        #xarray nctime to datetime:
        #xarray nctime to timestamp
        if isinstance(nctime.to_numpy()[0],np.datetime64):
            nctime_calendar_type = 'greg'
            nctime_timestamp = ( nctime.to_numpy() - np.datetime64('1970-01-01T00:00:00'))/ np.timedelta64(1,'s')

            time_datetime = np.array([datetime.utcfromtimestamp(ss) for ss in nctime_timestamp])
            
            #time_datetime_since_1970 = np.array([(ss - datetime(1970,1,1,0,0)).total_seconds()/86400 for ss in time_datetime])
            time_datetime_since_1970 = nctime_timestamp/86400
        elif isinstance(nctime.to_numpy()[0],cftime.Datetime360Day):
            nctime_calendar_type = '360_day'

            time_datetime_since_1970 = np.array([ss.year + (ss.month-1)/12 + (ss.day-1)/360 for ss in np.array(nctime)])
            time_datetime = time_datetime_since_1970
        else: 
            nctime_calendar_type = 'greg'
            print('Interpreted time info class:',type(nctime.to_numpy()[0]))
            # create dummy time data, starting with today, and going forward one day for each time.


            tmpdatetime_now = datetime.now()
            
            
            #missing_time_baseline = datetime(2022,1,1)
            #missing_time_freq_hr = 24.
            tmp_ntime = len(nctime)
            # today
            tmpdatetime_now = datetime.now()
            tmpdate_now = datetime(tmpdatetime_now.year, tmpdatetime_now.month, tmpdatetime_now.day)
            #pdb.set_trace()
            #time values in array: if all are zero, increment, otherwise use. 
            nctime_in_array = nctime.to_numpy()
            if (nctime_in_array == 0).all():
                nctime_in_array = np.arange( len(nctime))
            
            #time_datetime = np.array([tmpdate_now + timedelta(days = int(i_i)) for i_i in nctime_in_array])
            time_datetime = np.array([missing_time_baseline + timedelta(hours = int(missing_time_freq_hr*i_i)) for i_i in range(tmp_ntime)])
            time_datetime_since_1970 = np.array([(ss - datetime(1970,1,1,0,0)).total_seconds()/86400 for ss in time_datetime])



        ntime = time_datetime.size
        #if ('calendar' in nctime.attrs.keys()):
        #    nctime_calendar_type = nctime.attrs['calendar']
        #else:
        #    nctime_calendar_type = 'greg'


        if date_in_ind is not None:
            date_in_ind_datetime = datetime.strptime(date_in_ind,date_fmt)
            date_in_ind_datetime_timedelta = np.array([(ss - date_in_ind_datetime).total_seconds() for ss in time_datetime])
            ti = np.abs(date_in_ind_datetime_timedelta).argmin()
            if verbose_debugging: print('Setting ti from date_in_ind (%s): ti = %i (%s). '%(date_in_ind,ti, time_datetime[ti]), datetime.now())

        return time_datetime,time_datetime_since_1970,ntime,ti, nctime_calendar_type
    




    except:
        print('\n\n\n\nTrying new time processing failed\n\n\n\n\n')
        #pdb.set_trace()

    # if all times are 0, and no time_origin, suggests time is not set for these input files, so make dummy time data

    # if ((nctime.load()[:] == 0).all()) & ('time_origin' not in nctime.attrs.keys()):

    #if time_origin not in time attributesxarr_dict_in

    use_time_units_for_origin = False
    if ('time_origin' not in nctime.attrs.keys()):
        pdb.set_trace()
        if ('units' in nctime.attrs.keys()):
            use_time_units_for_origin = True
        else:
            #if all time values are 0.
            all_time_0 = (nctime.load()[:] == 0).all()

            if all_time_0:
                print('No time origin and all time values == 0')
            else:
                print('No time origin but some time values != 0')
                print('Setting all_time_0 = True')
                all_time_0 = True

            if all_time_0:
                #pdb.set_trace()
                # add time data as daily from the current day.
                #time_datetime = np.array([datetime(datetime.now().year, datetime.now().month, datetime.now().day) + timedelta(days = i_i) for i_i in range( xarr_dict_in[0].dims[t_dim])])
                missing_time_baseline = datetime.now()
                #missing_time_baseline = datetime(2022,1,1)
                #missing_time_freq_hr = 24
                tmp_ntime = xarr_dict_in[0].dims[t_dim]
                missing_time_baseline = datetime(missing_time_baseline.year, missing_time_baseline.month, datetime.now().day)
                time_datetime = np.array([missing_time_baseline + timedelta(hours = missing_time_freq_hr*i_i) for i_i in range(tmp_ntime)])
                print("xarr_dict_in[0].dims[t_dim]")
                #except:
                #    time_datetime = np.array([datetime(datetime.now().year, datetime.now().month, datetime.now().day) + timedelta(days = i_i) for i_i in range( xarr_dict_in[0][0].dims[t_dim])])
                #    print("xarr_dict_in[0][0].dims[t_dim]")
                time_datetime_since_1970 = np.array([(ss - datetime(1970,1,1,0,0)).total_seconds()/86400 for ss in time_datetime])

                if date_in_ind is not None: ti = 0
                ntime = time_datetime.size
                nctime_calendar_type = 'greg'


                return time_datetime,time_datetime_since_1970,ntime,ti, nctime_calendar_type
            



    #different treatment for 360 days and gregorian calendars... needs time_datetime for plotting, and time_datetime_since_1970 for index selection
        
    # xarray appears to be inconsistent in how you access calendars, so rather risking crashing with some files,
    #   or using a try with 'calendar' in nctime.to_index()._attributes and nctime_calendar_type = nctime.to_index().calendar
    #   we simply check the type of the xarray datetime array
        
    nctime_calendar_type = None
    
    if str(type(nctime.load().data[0])).find('Datetime360Day')>0:
        nctime_calendar_type = '360_day'
    else:
        nctime_calendar_type = 'greg'

    

    # If there is a time_origin use it, otherwise make a dummy time_origin
    if 'time_origin' in nctime.attrs.keys():
        nc_time_origin = nctime.attrs['time_origin']
    else:
        if use_time_units_for_origin:
            nc_units = nctime.attrs['units']
            pdb.set_trace()
            #nc_time_origin = 
        else:
            nc_time_origin = '1980-01-01 00:00:00'
            print('No time origin set - set to 1/1/1980. Other Time parameters likely to be missing')
   


    #calculate time_datetime_since_1970 differently for 360/360_day and greg
    if  nctime_calendar_type in ['360','360_day']:
        # if 360 days

        time_datetime_since_1970 = np.array([ss.year + (ss.month-1)/12 + (ss.day-1)/360 for ss in np.array(nctime)])
        time_datetime = time_datetime_since_1970
    else:
        # if gregorian        
        sec_since_origin = [float(ii.data - np.datetime64(nc_time_origin))/1e9 for ii in nctime]
        time_datetime_cft = num2date(sec_since_origin,units = 'seconds since ' + nc_time_origin,calendar = 'gregorian') #nctime.calendar)

        time_datetime = np.array([datetime(ss.year, ss.month,ss.day,ss.hour,ss.minute) for ss in time_datetime_cft])
        time_datetime_since_1970 = np.array([(ss - datetime(1970,1,1,0,0)).total_seconds()/86400 for ss in time_datetime])


    # if the input time index is given as a date, convert it to the time index. 
    if date_in_ind is not None:
        date_in_ind_datetime = datetime.strptime(date_in_ind,date_fmt)
        date_in_ind_datetime_timedelta = np.array([(ss - date_in_ind_datetime).total_seconds() for ss in time_datetime])
        ti = np.abs(date_in_ind_datetime_timedelta).argmin()
        if verbose_debugging: print('Setting ti from date_in_ind (%s): ti = %i (%s). '%(date_in_ind,ti, time_datetime[ti]), datetime.now())


    ntime = time_datetime.size
    #print(nctime_calendar_type,nc_time_origin)

    return time_datetime,time_datetime_since_1970,ntime,ti, nctime_calendar_type



__all__ = ['load_nc_dims', 'detect_config_from_netcdf', 'load_nc_var_name_list', 'load_nc_var_name_list_WW3', 'load_nn_amm15_amm7_wgt', 'load_nn_amm7_amm15_wgt', 'connect_to_files_with_xarray', 'remove_extra_end_file_dict', 'trim_file_dict', 'create_col_lst', 'create_xarr_dict', 'create_Dataset_lst', 'load_grid_dict', 'create_config_fnames_dict', 'create_rootgrp_gdept_dict', 'create_gdept_ncvarnames', 'create_ncvar_lon_lat_time_dict', 'find_cutout_indices', 'find_cutout_indices_from_netcdf', 'create_lon_lat_dict', 'resample_xarray', 'extract_time_from_xarr']
