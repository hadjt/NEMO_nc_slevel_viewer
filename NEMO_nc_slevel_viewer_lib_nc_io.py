
import pdb,sys,os,cftime,socket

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
    tmp_data : xarray.Dataset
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
    
    nc_dims = [ss for ss in tmp_data._dims.keys()]

    poss_zdims = ['depth','deptht','depthu','depthv','depthw','z', 'nc','nav_lev']
    poss_tdims = ['time_counter','time','t']
    poss_xdims = ['x','X','lon','ni','x_grid_T','x_grid_U','x_grid_V', 'lon','longitude','xbt','xbT','xbU','xbV','xb']
    poss_ydims = ['y','Y','lat','nj','y_grid_T','y_grid_U','y_grid_V', 'lat','latitude','yb']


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


def load_nc_var_name_list_WW3(tmp_data,sp_dim,t_dim):
    """
    List the variables in a WAVEWATCH III dataset, which has dimensions (time, spatial point).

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
    var_mat = np.array([ss for ss in tmp_data.variables.keys() if tmp_data.variables[ss].dims == (t_dim,sp_dim )])
    #pdb.set_trace()
    #nvar3d = var_mat.size

    #var_mat = var_3d_mat
    nvar = var_mat.size


    var_dim = {}
    for vi,var_dat in enumerate(var_mat): var_dim[var_dat] = 3

    return  var_mat,  nvar, var_dim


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
    """Return the positional time slice for a supported WW3 lead-time label."""
    slices = {
        '-12': (1, 25),
        '-36': (1, 25),
        '012': (26, 50),
        '036': (50, 74),
        '060': (74, 98),
        '084': (99, 123),
        '108': (123, 147),
        '132': (147, 171),
    }
    label = str(lead_time_label)
    try:
        start, stop = slices[label]
    except KeyError:
        raise ValueError(
            f"Unsupported WW3 lead-time label: {label!r}"
        ) from None
    return slice(start, stop)


def _open_ww3_mfdataset(file_names, lead_time_label=None):
    """Open WW3 files after removing overlapping midnight records."""
    time_slice = (
        slice(1, 25)
        if lead_time_label is None
        else _ww3_lead_time_slice(lead_time_label)
    )
    return xarray.open_mfdataset(
        file_names,
        combine='by_coords',
        parallel=True,
        preprocess=lambda ds: ds[{'time': time_slice}],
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


def connect_to_files_with_xarray(Dataset_lst,fname_dict,xarr_dict,nldi,ldi_ind_mat, ld_lab_mat,ld_nctvar,
        force_dim_d = None,
        xarr_rename_master_dict=None,
        gr_1st = 'T',
        do_addtimedim = None,
        do_all_WW3 = False,
        define_time_dict = None,
        tide_harm_d = None):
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
        variables and the time variable to use).
    force_dim_d : dict, optional
        Forced dimension names (see process_argparse_forced_dim).
    xarr_rename_master_dict : dict, optional
        Variable renaming (see process_argparse_rename_var).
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

    Example
    -------
    >>> var_d, var_dim, var_grid, ncvar_d, ncdim_d, time_d = connect_to_files_with_xarray(
    ...     Dataset_lst, fname_dict, xarr_dict, nldi, ldi_ind_mat, ld_lab_mat, ld_nctvar,
    ...     force_dim_d=force_dim_d, xarr_rename_master_dict=xarr_rename_master_dict,
    ...     gr_1st=gr_1st, define_time_dict=define_time_dict, tide_harm_d=tide_harm_d)
    """
    # connect to files with xarray, and create dictionaries with vars, dims, grids, time etc. 

    do_addtimedim = True

    WW3_var_lst = ['hs','tp','t0m1','dp','spr','uwnd','vwnd','ucur','vcur',]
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
            #pdb.set_trace()
            time_d[tmp_datstr][tmpgrid] = {}
            #pdb.set_trace()
            # Increments don't have muliple lead times like other grids.
            #if tmpgrid != 'I':
            if tmpgrid not in  ['I','In','Ic']: # 
                #pdb.set_trace()
                if (nldi == 0) : # If only loading one lead time:   
                    #xarr_dict[tmp_datstr][tmpgrid].append(
                    #    xarray.open_mfdataset(fname_dict[tmp_datstr][tmpgrid], 
                    #    combine='by_coords',parallel = True))  
                    '''
                    '''
                    ###WW3 time ncvar name
                    # may be required if a problem with WW3 having 25 instantaneous hours every 25 hours.
                    # if loading in many daily files, there will be repeated hours, so, only load the last 24 hours of the files. 
                    if tmpgrid == 'WW3':
                        xarr_dict[tmp_datstr][tmpgrid].append(
                            _open_ww3_mfdataset(fname_dict[tmp_datstr][tmpgrid])
                        )
                    else:
                        xarr_dict[tmp_datstr][tmpgrid].append(
                            xarray.open_mfdataset(fname_dict[tmp_datstr][tmpgrid], 
                            combine='by_coords',parallel = True)) 
                        #pdb.set_trace()
                        
                else: # if loading different lead times. 
                    #pdb.set_trace()
                    '''
                    fc_nday_ldtime = 2
                    
                    
                    tmp_xarr_data = xarray.open_mfdataset(fname_dict[tmp_datstr][tmpgrid],combine='nested', concat_dim='time_counter', parallel = True)
                    tmptc_np64 = tmp_xarr_data.time_counter.load()
                    tmptc = np.array([datetime.utcfromtimestamp(((ss.data -  np.datetime64('1970-01-01T00:00:00'))/np.timedelta64(1, 's'))) for ss in tmptc_np64])

                    #fc_len = np.diff(np.where(np.array([ss.days for ss in np.diff(tmptc)])!=1)[0])
                    fc_len_mat = np.diff(np.where(np.array([ss.days for ss in np.diff(tmptc)])<1)[0])
                    
                    if len(fc_len_mat) == 0:
                        fc_len = 1
                    else:
                        if fc_len_mat.std() != 0:
                            print('not all fc are the same length',fc_len_mat)
                            pdb.set_trace()
                        fc_len = ((fc_len_mat).mean()).astype('int')
                    
                    
                    bltc = tmptc[2::fc_len]
                    bltc_mat = np.array([ss  for ss in bltc for i_i in range(8)] )
                    ldtc_mat = np.array([ss.days for ss in (tmptc - bltc_mat)])


                    tmp_xarr_data = tmp_xarr_data.assign_coords(bull_time = bltc_mat)
                    tmp_xarr_data = tmp_xarr_data.assign_coords(lead_time = ldtc_mat)
               
                    tmpgpby_bull = tmp_xarr_data.groupby('bull_time')
                    tmpgpby_lead = tmp_xarr_data.groupby('lead_time')

                    for ss in tmpgpby_bull.groups: ss,tmpgpby_bull.groups[ss]
                    for ss in tmpgpby_lead.groups: ss,tmpgpby_lead.groups[ss]

                    tmp_xarr_data.votemper[tmpgpby_lead.groups[-2],:,:,:]
                    tmp_xarr_data.votemper[tmpgpby_bull.groups[np.datetime64('2024-05-11T12:00:00.000000000')],:,:,:]


                    rootgrp_hpc_time = Dataset('/scratch/frwave/wave_rolling_archive/amm15/amm15_2024101200.nc', 'r', format='NETCDF4')
                    fcper = rootgrp_hpc_time.variables['forecast_period'][:]
                    rootgrp_hpc_time.close()

                    pdb.set_trace()





                    -12,  fcper[:24]/86400
                    12, fcper[25:25+24]/86400
                    36, fcper[25+24:25+24+24]/86400
                    60, fcper[25+24+24:25+24+24+24]/86400
                    84, fcper[25+72+1:25+72+1+24]/86400
                    108, fcper[25+72+1+24:25+72+1+24+24]/86400
                    132, fcper[25+72+1+24+24:25+72+1+24+24+24]/86400
                    156, fcper[25+72+1+24+24+24:25+72+1+24+24+24+24]/86400


                    -12,  fcper[1:24+1]/86400
                    12, fcper[25+1:25+24+1]/86400
                    36, fcper[25+1+24:25+24+24+1]/86400
                    60, fcper[25+1+24+24:25+24+24+24+1]/86400
                    84, fcper[25+1+72+1:25+72+1+24+1]/86400
                    108, fcper[25+1+72+1+24:25+72+1+24+24+1]/86400
                    132, fcper[25+1+72+1+24+24:25+72+1+24+24+24+1]/86400

                    -12,1,24+1
                    12,25+1,25+24+1
                    36,25+1+24,25+24+24+1
                    60, 25+1+24+24,25+24+24+24+1
                    84, 25+1+72+1,25+72+1+24+1
                    108,   25+1+72+1+24,25+72+1+24+24+1
                    132,   25+1+72+1+24+24,25+72+1+24+24+24+1




                    '''
                    ###WW3 time ncvar name
                    for li,(ldi,ldilab) in enumerate(zip(ldi_ind_mat, ld_lab_mat)): 
                        if tmpgrid == 'WW3':
                            xarr_dict[tmp_datstr][tmpgrid].append(
                                _open_ww3_mfdataset(
                                    fname_dict[tmp_datstr][tmpgrid],
                                    lead_time_label=ldilab,
                                )
                            )
                        else:
                            #print(li,(ldi,ldilab))
                            xarr_dict[tmp_datstr][tmpgrid].append(
                                xarray.open_mfdataset(fname_dict[tmp_datstr][tmpgrid], 
                                combine='by_coords',parallel = True, preprocess=lambda ds: ds[{ld_nctvar:slice(ldi,ldi+1)}]))   

                    '''
                    for li,(ldi,ldilab) in enumerate(zip(ldi_ind_mat, ld_lab_mat)): 
                        #print(li,(ldi,ldilab))
                        xarr_dict[tmp_datstr][tmpgrid].append(
                            xarray.open_mfdataset(fname_dict[tmp_datstr][tmpgrid], 
                            combine='by_coords',parallel = True, preprocess=lambda ds: ds[{ld_nctvar:slice(ldi,ldi+1)}]))   
                    '''
            #elif tmpgrid == 'I':
            else: # elif tmpgrid in  ['I','In','Ic']: # 

                #pdb.set_trace()
                ######################################################################
                ######################################################################
                ######################################################################
                
                tmp_xarr_data = xarray.open_mfdataset(
                    fname_dict[tmp_datstr][tmpgrid],
                    combine='nested',
                    concat_dim='t',
                    parallel=True,
                    data_vars='all',
                )
                inc_T_time_datetime = _parse_increment_dates(
                    tmp_xarr_data,
                    len(fname_dict[tmp_datstr][tmpgrid]),
                )
                if inc_T_time_datetime is None:
                    curr_define_time_dict = None
                    if define_time_dict is not None:
                        curr_define_time_dict = define_time_dict.get(
                            'Dataset 1', {}
                        ).get(gr_1st)
                    (
                        tmp_T_time_datetime,
                        tmp_T_time_datetime_since_1970,
                        ntime,
                        ti,
                        nctime_calendar_type,
                    ) = extract_time_from_xarr(
                        [tmp_xarr_data],
                        fname_dict['Dataset 1'][gr_1st][0],
                        'time_counter',
                        'time_counter',
                        None,
                        '%Y%m%d',
                        1,
                        False,
                        curr_define_time_dict=curr_define_time_dict,
                    )
                    if tmp_T_time_datetime.size == len(fname_dict[tmp_datstr][tmpgrid]):
                        inc_T_time_datetime = tmp_T_time_datetime
                        inc_T_time_datetime_since_1970 = tmp_T_time_datetime_since_1970
                    else:
                        inc_T_time_datetime = [
                            tmp_T_time_datetime[0] + timedelta(days=i_i)
                            for i_i in range(len(fname_dict[tmp_datstr][tmpgrid]))
                        ]
                        inc_T_time_datetime_since_1970 = [
                            tmp_T_time_datetime_since_1970[0] + i_i * 86400
                            for i_i in range(len(fname_dict[tmp_datstr][tmpgrid]))
                        ]
                else:
                    inc_T_time_datetime_since_1970 = np.array([
                        (date - datetime(1970, 1, 1)).total_seconds() / 86400
                        for date in inc_T_time_datetime
                    ])

                time_d[tmp_datstr][tmpgrid]['datetime'] = np.array(inc_T_time_datetime)
                time_d[tmp_datstr][tmpgrid]['datetime_since_1970'] = np.array(inc_T_time_datetime_since_1970)
                
                tmp_xarr_data = tmp_xarr_data.assign_coords(t = time_d[tmp_datstr][tmpgrid]['datetime'])
                xarr_dict[tmp_datstr][tmpgrid].append(tmp_xarr_data)


                """
                ######################################################################
                ######################################################################
                ######################################################################
                try:
                    #tmp_T_time_datetime,tmp_T_time_datetime_since_1970,ntime,ti, nctime_calendar_type = extract_time_from_xarr(xarr_dict['Dataset 1']['T'],fname_dict['Dataset 1']['T'][0],'time_counter','time_counter',None,'%Y%m%d',1,False)

                    tmp_T_time_datetime,tmp_T_time_datetime_since_1970,ntime,ti, nctime_calendar_type = extract_time_from_xarr(xarr_dict['Dataset 1'][gr_1st],fname_dict['Dataset 1'][gr_1st][0],'time_counter','time_counter',None,'%Y%m%d',1,False)
                    if tmp_T_time_datetime.size == len(fname_dict[tmp_datstr][tmpgrid]):
                        inc_T_time_datetime = tmp_T_time_datetime
                        inc_T_time_datetime_since_1970 = tmp_T_time_datetime_since_1970
                    else:
                        inc_T_time_datetime = [tmp_T_time_datetime[0] + timedelta(days = i_i) for i_i in range(len(fname_dict[tmp_datstr][tmpgrid]))]
                        tmp_T_time_datetime_since_1970 = [tmp_T_time_datetime_since_1970[0] + i_i*86400 for i_i in range(len(fname_dict[tmp_datstr][tmpgrid]))]

                    time_d[tmp_datstr][tmpgrid]['datetime'] = np.array(inc_T_time_datetime)
                    time_d[tmp_datstr][tmpgrid]['datetime_since_1970'] = np.array(tmp_T_time_datetime_since_1970)

                    inc_time_done = True
                except:
                    inc_time_done = False


                # if you are loading increments, without T grid data (i.e. using gr_1st), and you're
                # loading more than one time, you need to add the time, but you need to load the times from the 
                # files first. 



                '''
                
                if len(xarr_dict['Dataset 1'][gr_1st]) == 0:
                    #if len(xarr_dict['Dataset 1'][gr_1st]) == 0:
                    tmp_T_time_datetime_lst,tmp_T_time_datetime_since_1970_lst = [],[]
                    for tmp_ii in range(len(fname_dict[tmp_datstr][tmpgrid])):
                        tmpxarr = xarray.open_mfdataset(fname_dict[tmp_datstr][tmpgrid][tmp_ii], combine='by_coords',parallel = True)

                        tmp_tmp_T_time_datetime,tmp_tmp_T_time_datetime_since_1970,ntime,ti, nctime_calendar_type = extract_time_from_xarr([tmpxarr],fname_dict['Dataset 1'][gr_1st][tmp_ii],'time_counter','time_counter',None,'%Y%m%d',1,False)
                        tmp_T_time_datetime_lst.append(tmp_tmp_T_time_datetime[0])
                        tmp_T_time_datetime_since_1970_lst.append(tmp_tmp_T_time_datetime_since_1970[0])
                    inc_T_time_datetime =  np.array(tmp_T_time_datetime_lst)
                    tmp_T_time_datetime_since_1970 = np.array(tmp_T_time_datetime_since_1970_lst)
                    pdb.set_trace()

                else:
                    #tmp_T_time_datetime,tmp_T_time_datetime_since_1970,ntime,ti, nctime_calendar_type = extract_time_from_xarr(xarr_dict['Dataset 1']['T'],fname_dict['Dataset 1']['T'][0],'time_counter','time_counter',None,'%Y%m%d',1,False)
                    tmp_T_time_datetime,tmp_T_time_datetime_since_1970,ntime,ti, nctime_calendar_type = extract_time_from_xarr(xarr_dict['Dataset 1'][gr_1st],fname_dict['Dataset 1'][gr_1st][0],'time_counter','time_counter',None,'%Y%m%d',1,False)
                    if tmp_T_time_datetime.size == len(fname_dict[tmp_datstr][tmpgrid]):
                        inc_T_time_datetime = tmp_T_time_datetime
                        inc_T_time_datetime_since_1970 = tmp_T_time_datetime_since_1970
                    else:
                        inc_T_time_datetime = [tmp_T_time_datetime[0] + timedelta(days = i_i) for i_i in range(len(fname_dict[tmp_datstr][tmpgrid]))]
                        tmp_T_time_datetime_since_1970 = [tmp_T_time_datetime_since_1970[0] + i_i*86400 for i_i in range(len(fname_dict[tmp_datstr][tmpgrid]))]
                '''


                '''
                try:
                #tmp_T_time_datetime,tmp_T_time_datetime_since_1970,ntime,ti, nctime_calendar_type = extract_time_from_xarr(xarr_dict['Dataset 1']['T'],fname_dict['Dataset 1']['T'][0],'time_counter','time_counter',None,'%Y%m%d',1,False)
                    tmp_T_time_datetime,tmp_T_time_datetime_since_1970,ntime,ti, nctime_calendar_type = extract_time_from_xarr(xarr_dict['Dataset 1'][gr_1st],fname_dict['Dataset 1'][gr_1st][0],'time_counter','time_counter',None,'%Y%m%d',1,False)
                    if tmp_T_time_datetime.size == len(fname_dict[tmp_datstr][tmpgrid]):
                        inc_T_time_datetime = tmp_T_time_datetime
                        inc_T_time_datetime_since_1970 = tmp_T_time_datetime_since_1970
                    else:
                        inc_T_time_datetime = [tmp_T_time_datetime[0] + timedelta(days = i_i) for i_i in range(len(fname_dict[tmp_datstr][tmpgrid]))]
                        tmp_T_time_datetime_since_1970 = [tmp_T_time_datetime_since_1970[0] + i_i*86400 for i_i in range(len(fname_dict[tmp_datstr][tmpgrid]))]
                except:
                    #if len(xarr_dict['Dataset 1'][gr_1st]) == 0:
                    tmp_T_time_datetime_lst,tmp_T_time_datetime_since_1970_lst = [],[]
                    for tmp_ii in range(len(fname_dict[tmp_datstr][tmpgrid])):
                        tmpxarr = xarray.open_mfdataset(fname_dict[tmp_datstr][tmpgrid][tmp_ii], combine='by_coords',parallel = True)

                        tmp_tmp_T_time_datetime,tmp_tmp_T_time_datetime_since_1970,ntime,ti, nctime_calendar_type = extract_time_from_xarr([tmpxarr],fname_dict['Dataset 1'][gr_1st][tmp_ii],'time_counter','time_counter',None,'%Y%m%d',1,False)
                        tmp_T_time_datetime_lst.append(tmp_tmp_T_time_datetime[0])
                        tmp_T_time_datetime_since_1970_lst.append(tmp_tmp_T_time_datetime_since_1970[0])
                    inc_T_time_datetime =  np.array(tmp_T_time_datetime_lst)
                    tmp_T_time_datetime_since_1970 = np.array(tmp_T_time_datetime_since_1970_lst)
                pdb.set_trace()
                '''
                #time_d[tmp_datstr][tmpgrid]['datetime'] = np.array(inc_T_time_datetime)
                #time_d[tmp_datstr][tmpgrid]['datetime_since_1970'] = np.array(tmp_T_time_datetime_since_1970)

                tmp_xarr_data = xarray.open_mfdataset(fname_dict[tmp_datstr][tmpgrid],combine='nested', concat_dim='t', parallel = True)

                if not inc_time_done:
                    tmp_T_time_datetime,tmp_T_time_datetime_since_1970,ntime,ti, nctime_calendar_type = extract_time_from_xarr([tmp_xarr_data],fname_dict['Dataset 1'][gr_1st][0],'time_counter','time_counter',None,'%Y%m%d',1,False)
                    #pdb.set_trace()
                    time_d[tmp_datstr][tmpgrid]['datetime'] = np.array(tmp_T_time_datetime)
                    time_d[tmp_datstr][tmpgrid]['datetime_since_1970'] = np.array(tmp_T_time_datetime_since_1970)
                tmp_xarr_data.assign_coords(t = time_d[tmp_datstr][tmpgrid]['datetime'])
                xarr_dict[tmp_datstr][tmpgrid].append(tmp_xarr_data)


                """


                ######################################################################
                ######################################################################
                ######################################################################
            #pdb.set_trace()    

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
                        #pdb.set_trace()
                        xarr_dict[tmp_datstr][tmpgrid][tmpldi] = xarr_dict[tmp_datstr][tmpgrid][tmpldi].expand_dims(dim={"time_counter": 1})
                        #pdb.set_trace()
                        xarr_dict[tmp_datstr][tmpgrid][tmpldi]["time_counter"]=(['time_counter'],  [0.])
                        xarr_dict[tmp_datstr][tmpgrid][tmpldi]["time_counter"].attrs = {'standard_name':"time",'long_name':"Time axis",'calendar':"gregorian",'units':"seconds since  2025-01-01 00:00:00",'time_origin':" 2025-01-01 00:00:00"}



                    '''
                    time_counter:least_significant_digit = 4 ;
                    time_counter:axis = "T" ;
                    time_counter:standard_name = "time" ;
                    time_counter:long_name = "Time axis" ;
                    time_counter:calendar = "gregorian" ;
                    time_counter:units = "seconds since  2010-01-01 00:00:00" ;
                    time_counter:time_origin = " 2010-01-01 00:00:00" ;
                    time_counter:bounds = "time_counter_bounds" ;


                    axis = "T" ;
                    
                    '''

                    #xarr_dict[tmp_datstr][tmpgrid][tmpldi].["time_counter"] = tmpnctime

                    #xarr_dict[tmp_datstr][tmpgrid][tmpldi].Dataset({"time_counter": [0]})
                    #xarr_dict[tmp_datstr][tmpgrid][tmpldi].assign_attrs(units="Celsius", description="Temperature data

            
                #.expand_dims(dim={"t": 1})
            #pdb.set_trace()
            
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

            #xarr_rename_master_dict = None
            if xarr_rename_master_dict is not None:
                
                xarr_rename_dict = {}
                tmp_cur_var = [ss for ss in xarr_dict[tmp_datstr][tmpgrid][-1].variables.keys() ]
                for ss in tmp_cur_var: 
                    if ss in xarr_rename_master_dict.keys():
                        xarr_rename_dict[ss] = xarr_rename_master_dict[ss]
                        #xarr_rename_dict[xarr_rename_master_dict[ss]] = ss
                #pdb.set_trace()
                if len(xarr_rename_dict)>0:
                    xarr_dict[tmp_datstr][tmpgrid][-1] = xarr_dict[tmp_datstr][tmpgrid][-1].rename(xarr_rename_dict)
                    if len(xarr_dict[tmp_datstr][tmpgrid]) > 1:
                        print('Check coded for muliple lead times, and renamed variables.')
                        pdb.set_trace()
                #pdb.set_trace()

            
            init_timer.append((datetime.now(),'xarray open_mfdataset %s %s connected'%(tmp_datstr,tmpgrid)))
            print ('xarray open_mfdataset %s %s, Loaded'%(tmp_datstr,tmpgrid),datetime.now())
            #pdb.set_trace()
            ncvar_mat = [ss for ss in xarr_dict[tmp_datstr][tmpgrid][0].variables.keys()]
            
    
            ncvar_d[tmp_datstr][tmpgrid] = ncvar_mat
            tmp_x_dim, tmp_y_dim, tmp_z_dim, tmp_t_dim  = load_nc_dims(xarr_dict[tmp_datstr][tmpgrid][0]) #  find the names of the x, y, z and t dimensions.
            #pdb.set_trace()


            # If files have more than grid, with differing dimension for each, you can enforce the dimenson for each grid.
            # For example, the SMHI BAL-MFC NRT system (BALMFCorig) hourly surface files have the T, U, V and T_inner grid in the same file. 
            # Load the same file in for each grid:
            # Nslvdev BALMFCorig NS01_SURF_2025020912_1-24H.nc 
            # --files 1 U NS01_SURF_2025020912_1-24H.nc --files 1 V NS01_SURF_2025020912_1-24H.nc --files 1 Ti NS01_SURF_2025020912_1-24H.nc 
            # .....   --th 1 dxy 
            # and enforce which dimensions are used for the T, U, V and T_inner grid (x,y,z and T)
            #--forced_dim U x x_grid_U y y_grid_U --forced_dim V x x_grid_V y y_grid_V --forced_dim T x x_grid_T y y_grid_T --forced_dim Ti x x_grid_T_inner y y_grid_T_inner
            #
            #
            # force_dim_d_in = 
            # {'U': {'x': 'x_grid_U', 'y': 'y_grid_U'}, 'V': {'x': 'x_grid_V', 'y': 'y_grid_V'}, 'T': {'x': 'x_grid_T', 'y': 'y_grid_T'}, 'x': {'x_grid_T_inner': 'y'}}
            
            if force_dim_d is not None:
                #pdb.set_trace()
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                if th_d_ind in force_dim_d.keys():
                    if tmpgrid in force_dim_d[th_d_ind].keys():
                        if 'x' in force_dim_d[th_d_ind][tmpgrid].keys(): tmp_x_dim = force_dim_d[th_d_ind][tmpgrid]['x']
                        if 'y' in force_dim_d[th_d_ind][tmpgrid].keys(): tmp_y_dim = force_dim_d[th_d_ind][tmpgrid]['y']
                        if 'z' in force_dim_d[th_d_ind][tmpgrid].keys(): tmp_z_dim = force_dim_d[th_d_ind][tmpgrid]['z']
                        if 't' in force_dim_d[th_d_ind][tmpgrid].keys(): tmp_t_dim = force_dim_d[th_d_ind][tmpgrid]['t']

                
            #if th_d_ind == 2:
            #    pdb.set_trace()
                #tmp_x_dim, tmp_y_dim, tmp_z_dim,tmp_t_dim = ('x_grid_T', 'y_grid_T', '', 'time_counter')
                #tmp_x_dim, tmp_y_dim, tmp_z_dim,tmp_t_dim = ('x', 'y', '', 'time_counter')
            tmp_var_names = load_nc_var_name_list(xarr_dict[tmp_datstr][tmpgrid][0], tmp_x_dim, tmp_y_dim, tmp_z_dim,tmp_t_dim, tide_harm_d = tide_harm_d)# find the variable names in the nc file # var_4d_mat, var_3d_mat, var_d[1]['T'], nvar4d, nvar3d, nvar, var_dim = 


            if force_dim_d is not None:
                if tmp_var_names[2].size == 0:
                    original_dims = load_nc_dims(xarr_dict[tmp_datstr][tmpgrid][0]) #  find the names of the x, y, z and t dimensions.
            
                    print('The dimensions have been forced for this dataset and grid with --forced_dim, '
                    'and no variables have been found. ',
                    'Perhaps check that you want to be forcing the dims for this dataset?')
                    print('%s; Grid: %s'%(tmp_datstr,tmpgrid))
                    print('original dims:',original_dims)
                    print('forced dims:',(tmp_x_dim, tmp_y_dim, tmp_z_dim, tmp_t_dim))
                    print('Consider specifying a particular dataset for forced_dim at the command line')
                    print('e.g. change --forced_dim U x x_grid_U y y_grid_U')
                    print('to') 
                    print('e.g. change --forced_dim 1 U x x_grid_U y y_grid_U')
                    pdb.set_trace()
                    

            ncdim_d[tmp_datstr][tmpgrid]  = {}
            ncdim_d[tmp_datstr][tmpgrid]['t'] = tmp_t_dim
            ncdim_d[tmp_datstr][tmpgrid]['z'] = tmp_z_dim
            ncdim_d[tmp_datstr][tmpgrid]['y'] = tmp_y_dim
            ncdim_d[tmp_datstr][tmpgrid]['x'] = tmp_x_dim
        
            tmp_var_dim = tmp_var_names[6]
            var_d[th_d_ind][tmpgrid] = tmp_var_names[2]

            #if len(tmp_var_names[2]) == 0:
            #    print("len(var_d[%i]['%s']) == 0"%(th_d_ind,tmpgrid))
            #    pdb.set_trace()
            #pdb.set_trace()

            if tmpgrid == 'WW3':
                tmp_WW3_var_mat,  WW3_nvar, tmp_var_dim = load_nc_var_name_list_WW3(xarr_dict[tmp_datstr][tmpgrid][0],'seapoint',tmp_t_dim)
                if do_all_WW3:
                    WW3_var_mat = [ss for ss in tmp_WW3_var_mat]
                else:
                    WW3_var_mat = [ss for ss in tmp_WW3_var_mat if ss in WW3_var_lst]
                var_d[th_d_ind][tmpgrid] = WW3_var_mat
                #pdb.set_trace()


            
            for ss in tmp_var_dim: var_dim[ss] = tmp_var_dim[ss]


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



    #if both time and time_counter used, (as in increments), use time_counter
    if ('time' in xarr_dict_in[0].variables.keys()) & ('time_counter' in xarr_dict_in[0].variables.keys()):
        time_varname = 'time_counter'
    else:
        time_varname = time_varname_in
    #pdb.set_trace()
    # Extract time variable (with attributes) from xarray


    

    try:
        nctime = xarr_dict_in[0].variables[time_varname]
    except:


        pdb.set_trace()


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



__all__ = ['load_nc_dims', 'load_nc_var_name_list', 'load_nc_var_name_list_WW3', 'load_nn_amm15_amm7_wgt', 'load_nn_amm7_amm15_wgt', 'connect_to_files_with_xarray', 'remove_extra_end_file_dict', 'trim_file_dict', 'create_col_lst', 'create_xarr_dict', 'create_Dataset_lst', 'load_grid_dict', 'create_config_fnames_dict', 'create_rootgrp_gdept_dict', 'create_gdept_ncvarnames', 'create_ncvar_lon_lat_time_dict', 'create_lon_lat_dict', 'resample_xarray', 'extract_time_from_xarr']
