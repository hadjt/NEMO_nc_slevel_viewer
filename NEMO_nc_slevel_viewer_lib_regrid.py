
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
from NEMO_nc_slevel_viewer_lib_timing import sub_mark


RotNPole_lon = 177.5
RotNPole_lat = 37.5
RotSPole_lon = RotNPole_lon-180
RotSPole_lat = RotNPole_lat*-1
NP_coor = np.array([RotNPole_lon,RotNPole_lat])
SP_coor = np.array([RotSPole_lon,RotSPole_lat])

try:
    from .NEMO_nc_slevel_viewer_lib_physics import interp1dmat_create_weight, interp1dmat_wgt, nearbed_int_index_val, weighted_depth_mean_masked_var
except ImportError:
    from NEMO_nc_slevel_viewer_lib_physics import interp1dmat_create_weight, interp1dmat_wgt, nearbed_int_index_val, weighted_depth_mean_masked_var


def update_cur_var_grid(var,tmp_datstr,ldi, var_grid, xarr_dict):
    """
    Work out which grid(s) of a dataset a variable is actually stored in, for the current file.

    Starts from the grids listed in var_grid[var], and where the variable is not in that
    grid's file, searches the other grids of the dataset for it.

    Parameters
    ----------
    var : str
        Variable name.
    tmp_datstr : str
        Dataset name, e.g. 'Dataset 1'.
    ldi : int
        Index of the currently loaded file.
    var_grid : dict
        Grids containing each variable, for this dataset (var_grid[var] = list of grids).
    xarr_dict : dict
        xarr_dict['Dataset N'][grid][file index] = xarray dataset.

    Returns
    -------
    list of str
        Grid to use for each entry in var_grid[var].

    Example
    -------
    >>> tmp_cur_var_grid_lst = update_cur_var_grid(var, 'Dataset 1', ldi, var_grid['Dataset 1'], xarr_dict)
    """

    #tmp_cur_var_grid = var_grid(var,tmp_datstr,ldi, var_grid, xarr_dict )
    
    tmp_cur_var_grid_lst = var_grid[var]
    ntmp_cur_var_grid_lst = len(tmp_cur_var_grid_lst)
    
    tmp_cur_var_grid_lst = []

    for tmp_cur_var_grid in var_grid[var]:
        #print(tmp_cur_var_grid)

        # sometime we take T, S and SSH from different files (grid), and compare to a config where they are all in the same file
        # so check where it is?

        check_cur_var_grid = False
        if tmp_cur_var_grid not in xarr_dict[tmp_datstr].keys():
            check_cur_var_grid = True
        else:
            if var not in xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables.keys():
                check_cur_var_grid = True


        if check_cur_var_grid:

            #print('tmp_cur_var_grid',tmp_cur_var_grid)
            #for tmp_var_grid in xarr_dict[tmp_datstr].keys():tmp_var_grid,var,var in xarr_dict[tmp_datstr][tmp_var_grid][ldi].variables.keys(),[ss for ss in xarr_dict[tmp_datstr][tmp_var_grid][ldi].variables.keys()]

            for tmp_var_grid in xarr_dict[tmp_datstr].keys():
                #print('tmp_var_grid',tmp_var_grid)
                if var in xarr_dict[tmp_datstr][tmp_var_grid][ldi].variables.keys():
                    #print('tmp_cur_var_grid before',tmp_cur_var_grid)
                    tmp_cur_var_grid = tmp_var_grid
                    #print('tmp_cur_var_grid after',tmp_cur_var_grid)

        tmp_cur_var_grid_lst.append(tmp_cur_var_grid)
        #print(tmp_cur_var_grid,tmp_cur_var_grid_lst)

    return tmp_cur_var_grid_lst


def LBC_iijj_ind(do_LBC_d,LBC_coord_d,var_grid,var, LBC_iijj_threshold = 1):
    """
    Find the index along the lateral boundary condition (LBC) rim nearest to the selected point.

    Used when Dataset 1 is a lateral boundary file, where data is stored as a
    1D list of boundary points rather than on a 2D grid.

    Parameters
    ----------
    do_LBC_d : dict
        {dataset number: bool}, whether that dataset is an LBC dataset.
    LBC_coord_d : dict
        LBC coordinates, LBC_coord_d[dataset number][LBC set]['nbi'/'nbj'/'nbr' + type].
    var_grid : dict
        var_grid['Dataset 1'][var] = list of grids.
    var : str
        Variable name.
    LBC_iijj_threshold : float
        Maximum distance (in grid points) to accept a boundary point.

    Returns
    -------
    ii, jj : int
        Index along the rim and 0, or ii masked if no point is within the threshold.

    Note
    ----
    Relies on ii and jj being defined at module level; only meaningful when Dataset 1 is an LBC dataset.

    Example
    -------
    >>> ii, jj = LBC_iijj_ind(do_LBC_d, LBC_coord_d, var_grid, var)
    """

    tmp_datstr = 'Dataset 1'
    th_d_ind = int(tmp_datstr[8:])
    if do_LBC_d[th_d_ind]:
        
        tmp_LBC_grid = var_grid[tmp_datstr][var][0]
        if tmp_LBC_grid == 'T': tmp_LBC_grid = 'T_1'
        
        LBC_set = int(tmp_LBC_grid[-1])
        LBC_type = tmp_LBC_grid[:-2]

        if LBC_type in ['T','U','V']:
            tmpLBCnbj = LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type.lower()]-1
            tmpLBCnbi = LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type.lower()]-1
        elif LBC_type in ['T_bt','U_bt','V_bt']:
            tmpLBCnbj =LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type[0].lower()][LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]-1
            tmpLBCnbi =LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type[0].lower()][LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]-1

                    
        LBC_dist_mat = np.sqrt((tmpLBCnbj - jj) **2  + (tmpLBCnbi - ii)**2)
        jj = 0
        if LBC_dist_mat.min()<LBC_iijj_threshold:
            ii = LBC_dist_mat.argmin()
        else:
            ii = np.ma.masked

    return ii,jj


def  LBC_regrid_ind_update_one_dataset(do_LBC_d,LBC_coord_d,thd,Dataset_lst,tmp_data_inst,tmp_LBC_data_out,tmp_datstr,tmp_cur_var_grid,grid_dict,var,var_grid):
    """
    Place lateral boundary condition (LBC) data for one dataset onto the model grid.

    If the data is on the LBC rim rather than the model grid (shape differs from
    gdept), it is inserted at the rim points of a masked array of the model grid shape,
    accounting for thinning. Otherwise the data is left as is.

    Parameters
    ----------
    do_LBC_d : dict
        {dataset number: bool}, whether the dataset is an LBC dataset.
    LBC_coord_d : dict
        LBC rim coordinates.
    thd : dict
        Thinning options.
    Dataset_lst : list of str
        Dataset names.
    tmp_data_inst : numpy.ndarray
        Data for this dataset (rim or model grid).
    tmp_LBC_data_out : numpy.ma.MaskedArray or None
        Array to fill in; created (fully masked) if None.
    tmp_datstr : str
        Dataset name.
    tmp_cur_var_grid : str
        Grid of the variable, e.g. 'T', 'U_bt'.
    grid_dict : dict
        Grid metrics (uses gdept for the shape).
    var : str
        Variable name.
    var_grid : dict
        Grids containing each variable.

    Returns
    -------
    tmp_data_inst : numpy.ndarray or numpy.ma.MaskedArray
        Data on the model grid.

    Example
    -------
    >>> data = LBC_regrid_ind_update_one_dataset(do_LBC_d, LBC_coord_d, thd, Dataset_lst, tmp_data_inst,
    ...     None, 'Dataset 1', 'T', grid_dict, var, var_grid)
    """

    th_d_ind = int(tmp_datstr[8:])
    #
    #
    #



    # if the this dataset is LBC
    if do_LBC_d[th_d_ind]:
        try:
            # if the data_inst is not the correct shape, i.e. is likely the LBC rather than the model grid
            if tmp_data_inst.shape[-2:] != grid_dict[tmp_datstr]['gdept'].shape[-2:]:
                
                # LBC_regrid_ind(LBC_coord_d,Dataset_lst,data_inst,grid_dict[tmp_datstr]['gdept'].shape,var_grid)
                # tmp_LBC_data_in = data_inst[tmp_datstr]

                tmp_LBC_grid = tmp_cur_var_grid
                if tmp_LBC_grid == 'T': tmp_LBC_grid = 'T_1'
                
                LBC_set = int(tmp_LBC_grid[-1])
                LBC_type = tmp_LBC_grid[:-2]

            
                tmp_LBC_data_in = tmp_data_inst



                if LBC_type in ['T','U','V']:
                    tmpLBCnbj = LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type.lower()] - 1 #[LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]
                    tmpLBCnbi = LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type.lower()] - 1#[LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]

                    tmpLBCnbj = tmpLBCnbj//thd[th_d_ind]['dy']
                    tmpLBCnbi = tmpLBCnbi//thd[th_d_ind]['dx']


                    if tmp_LBC_data_out is None:
                        tmp_LBC_data_out = np.ma.zeros(grid_dict[tmp_datstr]['gdept'].shape)*np.ma.masked                                
                    #tmp_LBC_data_out[:,LBC_coord_d[th_d_ind][LBC_set]['nbjt'], LBC_coord_d[th_d_ind][LBC_set]['nbit']] = tmp_LBC_data_in
                    tmp_LBC_data_out[:,tmpLBCnbj,tmpLBCnbi] = tmp_LBC_data_in
                elif LBC_type in ['T_bt','U_bt','V_bt']:
                    #Baltic SSH and U and V have a rim
                    full_rim = (LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type[0].lower()]).size == (tmp_LBC_data_in).size
                    if full_rim:
                        tmpLBCnbj =LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type[0].lower()]-1
                        tmpLBCnbi =LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type[0].lower()]-1
                    else:
                        tmpLBCnbj =LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type[0].lower()][LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]-1
                        tmpLBCnbi =LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type[0].lower()][LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]-1


                    tmpLBCnbj = tmpLBCnbj//thd[th_d_ind]['dy']
                    tmpLBCnbi = tmpLBCnbi//thd[th_d_ind]['dx']


                    if tmp_LBC_data_out is None:
                        tmp_LBC_data_out = np.ma.zeros(grid_dict[tmp_datstr]['gdept'].shape[1:])*np.ma.masked  
                    tmp_LBC_data_out[tmpLBCnbj,tmpLBCnbi] = tmp_LBC_data_in
                else:
                    pdb.set_trace()
                tmp_data_inst = tmp_LBC_data_out.copy()
                del(tmp_LBC_data_out)
        except:
            pdb.set_trace()

    return tmp_data_inst


def  LBC_regrid_ind(do_LBC_d,LBC_coord_d,Dataset_lst,data_inst,grid_dict,var,var_grid):
    """
    Place lateral boundary condition (LBC) data onto the model grid, for every LBC dataset.

    For each dataset flagged in do_LBC_d whose data is on the LBC rim (shape differs
    from the model grid), the data is inserted at the rim points of a masked array of
    the model grid shape. See LBC_regrid_ind_update_one_dataset for a single dataset.

    Parameters
    ----------
    do_LBC_d : dict
        {dataset number: bool}, whether the dataset is an LBC dataset.
    LBC_coord_d : dict
        LBC rim coordinates.
    Dataset_lst : list of str
        Dataset names.
    data_inst : dict
        Data per dataset name.
    grid_dict : dict
        Grid metrics (uses gdept for the shape).
    var : str
        Variable name.
    var_grid : dict
        Grids containing each variable.

    Returns
    -------
    dict
        data_inst with the LBC datasets on the model grid.

    Example
    -------
    >>> data_inst = LBC_regrid_ind(do_LBC_d, LBC_coord_d, Dataset_lst, data_inst, grid_dict, var, var_grid)
    """
    
    # loop throigh the datasets
    for tmp_datstr in  Dataset_lst:
        th_d_ind = int(tmp_datstr[8:])
        #print('do_LBC_d[th_d_ind]',do_LBC_d[th_d_ind])

        # if the this dataset is LBC
        if do_LBC_d[th_d_ind]:
            try:
                # if the data_inst is not the correct shape, i.e. is likely the LBC rather than the model grid
                if data_inst[tmp_datstr].shape[-2:] != grid_dict[tmp_datstr]['gdept'].shape[-2:]:
                    
                    # LBC_regrid_ind(LBC_coord_d,Dataset_lst,data_inst,grid_dict[tmp_datstr]['gdept'].shape,var_grid)
                    # tmp_LBC_data_in = data_inst[tmp_datstr]

                    tmp_LBC_grid = var_grid[tmp_datstr][var][0]
                    if tmp_LBC_grid == 'T': tmp_LBC_grid = 'T_1'
                    
                    LBC_set = int(tmp_LBC_grid[-1])
                    LBC_type = tmp_LBC_grid[:-2]

                
                    tmp_LBC_data_in = data_inst[tmp_datstr]



                    if LBC_type in ['T','U','V']:
                        tmpLBCnbj = LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type.lower()]-1
                        tmpLBCnbi = LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type.lower()]-1
                        tmp_LBC_data_out = np.ma.zeros(grid_dict[tmp_datstr]['gdept'].shape)*np.ma.masked                                
                        #tmp_LBC_data_out[:,LBC_coord_d[th_d_ind][LBC_set]['nbjt'], LBC_coord_d[th_d_ind][LBC_set]['nbit']] = tmp_LBC_data_in
                        tmp_LBC_data_out[:,tmpLBCnbj,tmpLBCnbi] = tmp_LBC_data_in
                    elif LBC_type in ['T_bt','U_bt','V_bt']:
                        tmpLBCnbj =LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type[0].lower()][LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]-1
                        tmpLBCnbi =LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type[0].lower()][LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]-1

                        tmp_LBC_data_out = np.ma.zeros(grid_dict[tmp_datstr]['gdept'].shape[1:])*np.ma.masked  
                        tmp_LBC_data_out[tmpLBCnbj,tmpLBCnbi] = tmp_LBC_data_in
                    else:
                        pdb.set_trace()
                    data_inst[tmp_datstr] = tmp_LBC_data_out.copy()
                    del(tmp_LBC_data_out)
            except:
                print('Incorrect LBC regridding, possibly using incorrect coord file, or rim width')
                pdb.set_trace()

    return data_inst


def reload_map_data_comb(var,z_meth,zz,zi, data_inst,var_dim,interp1d_ZwgtT,grid_dict,nav_lon,nav_lat,regrid_params,regrid_meth,thd,configd,Dataset_lst,use_xarray_gdept = False,Sec_regrid = False):
    """
    Create the 2D map data for every dataset, for the chosen depth method, on the Dataset 1 grid.

    Selects the 2D field from the 3D data (surface, near-bed, depth mean, depth slice or
    level index, depending on z_meth) and regrids secondary datasets onto Dataset 1's
    grid. 3D variables (var_dim 3) are already 2D.

    Parameters
    ----------
    var : str
        Variable name.
    z_meth : str
        Depth method: 'ss' (surface), 'nb' (near bed), 'df', 'zm', 'zx', 'zn', 'zd',
        'zs' (depth-averaged or statistical options), 'z_slice' or 'z_index'.
    zz : float
        Depth for 'z_slice'.
    zi : int
        Level index for 'z_index'.
    data_inst : dict
        Data per dataset name.
    var_dim : dict
        {variable: number of dimensions}.
    interp1d_ZwgtT : dict
        Cache of vertical interpolation weights per dataset and depth.
    grid_dict : dict
        Grid metrics per dataset.
    nav_lon, nav_lat : numpy.ndarray
        Longitude / latitude of the Dataset 1 grid.
    regrid_params : dict
        Regridding indices and weights per secondary dataset.
    regrid_meth : int
        Regridding method (1 = nearest neighbour, 2 = bilinear).
    thd : dict
        Thinning options.
    configd : dict
        Configuration per dataset number.
    Dataset_lst : list of str
        Dataset names.
    use_xarray_gdept : bool
        Whether depths are xarray arrays.
    Sec_regrid : bool
        Also keep the un-regridded secondary data, under 'Dataset N_Sec_regrid'.

    Returns
    -------
    dict
        map_dat_dict['Dataset N'] = 2D field, plus 'x' and 'y' (nav_lon, nav_lat).

    Example
    -------
    >>> map_dat_dict = reload_map_data_comb(var, z_meth, zz, zi, data_inst, var_dim, interp1d_ZwgtT,
    ...     grid_dict, lon_d[1], lat_d[1], regrid_params, regrid_meth, thd, configd, Dataset_lst,
    ...     use_xarray_gdept=use_xarray_gdept, Sec_regrid=Sec_regrid)
    """

    if var_dim[var] == 3:
        map_dat_dict = reload_map_data_comb_2d(data_inst,regrid_params,regrid_meth ,thd,configd,Dataset_lst,Sec_regrid = Sec_regrid)

    else:
        if z_meth == 'z_slice':
            map_dat_dict = reload_map_data_comb_zmeth_zslice(zz, data_inst,interp1d_ZwgtT,grid_dict,regrid_params,regrid_meth ,thd,configd,Dataset_lst,use_xarray_gdept = use_xarray_gdept,Sec_regrid = Sec_regrid)
        elif z_meth in ['nb','df','zm','zx','zn','zd','zs']:
            map_dat_dict = reload_map_data_comb_zmeth_nb_df_zm_3d(z_meth, data_inst,grid_dict,regrid_params,regrid_meth ,thd,configd,Dataset_lst,Sec_regrid = Sec_regrid)
        elif z_meth in ['ss']:
            map_dat_dict = reload_map_data_comb_zmeth_ss_3d(data_inst,regrid_params,regrid_meth,thd,configd,Dataset_lst,Sec_regrid = Sec_regrid)
        elif z_meth == 'z_index':
            map_dat_dict = reload_map_data_comb_zmeth_zindex(data_inst,zi,regrid_params,regrid_meth,thd,configd,Dataset_lst,Sec_regrid = Sec_regrid)
        else:
            print('z_meth not supported:',z_meth)
            pdb.set_trace()

    map_dat_dict['x'] = nav_lon
    map_dat_dict['y'] = nav_lat

    return map_dat_dict


def reload_map_data_comb_2d(data_inst,regrid_params,regrid_meth,thd,configd,Dataset_lst,Sec_regrid = False): # ,
    """
    Create map data for 2D variables, regridding secondary datasets onto the Dataset 1 grid.

    Parameters
    ----------
    data_inst : dict
        2D data per dataset name.
    regrid_params : dict
        Regridding indices and weights per secondary dataset.
    regrid_meth : int
        Regridding method (1 = nearest neighbour, 2 = bilinear).
    thd : dict
        Thinning options.
    configd : dict
        Configuration per dataset number.
    Dataset_lst : list of str
        Dataset names.
    Sec_regrid : bool
        Also keep the un-regridded secondary data as 'Dataset N_Sec_regrid'.

    Returns
    -------
    dict
        map_dat_dict['Dataset N'] = 2D field on the Dataset 1 grid.

    Example
    -------
    >>> map_dat_dict = reload_map_data_comb_2d(data_inst, regrid_params, regrid_meth, thd, configd, Dataset_lst)
    """
    #Dataset_lst = [ss for ss in data_inst.keys()]
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')  

    map_dat_dict= {}
    map_dat_dict['Dataset 1'] = data_inst['Dataset 1']
    for tmp_datstr in Dataset_lst_secondary:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        tmp_map_data = data_inst[tmp_datstr]
        map_dat_dict[tmp_datstr] = regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,tmp_map_data)
        if Sec_regrid: map_dat_dict[tmp_datstr + '_Sec_regrid'] = tmp_map_data


    
    sub_mark('2d: select + regrid all datasets')
    return map_dat_dict


def reload_map_data_comb_zmeth_ss_3d(data_inst,regrid_params,regrid_meth,thd,configd,Dataset_lst,Sec_regrid = False):
    """
    Create map data of the surface level of 3D variables (z_meth 'ss'), regridding secondary datasets to Dataset 1.

    Parameters
    ----------
    data_inst : dict
        3D (depth, y, x) data per dataset name.
    regrid_params : dict
        Regridding indices and weights per secondary dataset.
    regrid_meth : int
        Regridding method (1 = nearest neighbour, 2 = bilinear).
    thd : dict
        Thinning options.
    configd : dict
        Configuration per dataset number.
    Dataset_lst : list of str
        Dataset names.
    Sec_regrid : bool
        Also keep the un-regridded secondary data as 'Dataset N_Sec_regrid'.

    Returns
    -------
    dict
        map_dat_dict['Dataset N'] = surface field.

    Example
    -------
    >>> map_dat_dict = reload_map_data_comb_zmeth_ss_3d(data_inst, regrid_params, regrid_meth, thd, configd, Dataset_lst)
    """
    #Dataset_lst = [ss for ss in data_inst.keys()]
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')  

    map_dat_dict= {}
    map_dat_dict['Dataset 1'] = data_inst['Dataset 1'][0]
    for tmp_datstr in Dataset_lst_secondary:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        tmp_map_data = data_inst[tmp_datstr][0]
        map_dat_dict[tmp_datstr] = regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,tmp_map_data)
        if Sec_regrid: map_dat_dict[tmp_datstr + '_Sec_regrid'] = tmp_map_data
        #pdb.set_trace()


    sub_mark('ss: select + regrid all datasets')
    return map_dat_dict


def reload_map_data_comb_zmeth_nb_df_zm_3d(z_meth, data_inst,grid_dict,regrid_params,regrid_meth,thd,configd,Dataset_lst,Sec_regrid = False):
    """
    Create map data from 3D variables using a depth reduction method, regridding secondary datasets to Dataset 1.

    Reduces each dataset's 3D field to 2D by z_meth (near-bed 'nb', or depth
    mean/extremes etc. 'df', 'zm', 'zx', 'zn', 'zd', 'zs'), using that dataset's grid metrics.

    Parameters
    ----------
    z_meth : str
        Depth method.
    data_inst : dict
        3D (depth, y, x) data per dataset name.
    grid_dict : dict
        Grid metrics per dataset (e.g. gdept, e3t, tmask).
    regrid_params : dict
        Regridding indices and weights per secondary dataset.
    regrid_meth : int
        Regridding method (1 = nearest neighbour, 2 = bilinear).
    thd : dict
        Thinning options.
    configd : dict
        Configuration per dataset number.
    Dataset_lst : list of str
        Dataset names.
    Sec_regrid : bool
        Also keep the un-regridded secondary data as 'Dataset N_Sec_regrid'.

    Returns
    -------
    dict
        map_dat_dict['Dataset N'] = 2D field.

    Example
    -------
    >>> map_dat_dict = reload_map_data_comb_zmeth_nb_df_zm_3d('nb', data_inst, grid_dict,
    ...     regrid_params, regrid_meth, thd, configd, Dataset_lst)
    """
    #Dataset_lst = [ss for ss in data_inst.keys()]
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')  

    map_dat_dict= {}


    # load files
    map_dat_3d_1 = data_inst['Dataset 1'].copy()
    

    # process onto 2d levels
    if z_meth in ['nb']:
        map_dat_nb_1 = nearbed_int_index_val(map_dat_3d_1)
    elif z_meth == 'df':
        map_dat_ss_1 = map_dat_3d_1[0]
        map_dat_nb_1 = nearbed_int_index_val(map_dat_3d_1)
        map_dat_df_1 = map_dat_ss_1 - map_dat_nb_1
        del(map_dat_ss_1)
        del(map_dat_nb_1)
    elif z_meth == 'zm':
        map_dat_zm_1 = weighted_depth_mean_masked_var(map_dat_3d_1,grid_dict['Dataset 1']['e3t'])
    elif z_meth == 'zx':
        map_dat_zx_1 = map_dat_3d_1.max(axis = 0)
        #map_dat_zx_1 = map_dat_3d_1[:-3].max(axis = 0)
    elif z_meth == 'zn':
        map_dat_zn_1 = map_dat_3d_1.min(axis = 0)
    elif z_meth == 'zd': #  z despike

        #effectively high pass filter the data
        map_dat_3d_1_hpf = map_dat_3d_1[1:-1] - ((map_dat_3d_1[0:-2] + 2*map_dat_3d_1[1:-1] + map_dat_3d_1[2:])/4)
        
        zzzwgt = np.ones((map_dat_3d_1_hpf.shape[0]))
        zzzwgt[1::2] = -1
        map_dat_zd_1 = np.abs((map_dat_3d_1_hpf.T*zzzwgt).T.mean(axis = 0))
        del(map_dat_3d_1_hpf)
    elif z_meth == 'zs':
        map_dat_zs_1 = map_dat_3d_1.std(axis = 0)
    del(map_dat_3d_1)


    if   z_meth == 'nb': map_dat_dict['Dataset 1'] = map_dat_nb_1
    elif z_meth == 'df': map_dat_dict['Dataset 1'] = map_dat_df_1 # map_dat_ss_1 - map_dat_nb_1
    elif z_meth == 'zm': map_dat_dict['Dataset 1'] = map_dat_zm_1
    elif z_meth == 'zx': map_dat_dict['Dataset 1'] = map_dat_zx_1
    elif z_meth == 'zn': map_dat_dict['Dataset 1'] = map_dat_zn_1
    elif z_meth == 'zd': map_dat_dict['Dataset 1'] = map_dat_zd_1
    elif z_meth == 'zs': map_dat_dict['Dataset 1'] = map_dat_zs_1

    for tmp_datstr in Dataset_lst_secondary:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
    
        map_dat_3d_2 = np.ma.masked_invalid(data_inst[tmp_datstr].copy())

        if z_meth == 'nb': 
            map_dat_nb_2 = nearbed_int_index_val(map_dat_3d_2)
        elif z_meth == 'df': 
            map_dat_ss_2 = map_dat_3d_2[0]
            map_dat_nb_2 = nearbed_int_index_val(map_dat_3d_2)
            map_dat_df_2 = map_dat_ss_2 - map_dat_nb_2
        elif z_meth == 'zm': 
            map_dat_zm_2 = weighted_depth_mean_masked_var(map_dat_3d_2,grid_dict[tmp_datstr]['e3t'])
        elif z_meth == 'zx': 
            map_dat_zx_2 = map_dat_3d_2.max(axis = 0)
            #map_dat_zx_2 = map_dat_3d_2[:-3].max(axis = 0)
        elif z_meth == 'zn': 
            map_dat_zn_2 = map_dat_3d_2.min(axis = 0)
        elif z_meth == 'zd': # z despike
            #effectively high pass filter the data
            map_dat_3d_2_hpf = map_dat_3d_2[1:-1] - ((map_dat_3d_2[0:-2] + 2*map_dat_3d_2[1:-1] + map_dat_3d_2[2:])/4)
            
            zzzwgt = np.ones((map_dat_3d_2_hpf.shape[0]))
            zzzwgt[1::2] = -1
            map_dat_zd_2 = np.abs((map_dat_3d_2_hpf.T*zzzwgt).T.mean(axis = 0))
            del(map_dat_3d_2_hpf)
        elif z_meth == 'zs': 
            map_dat_zs_2 = map_dat_3d_2.std(axis = 0)
        del(map_dat_3d_2)
        if   z_meth == 'nb': map_dat_dict[tmp_datstr] = regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,map_dat_nb_2)
        elif z_meth == 'df': map_dat_dict[tmp_datstr] = regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,map_dat_df_2)
        elif z_meth == 'zm': map_dat_dict[tmp_datstr] = regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,map_dat_zm_2)
        elif z_meth == 'zx': map_dat_dict[tmp_datstr] = regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,map_dat_zx_2)
        elif z_meth == 'zn': map_dat_dict[tmp_datstr] = regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,map_dat_zn_2)
        elif z_meth == 'zd': map_dat_dict[tmp_datstr] = regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,map_dat_zd_2)
        elif z_meth == 'zs': map_dat_dict[tmp_datstr] = regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,map_dat_zs_2)

        if Sec_regrid:
            if   z_meth == 'nb': map_dat_dict[tmp_datstr + '_Sec_regrid'] = map_dat_nb_2
            elif z_meth == 'df': map_dat_dict[tmp_datstr + '_Sec_regrid'] = map_dat_df_2
            elif z_meth == 'zm': map_dat_dict[tmp_datstr + '_Sec_regrid'] = map_dat_zm_2
            elif z_meth == 'zx': map_dat_dict[tmp_datstr + '_Sec_regrid'] = map_dat_zx_2
            elif z_meth == 'zn': map_dat_dict[tmp_datstr + '_Sec_regrid'] = map_dat_zn_2
            elif z_meth == 'zd': map_dat_dict[tmp_datstr + '_Sec_regrid'] = map_dat_zd_2
            elif z_meth == 'zs': map_dat_dict[tmp_datstr + '_Sec_regrid'] = map_dat_zs_2
        
    sub_mark('nb/df/zm: select + regrid all datasets')
    return map_dat_dict


def reload_map_data_comb_zmeth_zslice(zz, data_inst,interp1d_ZwgtT,grid_dict,regrid_params,regrid_meth,thd,configd,Dataset_lst,use_xarray_gdept = False,Sec_regrid = False):
    """
    Create map data on a fixed depth (z_meth 'z_slice'), regridding secondary datasets to Dataset 1.

    Each dataset's 3D field is interpolated vertically to depth zz, using weights
    cached in interp1d_ZwgtT (created if not already present).

    Parameters
    ----------
    zz : float
        Depth (m) to interpolate to.
    data_inst : dict
        3D (depth, y, x) data per dataset name.
    interp1d_ZwgtT : dict
        Cache of vertical interpolation weights, interp1d_ZwgtT['Dataset N'][zz]; updated in place.
    grid_dict : dict
        Grid metrics per dataset (gdept).
    regrid_params : dict
        Regridding indices and weights per secondary dataset.
    regrid_meth : int
        Regridding method (1 = nearest neighbour, 2 = bilinear).
    thd : dict
        Thinning options.
    configd : dict
        Configuration per dataset number.
    Dataset_lst : list of str
        Dataset names.
    use_xarray_gdept : bool
        Whether depths are xarray arrays.
    Sec_regrid : bool
        Also keep the un-regridded secondary data as 'Dataset N_Sec_regrid'.

    Returns
    -------
    dict
        map_dat_dict['Dataset N'] = 2D field at depth zz.

    Example
    -------
    >>> map_dat_dict = reload_map_data_comb_zmeth_zslice(100., data_inst, interp1d_ZwgtT, grid_dict,
    ...     regrid_params, regrid_meth, thd, configd, Dataset_lst)
    """
    #Dataset_lst = [ss for ss in data_inst.keys()]
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')  

    map_dat_dict= {}


    if zz not in interp1d_ZwgtT['Dataset 1'].keys():
        interp1d_ZwgtT['Dataset 1'][zz] = interp1dmat_create_weight(grid_dict['Dataset 1']['gdept'],zz,use_xarray_gdept = use_xarray_gdept)
    sub_mark('zslice Dataset 1: interp weights')


    # interp1dmat_wgt only reads the two levels around zz, so mask the 2D result, rather than copying and masking the whole 3D array
    map_dat_3d_1 = np.ma.asanyarray(data_inst['Dataset 1'])
    sub_mark('zslice Dataset 1: wrap 3D')


    map_dat_dict['Dataset 1'] =  np.ma.masked_invalid(interp1dmat_wgt(map_dat_3d_1,interp1d_ZwgtT['Dataset 1'][zz]))
    sub_mark('zslice Dataset 1: vertical interp + mask 2D')

    #if load_2nd_files:
    #    map_dat_3d_2 = np.ma.masked_invalid(data_inst['Dataset 2'])
    #else:
    #    map_dat_3d_2 = map_dat_3d_1


    
    for tmp_datstr in Dataset_lst_secondary:
        map_dat_3d_2 = np.ma.asanyarray(data_inst[tmp_datstr])
        sub_mark('zslice %s: wrap 3D'%tmp_datstr)
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
    
        if zz not in interp1d_ZwgtT[tmp_datstr].keys(): 
            interp1d_ZwgtT[tmp_datstr][zz] = interp1dmat_create_weight(grid_dict[tmp_datstr]['gdept'],zz,use_xarray_gdept = use_xarray_gdept)
        sub_mark('zslice %s: interp weights'%tmp_datstr)
        #pdb.set_trace()
        tmp_map_data = np.ma.masked_invalid(interp1dmat_wgt(map_dat_3d_2,interp1d_ZwgtT[tmp_datstr][zz]))
        sub_mark('zslice %s: vertical interp + mask 2D'%tmp_datstr)
        #pdb.set_trace()
        map_dat_dict[tmp_datstr] = np.ma.masked_invalid(regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,tmp_map_data))
        sub_mark('zslice %s: regrid_2nd'%tmp_datstr)
        if Sec_regrid: map_dat_dict[tmp_datstr + '_Sec_regrid'] = tmp_map_data
       

    return map_dat_dict


def reload_map_data_comb_zmeth_zindex(data_inst,zi,regrid_params,regrid_meth,thd,configd,Dataset_lst,Sec_regrid = False):
    """
    Create map data for a given model level index (z_meth 'z_index'), regridding secondary datasets to Dataset 1.

    Parameters
    ----------
    data_inst : dict
        3D (depth, y, x) data per dataset name.
    zi : int
        Level index to extract.
    regrid_params : dict
        Regridding indices and weights per secondary dataset.
    regrid_meth : int
        Regridding method (1 = nearest neighbour, 2 = bilinear).
    thd : dict
        Thinning options.
    configd : dict
        Configuration per dataset number.
    Dataset_lst : list of str
        Dataset names.
    Sec_regrid : bool
        Also keep the un-regridded secondary data as 'Dataset N_Sec_regrid'.

    Returns
    -------
    dict
        map_dat_dict['Dataset N'] = masked 2D field at level zi.

    Example
    -------
    >>> map_dat_dict = reload_map_data_comb_zmeth_zindex(data_inst, 10, regrid_params, regrid_meth, thd, configd, Dataset_lst)
    """
    #Dataset_lst = [ss for ss in data_inst.keys()]
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')  

    map_dat_dict= {}


    map_dat_dict['Dataset 1'] = np.ma.masked_invalid(data_inst['Dataset 1'][zi])
    for tmp_datstr in Dataset_lst_secondary:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        tmp_map_data = data_inst[tmp_datstr][zi]
        map_dat_dict[tmp_datstr] = np.ma.masked_invalid(regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,tmp_map_data))
        if Sec_regrid: map_dat_dict[tmp_datstr + '_Sec_regrid'] = tmp_map_data


    sub_mark('z_index: select + regrid all datasets')
    return map_dat_dict


def reload_ew_data_comb(ii_in,jj_in, data_inst, lon_d, lat_d, grid_dict,n_dim_in,regrid_meth, iijj_ind,Dataset_lst,configd):
    """
    Create the east-west cross-section (along row jj) of the data for every dataset.

    Dataset 1 is extracted along row jj_in; secondary datasets are extracted along
    the matching row of their own grid (from iijj_ind) as well as on Dataset 1's.
    Returns the slices together with x (longitude) and y (depth) coordinates.

    Parameters
    ----------
    ii_in, jj_in : int
        Selected column and row on the Dataset 1 grid.
    data_inst : dict
        Data per dataset name (2D or 3D).
    lon_d, lat_d : dict
        Longitude / latitude per dataset number.
    grid_dict : dict
        Grid metrics per dataset.
    n_dim_in : int
        Number of dimensions of the variable (3 or 4).
    regrid_meth : int
        Regridding method (1 = nearest neighbour, 2 = bilinear).
    iijj_ind : dict
        Matching i, j indices of the selected point on each secondary dataset's grid.
    Dataset_lst : list of str
        Dataset names.
    configd : dict
        Configuration per dataset number.

    Returns
    -------
    dict
        ew_slice_dict with 'x', 'y', 'Sec Grid' and the slice for each 'Dataset N'.

    Example
    -------
    >>> ew_slice_dict = reload_ew_data_comb(ii, jj, data_inst, lon_d, lat_d, grid_dict, var_dim[var],
    ...     regrid_meth, iijj_ind, Dataset_lst, configd)
    """
    #Dataset_lst = [ss for ss in data_inst.keys()]
    # nav_lon, nav_lat = lon_d[1], lat_d[1]
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')  
    '''
    reload the data for the E-W cross-section


    '''
    ii,jj = ii_in,jj_in

    ew_slice_dict = {}



    ew_slice_dict['x'] =  lon_d[1][jj,:].copy()
    ew_slice_dict['y'] =  grid_dict['Dataset 1']['gdept'][:,jj,:].copy()
    ew_slice_dict['Sec Grid'] = {}
    for tmp_datstr in Dataset_lst:
        ew_slice_dict['Sec Grid'][tmp_datstr] = {}
    





    if n_dim_in == 3:   
        ew_slice_dict['Dataset 1'] = np.ma.masked_invalid(data_inst['Dataset 1'][jj,:]).copy()
    elif n_dim_in == 4:   
        ew_slice_dict['Dataset 1'] = np.ma.masked_invalid(data_inst['Dataset 1'][:,jj,:]).copy()


    ew_slice_dict['Sec Grid']['Dataset 1']['x'] = ew_slice_dict['x'].copy()
    ew_slice_dict['Sec Grid']['Dataset 1']['y'] = ew_slice_dict['y'].copy()
    ew_slice_dict['Sec Grid']['Dataset 1']['data'] = ew_slice_dict['Dataset 1'].copy()
    ew_slice_dict['Sec Grid']['Dataset 1']['lon'] = lon_d[1][jj,:].copy()
    ew_slice_dict['Sec Grid']['Dataset 1']['lat'] = lat_d[1][jj,:].copy()




    for tmp_datstr in Dataset_lst_secondary:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])



        #if configd[th_d_ind] == configd[1]: #if configd[th_d_ind] is None:

        if (configd[th_d_ind].upper() == configd[1].upper())|(configd[th_d_ind].split('_')[0].upper() == configd[1].split('_')[0].upper()):
            if n_dim_in == 3:   
                ew_slice_dict[tmp_datstr] = np.ma.masked_invalid(data_inst[tmp_datstr][jj,:]).copy()
            elif n_dim_in == 4:   
                ew_slice_dict[tmp_datstr] = np.ma.masked_invalid(data_inst[tmp_datstr][:,jj,:]).copy()
            
            ew_slice_dict['Sec Grid'][tmp_datstr]['x'] = ew_slice_dict['x'].copy()
            ew_slice_dict['Sec Grid'][tmp_datstr]['y'] = ew_slice_dict['y'].copy()
            ew_slice_dict['Sec Grid'][tmp_datstr]['data'] = ew_slice_dict[tmp_datstr].copy()


        else:

            ew_ii_2nd_ind,ew_jj_2nd_ind,ew_bl_jj_ind_final,ew_bl_ii_ind_final,ew_wgt = iijj_ind[tmp_datstr]['ew_ii'],iijj_ind[tmp_datstr]['ew_jj'], iijj_ind[tmp_datstr]['ew_bl_jj'],iijj_ind[tmp_datstr]['ew_bl_ii'],iijj_ind[tmp_datstr]['ew_wgt']

            if regrid_meth == 1:
                if n_dim_in == 3:   
                    tmpdat_ew_slice = np.ma.masked_invalid(data_inst[tmp_datstr][ew_jj_2nd_ind,ew_ii_2nd_ind].T)
                elif n_dim_in == 4: 
                    tmpdat_ew_slice = np.ma.masked_invalid(data_inst[tmp_datstr][:,ew_jj_2nd_ind,ew_ii_2nd_ind].T)  
            elif regrid_meth == 2:  
                if n_dim_in == 3: 
                    tmp_data_inst_2_bl = data_inst[tmp_datstr][ew_bl_jj_ind_final,ew_bl_ii_ind_final]
                    tmp_ew_wgt = ew_wgt.copy()
                    tmp_ew_wgt.mask = tmp_ew_wgt.mask | tmp_data_inst_2_bl.mask
                    tmpdat_ew_slice = ((tmp_data_inst_2_bl* tmp_ew_wgt).sum(axis = 0)/tmp_ew_wgt.sum(axis = 0)).T           
                elif n_dim_in == 4:  
                    tmp_data_inst_2_bl = data_inst[tmp_datstr][:,ew_bl_jj_ind_final,ew_bl_ii_ind_final]
                    tmp_ew_wgt = ew_wgt.copy()
                    tmp_ew_wgt.mask = tmp_ew_wgt.mask | tmp_data_inst_2_bl.mask
                    tmpdat_ew_slice = ((tmp_data_inst_2_bl* tmp_ew_wgt).sum(axis = 1)/tmp_ew_wgt.sum(axis = 0)).T


            if n_dim_in == 3: 
                #tmpdat_ew_gdept=grid_dict[tmp_datstr]['gdept'][:,ew_jj_2nd_ind,ew_ii_2nd_ind].T
                #ew_slice_dict[tmp_datstr] = np.ma.zeros(data_inst['Dataset 1'].shape[0::2])*np.ma.masked
                #for i_i,(tmpdat,tmpz,tmpzorig) in enumerate(zip(tmpdat_ew_slice,tmpdat_ew_gdept,ew_slice_dict['y'].T)):ew_slice_dict[tmp_datstr][:,i_i] = np.ma.masked_invalid(np.interp(tmpzorig, tmpz, np.ma.array(tmpdat.copy(),fill_value=np.nan).filled()  ))
                ew_slice_dict[tmp_datstr] = tmpdat_ew_slice
            #pdb.set_trace()
            if n_dim_in == 4: 
                tmpdat_ew_gdept=grid_dict[tmp_datstr]['gdept'][:,ew_jj_2nd_ind,ew_ii_2nd_ind].T
                ew_slice_dict[tmp_datstr] = np.ma.zeros(data_inst['Dataset 1'].shape[0::2])*np.ma.masked
                for i_i,(tmpdat,tmpz,tmpzorig) in enumerate(zip(tmpdat_ew_slice,tmpdat_ew_gdept,ew_slice_dict['y'].T)):
                    ew_slice_dict[tmp_datstr][:,i_i] = np.ma.masked_invalid(np.interp(tmpzorig, tmpz, np.ma.array(tmpdat.copy(),fill_value=np.nan).filled()  ))
            if np.ma.is_masked(iijj_ind[tmp_datstr]['jj']):
                ew_slice_dict['Sec Grid'][tmp_datstr]['x'] = ew_slice_dict['x'].copy()
                ew_slice_dict['Sec Grid'][tmp_datstr]['y'] = ew_slice_dict['y'].copy()
                ew_slice_dict['Sec Grid'][tmp_datstr]['data'] = ew_slice_dict['Dataset 1'].copy()*np.ma.masked
                ew_slice_dict['Sec Grid'][tmp_datstr]['lon'] = ew_slice_dict['x'].copy()*np.ma.masked
                ew_slice_dict['Sec Grid'][tmp_datstr]['lat'] = ew_slice_dict['x'].copy()*np.ma.masked
            else:
                ew_slice_dict['Sec Grid'][tmp_datstr]['x'] = lon_d[th_d_ind][iijj_ind[tmp_datstr]['jj'],:].copy()
                ew_slice_dict['Sec Grid'][tmp_datstr]['y'] = grid_dict[tmp_datstr]['gdept'][:,iijj_ind[tmp_datstr]['jj'],:].copy()
                ew_slice_dict['Sec Grid'][tmp_datstr]['data'] = np.ma.masked_invalid(data_inst[tmp_datstr].T[:,iijj_ind[tmp_datstr]['jj']].T).copy()
                ew_slice_dict['Sec Grid'][tmp_datstr]['lon'] = lon_d[th_d_ind][iijj_ind[tmp_datstr]['jj'],:].copy()
                ew_slice_dict['Sec Grid'][tmp_datstr]['lat'] = lat_d[th_d_ind][iijj_ind[tmp_datstr]['jj'],:].copy()



    #pdb.set_trace()
    return ew_slice_dict


def reload_ns_data_comb(ii_in,jj_in, data_inst, lon_d, lat_d, grid_dict, n_dim_in,regrid_meth,iijj_ind,Dataset_lst,configd):       
    """
    Create the north-south cross-section (along column ii) of the data for every dataset.

    Dataset 1 is extracted along column ii_in; secondary datasets are extracted along
    the matching column of their own grid (from iijj_ind) as well as on Dataset 1's.
    Returns the slices together with x (latitude) and y (depth) coordinates.

    Parameters
    ----------
    ii_in, jj_in : int
        Selected column and row on the Dataset 1 grid.
    data_inst : dict
        Data per dataset name (2D or 3D).
    lon_d, lat_d : dict
        Longitude / latitude per dataset number.
    grid_dict : dict
        Grid metrics per dataset.
    n_dim_in : int
        Number of dimensions of the variable (3 or 4).
    regrid_meth : int
        Regridding method (1 = nearest neighbour, 2 = bilinear).
    iijj_ind : dict
        Matching i, j indices of the selected point on each secondary dataset's grid.
    Dataset_lst : list of str
        Dataset names.
    configd : dict
        Configuration per dataset number.

    Returns
    -------
    dict
        ns_slice_dict with 'x', 'y', 'Sec Grid' and the slice for each 'Dataset N'.

    Example
    -------
    >>> ns_slice_dict = reload_ns_data_comb(ii, jj, data_inst, lon_d, lat_d, grid_dict, var_dim[var],
    ...     regrid_meth, iijj_ind, Dataset_lst, configd)
    """
#def reload_ns_data_comb(ii_in,jj_in, data_inst, nav_lon, nav_lat, grid_dict, n_dim_in,regrid_meth,iijj_ind,Dataset_lst,configd):        
    #Dataset_lst = [ss for ss in data_inst.keys()]      
    #nav_lon, nav_lat = lon_d[1], lat_d[1]
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')  
    '''
    reload the data for the N-S cross-section

    '''
    ii,jj = ii_in,jj_in



    ns_slice_dict = {}
   
    ns_slice_dict['x'] =  lat_d[1][:,ii].copy()
    ns_slice_dict['y'] =  grid_dict['Dataset 1']['gdept'][:,:,ii].copy()
    ns_slice_dict['Sec Grid'] = {}
    for tmp_datstr in Dataset_lst:
        ns_slice_dict['Sec Grid'][tmp_datstr] = {}
    


    if n_dim_in == 3:   
        ns_slice_dict['Dataset 1'] = np.ma.masked_invalid(data_inst['Dataset 1'][:,ii]).copy()
    elif n_dim_in == 4:   
        ns_slice_dict['Dataset 1'] = np.ma.masked_invalid(data_inst['Dataset 1'][:,:,ii]).copy()



    ns_slice_dict['Sec Grid']['Dataset 1']['x'] = ns_slice_dict['x'].copy()
    ns_slice_dict['Sec Grid']['Dataset 1']['y'] = ns_slice_dict['y'].copy()
    ns_slice_dict['Sec Grid']['Dataset 1']['data'] = ns_slice_dict['Dataset 1'].copy()
    ns_slice_dict['Sec Grid']['Dataset 1']['lon'] = lon_d[1][:,ii].copy()
    ns_slice_dict['Sec Grid']['Dataset 1']['lat'] = lat_d[1][:,ii].copy()

    for tmp_datstr in Dataset_lst_secondary:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])




        #if configd[th_d_ind] == configd[1]: #if configd[th_d_ind] is None:
            
        if (configd[th_d_ind].upper() == configd[1].upper())|(configd[th_d_ind].split('_')[0].upper() == configd[1].split('_')[0].upper()):
            #ns_slice_dict[tmp_datstr] = np.ma.masked_invalid(data_inst[tmp_datstr][:,:,ii])


            if n_dim_in == 3:   
                ns_slice_dict[tmp_datstr] = np.ma.masked_invalid(data_inst[tmp_datstr][:,ii]).copy()
            elif n_dim_in == 4:   
                ns_slice_dict[tmp_datstr] = np.ma.masked_invalid(data_inst[tmp_datstr][:,:,ii]).copy()


            ns_slice_dict['Sec Grid'][tmp_datstr]['x'] = ns_slice_dict['x'].copy()
            ns_slice_dict['Sec Grid'][tmp_datstr]['y'] = ns_slice_dict['y'].copy()
            ns_slice_dict['Sec Grid'][tmp_datstr]['data'] = ns_slice_dict[tmp_datstr].copy()




            
        else:
            

            ns_ii_2nd_ind,ns_jj_2nd_ind,ns_bl_jj_ind_final,ns_bl_ii_ind_final,ns_wgt = iijj_ind[tmp_datstr]['ns_ii'],iijj_ind[tmp_datstr]['ns_jj'], iijj_ind[tmp_datstr]['ns_bl_jj'],iijj_ind[tmp_datstr]   ['ns_bl_ii'],iijj_ind[tmp_datstr]['ns_wgt']
            if regrid_meth == 1:
                if n_dim_in == 3:  
                    tmpdat_ns_slice = np.ma.masked_invalid(data_inst[tmp_datstr][ns_jj_2nd_ind,ns_ii_2nd_ind].T)
                elif n_dim_in == 4:    
                    tmpdat_ns_slice = np.ma.masked_invalid(data_inst[tmp_datstr][:,ns_jj_2nd_ind,ns_ii_2nd_ind].T)
            elif regrid_meth == 2:
                if n_dim_in == 3:  
                    tmp_data_inst_2_bl = data_inst[tmp_datstr][ns_bl_jj_ind_final,ns_bl_ii_ind_final]
                    tmp_ns_wgt = ns_wgt.copy()
                    tmp_ns_wgt.mask = tmp_ns_wgt.mask | tmp_data_inst_2_bl.mask
                    tmpdat_ns_slice = ((tmp_data_inst_2_bl* tmp_ns_wgt).sum(axis = 0)/tmp_ns_wgt.sum(axis = 0)).T
                elif n_dim_in == 4:  
                    tmp_data_inst_2_bl = data_inst[tmp_datstr][:,ns_bl_jj_ind_final,ns_bl_ii_ind_final]
                    tmp_ns_wgt = ns_wgt.copy()
                    tmp_ns_wgt.mask = tmp_ns_wgt.mask | tmp_data_inst_2_bl.mask
                    tmpdat_ns_slice = ((tmp_data_inst_2_bl* tmp_ns_wgt).sum(axis = 1)/tmp_ns_wgt.sum(axis = 0)).T

            if n_dim_in == 3:                  
                #pdb.set_trace()
                #tmpdat_ns_gdept = grid_dict[tmp_datstr]['gdept'][:,ns_jj_2nd_ind,ns_ii_2nd_ind].T
                #ns_slice_dict[tmp_datstr] = np.ma.zeros(data_inst['Dataset 1'].shape[0:2])*np.ma.masked
                #for i_i,(tmpdat,tmpz,tmpzorig) in enumerate(zip(tmpdat_ns_slice,tmpdat_ns_gdept,ns_slice_dict['y'].T)):ns_slice_dict[tmp_datstr][:,i_i] = np.ma.masked_invalid(np.interp(tmpzorig, tmpz, np.ma.array(tmpdat.copy(),fill_value=np.nan).filled()  ))
                ns_slice_dict[tmp_datstr] = tmpdat_ns_slice


            elif n_dim_in == 4:  
                tmpdat_ns_gdept = grid_dict[tmp_datstr]['gdept'][:,ns_jj_2nd_ind,ns_ii_2nd_ind].T
                ns_slice_dict[tmp_datstr] = np.ma.zeros(data_inst['Dataset 1'].shape[0:2])*np.ma.masked
                for i_i,(tmpdat,tmpz,tmpzorig) in enumerate(zip(tmpdat_ns_slice,tmpdat_ns_gdept,ns_slice_dict['y'].T)):ns_slice_dict[tmp_datstr][:,i_i] = np.ma.masked_invalid(np.interp(tmpzorig, tmpz, np.ma.array(tmpdat.copy(),fill_value=np.nan).filled()  ))
            if np.ma.is_masked(iijj_ind[tmp_datstr]['ii']):
                ns_slice_dict['Sec Grid'][tmp_datstr]['x'] = ns_slice_dict['x'].copy()
                ns_slice_dict['Sec Grid'][tmp_datstr]['y'] = ns_slice_dict['y'].copy()
                ns_slice_dict['Sec Grid'][tmp_datstr]['data'] = ns_slice_dict['Dataset 1'].copy()*np.ma.masked
                ns_slice_dict['Sec Grid'][tmp_datstr]['lon'] = ns_slice_dict['x'].copy()
                ns_slice_dict['Sec Grid'][tmp_datstr]['lat'] = ns_slice_dict['x'].copy()
            else:
                ns_slice_dict['Sec Grid'][tmp_datstr]['x'] = lat_d[th_d_ind][:,iijj_ind[tmp_datstr]['ii']].copy()
                ns_slice_dict['Sec Grid'][tmp_datstr]['y'] = grid_dict[tmp_datstr]['gdept'][:,:,iijj_ind[tmp_datstr]['ii']].copy()
                ns_slice_dict['Sec Grid'][tmp_datstr]['data'] = np.ma.masked_invalid(data_inst[tmp_datstr].T[iijj_ind[tmp_datstr]['ii']]).T.copy()
                ns_slice_dict['Sec Grid'][tmp_datstr]['lon'] = lon_d[th_d_ind][:,iijj_ind[tmp_datstr]['ii']].copy()
                ns_slice_dict['Sec Grid'][tmp_datstr]['lat'] = lat_d[th_d_ind][:,iijj_ind[tmp_datstr]['ii']].copy()

    return ns_slice_dict


def reload_pf_data_comb(data_inst,var,var_dim,ii,jj,nz,grid_dict,Dataset_lst,configd,iijj_ind):
    
            
    '''
    reload the data for the data_inst
    '''

    pf_dat = {}

    pf_dat['y'] = grid_dict['Dataset 1']['gdept'][:,jj,ii]

    #pdb.set_trace()
    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        tmp_jj,tmp_ii = jj,ii
        if configd[th_d_ind] != configd[1]: 
            tmp_jj,tmp_ii = iijj_ind[tmp_datstr]['jj'],iijj_ind[tmp_datstr]['ii']
                
        if var_dim[var] == 4:
            #pf_dat[tmp_datstr]  = np.ma.masked_invalid(data_inst[tmp_datstr][:,jj,ii])
            #pdb.set_trace()
            if np.ma.is_masked(tmp_jj)|np.ma.is_masked(tmp_ii):
                pf_dat[tmp_datstr] = np.ma.zeros((nz))*np.ma.masked
            else:
                tmp_pf = np.ma.masked_invalid(data_inst[tmp_datstr][:,tmp_jj,tmp_ii])
                #pf_dat[tmp_datstr] = np.ma.masked_invalid(np.interp(pf_dat['y'], grid_dict[tmp_datstr]['gdept'][:,tmp_jj,tmp_ii], tmp_pf))
                pf_dat[tmp_datstr] = np.ma.masked_invalid(np.interp(pf_dat['y'], grid_dict[tmp_datstr]['gdept'][:,tmp_jj,tmp_ii], tmp_pf.filled(np.nan)))
#            

            #pdb.set_trace()
        else:
            for tmp_datstr in Dataset_lst: pf_dat[tmp_datstr] = np.ma.zeros((nz))*np.ma.masked
       
    return pf_dat


def regrid_2nd(regrid_params_in,regrid_meth,thd,configd,th_d_ind,dat_in): #):
    """
    Regrid a secondary dataset onto the Dataset 1 grid, for the AMM15 / AMM7 pair.

    If the two datasets share a configuration the data is returned unchanged.
    Otherwise it is regridded by nearest neighbour (regrid_meth 1) or bilinear
    interpolation (regrid_meth 2), using precomputed indices and weights. Needs
    the first dataset's x0 and y0 thinning to be 0.

    Parameters
    ----------
    regrid_params_in : tuple
        (bilinear jj indices, bilinear ii indices, weights, nearest neighbour jj indices,
        nearest neighbour ii indices) for this dataset.
    regrid_meth : int
        1 = nearest neighbour, 2 = bilinear.
    thd : dict
        Thinning options.
    configd : dict
        Configuration per dataset number.
    th_d_ind : int
        Dataset number being regridded.
    dat_in : numpy.ma.MaskedArray
        2D data on the dataset's own grid.

    Returns
    -------
    numpy.ma.MaskedArray
        Data on the Dataset 1 grid.

    Example
    -------
    >>> map_data = regrid_2nd(regrid_params['Dataset 2'], regrid_meth, thd, configd, 2, tmp_map_data)
    """
    start_regrid_timer = datetime.now()

    # if its the same as the first config, don't regrid
    #     or if its the same before '_' (i.e. amm7 and amm7_LBC), don't regrid

    #
    # if configd[th_d_ind] == 'GULF18': pdb.set_trace()
    if (configd[th_d_ind].upper() == configd[1].upper())|(configd[th_d_ind].split('_')[0].upper() == configd[1].split('_')[0].upper())|((configd[th_d_ind].split('_')[0].upper() in ['AMM15','CO9P2','C09P2']) & (configd[1].split('_')[0].upper() in ['AMM15','CO9P2','C09P2'])):
        #print('dont regrid',configd[th_d_ind],configd[1])


        dat_out = dat_in
    else:
        (NWS_amm_bl_jj_ind_out, NWS_amm_bl_ii_ind_out, NWS_amm_wgt_out, NWS_amm_nn_jj_ind_out, NWS_amm_nn_ii_ind_out) = regrid_params_in
        if (thd[1]['x0']!=0)|(thd[1]['y0']!=0): 
            print('thin_x0 and thin_y0 must equal 0, if not, need to work out thinning code in the regrid index method')
            #pdb.set_trace()
        #pdb.set_trace()

        if regrid_meth == 1:
            # Nearest Neighbour Interpolation   ~0.01 sec
            #dat_out = dat_in[NWS_amm_nn_jj_ind_final,NWS_amm_nn_ii_ind_final]
            #pdb.set_trace()
            #if NWS_amm_wgt_out.mask.sum(axis = 0).any(): pdb.set_trace()
            dat_out = dat_in[NWS_amm_nn_jj_ind_out,NWS_amm_nn_ii_ind_out]
            dat_out.mask = dat_out.mask|NWS_amm_wgt_out.mask.sum(axis =0)

        elif regrid_meth == 2:
            # Bilinear Interpolation            ~0.2sec

            dat_in_selected_corners =  dat_in[NWS_amm_bl_jj_ind_out ,NWS_amm_bl_ii_ind_out ].copy()
            # use a local masked copy of the weights: assigning to NWS_amm_wgt_out.mask would change the stored regrid_params,
            # accumulating the masks of every previous call (e.g. deep levels masking shelf points at shallower levels)
            wgt_out = np.ma.array(NWS_amm_wgt_out.data, mask = NWS_amm_wgt_out.mask | dat_in_selected_corners.mask)

            dat_out = (dat_in_selected_corners*wgt_out).sum(axis = 0)/(wgt_out).sum(axis = 0)
            

        else:
            print('config and configd_in must be AMM15 and AMM7')
            pdb.set_trace()
    
    #if verbose_debugging:  print ('Regrid timer for method #%i: '%regrid_meth, datetime.now() - start_regrid_timer)
    return dat_out



def grad_horiz_ns_data(thd,grid_dict,ii, iijj_ind, ns_slice_dict, meth=0, abs_pre = False, abs_post = False, regrid_xy = False,dx_d_dx = False,
                       grad_horiz_vert_wgt = False,Sec_regrid_slice = False):
    """
    Replace a north-south slice of data with its horizontal (along-slice) gradient, for each dataset.

    Uses the model grid spacing (e2t, scaled by thinning) to turn differences into a
    gradient per metre. Edge points that cannot be computed are masked.

    Parameters
    ----------
    thd : dict
        Thinning options.
    grid_dict : dict
        Grid metrics per dataset (e2t).
    ii : int
        Column of the slice on the Dataset 1 grid.
    iijj_ind : dict
        Matching i, j indices on each secondary dataset's grid.
    ns_slice_dict : dict
        Slice data from reload_ns_data_comb ('x', 'y', 'Sec Grid' and each 'Dataset N').
    meth : int
        0 for centred differences, 1 for forward differences.
    abs_pre, abs_post : bool
        Take the absolute value before / after the gradient.
    regrid_xy : bool
        Not used.
    dx_d_dx : bool
        Return the difference only, without dividing by the grid spacing.
    grad_horiz_vert_wgt : bool
        Not used.
    Sec_regrid_slice : bool
        Operate on the slices on each secondary dataset's own grid ('Sec Grid').

    Returns
    -------
    dict
        ns_slice_dict, with the data replaced by its gradient.

    Example
    -------
    >>> ns_slice_dict = grad_horiz_ns_data(thd, grid_dict, ii, iijj_ind, ns_slice_dict,
    ...     meth=grad_meth, abs_pre=grad_abs_pre, abs_post=grad_abs_post,
    ...     Sec_regrid_slice=Sec_regrid_slice)
    """
    Dataset_lst = [ss for ss in ns_slice_dict.keys()] 
    Dataset_lst.remove('x')
    Dataset_lst.remove('y')
    Dataset_lst.remove('Sec Grid')

    if Sec_regrid_slice == False:
        if meth == 0:
            ns_slice_dx =  thd[1]['dx']*((grid_dict['Dataset 1']['e2t'][2:,ii] +  grid_dict['Dataset 1']['e2t'][:-2,ii])/2 + grid_dict['Dataset 1']['e2t'][1:-1,ii])
        elif meth == 1:
            ns_slice_dx =  thd[1]['dx']*((grid_dict['Dataset 1']['e2t'][1:,ii] +  grid_dict['Dataset 1']['e2t'][:-1,ii])/2 )

    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])


        if Sec_regrid_slice:
            tmp_dat = ns_slice_dict[tmp_datstr]


            if th_d_ind == 1:
                ii_in = ii
            else:
                ii_in = iijj_ind[tmp_datstr]['ii']
            
            if np.ma.is_masked(ii_in):
                continue
            



            if meth == 0:
                ns_slice_dx =  thd[th_d_ind]['dx']*((grid_dict[tmp_datstr]['e2t'][2:,ii_in] +  grid_dict[tmp_datstr]['e2t'][:-2,ii_in])/2 + grid_dict[tmp_datstr]['e2t'][1:-1,ii_in])
            elif meth == 1:
                ns_slice_dx =  thd[th_d_ind]['dx']*((grid_dict[tmp_datstr]['e2t'][1:,ii_in] +  grid_dict[tmp_datstr]['e2t'][:-1,ii_in])/2 )

            tmp_data_in = ns_slice_dict['Sec Grid'][tmp_datstr]['data']
        else:
            tmp_data_in = ns_slice_dict[tmp_datstr]


        if abs_pre:
            tmp_data_in = np.abs(tmp_data_in)
        else:
            tmp_data_in = tmp_data_in

        if meth == 0:
            dns_1 = tmp_data_in[:,2:] - tmp_data_in[:,:-2]

            if dx_d_dx:
                tmp_data_in[:,1:-1] = dns_1
            else:
                tmp_data_in[:,1:-1] = dns_1/ns_slice_dx

            tmp_data_in[:,-1] = np.ma.masked
        if meth == 1:
            dns_1 = tmp_data_in[:,1:] - tmp_data_in[:,:-1]

            if dx_d_dx:
                tmp_data_in[:,:-1] = dns_1
            else:
                tmp_data_in[:,:-1] = dns_1/ns_slice_dx
                
            tmp_data_in[:,-1] = np.ma.masked

        if abs_post:
            tmp_data_in = np.abs(tmp_data_in)

        if Sec_regrid_slice:
            ns_slice_dict['Sec Grid'][tmp_datstr]['data'] = tmp_data_in
        else:
            ns_slice_dict[tmp_datstr] = tmp_data_in


    return ns_slice_dict


def grad_horiz_ew_data(thd,grid_dict,jj, iijj_ind, ew_slice_dict, meth=0, abs_pre = False, abs_post = False, regrid_xy = False,dx_d_dx = False,
                       grad_horiz_vert_wgt = False,Sec_regrid_slice = False):
    """
    Replace an east-west slice of data with its horizontal (along-slice) gradient, for each dataset.

    Uses the model grid spacing (e1t, scaled by thinning) to turn differences into a
    gradient per metre. Edge points that cannot be computed are masked.

    Parameters
    ----------
    thd : dict
        Thinning options.
    grid_dict : dict
        Grid metrics per dataset (e1t).
    jj : int
        Row of the slice on the Dataset 1 grid.
    iijj_ind : dict
        Matching i, j indices on each secondary dataset's grid.
    ew_slice_dict : dict
        Slice data from reload_ew_data_comb ('x', 'y', 'Sec Grid' and each 'Dataset N').
    meth : int
        0 for centred differences, 1 for forward differences.
    abs_pre, abs_post : bool
        Take the absolute value before / after the gradient.
    regrid_xy : bool
        Not used.
    dx_d_dx : bool
        Return the difference only, without dividing by the grid spacing.
    grad_horiz_vert_wgt : bool
        Not used.
    Sec_regrid_slice : bool
        Operate on the slices on each secondary dataset's own grid ('Sec Grid').

    Returns
    -------
    dict
        ew_slice_dict, with the data replaced by its gradient.

    Example
    -------
    >>> ew_slice_dict = grad_horiz_ew_data(thd, grid_dict, jj, iijj_ind, ew_slice_dict,
    ...     meth=grad_meth, abs_pre=grad_abs_pre, abs_post=grad_abs_post,
    ...     Sec_regrid_slice=Sec_regrid_slice)
    """
    Dataset_lst = [ss for ss in ew_slice_dict.keys()] 
    Dataset_lst.remove('x')
    Dataset_lst.remove('y')
    Dataset_lst.remove('Sec Grid')


    if Sec_regrid_slice == False:
        if meth == 0:
            ew_slice_dx =  thd[1]['dx']*((grid_dict['Dataset 1']['e1t'][jj,2:] +  grid_dict['Dataset 1']['e1t'][jj,:-2])/2 + grid_dict['Dataset 1']['e1t'][jj,1:-1])
        elif meth == 1:
            ew_slice_dx =  thd[1]['dx']*((grid_dict['Dataset 1']['e1t'][jj,1:] +  grid_dict['Dataset 1']['e1t'][jj,:-1])/2)

    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        if Sec_regrid_slice:
            if th_d_ind == 1:
                jj_in = jj
            else:
                jj_in = iijj_ind[tmp_datstr]['jj']



            if np.ma.is_masked(jj_in):
                continue

            if meth == 0:
                ew_slice_dx =  thd[th_d_ind]['dx']*((grid_dict[tmp_datstr]['e1t'][jj_in,2:] +  grid_dict[tmp_datstr]['e1t'][jj_in,:-2])/2 + grid_dict[tmp_datstr]['e1t'][jj_in,1:-1])
            elif meth == 1:
                ew_slice_dx =  thd[th_d_ind]['dx']*((grid_dict[tmp_datstr]['e1t'][jj_in,1:] +  grid_dict[tmp_datstr]['e1t'][jj_in,:-1])/2)

            tmp_data_in = ew_slice_dict['Sec Grid'][tmp_datstr]['data']
        else:
            tmp_data_in = ew_slice_dict[tmp_datstr]


        if abs_pre:
            tmp_data_in = np.abs(tmp_data_in)
        else:
            tmp_data_in = tmp_data_in

        if meth == 0:
            dew_1 = tmp_data_in[:,2:] - tmp_data_in[:,:-2]

            if dx_d_dx:
                tmp_data_in[:,1:-1] = dew_1
            else:
                tmp_data_in[:,1:-1] = dew_1/ew_slice_dx
                
            tmp_data_in[:,-1] = np.ma.masked
        elif meth == 1:
            dew_1 = tmp_data_in[:,1:] - tmp_data_in[:,:-1]

            if dx_d_dx:
                tmp_data_in[:,:-1] = dew_1
            else:
                tmp_data_in[:,:-1] = dew_1/ew_slice_dx
            tmp_data_in[:,-1] = np.ma.masked

        if abs_post:
            tmp_data_in = np.abs(tmp_data_in)

        if Sec_regrid_slice:
            ew_slice_dict['Sec Grid'][tmp_datstr]['data'] = tmp_data_in
        else:
            ew_slice_dict[tmp_datstr] = tmp_data_in

        
    return ew_slice_dict


def grad_vert_ns_data(ns_slice_dict, meth=0, abs_pre = False, abs_post = False, regrid_xy = False,dx_d_dx = False,Sec_regrid_slice = False):
    """
    Replace a north-south slice of data with its vertical gradient, for each dataset.

    The gradient is the change in data divided by the change in depth between levels
    (the slice's 'y' values). Top/bottom levels that cannot be computed are masked.

    Parameters
    ----------
    ns_slice_dict : dict
        Slice data from reload_ns_data_comb ('x', 'y', 'Sec Grid' and each 'Dataset N').
    meth : int
        0 for centred differences, 1 for forward differences.
    abs_pre, abs_post : bool
        Take the absolute value before / after the gradient.
    regrid_xy : bool
        Not used.
    dx_d_dx : bool
        Return the difference only, without dividing by the depth change.
    Sec_regrid_slice : bool
        Operate on the slices on each secondary dataset's own grid ('Sec Grid').

    Returns
    -------
    dict
        ns_slice_dict, with the data replaced by its vertical gradient.

    Example
    -------
    >>> ns_slice_dict = grad_vert_ns_data(ns_slice_dict, meth=grad_meth, abs_pre=grad_abs_pre,
    ...     abs_post=grad_abs_post, Sec_regrid_slice=Sec_regrid_slice)
    """
    
    # meth = 0 is centred differnce, 1 = forward diff

    
    Dataset_lst = [ss for ss in ns_slice_dict.keys()] 
    Dataset_lst.remove('x')
    Dataset_lst.remove('y')
    Dataset_lst.remove('Sec Grid')
    ns_slice_y = ns_slice_dict['y']
    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])



        if Sec_regrid_slice:
            ns_slice_y = ns_slice_dict['Sec Grid'][tmp_datstr]['y'].copy()
            if meth == 0:
                dns_z = ns_slice_y[2:,:] - ns_slice_y[:-2,:]
            elif meth == 1:
                dns_z = ns_slice_y[1:,:] - ns_slice_y[:-1,:]

            tmp_data_in =  ns_slice_dict['Sec Grid'][tmp_datstr]['data'].copy()
        else:
            tmp_data_in = ns_slice_dict[tmp_datstr].copy()


        if meth == 0:
            dns_z = ns_slice_y[2:,:] - ns_slice_y[:-2,:]
        elif meth == 1:
            dns_z = ns_slice_y[1:,:] - ns_slice_y[:-1,:]


        if abs_pre:
            tmp_data_in = np.abs(tmp_data_in)


        if meth == 0:
            dns_1 = tmp_data_in[2:,:] - tmp_data_in[:-2,:]

            if dx_d_dx:
                tmp_data_in[1:-1,:] = dns_1
            else:
                tmp_data_in[1:-1,:] = dns_1/dns_z

            tmp_data_in[ 0,:] = np.ma.masked
            tmp_data_in[-1,:] = np.ma.masked
        elif meth == 1:
            dns_1 = tmp_data_in[1:,:] - tmp_data_in[:-1,:]

            if dx_d_dx:
                tmp_data_in[:-1,:] = dns_1
            else:
                tmp_data_in[:-1,:] = dns_1/dns_z

            tmp_data_in[-1,:] = np.ma.masked

        if abs_post:
            tmp_data_in= np.abs(tmp_data_in)

        if Sec_regrid_slice:
            ns_slice_dict['Sec Grid'][tmp_datstr]['data'] = tmp_data_in
        else:
            ns_slice_dict[tmp_datstr] = tmp_data_in

    return ns_slice_dict


def grad_vert_ew_data(ew_slice_dict, meth=0, abs_pre = False, abs_post = False, regrid_xy = False,dx_d_dx = False, Sec_regrid_slice = False):
    """
    Replace an east-west slice of data with its vertical gradient, for each dataset.

    The gradient is the change in data divided by the change in depth between levels
    (the slice's 'y' values). Top/bottom levels that cannot be computed are masked.

    Parameters
    ----------
    ew_slice_dict : dict
        Slice data from reload_ew_data_comb ('x', 'y', 'Sec Grid' and each 'Dataset N').
    meth : int
        0 for centred differences, 1 for forward differences.
    abs_pre, abs_post : bool
        Take the absolute value before / after the gradient.
    regrid_xy : bool
        Not used.
    dx_d_dx : bool
        Return the difference only, without dividing by the depth change.
    Sec_regrid_slice : bool
        Operate on the slices on each secondary dataset's own grid ('Sec Grid').

    Returns
    -------
    dict
        ew_slice_dict, with the data replaced by its vertical gradient.

    Example
    -------
    >>> ew_slice_dict = grad_vert_ew_data(ew_slice_dict, meth=grad_meth, abs_pre=grad_abs_pre,
    ...     abs_post=grad_abs_post, Sec_regrid_slice=Sec_regrid_slice)
    """
    
    # meth = 0 is centred differnce, 1 = forward diff


    Dataset_lst = [ss for ss in ew_slice_dict.keys()] 
    Dataset_lst.remove('x')
    Dataset_lst.remove('y')
    Dataset_lst.remove('Sec Grid')

    ew_slice_y = ew_slice_dict['y']

    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])




        if Sec_regrid_slice:
            ew_slice_y = ew_slice_dict['Sec Grid'][tmp_datstr]['y'].copy()
            if meth == 0:
                dew_1 = ew_slice_y[2:,:] - ew_slice_y[:-2,:]
            elif meth == 1:
                dew_1 = ew_slice_y[1:,:] - ew_slice_y[:-1,:]

            tmp_data_in =  ew_slice_dict['Sec Grid'][tmp_datstr]['data'].copy()
        else:
            tmp_data_in = ew_slice_dict[tmp_datstr].copy()


        if meth == 0:
            dew_z = ew_slice_y[2:,:] - ew_slice_y[:-2,:]
        elif meth == 1:
            dew_z = ew_slice_y[1:,:] - ew_slice_y[:-1,:]


        if abs_pre:
            tmp_data_in = np.abs(tmp_data_in)

            
        if meth == 0:
            dew_1 = tmp_data_in[2:,:] - tmp_data_in[:-2,:]
            if dx_d_dx:
                tmp_data_in[1:-1,:] = dew_1
            else:
                tmp_data_in[1:-1,:] = dew_1/dew_z

            tmp_data_in[ 0,:] = np.ma.masked
            tmp_data_in[-1,:] = np.ma.masked
        elif meth == 1:
            dew_1 = tmp_data_in[1:,:] - tmp_data_in[:-1,:]
            if dx_d_dx:
                tmp_data_in[:-1,:] = dew_1
            else:
                tmp_data_in[:-1,:] = dew_1/dew_z

            tmp_data_in[-1,:] = np.ma.masked


        if abs_post:
            tmp_data_in= np.abs(tmp_data_in)

        if Sec_regrid_slice:
            ew_slice_dict['Sec Grid'][tmp_datstr]['data'] = tmp_data_in
        else:
            ew_slice_dict[tmp_datstr] = tmp_data_in
    return ew_slice_dict


def grad_vert_hov_prof_data(hov_dat_dict, meth=0, abs_pre = False, abs_post = False, regrid_xy = False,dx_d_dx = False):
    """
    Replace Hovmoller or profile data with its vertical gradient, for each dataset.

    The gradient is the change in data divided by the change in depth between levels.
    Top/bottom levels that cannot be computed are masked.

    Parameters
    ----------
    hov_dat_dict : dict
        Hovmoller or profile data ('x', 'y' and each 'Dataset N').
    meth : int
        0 for centred differences, 1 for forward differences.
    abs_pre, abs_post : bool
        Take the absolute value before / after the gradient.
    regrid_xy : bool
        Not used.
    dx_d_dx : bool
        Return the difference only, without dividing by the depth change.

    Returns
    -------
    dict
        hov_dat_dict, with the data replaced by its vertical gradient.

    Example
    -------
    >>> pf_dat_dict = grad_vert_hov_prof_data(pf_dat_dict, meth=grad_meth, abs_pre=grad_abs_pre,
    ...     abs_post=grad_abs_post)
    """

  

    # meth = 0 is centred differnce, 1 = forward diff

    Dataset_lst = [ss for ss in hov_dat_dict.keys()]   
    if 'x' in Dataset_lst: Dataset_lst.remove('x')       
    if 'y' in Dataset_lst: Dataset_lst.remove('y')    
    
    if 'Sec Grid' in Dataset_lst: Dataset_lst.remove('Sec Grid')    


    hov_y = hov_dat_dict['y']
    if meth == 0:
        dhov_z = hov_y[2:] - hov_y[:-2]
    elif meth == 1:
        dhov_z = hov_y[1:] - hov_y[:-1]
    
    for tmp_datstr in Dataset_lst:

        if abs_pre:
            tmp_data_in = np.abs(hov_dat_dict[tmp_datstr])
        else:
            tmp_data_in = hov_dat_dict[tmp_datstr]

        if meth == 0:
            dhov_1 = tmp_data_in[2:] - tmp_data_in[:-2]
            if dx_d_dx:
                hov_dat_dict[tmp_datstr][1:-1] = (dhov_1.T).T
            else:
                hov_dat_dict[tmp_datstr][1:-1] = (dhov_1.T/dhov_z).T
            hov_dat_dict[tmp_datstr][ 0] = np.ma.masked
            hov_dat_dict[tmp_datstr][-1] = np.ma.masked
        elif meth == 1:
            dhov_1 = tmp_data_in[1:] - tmp_data_in[:-1]
            if dx_d_dx:
                hov_dat_dict[tmp_datstr][:-1] = (dhov_1.T).T
            else:
                hov_dat_dict[tmp_datstr][:-1] = (dhov_1.T/dhov_z).T
            hov_dat_dict[tmp_datstr][-1] = np.ma.masked

        hov_dat_dict[tmp_datstr][ 0] = np.ma.masked
        hov_dat_dict[tmp_datstr][-1] = np.ma.masked


        if abs_post:
            hov_dat_dict[tmp_datstr] = np.abs(hov_dat_dict[tmp_datstr])


    return hov_dat_dict


def split_secdataset_proc(secdataset_proc, oper_lst):
    """
    Split a dataset selection string into dataset number(s) and the difference operator.

    Accepts 'Dataset N' (a single dataset) or 'DatN<op>DatM' (a comparison, e.g.
    'Dat2-Dat1'). Anything else prints an error and enters the debugger.

    Parameters
    ----------
    secdataset_proc : str
        Selection string, e.g. 'Dataset 2' or 'Dat2-Dat1'.
    oper_lst : list of str
        Operator characters, e.g. dataset_diff_oper_dict['oper_lst'].

    Returns
    -------
    tmpdatasetnum_1, tmpdatasetnum_2 : str or None
        Dataset numbers as strings (the second is None for a single dataset).
    tmpdataset_oper : str or None
        The operator character (None for a single dataset).

    Example
    -------
    >>> split_secdataset_proc('Dat2-Dat1', ['-', '/', '%'])
    ('2', '1', '-')
    """
    # for a given secdataset_proc string in the format of:
    #   "Dataset 1" or "Dat1-Dat4"
    # return 
    #   "1", None, None    or
    #   "1","4","-"
    #

    if secdataset_proc[:8] == 'Dataset ':
        tmpdatasetnum_1 = secdataset_proc[8:]
        tmpdatasetnum_2,tmpdataset_oper  = None, None
    elif secdataset_proc[:3] == 'Dat':
        datind2 = secdataset_proc.find('Dat',1)
        # find which character in secdataset_proc is the operator character ('-','/','%' etc)
        isOpCh = np.array([ss in  oper_lst for ss in secdataset_proc])
        if isOpCh.any() == 0:
            print('split_secdataset_proc: operator character not found in secdataset_proc',secdataset_proc,oper_lst)
            pdb.set_trace()
        OpChind = int(np.where(isOpCh)[0][0])

        tmpdatasetnum_1 = secdataset_proc[3:OpChind]
        tmpdataset_oper = secdataset_proc[OpChind]
        tmpdatasetnum_2 = secdataset_proc[datind2+3:]
   
    else:

        print('split_secdataset_proc: secdataset_proc not in form of Dataset %i, or Dat%i%1sDat%i',secdataset_proc)
        pdb.set_trace()

    #tmpdatasetnum_1 = secdataset_proc[3]
    #tmpdatasetnum_2 = secdataset_proc[8]
    #tmpdataset_oper = secdataset_proc[4]



    #pdb.set_trace()
    return tmpdatasetnum_1,tmpdatasetnum_2,tmpdataset_oper


def dataset_comp_func(dataset_1_in, dataset_2_in, method = None):
    """
    Compare two datasets, by difference, ratio or centred percentage difference.

    Parameters
    ----------
    dataset_1_in, dataset_2_in : numpy.ndarray
        Data to compare.
    method : str, optional
        '-' (default) for dataset_1 - dataset_2, '/' for the ratio, or '%' or
        'centred_percentage_difference' for 100*(d1 - d2)/mean(d1, d2).

    Returns
    -------
    numpy.ndarray
        Result of the comparison.

    Example
    -------
    >>> map_dat = dataset_comp_func(map_dat_dict['Dataset 1'], map_dat_dict['Dataset 2'], method='-')
    """
    if method is None:
        out_dataset = dataset_1_in - dataset_2_in
    else:
        if method in ['-']:
            out_dataset = dataset_1_in - dataset_2_in
        if method in ['/']:
            out_dataset = dataset_1_in / dataset_2_in
        if method in ['%','centred_percentage_difference']:
            out_dataset = 100*(dataset_1_in - dataset_2_in)/((dataset_1_in + dataset_2_in)/2.)

    return out_dataset 



__all__ = ['update_cur_var_grid', 'LBC_iijj_ind', 'LBC_regrid_ind_update_one_dataset', 'LBC_regrid_ind', 'reload_map_data_comb', 'reload_map_data_comb_2d', 'reload_map_data_comb_zmeth_ss_3d', 'reload_map_data_comb_zmeth_nb_df_zm_3d', 'reload_map_data_comb_zmeth_zslice', 'reload_map_data_comb_zmeth_zindex', 'reload_ew_data_comb', 'reload_ns_data_comb', 'reload_pf_data_comb', 'regrid_2nd', 'grad_horiz_ns_data', 'grad_horiz_ew_data', 'grad_vert_ns_data', 'grad_vert_ew_data', 'grad_vert_hov_prof_data', 'split_secdataset_proc', 'dataset_comp_func']
