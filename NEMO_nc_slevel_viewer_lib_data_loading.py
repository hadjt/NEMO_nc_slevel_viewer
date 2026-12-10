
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
    from .NEMO_nc_slevel_viewer_lib_physics import EOS_convert_EOS80_2_TEOS10_S, EOS_convert_EOS80_2_TEOS10_T, EOS_convert_TEOS10_2_EOS80_S, EOS_convert_TEOS10_2_EOS80_T, pea_TS, pycnocline_params, stream_from_vocetr_eff, sw_dens, vector_curl, vector_div
except ImportError:
    from NEMO_nc_slevel_viewer_lib_physics import EOS_convert_EOS80_2_TEOS10_S, EOS_convert_EOS80_2_TEOS10_T, EOS_convert_TEOS10_2_EOS80_S, EOS_convert_TEOS10_2_EOS80_T, pea_TS, pycnocline_params, stream_from_vocetr_eff, sw_dens, vector_curl, vector_div
try:
    from .NEMO_nc_slevel_viewer_lib_regrid import LBC_regrid_ind, LBC_regrid_ind_update_one_dataset, update_cur_var_grid
except ImportError:
    from NEMO_nc_slevel_viewer_lib_regrid import LBC_regrid_ind, LBC_regrid_ind_update_one_dataset, update_cur_var_grid


def reload_data_instances_time(var,thd,ldi,ti,current_time_datetime_since_1970,time_d,
                               var_d,var_grid,lon_d,lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                               do_LBC = None, do_LBC_d = None,LBC_coord_d = None, EOS_d = None,do_match_time = True,
                               tide_harm_d=None):
    """
    Load the data for one variable at one time, for every dataset, ready for plotting.

    Reads the variable from the xarray files (3D or 4D, thinned or cut out as set in thd),
    adding tidal harmonics if requested and applying temperature/salinity equation of
    state conversions (EOS_d) and lateral boundary data (do_LBC). Derived variables
    (e.g. rho, N2, pea, barotropic/baroclinic and volume transport magnitude, direction,
    divergence and curl, wind magnitude, stream function) are computed from the
    underlying fields. WAVEWATCH III data is mapped to the model grid.

    Parameters
    ----------
    var : str
        Variable name.
    thd : dict
        Thinning options.
    ldi : int
        Index of the file containing the time.
    ti : int
        Time index within that file.
    current_time_datetime_since_1970 : float
        Time (seconds since 1970) being loaded.
    time_d : dict
        Time information per dataset and grid.
    var_d, var_grid : dict
        Variable lists and grids per dataset (see connect_to_files_with_xarray).
    lon_d, lat_d : dict
        Longitude / latitude per dataset number.
    xarr_dict : dict
        xarray datasets per dataset and grid.
    grid_dict : dict
        Grid metrics per dataset.
    var_dim : dict
        {variable: number of dimensions}.
    Dataset_lst : list of str
        Dataset names.
    load_2nd_files : bool
        Whether further datasets are loaded.
    do_LBC, do_LBC_d, LBC_coord_d : optional
        Lateral boundary condition options.
    EOS_d : dict, optional
        Equation of state conversion options (see process_argparse_EOS).
    do_match_time : bool
        Match the time of secondary datasets to Dataset 1.
    tide_harm_d : dict, optional
        Tidal harmonic options (see process_argparse_tide_harm_dict).

    Returns
    -------
    data_inst : dict
        data_inst['Dataset N'] = data for the variable.
    preload_data_ti, preload_data_var, preload_data_ldi
        Time index, variable and file index the data were loaded for (to avoid reloading).

    Example
    -------
    >>> data_inst, preload_data_ti, preload_data_var, preload_data_ldi = reload_data_instances_time(
    ...     var, thd, ldi, ti, time_datetime_since_1970[ti], time_d, var_d, var_grid, lon_d, lat_d,
    ...     xarr_dict, grid_dict, var_dim, Dataset_lst, load_second_files, do_LBC=do_LBC,
    ...     do_LBC_d=do_LBC_d, LBC_coord_d=LBC_coord_d, EOS_d=EOS_d, do_match_time=do_match_time,
    ...     tide_harm_d=tide_harm_d)
    """
    #do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d
    tmp_var_U, tmp_var_V = 'vozocrtx','vomecrty'


    if tide_harm_d is None:
        do_addtideharm = False
        tide_dim = 'per'
        tide_ii = 0
    else:
        do_addtideharm = tide_harm_d['do_addtideharm']
        tide_dim = tide_harm_d['dim']
        tide_ii = tide_harm_d['tide_ii']
    #pdb.set_trace()

    preload_data_ti = ti
    preload_data_var = var
    preload_data_ldi = ldi
    data_inst = {}
    #Dataset_lst = [ss for ss in xarr_dict.keys()]
    #pdb.set_trace()

    if var_grid['Dataset 1'][var][0] == 'WW3':

        if  var in ['wnd_mag']: # ,'barot_div','barot_curl']:
            tmp_var_Ubar = 'uwnd'
            tmp_var_Vbar = 'vwnd'
            #map_dat_2d_U_1 = reload_data_instances('uwnd',thd,ldi,ti,var_d,var_grid['Dataset 1'], xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files)[0]
            #map_dat_2d_V_1 = reload_data_instances('vwnd',thd,ldi,ti,var_d,var_grid['Dataset 1'], xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files)[0]

            data_inst_U,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time('uwnd',thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            data_inst_V,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time('vwnd',thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time)
            
            #map_dat_2d_U_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['U'][ldi].variables[tmp_var_Ubar][ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            #map_dat_2d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_Vbar][ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            if var == 'wnd_mag': 
                for tmp_datstr in Dataset_lst:
                    map_dat_2d_U_1 = data_inst_U[tmp_datstr]
                    map_dat_2d_V_1 = data_inst_V[tmp_datstr]

                    #data_inst[tmp_datstr] = np.sqrt(map_dat_2d_U_1[tmp_datstr]**2 + map_dat_2d_V_1[tmp_datstr]**2)
                    data_inst[tmp_datstr] = np.sqrt(map_dat_2d_U_1**2 + map_dat_2d_V_1**2)
            #elif  var == 'wnd_div': data_inst[tmp_datstr] = vector_div(map_dat_2d_U_1, map_dat_2d_V_1,grid_dict[tmp_datstr]['e1t'],grid_dict[tmp_datstr]['e2t'])
            #elif var == 'wnd_curl': data_inst[tmp_datstr] = vector_curl(map_dat_2d_U_1, map_dat_2d_V_1,grid_dict[tmp_datstr]['e1t'],grid_dict[tmp_datstr]['e2t'])
                del(map_dat_2d_U_1)
                del(map_dat_2d_V_1)
            del(data_inst_U)
            del(data_inst_V)
            
        else:
           
            for tmp_datstr in Dataset_lst:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])

                tmpdat_inst = np.ma.masked_invalid(xarr_dict[tmp_datstr][var_grid[tmp_datstr][var][0]][ldi].variables[var][ti,:].load()) 

                data_inst[tmp_datstr] = np.ma.array(tmpdat_inst[grid_dict['WW3']['NWS_WW3_nn_ind']],mask = grid_dict['WW3']['AMM15_mask'])[thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']]
                
                #if you want to use a non masked land value
                #data_inst[tmp_datstr] = data_inst[tmp_datstr].filled(0)
        return data_inst,preload_data_ti,preload_data_var,preload_data_ldi

        #pdb.set_trace()

    start_time_load_inst = datetime.now()

    if var in var_d['d']:
        if var == 'N:P':
            
            #map_dat_N_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr][var_grid[tmp_datstr][var]][ldi].variables['N3n'][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            #map_dat_P_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr][var_grid[tmp_datstr][var]][ldi].variables['N1p'][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            #data_inst[tmp_datstr] = map_dat_N_1/map_dat_P_1


            data_inst_N,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time('N3n',thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            data_inst_P,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time('N1p',thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            #tmp_T_data_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr][var_grid[tmp_datstr][var][0]][ldi].variables['votemper'][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            #tmp_S_data_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr][var_grid[tmp_datstr][var][0]][ldi].variables['vosaline'][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            
            
            for tmp_datstr in Dataset_lst:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])

                map_dat_N_1 = data_inst_N[tmp_datstr]
                map_dat_P_1 = data_inst_P[tmp_datstr]
                data_inst[tmp_datstr] = map_dat_N_1/map_dat_P_1

                del(map_dat_N_1)
                del(map_dat_P_1)
            del(data_inst_N)
            del(data_inst_P)

        elif var in ['dUdz']:


            data_inst_U,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_U,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            for tmp_datstr in Dataset_lst:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                gdept_mat = grid_dict[tmp_datstr]['gdept'][np.newaxis]
                dz_mat = grid_dict[tmp_datstr]['e3t'][np.newaxis]

                map_dat_3d_U_1 = data_inst_U[tmp_datstr]
                #map_dat_3d_V_1 = data_inst_V[tmp_datstr]

                #map_dat_3d_U_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['U'][ldi].variables[tmp_var_U][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                #pdb.set_trace()
        
                data_inst[tmp_datstr] = map_dat_3d_U_1
                data_inst[tmp_datstr][0:-1] = map_dat_3d_U_1[0:-1] - map_dat_3d_U_1[1:]

            
                del(map_dat_3d_U_1)
            del(data_inst_U)
            
        elif var in ['dVdz']:
            

            data_inst_V,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_V,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            for tmp_datstr in Dataset_lst:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                gdept_mat = grid_dict[tmp_datstr]['gdept'][np.newaxis]
                dz_mat = grid_dict[tmp_datstr]['e3t'][np.newaxis]

                #map_dat_3d_U_1 = data_inst_U[tmp_datstr]
                map_dat_3d_V_1 = data_inst_V[tmp_datstr]
                #map_dat_3d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_V][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                data_inst[tmp_datstr] = map_dat_3d_V_1
                data_inst[tmp_datstr][0:-1] = map_dat_3d_V_1[0:-1] - map_dat_3d_V_1[1:]

                del(map_dat_3d_V_1)
            del(data_inst_V)


        elif var in ['abs_dUdz']:

            data_inst_U,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_U,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            for tmp_datstr in Dataset_lst:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                gdept_mat = grid_dict[tmp_datstr]['gdept'][np.newaxis]
                dz_mat = grid_dict[tmp_datstr]['e3t'][np.newaxis]

                map_dat_3d_U_1 = data_inst_U[tmp_datstr]
                #map_dat_3d_V_1 = data_inst_V[tmp_datstr]
                #map_dat_3d_U_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['U'][ldi].variables[tmp_var_U][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                #pdb.set_trace()
        
                data_inst[tmp_datstr] = map_dat_3d_U_1
                data_inst[tmp_datstr][0:-1] = map_dat_3d_U_1[0:-1] - map_dat_3d_U_1[1:]
                data_inst[tmp_datstr] = np.abs(data_inst[tmp_datstr])
            
                del(map_dat_3d_U_1)
            del(data_inst_U)
            
        elif var in ['abs_dVdz']:
            
            data_inst_V,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_V,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            for tmp_datstr in Dataset_lst:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                gdept_mat = grid_dict[tmp_datstr]['gdept'][np.newaxis]
                dz_mat = grid_dict[tmp_datstr]['e3t'][np.newaxis]

                #map_dat_3d_U_1 = data_inst_U[tmp_datstr]
                map_dat_3d_V_1 = data_inst_V[tmp_datstr]
                #map_dat_3d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_V][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                data_inst[tmp_datstr] = map_dat_3d_V_1
                data_inst[tmp_datstr][0:-1] = map_dat_3d_V_1[0:-1] - map_dat_3d_V_1[1:]
                data_inst[tmp_datstr] = np.abs(data_inst[tmp_datstr])

                del(map_dat_3d_V_1)
            del(data_inst_V)

        elif var in ['baroc_mag','baroc_div','baroc_curl','baroc_phi']:

            data_inst_U,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_U,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            data_inst_V,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_V,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            for tmp_datstr in Dataset_lst:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                gdept_mat = grid_dict[tmp_datstr]['gdept'][np.newaxis]
                dz_mat = grid_dict[tmp_datstr]['e3t'][np.newaxis]

                map_dat_3d_U_1 = data_inst_U[tmp_datstr]
                map_dat_3d_V_1 = data_inst_V[tmp_datstr]

                
                
                #map_dat_3d_U_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['U'][ldi].variables[tmp_var_U][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                #map_dat_3d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_V][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                if   var == 'baroc_mag': data_inst[tmp_datstr] = np.sqrt(map_dat_3d_U_1**2 + map_dat_3d_V_1**2)
                elif var == 'baroc_phi': data_inst[tmp_datstr] = 180.*np.arctan2(map_dat_3d_V_1,map_dat_3d_U_1)/np.pi
                elif var == 'baroc_div': data_inst[tmp_datstr] = vector_div(map_dat_3d_U_1, map_dat_3d_V_1,grid_dict[tmp_datstr]['e1t']*thd[th_d_ind]['dx'],grid_dict[tmp_datstr]['e2t']*thd[th_d_ind]['dx'])
                elif var == 'baroc_curl': data_inst[tmp_datstr] = vector_curl(map_dat_3d_U_1, map_dat_3d_V_1,grid_dict[tmp_datstr]['e1t']*thd[th_d_ind]['dx'],grid_dict[tmp_datstr]['e2t']*thd[th_d_ind]['dx'])

                del(map_dat_3d_U_1)
                del(map_dat_3d_V_1)
            del(data_inst_U)
            del(data_inst_V)


        elif var in ['VolTran_e3_mag','VolTran_e3_phi','VolTran_e3_div','VolTran_e3_curl']:
            tmp_var_Ubar = 'uocetr_eff_e3u'
            tmp_var_Vbar = 'vocetr_eff_e3v'
            data_inst_U,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_Ubar,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            data_inst_V,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_Vbar,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            for tmp_datstr in Dataset_lst:
            
                #map_dat_2d_U_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['U'][ldi].variables[tmp_var_Ubar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                #map_dat_2d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_Vbar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())

                map_dat_2d_U_1 = data_inst_U[tmp_datstr] 
                map_dat_2d_V_1 = data_inst_V[tmp_datstr] 

                
                if   var == 'VolTran_e3_mag': data_inst[tmp_datstr] = np.sqrt(map_dat_2d_U_1**2 + map_dat_2d_V_1**2)
                elif var == 'VolTran_e3_phi': data_inst[tmp_datstr] = 180.*np.arctan2(map_dat_2d_V_1,map_dat_2d_U_1)/np.pi
                elif var == 'VolTran_e3_div': data_inst[tmp_datstr] = vector_div(map_dat_2d_U_1, map_dat_2d_V_1,grid_dict[tmp_datstr]['e1t'],grid_dict[tmp_datstr]['e2t'])
                elif var == 'VolTran_e3_curl': data_inst[tmp_datstr] = vector_curl(map_dat_2d_U_1, map_dat_2d_V_1,grid_dict[tmp_datstr]['e1t'],grid_dict[tmp_datstr]['e2t'])
                del(map_dat_2d_U_1)
                del(map_dat_2d_V_1)
            del(data_inst_U)
            del(data_inst_V)


        elif var in ['VolTran_mag','VolTran_phi','VolTran_div','VolTran_curl']:
            tmp_var_Ubar = 'uocetr_eff'
            tmp_var_Vbar = 'vocetr_eff'
            data_inst_U,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_Ubar,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            data_inst_V,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_Vbar,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            for tmp_datstr in Dataset_lst:
            
                #map_dat_2d_U_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['U'][ldi].variables[tmp_var_Ubar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                #map_dat_2d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_Vbar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())

                map_dat_2d_U_1 = data_inst_U[tmp_datstr] 
                map_dat_2d_V_1 = data_inst_V[tmp_datstr] 
                
                #map_dat_2d_U_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['U'][ldi].variables[tmp_var_Ubar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                #map_dat_2d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_Vbar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                if   var == 'VolTran_mag': data_inst[tmp_datstr] = np.sqrt(map_dat_2d_U_1**2 + map_dat_2d_V_1**2)
                elif var == 'VolTran_phi': data_inst[tmp_datstr] = 180.*np.arctan2(map_dat_2d_V_1,map_dat_2d_U_1)/np.pi
                elif var == 'VolTran_div': data_inst[tmp_datstr] = vector_div(map_dat_2d_U_1, map_dat_2d_V_1,grid_dict[tmp_datstr]['e1t'],grid_dict[tmp_datstr]['e2t'])
                elif var == 'VolTran_curl': data_inst[tmp_datstr] = vector_curl(map_dat_2d_U_1, map_dat_2d_V_1,grid_dict[tmp_datstr]['e1t'],grid_dict[tmp_datstr]['e2t'])
                del(map_dat_2d_U_1)
                del(map_dat_2d_V_1)
            del(data_inst_U)
            del(data_inst_V)


        elif var in ['barot_mag','barot_phi','barot_div','barot_curl']:

            if 'ubar' in var_d[1]['mat']:
                tmp_var_Ubar = 'ubar'
            elif 'vobtcrtx' in var_d[1]['mat']:
                tmp_var_Ubar = 'vobtcrtx'

            if 'vbar' in var_d[1]['mat']:
                tmp_var_Vbar = 'vbar'
            elif 'vobtcrty' in var_d[1]['mat']:
                tmp_var_Vbar = 'vobtcrty'
            #pdb.set_trace()
            #tmp_var_U_grid = var_grid[tmp_datstr][tmp_var_Ubar]
            #tmp_var_V_grid = var_grid[tmp_datstr][tmp_var_Vbar]



            data_inst_U,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_Ubar,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            data_inst_V,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_Vbar,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            for tmp_datstr in Dataset_lst:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                gdept_mat = grid_dict[tmp_datstr]['gdept'][np.newaxis]
                dz_mat = grid_dict[tmp_datstr]['e3t'][np.newaxis]

                map_dat_2d_U_1 = data_inst_U[tmp_datstr]
                map_dat_2d_V_1 = data_inst_V[tmp_datstr]

                
                #map_dat_2d_U_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['U'][ldi].variables[tmp_var_Ubar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                #map_dat_2d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_Vbar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                #map_dat_2d_U_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr][tmp_var_U_grid][ldi].variables[tmp_var_Ubar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                #map_dat_2d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr][tmp_var_V_grid][ldi].variables[tmp_var_Vbar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                if   var == 'barot_mag':  data_inst[tmp_datstr] = np.sqrt(map_dat_2d_U_1**2 + map_dat_2d_V_1**2)
                elif var == 'barot_phi':  data_inst[tmp_datstr] = 180.*np.arctan2(map_dat_2d_V_1,map_dat_2d_U_1)/np.pi
                elif var == 'barot_div':  data_inst[tmp_datstr] = vector_div(map_dat_2d_U_1, map_dat_2d_V_1,grid_dict[tmp_datstr]['e1t'],grid_dict[tmp_datstr]['e2t'])
                elif var == 'barot_curl': data_inst[tmp_datstr] = vector_curl(map_dat_2d_U_1, map_dat_2d_V_1,grid_dict[tmp_datstr]['e1t'],grid_dict[tmp_datstr]['e2t'])
                del(map_dat_2d_U_1)
                del(map_dat_2d_V_1)

            del(data_inst_U)
            del(data_inst_V)
    
        elif var in ['StreamFunction']:
            tmp_var_Vbar = 'vocetr_eff'
            data_inst_V,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_Vbar,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            for tmp_datstr in Dataset_lst:
                map_dat_2d_V_1 = data_inst_V[tmp_datstr] 
                #map_dat_2d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_Vbar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            
                #map_dat_2d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_Vbar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                
                data_inst[tmp_datstr] = np.ma.array(stream_from_vocetr_eff(map_dat_2d_V_1),mask = map_dat_2d_V_1==0)
                del(map_dat_2d_V_1)
            del(data_inst_V)
    
        elif var in ['StreamFunction_e3']:
            tmp_var_Vbar = 'vocetr_eff_e3v'


            data_inst_V,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time(tmp_var_Vbar,thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            for tmp_datstr in Dataset_lst:
                map_dat_2d_V_1 = data_inst_V[tmp_datstr] 
                #map_dat_2d_V_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr]['V'][ldi].variables[tmp_var_Vbar][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            
                data_inst[tmp_datstr] = np.ma.array(stream_from_vocetr_eff(map_dat_2d_V_1),mask = map_dat_2d_V_1==0)
                del(map_dat_2d_V_1)
            del(data_inst_V)
    
        elif var.upper() in ['PEA', 'PEAT','PEAS']:
            data_inst_T,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time('votemper',thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            data_inst_S,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time('vosaline',thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)



            #tmp_T_data_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr][var_grid[tmp_datstr][var]][ldi].variables['votemper'][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            #tmp_S_data_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr][var_grid[tmp_datstr][var]][ldi].variables['vosaline'][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                
            for tmp_datstr in Dataset_lst:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                gdept_mat = grid_dict[tmp_datstr]['gdept'][np.newaxis]
                dz_mat = grid_dict[tmp_datstr]['e3t'][np.newaxis]

                tmp_T_data_1 = data_inst_T[tmp_datstr]
                tmp_S_data_1 = data_inst_S[tmp_datstr]

                tmppea_1, tmppeat_1, tmppeas_1 = pea_TS(tmp_T_data_1[np.newaxis],tmp_S_data_1[np.newaxis],gdept_mat,dz_mat,calc_TS_comp = True ) 
                if var.upper() == 'PEA':
                    data_inst[tmp_datstr]= tmppea_1[0]
                elif var.upper() == 'PEAT':
                    data_inst[tmp_datstr] = tmppeat_1[0]
                elif var.upper() == 'PEAS':
                    data_inst[tmp_datstr] = tmppeas_1[0]
                del(tmp_T_data_1)
                del(tmp_S_data_1)
            del(data_inst_T)
            del(data_inst_S)


        elif var.upper() in ['RHO','N2'.upper(),'Pync_Z'.upper(),'Pync_Th'.upper(),'N2max'.upper()]:
            #tmp_rho = {}
            data_inst_T,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time('votemper',thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            data_inst_S,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time('vosaline',thd,ldi,ti,
                current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)


            #tmp_T_data_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr][var_grid[tmp_datstr][var]][ldi].variables['votemper'][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            #tmp_S_data_1 = np.ma.masked_invalid(xarr_dict[tmp_datstr][var_grid[tmp_datstr][var]][ldi].variables['vosaline'][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
            
            
            for tmp_datstr in Dataset_lst:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])

                tmp_T_data_1 = data_inst_T[tmp_datstr]
                tmp_S_data_1 = data_inst_S[tmp_datstr]
                
                tmp_rho = sw_dens(tmp_T_data_1,tmp_S_data_1) 
                

                if var.upper() =='RHO'.upper():
                    data_inst[tmp_datstr]=tmp_rho# - 1000.

                elif var.upper() in ['N2'.upper(),'Pync_Z'.upper(),'Pync_Th'.upper(),'N2max'.upper()]:
                    
                    N2,Pync_Z,Pync_Th,N2_max,N2_maxz = pycnocline_params(tmp_rho[np.newaxis],grid_dict[tmp_datstr]['gdept'],grid_dict[tmp_datstr]['e3t'])
                    
                    if var.upper() =='N2'.upper():data_inst[tmp_datstr]=N2[0]
                    elif var.upper() =='Pync_Z'.upper():data_inst[tmp_datstr]=Pync_Z[0]
                    elif var.upper() =='Pync_Th'.upper():data_inst[tmp_datstr]=Pync_Th[0]
                    elif var.upper() =='N2max'.upper():data_inst[tmp_datstr]=N2_max[0]
                del(tmp_T_data_1)
                del(tmp_S_data_1)
                del(tmp_rho)
            del(data_inst_T)
            del(data_inst_S)
        else:
            print("var in var_d['d'], but not encoded")
            pdb.set_trace()




    else:
        #pdb.set_trace()

        #do_match_time = False

        for tmp_datstr in Dataset_lst:
            th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])

            if tmp_datstr == 'Dataset 1':
                curr_ti = ti
                curr_d_offset = 0
                curr_d_offset_threshold = 1

                curr_load_data = True
            else:
                tmp_grid = var_grid[tmp_datstr][var][0]

                tmp_cur_var_grid = update_cur_var_grid(var,tmp_datstr,ldi, var_grid[tmp_datstr], xarr_dict )
                if len(tmp_cur_var_grid)!=1:
                    print('Current variable (%s) is in two grids (%s)'%(var,tmp_cur_var_grid ))
                    print('Use %s in first grid (%s), and continue?'%(var,tmp_cur_var_grid[0] ))
                    pdb.set_trace()
                    tmp_cur_var_grid = tmp_cur_var_grid[0]
                else:
                    tmp_cur_var_grid = tmp_cur_var_grid[0]

                tmp_datetime_since_1970 = time_d[tmp_datstr][tmp_cur_var_grid]['datetime_since_1970']


                if do_match_time:
                    # Ensure you are loading the same time instances for all data sets, even if they cover different periods
                    # don't load any data for secondary datasets if the times don't match within a tolerance

                    abs_d_offset = np.abs(tmp_datetime_since_1970 - current_time_datetime_since_1970)

                    curr_ti = abs_d_offset.argmin()
                    curr_d_offset = abs_d_offset[curr_ti]

                    curr_d_offset_threshold = np.median(np.diff(tmp_datetime_since_1970))
                    if curr_d_offset_threshold!=curr_d_offset_threshold:
                        curr_d_offset_threshold = 1

                    curr_load_data = curr_d_offset<=curr_d_offset_threshold

                    if curr_load_data == False:
                        print('\nNot Loading data instance for %s as current time is %.2f days from available data, greater than the threshold of %.2f\n\n'%(tmp_datstr,curr_d_offset,curr_d_offset_threshold))

                else:
                    # Allow different times for differnt datasets - helpful for testing.
                    curr_ti = ti
                    curr_d_offset = 0
                    curr_d_offset_threshold = 1
                    if ti<len(tmp_datetime_since_1970):
                        curr_load_data = True
                    else:
                        curr_load_data = False
                    
       
            if curr_load_data:
                #try:


                #pdb.set_trace()

                grid_with_var = var_grid[tmp_datstr][var]
                ngrid_with_var = len(grid_with_var)

                if ngrid_with_var == 1:
                    tmp_cur_var_grid = update_cur_var_grid(var,tmp_datstr,ldi, var_grid[tmp_datstr], xarr_dict )
                    if len(tmp_cur_var_grid)!=1:
                        pdb.set_trace()
                    else:
                        tmp_cur_var_grid = tmp_cur_var_grid[0]
                    if var not in xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables.keys():
                        pdb.set_trace()

                    #pdb.set_trace()
                    tmpcurdims = xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables[var].dims



                    if tide_dim in tmpcurdims:
                        if do_addtideharm:
                            if var not in tide_harm_d['tide_var']: tide_harm_d['tide_var'].append(var)
                        print('reload_data tide_ii:',tide_ii, tide_harm_d['tide_ii'])
                        if var_dim[var] == 3:
                            data_inst[tmp_datstr] = np.ma.masked_invalid(xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables[var].isel(**{tide_dim: tide_ii})[curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                            
                        elif var_dim[var] == 4:
                            #pdb.set_trace()
                            data_inst[tmp_datstr] = np.ma.masked_invalid(xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables[var].isel(**{tide_dim: tide_ii})[curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                        
                    else:


                        if var_dim[var] == 3:
                            data_inst[tmp_datstr] = np.ma.masked_invalid(xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables[var][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                            
                        elif var_dim[var] == 4:
                            #pdb.set_trace()
                            data_inst[tmp_datstr] = np.ma.masked_invalid(xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables[var][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                        else:
                            print('var_dim[var] not 3 or 4',var,var_dim[var]  )


                if (ngrid_with_var > 1) & do_LBC_d[th_d_ind]:
                    tmp_data_inst = {}
                    tmp_LBC_data_out = None
                    for tmp_cur_var_grid in grid_with_var:
                    #tmp_cur_var_grid = update_cur_var_grid(var,tmp_datstr,ldi, var_grid[tmp_datstr], xarr_dict )
                    #if var not in xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables.keys():
                    #    pdb.set_trace()

                        if var_dim[var] == 3:
                            tmp_data_inst_gr = np.ma.masked_invalid(xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables[var][curr_ti,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                            
                        elif var_dim[var] == 4:
                            #pdb.set_trace()
                            tmp_data_inst_gr = np.ma.masked_invalid(xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables[var][curr_ti,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].load())
                        else:
                            print('var_dim[var] not 3 or 4',var,var_dim[var]  )

                        
                        #pdb.set_trace()
                        tmp_LBC_data_out = LBC_regrid_ind_update_one_dataset(do_LBC_d,LBC_coord_d,thd,Dataset_lst,tmp_data_inst_gr,tmp_LBC_data_out,tmp_datstr,tmp_cur_var_grid,grid_dict,var,var_grid)
                        del(tmp_data_inst_gr)
                    data_inst[tmp_datstr] = tmp_LBC_data_out
                    #pdb.set_trace()


            else:
                print('reload_data_instants: failed... ti to late?')
                print('Consider --do_match_time False')

                if var_dim[var] == 3:
                    data_inst[tmp_datstr] = np.ma.zeros((xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables[var][0,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].shape))*np.ma.masked
                    
                elif var_dim[var] == 4:
                    data_inst[tmp_datstr] = np.ma.zeros((xarr_dict[tmp_datstr][tmp_cur_var_grid][ldi].variables[var][0,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].shape))*np.ma.masked
                else:
                    print('var_dim[var] not 3 or 4',var,var_dim[var]  )

    print('======================================')
    print('Reloaded data instances for ti = %i, var = %s %s = %s'%(ti,var,datetime.now(),datetime.now() - start_time_load_inst))
    #pdb.set_trace()
    if data_inst['Dataset 1'].mask.all():
        print("\n\n%s: data_inst['Dataset 1'].mask.all()\n\n"%var)
        pdb.set_trace()


    if do_LBC:
        data_inst = LBC_regrid_ind(do_LBC_d,LBC_coord_d,Dataset_lst,data_inst,grid_dict,var,var_grid)

    #pdb.set_trace()
    if EOS_d is None:
        EOS_d = {}
        EOS_d['do_TEOS_EOS_conv'] = False

    if EOS_d['do_TEOS_EOS_conv']:
        if var =='votemper':
            if EOS_d['T']:
                
                data_inst_S,preload_data_ti_T,preload_data_var_T,preload_data_ldi_T= reload_data_instances_time('vosaline',thd,ldi,ti,
                    current_time_datetime_since_1970,time_d,var_d,var_grid, lon_d, lat_d, xarr_dict, grid_dict,var_dim,Dataset_lst,load_2nd_files,
                    do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            
        for tmp_datstr in Dataset_lst:
            th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])

            dep = grid_dict[tmp_datstr]['gdept']
            lon = lon_d[th_d_ind]
            lat = lat_d[th_d_ind]

            if var =='vosaline':
                if EOS_d['S']:

                    if EOS_d[th_d_ind] == 'TEOS10_2_EOS80':
                        data_inst[tmp_datstr] = EOS_convert_TEOS10_2_EOS80_S(data_inst[tmp_datstr], dep, lon, lat,tmp_datstr = tmp_datstr)
                    elif EOS_d[th_d_ind] == 'EOS80_2_TEOS10':
                        data_inst[tmp_datstr] = EOS_convert_EOS80_2_TEOS10_S(data_inst[tmp_datstr], dep, lon, lat,tmp_datstr = tmp_datstr)
                    

            elif var =='votemper':
                if EOS_d['T']:

                    if EOS_d[th_d_ind] == 'TEOS10_2_EOS80':
                        data_inst[tmp_datstr] = EOS_convert_TEOS10_2_EOS80_T(data_inst[tmp_datstr],data_inst_S[tmp_datstr], dep, lon, lat,tmp_datstr = tmp_datstr)
                    elif EOS_d[th_d_ind] == 'EOS80_2_TEOS10':
                        data_inst[tmp_datstr] = EOS_convert_EOS80_2_TEOS10_T(data_inst[tmp_datstr],data_inst_S[tmp_datstr], dep, lon, lat,tmp_datstr = tmp_datstr)
                        


    return data_inst,preload_data_ti,preload_data_var,preload_data_ldi


def reload_time_dist_data_comb_time(var,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,
                              ii_in,jj_in,iijj_ind,nz,ntime,grid_dict,z_meth,zz,zi,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,
                              do_LBC = None, do_LBC_d = None,LBC_coord_d = None, EOS_d = None,do_match_time = True,secdataset_proc = None):       
    """
    Load the data for a time-distance (Hovmoller-like) plot along a path, for every dataset.

    Loads the variable (or derived variable) at each time along the selected
    section, at the selected depth method (z_meth, zz or zi), for Dataset 1 and,
    where present, secondary datasets and their differences.

    Parameters
    ----------
    var : str
        Variable name.
    var_mat : array-like
        All variables of Dataset 1.
    var_grid, var_dim : dict
        Grids and number of dimensions per variable.
    deriv_var : list of str
        Derived variables (var_d['d']).
    ldi : int
        Index of the first file to load.
    thd : dict
        Thinning options.
    time_datetime : array-like
        Datetimes of all times.
    time_d : dict
        Time information per dataset and grid.
    ii_in, jj_in : int
        Selected location on the Dataset 1 grid.
    iijj_ind : dict
        Matching i, j indices on each secondary dataset's grid.
    nz, ntime : int
        Number of depth levels and times.
    grid_dict : dict
        Grid metrics per dataset.
    z_meth : str
        Depth method ('ss', 'nb', 'z_slice', 'z_index', ...).
    zz : float
        Depth for 'z_slice'.
    zi : int
        Level for 'z_index'.
    lon_d, lat_d : dict
        Longitude / latitude per dataset number.
    xarr_dict : dict
        xarray datasets per dataset and grid.
    do_mask_dict : dict
        {dataset: bool}, whether to apply tmask.
    load_2nd_files : bool
        Whether further datasets are loaded.
    Dataset_lst : list of str
        Dataset names.
    configd : dict
        Configuration per dataset number.
    do_LBC, do_LBC_d, LBC_coord_d, EOS_d, do_match_time
        As for reload_data_instances_time.
    secdataset_proc : str, optional
        Dataset selection (e.g. 'Dataset 2' or 'Dat2-Dat1').

    Returns
    -------
    numpy.ndarray
        Time-distance data for the selected dataset(s).

    Example
    -------
    >>> timdist_dat_dict = reload_time_dist_data_comb_time(var, var_d[1]['mat'], var_grid, var_dim,
    ...     var_d['d'], ldi, thd, time_datetime, time_d, ii, jj, iijj_ind, nz, ntime, grid_dict,
    ...     z_meth, zz, zi, lon_d, lat_d, xarr_dict, do_mask_dict, load_second_files, Dataset_lst, configd,
    ...     secdataset_proc=secdataset_proc)
    """
    #Dataset_lst = [ss for ss in xarr_dict.keys()]   
    # #do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d   
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')    
            
    '''
    reload the data for the timdistmuller plot
    '''
    ii,jj = ii_in,jj_in

    timdist_dat = {}

    for xy in ['x','y']:
        timdist_dat[xy] = {}
        timdist_dat[xy]['t'] = time_datetime.copy()
        if xy == 'x':
            timdist_dat[xy]['z'] = grid_dict['Dataset 1']['gdept'][:,jj_in,:].copy()
            timdist_dat[xy]['x'] =  lon_d[1][jj_in,:].copy()

        elif xy == 'y':
            timdist_dat[xy]['z'] = grid_dict['Dataset 1']['gdept'][:,:,ii_in].copy()
            timdist_dat[xy]['x'] =  lat_d[1][:,ii_in].copy()



        timdist_dat[xy]['Sec Grid'] = {}
        for tmp_datstr in Dataset_lst:
            #if secdataset_proc is not None:
            #    if tmp_datstr == secdataset_proc: continue
            th_d_ind = int(tmp_datstr[8:]) 
            timdist_dat[xy]['Sec Grid'][tmp_datstr] = {}
            tmp_grid = var_grid[tmp_datstr][var][0]
            ############################
            tmp_cur_var_grid = update_cur_var_grid(var,tmp_datstr,ldi, var_grid[tmp_datstr], xarr_dict )
                
            timdist_dat[xy]['Sec Grid'][tmp_datstr]['t'] = time_d[tmp_datstr][tmp_grid]['datetime'].copy()


            #if the same config, extract same point. 
            #if configd[th_d_ind] == configd[1]: 
            if (configd[th_d_ind].upper() == configd[1].upper())|(configd[th_d_ind].split('_')[0].upper() == configd[1].split('_')[0].upper()):            
                ii,jj = ii_in,jj_in    
            #if differnet config
            else:
                # find equivalent iijj coord
                ii,jj = iijj_ind[tmp_datstr]['ii'],iijj_ind[tmp_datstr]['jj']


            if xy == 'x':
                timdist_dat[xy]['Sec Grid'][tmp_datstr]['z'] = grid_dict[tmp_datstr]['gdept'][:,jj_in,:].copy()
                timdist_dat[xy]['Sec Grid'][tmp_datstr]['x'] =  lon_d[th_d_ind][jj_in,:].copy()

            elif xy == 'y':
                timdist_dat[xy]['Sec Grid'][tmp_datstr]['z'] = grid_dict[tmp_datstr]['gdept'][:,:,ii_in].copy()
                timdist_dat[xy]['Sec Grid'][tmp_datstr]['x'] =  lat_d[th_d_ind][:,ii_in].copy()

            ############################
            
    for xy in ['x','y']:

        timdist_start = datetime.now()


        
        if var in var_mat:

            #tmp_var_grid_ind = 0
            #tmp_cur_var_grid

            for tmp_datstr in Dataset_lst:

                if secdataset_proc is not None:
                    if tmp_datstr != secdataset_proc: continue
                
                th_d_ind = int(tmp_datstr[8:]) 
                #th_d_ind = int(tmp_datstr[8:])

                tmp_cur_var_grid = update_cur_var_grid(var,tmp_datstr,ldi, var_grid[tmp_datstr], xarr_dict )

                #if tmp_datstr == 'Dataset 1':
                #    timdist_dat_2d = True
                #    if len(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].shape) == 3:
                #        timdist_dat_2d = False


                
                #if the same config, extract same point. 
                #if configd[th_d_ind] == configd[1]: 
                if (configd[th_d_ind].upper() == configd[1].upper())|(configd[th_d_ind].split('_')[0].upper() == configd[1].split('_')[0].upper()):            
                    ii,jj = ii_in,jj_in    
                #if differnet config
                else:
                    # find equivalent iijj coord
                    ii,jj = iijj_ind[tmp_datstr]['ii'],iijj_ind[tmp_datstr]['jj']

                #save orig_ii,orig_jj, as gdept not on LBC grid
                orig_ii,orig_jj = ii,jj

                cur_var_grid = None



                if (cur_var_grid is None) | isinstance(cur_var_grid,np.ndarray):
                    cur_var_grid = tmp_cur_var_grid[0]

                if var not in xarr_dict[tmp_datstr][cur_var_grid][ldi].variables.keys():
                    print('reload_timdist_data_comb_time - var no in current grid')
                    pdb.set_trace()

                # Copy to second grid
                timdist_dat[xy]['Sec Grid'][tmp_datstr]['t'] = time_d[tmp_datstr][cur_var_grid]['datetime'].copy()
                #if np.ma.is_masked(ii*jj):
                #    timdist_dat[xy]['Sec Grid'][tmp_datstr]['z'] = np.linspace(0,1,grid_dict[tmp_datstr]['gdept'][:,0,0].size)
                #else:
                #    timdist_dat[xy]['Sec Grid'][tmp_datstr]['z'] = grid_dict[tmp_datstr]['gdept'][:,ii,jj].copy()# [:,thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].copy()
                    
                if tmp_datstr == 'Dataset 1':
                    timdist_dat[xy]['t'] = time_d[tmp_datstr][cur_var_grid]['datetime'].copy()


                tmpnz, tmpnj, tmpni = grid_dict[tmp_datstr]['gdept'][:,:,:].shape

                if np.ma.is_masked(ii*jj):
                    if xy == 'x':
                        timdist_dat[xy]['Sec Grid'][tmp_datstr]['z'] = np.tile(np.linspace(0,1,grid_dict[tmp_datstr]['gdept'][:,0,0].size),(tmpni,1)).T
                    elif xy == 'y':
                        timdist_dat[xy]['Sec Grid'][tmp_datstr]['z'] = np.tile(np.linspace(0,1,grid_dict[tmp_datstr]['gdept'][:,0,0].size),(tmpnj,1)).T
                else:
                    
                    try:
                        #use orig_ii,orig_jj, as gdepth not on LBC grid
                        if xy == 'x':
                            timdist_dat[xy]['Sec Grid'][tmp_datstr]['z'] = grid_dict[tmp_datstr]['gdept'][:,orig_jj,:].copy()
                        elif xy == 'y':
                            timdist_dat[xy]['Sec Grid'][tmp_datstr]['z'] = grid_dict[tmp_datstr]['gdept'][:,:,orig_ii].copy()
                        
                    except:
                        print('get gdepth exception')
                        pdb.set_trace()
                    #timdist_dat[xy][tmp_datstr] = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var][:,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']][:,:,jj,ii].load()).T
         







                Sec_Grid_ntime = timdist_dat[xy]['Sec Grid'][tmp_datstr]['t'].size
                Sec_Grid_nx = timdist_dat[xy]['Sec Grid'][tmp_datstr]['x'].size
                if var_dim[var] == 4:
                    timdist_dat[xy][tmp_datstr] = np.ma.zeros((Sec_Grid_ntime,nz, Sec_Grid_nx))*np.ma.masked
                    timdist_dat[xy]['Sec Grid'][tmp_datstr]['data']  = np.ma.zeros((Sec_Grid_ntime,nz, Sec_Grid_nx))*np.ma.masked
                else:
                    timdist_dat[xy][tmp_datstr] = np.ma.zeros((Sec_Grid_ntime, Sec_Grid_nx))*np.ma.masked
                    timdist_dat[xy]['Sec Grid'][tmp_datstr]['data']  = np.ma.zeros((Sec_Grid_ntime, Sec_Grid_nx))*np.ma.masked




                #pdb.set_trace()

                if (do_LBC is None)|(do_LBC == False)|(do_LBC & do_LBC_d[th_d_ind] == False):



                    if not np.ma.is_masked(ii*jj): # if it is masked, don't need to do anything as preallocated masked array


                        if xy == 'x':
                            timdist_dat[xy][tmp_datstr] = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][:,jj].load()).T
                            #timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'] = timdist_dat[xy][tmp_datstr].copy() #np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].load())
                        elif xy == 'y':
                            timdist_dat[xy][tmp_datstr] = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,:].load()).T
                            #timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'] = timdist_dat[xy][tmp_datstr].copy() #np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].load())
                        timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'] = timdist_dat[xy][tmp_datstr].copy() #np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].load())
                    



                else:

                    if do_LBC:
                        #tmp_datstr = 'Dataset 1'
                        if do_LBC_d[th_d_ind]:
                            cur_var_grid_ii_lst = []
                            for tmp_LBC_grid in tmp_cur_var_grid:
                                if tmp_LBC_grid == 'T': tmp_LBC_grid = 'T_1'

                                tmpii, tmpjj = ii,jj
                                
                                LBC_set = int(tmp_LBC_grid[-1])
                                LBC_type = tmp_LBC_grid[:-2]

                                if LBC_type in ['T','U','V']:
                                    tmpLBCnbj = LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type.lower()]-1
                                    tmpLBCnbi = LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type.lower()]-1
                                elif LBC_type in ['T_bt','U_bt','V_bt']:
                                    tmpLBCnbj = LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type[0].lower()][LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]-1
                                    tmpLBCnbi = LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type[0].lower()][LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]-1

                                #if var_dim[var] == 3:pdb.set_trace()
                                #pdb.set_trace()
                                if xy == 'x': 
                                    if (orig_jj == tmpLBCnbj).any():
                                        tmpii = 0
                                        #tmpjj = np.where((orig_jj == tmpLBCnbj))[1]
                                        tmpjj = np.where((orig_jj == tmpLBCnbj).T)[0]

                                        if var_dim[var] == 4:
                                            timdist_dat[xy][tmp_datstr][:,:,tmpLBCnbi[orig_jj == tmpLBCnbj]] = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var][:,:,0,tmpjj].load())
                                        elif var_dim[var] == 3:
                                            timdist_dat[xy][tmp_datstr][:,tmpLBCnbj[orig_ii == tmpLBCnbi]] = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var][:,0,tmpjj].load())


                                elif xy == 'y':
                                    if (orig_ii == tmpLBCnbi).any():
                                        tmpjj = 0
                                        #tmpii = np.where((orig_ii == tmpLBCnbi))[1]
                                        tmpii = np.where((orig_ii == tmpLBCnbi).T)[0]
                                        
                                        if var_dim[var] == 4:
                                            timdist_dat[xy][tmp_datstr][:,:,tmpLBCnbj[orig_ii == tmpLBCnbi]] = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var][:,:,0,tmpii].load())
                                        elif var_dim[var] == 3:
                                            timdist_dat[xy][tmp_datstr][:,tmpLBCnbj[orig_ii == tmpLBCnbi]] = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var][:,0,tmpii].load())


                                timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'] = timdist_dat[xy][tmp_datstr].copy() #np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].load())
                    
                


                                #if timdist_dat[xy][tmp_datstr].mask.all():
                                #    print('Time-dist: ',xy,' is all masked')
                                #    pdb.set_trace()
                                    #pdb.set_trace()
                                '''
                                LBC_dist_mat = np.sqrt((tmpLBCnbj - tmpjj) **2  + (tmpLBCnbi - tmpii)**2)
                                if LBC_dist_mat.min()<1:
                                    tmpii = LBC_dist_mat.argmin()
                                else:
                                    tmpii = np.ma.masked
                                '''

                                cur_var_grid_ii_lst.append(tmpii)
                                cur_var_grid_ii_mat = np.ma.array(cur_var_grid_ii_lst)


                #pdb.set_trace()
                print(tmp_datstr,xy,  timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'].shape, timdist_dat[xy]['Sec Grid'][tmp_datstr]['t'].shape, timdist_dat[xy]['Sec Grid'][tmp_datstr]['z'].shape, (timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'].mask == False).sum())
        
                if do_mask_dict[tmp_datstr]:
                    try:
                    
                        if np.ma.is_masked(ii*jj) == False:
                            
                            if xy == 'x':
                                tmp_mask = grid_dict[tmp_datstr]['tmask'][:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']][:,orig_jj,:] == 0
                            elif xy == 'y':
                                tmp_mask = grid_dict[tmp_datstr]['tmask'][:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']][:,:,orig_ii] == 0
                            if var_dim[var] == 3:
                                tmp_mask = tmp_mask[0]
                            timdist_dat[xy][tmp_datstr][:,tmp_mask] = np.ma.masked
                            timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'][:,tmp_mask] = np.ma.masked
                            '''
                            if var_dim[var] == 4:
                                timdist_dat[xy][tmp_datstr][:,tmp_mask] = np.ma.masked
                                timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'][:,tmp_mask] = np.ma.masked
                            else:    
                                timdist_dat[xy][tmp_datstr][:,tmp_mask[0]] = np.ma.masked
                                timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'][:,tmp_mask[0]] = np.ma.masked
                            '''
                            
                    except:
                        print('timdist_time masked exception')
                        pdb.set_trace()


                
                #if the same config, extract same point. 
                #if configd[th_d_ind] == configd[1]: 
                #if (configd[th_d_ind].upper() == configd[1].upper())|(configd[th_d_ind].split('_')[0].upper() == configd[1].split('_')[0].upper()):
                # 
                #    print('')
                #if differnet config
                #else:

                # if the config is different from thefirst one, we need to interpolate the depths (and time)
                if ((configd[th_d_ind].upper() == configd[1].upper())|(configd[th_d_ind].split('_')[0].upper() == configd[1].split('_')[0].upper()))==False:
                    #print('not set for differing configs')
                    #pdb.set_trace()
                    ## find equivalent iijj coord
                    #ii_2nd_ind,jj_2nd_ind = iijj_ind[tmp_datstr]['ii'],iijj_ind[tmp_datstr]['jj']

                    

                    # Create a dummy array (effectively copy of Dataset 1)
                    #timdist_dat[xy][tmp_datstr] = np.ma.zeros(xarr_dict['Dataset 1'][var_grid['Dataset 1'][var][0]][ldi].variables[var][:,:,thd[1]['y0']:thd[1]['y1']:thd[1]['dy'],thd[1]['x0']:thd[1]['x1']:thd[1]['dx']].shape[1::-1])*np.ma.masked

                    if not np.ma.is_masked(ii*jj):
                    
                        # extract data for current dataset
                        #tmpdat_timdist = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var][:,:,thd[2]['y0']:thd[2]['y1']:thd[2]['dy'],thd[2]['x0']:thd[2]['x1']:thd[2]['dx']][:,:,jj,ii].load())
                        #tmpdat_timdist = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var][:,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']][:,:,jj,ii].load())
                        #tmpdat_timdist = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].load()).T
                    

                        if xy == 'x':
                            tmpdat_timdist = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][:,jj].load()).T
                        elif xy == 'y':
                            tmpdat_timdist = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,:].load()).T
                        
                        timdist_dat[xy][tmp_datstr] =tmpdat_timdist


                    else:
                        print('iijj masked',tmp_datstr)
                        #timdist_dat['Sec Grid'][tmp_datstr]['t'] = timdist_dat['t'].copy()
                        #timdist_dat['Sec Grid'][tmp_datstr]['z']= tmpdat_timdist_gdept.copy()
                        tmpnx = timdist_dat[xy]['Sec Grid'][tmp_datstr]['x'].size


                        if var_dim[var] == 4:#if timdist_dat_2d:
                            timdist_dat[xy][tmp_datstr] = np.ma.zeros((ntime,nz,tmpnx))*np.ma.masked
                            timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'] = np.ma.zeros((ntime,nz,tmpnx))*np.ma.masked
                        else:
                            timdist_dat[xy][tmp_datstr] = np.ma.zeros((ntime,tmpnx))*np.ma.masked
                            timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'] = np.ma.zeros((ntime,tmpnx))*np.ma.masked

                    #timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'] = timdist_dat[xy][tmp_datstr].copy()
                #else:
                #    print('I think we can now natively show timdist_time from other configs')
                #    pdb.set_trace()

                #pdb.set_trace()

                if var_dim[var] == 4:
                    for timdist_ext_ind in [1]: # [0,1]: # original grid and secondary grid

                        if timdist_ext_ind == 0:
                            tmp_timdist_dat = timdist_dat[xy][tmp_datstr].copy()
                            tmp_timdist_z = timdist_dat[xy]['z'].copy()
                            if xy == 'x':
                                #ts_e3t_1 = np.ma.array(grid_dict['Dataset 1']['e3t'][:,jj_in,:], mask = tmp_timdist_dat[0].mask)
                                ts_e3t_1 = np.ma.array(grid_dict[tmp_datstr]['e3t'][:,jj_in,:], mask = tmp_timdist_dat[0].mask)
                            elif xy == 'y':
                                #ts_e3t_1 = np.ma.array(grid_dict['Dataset 1']['e3t'][:,:,ii_in], mask = tmp_timdist_dat[0].mask)
                                ts_e3t_1 = np.ma.array(grid_dict[tmp_datstr]['e3t'][:,:,ii_in], mask = tmp_timdist_dat[0].mask)
                        else:
                            tmp_timdist_dat = timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'].copy()
                            tmp_timdist_z = timdist_dat[xy]['Sec Grid'][tmp_datstr]['z'].copy()
                            #pdb.set_trace()
                            if xy == 'x':
                                ts_e3t_1 = np.ma.array(grid_dict[tmp_datstr]['e3t'][:,jj_in,:], mask = tmp_timdist_dat[0].mask)
                            elif xy == 'y':
                                ts_e3t_1 = np.ma.array(grid_dict[tmp_datstr]['e3t'][:,:,ii_in], mask = tmp_timdist_dat[0].mask)
                        #pdb.set_trace()
                        if z_meth in ['ss','nb','df','zm','zx','zn','zd','zs']:
                            if z_meth == 'ss':
                                ss_ts_dat_1 = tmp_timdist_dat[:,0,:].copy()
                            elif z_meth == 'nb':
                                timdist_nb_ind_1 = (tmp_timdist_dat[0].mask == False).sum(axis = 0)-1
                                nb_ts_dat_1 = np.ma.array([tmp_timdist_dat[:,nb_i,i_i] for i_i,nb_i in enumerate( timdist_nb_ind_1)]).T
                            elif z_meth == 'df':
                                ss_ts_dat_1 = tmp_timdist_dat[:,0,:].copy()
                                timdist_nb_ind_1 = (tmp_timdist_dat[0].mask == False).sum(axis = 0)-1
                                nb_ts_dat_1 = np.ma.array([tmp_timdist_dat[:,nb_i,i_i] for i_i,nb_i in enumerate( timdist_nb_ind_1)]).T
                                df_ts_dat_1 = ss_ts_dat_1 - nb_ts_dat_1
                            elif z_meth == 'zm':
                                # We are working on the native time grid, but we have interpolated to Dataset 1 depths, so 
                                # we should use e3t from Dataset 1
                                #if xy == 'x':
                                #    ts_e3t_1 = np.ma.array(grid_dict['Dataset 1']['e3t'][:,jj_in,:], mask = tmp_timdist_dat[0].mask)
                                #elif xy == 'y':
                                #    ts_e3t_1 = np.ma.array(grid_dict['Dataset 1']['e3t'][:,:,ii_in], mask = tmp_timdist_dat[0].mask)

                                ts_dm_wgt_1 = ts_e3t_1/ts_e3t_1.sum(axis = 0)
                                zm_ts_dat_1 = ((tmp_timdist_dat*ts_dm_wgt_1)).sum(axis =1)
                            elif z_meth == 'zx':
                                zx_ts_dat_1 = tmp_timdist_dat[:].max(axis = 1).copy()
                                #mx_ts_dat_1 = tmp_timdist_dat[:-3].max(axis = 0).copy()
                            elif z_meth == 'zn':
                                zn_ts_dat_1 = tmp_timdist_dat.min(axis = 1).copy()
                            elif z_meth == 'zd': #z depsike
                                #effectively high pass filter the data
                                tmp_timdist_dat_1_hpf = tmp_timdist_dat[:,1:-1] - ((tmp_timdist_dat[:,0:-2] + 2*tmp_timdist_dat[:,1:-1] + tmp_timdist_dat[:,2:])/4)
                                
                                zzzwgt = np.ones((tmp_timdist_dat_1_hpf.shape[1]))
                                zzzwgt[1::2] = -1
                                #zd_ts_dat_1 = np.abs((     tmp_timdist_dat_1_hpf.T*zzzwgt).T.mean(axis = 0))

                                zd_ts_dat_1 = np.abs((tmp_timdist_dat_1_hpf.transpose(0,2,1)*zzzwgt).mean(axis = 2))
                                del(tmp_timdist_dat_1_hpf)
                            elif z_meth == 'zs':
                                zs_ts_dat_1 = tmp_timdist_dat.std(axis = 1).copy()
                            

                            if z_meth == 'ss':
                                tmp_ts_dat_dict_out = ss_ts_dat_1
                            elif z_meth == 'nb':
                                tmp_ts_dat_dict_out = nb_ts_dat_1
                            elif z_meth == 'df':
                                tmp_ts_dat_dict_out = df_ts_dat_1
                            elif z_meth == 'zm':
                                # We are working on the native time grid, but we have interpolated to Dataset 1 depths, so 
                                # we should use e3t from Dataset 1
                                #ts_e3t_1 = np.ma.array(grid_dict['Dataset 1']['e3t'][:,jj,ii], mask = tmp_timdist_dat[:,0].mask)
                                #ts_dm_wgt_1 = ts_e3t_1/ts_e3t_1.sum()
                                #ts_dat_dict[tmp_datstr] = ((tmp_timdist_dat.T*ts_dm_wgt_1).T).sum(axis = 0)
                                tmp_ts_dat_dict_out = zm_ts_dat_1
                            elif z_meth == 'zx':
                                tmp_ts_dat_dict_out = zx_ts_dat_1
                            elif z_meth == 'zn':
                                tmp_ts_dat_dict_out = zn_ts_dat_1
                            elif z_meth == 'zd':
                                tmp_ts_dat_dict_out = zd_ts_dat_1
                            elif z_meth == 'zs':
                                tmp_ts_dat_dict_out = zs_ts_dat_1

                        elif z_meth == 'z_slice':
                            #for tmp_datstr in Dataset_lst:
                            #tmp_timdist_dat = timdist_dat_dict['Sec Grid'][tmp_datstr]['data']
                            timdist_zi = (np.abs(zz - tmp_timdist_z)).argmin(axis = 0)
                            #ts_dat_dict[tmp_datstr] = tmp_timdist_dat[timdist_zi,:].copy()
                            #tmp_ts_dat_dict_out = tmp_timdist_dat[xy][timdist_zi,:].copy()
                            try:
                                tmp_ts_dat_dict_out = np.ma.array([tmp_timdist_dat[:,zm_i,i_i] for i_i,zm_i in enumerate( timdist_zi)]).T
                            except:
                                pdb.set_trace()

                        elif z_meth == 'z_index':
                            #for tmp_datstr in Dataset_lst:

                            #tmp_timdist_dat = timdist_dat_dict['Sec Grid'][tmp_datstr]['data']

                            #ts_dat_dict[tmp_datstr] = tmp_timdist_dat[zi,:]
                            tmp_ts_dat_dict_out = tmp_timdist_dat[:,zi,:].copy()
                        else:
                            print('reload_ts_data_comb_time z_meth not recognised')
                            pdb.set_trace()

                    
                        if timdist_ext_ind == 0:
                            timdist_dat[xy][tmp_datstr] = tmp_ts_dat_dict_out.copy()
                        else:
                            timdist_dat[xy]['Sec Grid'][tmp_datstr]['data'] = tmp_ts_dat_dict_out.copy()
                        del(tmp_ts_dat_dict_out)
                            







        else: # var not in  var_mat or deriv_var


            print('not set for no var')
            pdb.set_trace()
            '''
            for tmp_datstr in Dataset_lst: 
                if var_dim[var] == 4:#if timdist_dat_2d:
                    timdist_dat[xy][tmp_datstr] = np.ma.zeros((nz,ntime))*np.ma.masked
                else:
                    timdist_dat[xy][tmp_datstr] = np.ma.zeros((ntime))*np.ma.masked
            '''
            
        timdist_stop = datetime.now()
        

        '''
        for tmp_datstr in Dataset_lst:
            if 'data' not in timdist_dat['Sec Grid'][tmp_datstr].keys(): 
                print("Adding timdist_dat['Sec Grid'][tmp_datstr]['data']")
                timdist_dat['Sec Grid'][tmp_datstr]['data'] = timdist_dat[tmp_datstr].copy()
        '''


        #timdist_dat_2d = True
        #if len(timdist_dat['Dataset 1'].shape) == 1:
        #    timdist_dat_2d = False

        # temporally regrid the timdist data onto the the Dataset 1
        tmpx_1 = timdist_dat[xy]['t']
        #pdb.set_trace()
        # create a time stamp, time since an origin.
        #if 360 day calendar, timdist_dat[xy]['t'] isn';'t a datetime
        #do_match_time = False

        timdist_date_datetime = True
        if isinstance(timdist_dat[xy]['t'][0],float):
            timdist_date_datetime = False

        # if not 360days, we can use timestamps, otherwise not, 
        if timdist_date_datetime:
            tmp_timestamp_1 = np.array([ss.timestamp() for ss in timdist_dat[xy]['t']])
        else:
            tmp_timestamp_1 = timdist_dat[xy]['t'].copy()

        
        #Estimate a threshold of allowable time differences.     
        curr_d_offset_threshold = np.median(np.diff(tmp_timestamp_1))
        if curr_d_offset_threshold!=curr_d_offset_threshold:
            curr_d_offset_threshold = 86400


        #ntimdistt = tmpx_1# timdist_dat['Dataset 1'].shape[1]

    #pdb.set_trace()
    return timdist_dat


def reload_hov_data_comb_time(var,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,
                              ii_in,jj_in,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,
                              load_2nd_files,Dataset_lst,configd,
                              do_LBC = None, do_LBC_d = None,LBC_coord_d = None, EOS_d = None,
                              do_match_time = True,tide_harm_d = None):       
    """
    Load the data for a Hovmoller (depth against time) plot at the selected location, for every dataset.

    For every time, the profile at (ii_in, jj_in) is read from the files (and derived
    variables computed from their components), for Dataset 1 and secondary datasets
    on their own grids.

    Parameters
    ----------
    var : str
        Variable name.
    var_mat : array-like
        All variables of Dataset 1.
    var_grid, var_dim : dict
        Grids and number of dimensions per variable.
    deriv_var : list of str
        Derived variables (var_d['d']).
    ldi : int
        Index of the first file to load.
    thd : dict
        Thinning options.
    time_datetime : array-like
        Datetimes of all times.
    time_d : dict
        Time information per dataset and grid.
    ii_in, jj_in : int
        Selected location on the Dataset 1 grid.
    iijj_ind : dict
        Matching i, j indices on each secondary dataset's grid.
    nz, ntime : int
        Number of depth levels and times.
    grid_dict : dict
        Grid metrics per dataset.
    lon_d, lat_d : dict
        Longitude / latitude per dataset number.
    xarr_dict : dict
        xarray datasets per dataset and grid.
    do_mask_dict : dict
        {dataset: bool}, whether to apply tmask.
    load_2nd_files : bool
        Whether further datasets are loaded.
    Dataset_lst : list of str
        Dataset names.
    configd : dict
        Configuration per dataset number.
    do_LBC, do_LBC_d, LBC_coord_d, EOS_d, do_match_time, tide_harm_d
        As for reload_data_instances_time.

    Returns
    -------
    dict
        hov_dat['x'] = times, hov_dat['y'] = depths, and hov_dat['Dataset N'] = (depth, time) data.

    Example
    -------
    >>> hov_dat_dict = reload_hov_data_comb_time(var, var_d[1]['mat'], var_grid, var_dim, var_d['d'],
    ...     ldi, thd, time_datetime, time_d, ii, jj, iijj_ind, nz, ntime, grid_dict, lon_d, lat_d,
    ...     xarr_dict, do_mask_dict, load_second_files, Dataset_lst, configd, do_LBC=do_LBC,
    ...     do_LBC_d=do_LBC_d, LBC_coord_d=LBC_coord_d, EOS_d=EOS_d, do_match_time=do_match_time)
    """
    #Dataset_lst = [ss for ss in xarr_dict.keys()]   
    # #do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d   
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')    
            
    '''
    reload the data for the Hovmuller plot
    '''
    ii,jj = ii_in,jj_in

    hov_dat = {}

    hov_dat['x'] = time_datetime.copy()
    hov_dat['y'] = grid_dict['Dataset 1']['gdept'][:,jj_in,ii_in].copy()
    hov_dat['Sec Grid'] = {}
    for tmp_datstr in Dataset_lst:
        hov_dat['Sec Grid'][tmp_datstr] = {}
        tmp_grid = var_grid[tmp_datstr][var][0]
        
        
        ############################
        tmp_cur_var_grid = update_cur_var_grid(var,tmp_datstr,ldi, var_grid[tmp_datstr], xarr_dict )
            
        hov_dat['Sec Grid'][tmp_datstr]['x'] = time_d[tmp_datstr][tmp_grid]['datetime'].copy()
        ############################

    

    hov_start = datetime.now()


    if var in deriv_var:
        #pdb.set_trace()
        if var == 'baroc_mag':

            tmp_var_U, tmp_var_V = 'vozocrtx','vomecrty'

            hov_dat_U_dict = reload_hov_data_comb_time(tmp_var_U,var_mat,var_grid,var_dim,deriv_var,ldi,
                                                       thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,
                                                       grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,
                                                       load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, 
                                                       do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, 
                                                       EOS_d=EOS_d,do_match_time=do_match_time,
                                                       tide_harm_d = tide_harm_d)
            hov_dat_V_dict = reload_hov_data_comb_time(tmp_var_V,var_mat,var_grid,var_dim,deriv_var,ldi,
                                                       thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,
                                                       grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,
                                                       load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, 
                                                       do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, 
                                                       EOS_d=EOS_d,do_match_time=do_match_time,
                                                       tide_harm_d = tide_harm_d)

            for tmp_datstr in Dataset_lst:
                hov_dat[tmp_datstr]  = np.sqrt(hov_dat_U_dict[tmp_datstr]**2 + hov_dat_V_dict[tmp_datstr]**2)

        elif var == 'baroc_phi':

            tmp_var_U, tmp_var_V = 'vozocrtx','vomecrty'

            hov_dat_U_dict = reload_hov_data_comb_time(tmp_var_U,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            hov_dat_V_dict = reload_hov_data_comb_time(tmp_var_V,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)

            for tmp_datstr in Dataset_lst:
                hov_dat[tmp_datstr]  = 180.*np.arctan2(hov_dat_V_dict[tmp_datstr],hov_dat_U_dict[tmp_datstr])/np.pi
       
        elif var == 'dUdz':

            tmp_var_U, tmp_var_V = 'vozocrtx','vomecrty'

            hov_dat_U_dict = reload_hov_data_comb_time(tmp_var_U,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            #hov_dat_V_dict = reload_hov_data_comb_time(tmp_var_V,var_mat,var_grid,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd)
            #pdb.set_trace()
            for tmp_datstr in Dataset_lst:
                hov_dat[tmp_datstr] = hov_dat_U_dict[tmp_datstr]
                hov_dat[tmp_datstr][0:-1] = hov_dat[tmp_datstr][0:-1] - hov_dat[tmp_datstr][1:]

       
        elif var == 'dVdz':

            tmp_var_U, tmp_var_V = 'vozocrtx','vomecrty'

            #hov_dat_U_dict = reload_hov_data_comb_time(tmp_var_U,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd)
            hov_dat_V_dict = reload_hov_data_comb_time(tmp_var_V,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)

            for tmp_datstr in Dataset_lst:
                hov_dat[tmp_datstr]  = hov_dat_V_dict[tmp_datstr]
                hov_dat[tmp_datstr][0:-1] = hov_dat[tmp_datstr][0:-1] - hov_dat[tmp_datstr][1:]

       
        elif var == 'abs_dUdz':

            tmp_var_U, tmp_var_V = 'vozocrtx','vomecrty'

            hov_dat_U_dict = reload_hov_data_comb_time(tmp_var_U,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            #hov_dat_V_dict = reload_hov_data_comb_time(tmp_var_V,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd)
            #pdb.set_trace()
            for tmp_datstr in Dataset_lst:
                hov_dat[tmp_datstr] = hov_dat_U_dict[tmp_datstr]
                hov_dat[tmp_datstr][0:-1] = hov_dat[tmp_datstr][0:-1] - hov_dat[tmp_datstr][1:]
                hov_dat[tmp_datstr] = np.abs(hov_dat[tmp_datstr])

       
        elif var == 'abs_dVdz':

            tmp_var_U, tmp_var_V = 'vozocrtx','vomecrty'

            #hov_dat_U_dict = reload_hov_data_comb_time(tmp_var_U,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd)
            hov_dat_V_dict = reload_hov_data_comb_time(tmp_var_V,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)

            for tmp_datstr in Dataset_lst:
                hov_dat[tmp_datstr]  = hov_dat_V_dict[tmp_datstr]
                hov_dat[tmp_datstr][0:-1] = hov_dat[tmp_datstr][0:-1] - hov_dat[tmp_datstr][1:]
                hov_dat[tmp_datstr] = np.abs(hov_dat[tmp_datstr])
       
        elif var == 'rho':
            hov_dat_T_dict = reload_hov_data_comb_time('votemper',var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            hov_dat_S_dict = reload_hov_data_comb_time('vosaline',var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)

            
            for tmp_datstr in Dataset_lst:
                hov_dat[tmp_datstr]  = sw_dens(hov_dat_T_dict[tmp_datstr].copy(), hov_dat_S_dict[tmp_datstr].copy())# - 1000
                hov_dat['Sec Grid'][tmp_datstr]['data']  = sw_dens(hov_dat_T_dict['Sec Grid'][tmp_datstr]['data'].copy(), hov_dat_S_dict['Sec Grid'][tmp_datstr]['data'].copy())# - 1000

        elif var == 'N2':
            try:
                hov_dat_T_dict = reload_hov_data_comb_time('votemper',var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
                hov_dat_S_dict = reload_hov_data_comb_time('vosaline',var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)

                for tmp_datstr in Dataset_lst: # _secondary:

                    tmp_jj,tmp_ii = jj,ii

                    if tmp_datstr in Dataset_lst_secondary:
                        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                        if configd[th_d_ind] != configd[1]: 
                            tmp_jj,tmp_ii = iijj_ind[tmp_datstr]['jj'],iijj_ind[tmp_datstr]['ii']


                    gdept_mat = grid_dict[tmp_datstr]['gdept'][:,tmp_jj,tmp_ii]
                    dz_mat = grid_dict[tmp_datstr]['e3t'][:,tmp_jj,tmp_ii]
                    nt_ts = hov_dat_T_dict[tmp_datstr].T.shape[0]

                    gdept_mat_ts = np.tile(gdept_mat[np.newaxis,:,np.newaxis,np.newaxis].T,(1,1,1,nt_ts)).T
                    dz_mat_ts = np.tile(dz_mat[np.newaxis,:,np.newaxis,np.newaxis].T,(1,1,1,nt_ts)).T

                
            
                    tmp_rho  = sw_dens(hov_dat_T_dict[tmp_datstr], hov_dat_S_dict[tmp_datstr])
                    tmp_rho_ts = tmp_rho.T[:,:,np.newaxis,np.newaxis]

                    #pdb.set_trace()
                    tmpN2,tmpPync_Z,tmpPync_Th,tmpN2_max,tmpN2_maxz = pycnocline_params(tmp_rho_ts,gdept_mat_ts,dz_mat_ts )
                    #pdb.set_trace()
                    if var.upper() =='N2'.upper():hov_dat[tmp_datstr]=tmpN2[:,:,0,0].T

            except:
                pdb.set_trace()



        else:
            for tmp_datstr in Dataset_lst:
                hov_dat[tmp_datstr] = np.ma.zeros((nz,ntime))*np.ma.masked

    elif var in var_mat:

        #tmp_var_grid_ind = 0
        #tmp_cur_var_grid

        for tmp_datstr in Dataset_lst:
            th_d_ind = int(tmp_datstr[8:]) 

            tmp_cur_var_grid = update_cur_var_grid(var,tmp_datstr,ldi, var_grid[tmp_datstr], xarr_dict )

            #if tmp_datstr == 'Dataset 1':
            #    hov_dat_2d = True
            #    if len(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].shape) == 3:
            #        hov_dat_2d = False


            
            #if the same config, extract same point. 
            #if configd[th_d_ind] == configd[1]: 
            if (configd[th_d_ind].upper() == configd[1].upper())|(configd[th_d_ind].split('_')[0].upper() == configd[1].split('_')[0].upper()):            
                ii,jj = ii_in,jj_in    
            #if differnet config
            else:
                # find equivalent iijj coord
                ii,jj = iijj_ind[tmp_datstr]['ii'],iijj_ind[tmp_datstr]['jj']

            #save orig_ii,orig_jj, as gdept not on LBC grid
            orig_ii,orig_jj = ii,jj

            cur_var_grid = None


            if do_LBC is not None:
                if do_LBC:
                    #tmp_datstr = 'Dataset 1'
                    th_d_ind = int(tmp_datstr[8:])
                    if do_LBC_d[th_d_ind]:
                        cur_var_grid_ii_lst = []
                        for tmp_LBC_grid in tmp_cur_var_grid:
                            if tmp_LBC_grid == 'T': tmp_LBC_grid = 'T_1'

                            tmpii, tmpjj = ii,jj
                            
                            LBC_set = int(tmp_LBC_grid[-1])
                            LBC_type = tmp_LBC_grid[:-2]

                            if LBC_type in ['T','U','V']:
                                tmpLBCnbj = LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type.lower()]-1
                                tmpLBCnbi = LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type.lower()]-1
                            elif LBC_type in ['T_bt','U_bt','V_bt']:
                                tmpLBCnbj = LBC_coord_d[th_d_ind][LBC_set]['nbj'+LBC_type[0].lower()][LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]-1
                                tmpLBCnbi = LBC_coord_d[th_d_ind][LBC_set]['nbi'+LBC_type[0].lower()][LBC_coord_d[th_d_ind][LBC_set]['nbr'+LBC_type[0].lower()]==1]-1
                                        
                            LBC_dist_mat = np.sqrt((tmpLBCnbj - tmpjj) **2  + (tmpLBCnbi - tmpii)**2)
                            if LBC_dist_mat.min()<1:
                                tmpii = LBC_dist_mat.argmin()
                            else:
                                tmpii = np.ma.masked

                            cur_var_grid_ii_lst.append(tmpii)
                            cur_var_grid_ii_mat = np.ma.array(cur_var_grid_ii_lst)
                            
                        jj = 0
                        if cur_var_grid_ii_mat.mask.all():
                            ii = np.ma.masked
                            cur_var_grid = None

                        else:
                            # if point in one grid:
                            if (cur_var_grid_ii_mat.mask == False).sum() == 1:
                                ii = int(cur_var_grid_ii_mat[~cur_var_grid_ii_mat.mask])
                                cur_var_grid = np.array(tmp_cur_var_grid)[~cur_var_grid_ii_mat.mask][0]


                            else:
                                # if point in more than one grid, stop
                                print(ii,cur_var_grid)
                                pdb.set_trace()

                            #print(ii,cur_var_grid)


            #tmp_cur_var_grid = tmp_cur_var_grid[0]
            #tmp_cur_var_grid = tmp_cur_var_grid[0]

            if (cur_var_grid is None) | isinstance(cur_var_grid,np.ndarray):
                cur_var_grid = tmp_cur_var_grid[0]

            if var not in xarr_dict[tmp_datstr][cur_var_grid][ldi].variables.keys():
                print('reload_hov_data_comb_time - var no in current grid')
                pdb.set_trace()

            # Copy to second grid
            hov_dat['Sec Grid'][tmp_datstr]['x'] = time_d[tmp_datstr][cur_var_grid]['datetime'].copy()
            #if np.ma.is_masked(ii*jj):
            #    hov_dat['Sec Grid'][tmp_datstr]['y'] = np.linspace(0,1,grid_dict[tmp_datstr]['gdept'][:,0,0].size)
            #else:
            #    hov_dat['Sec Grid'][tmp_datstr]['y'] = grid_dict[tmp_datstr]['gdept'][:,ii,jj].copy()# [:,thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].copy()
                
            if tmp_datstr == 'Dataset 1':
                hov_dat['x'] = time_d[tmp_datstr][cur_var_grid]['datetime'].copy()
   
            if np.ma.is_masked(ii*jj):
                hov_dat['Sec Grid'][tmp_datstr]['y'] = np.linspace(0,1,grid_dict[tmp_datstr]['gdept'][:,0,0].size)
                Sec_Grid_ntime = hov_dat['Sec Grid'][tmp_datstr]['x'].size
                if var_dim[var] == 4:
                    hov_dat[tmp_datstr] = np.ma.zeros((nz,ntime))*np.ma.masked
                    hov_dat['Sec Grid'][tmp_datstr]['data']  = np.ma.zeros((nz,Sec_Grid_ntime))*np.ma.masked
                else:
                    hov_dat[tmp_datstr] = np.ma.zeros((ntime))*np.ma.masked
                    hov_dat['Sec Grid'][tmp_datstr]['data']  = np.ma.zeros((Sec_Grid_ntime))*np.ma.masked
            else:
                
                try:
                    #use orig_ii,orig_jj, as gdepth not on LBC grid
                    hov_dat['Sec Grid'][tmp_datstr]['y'] = grid_dict[tmp_datstr]['gdept'][:,orig_jj,orig_ii].copy()# [:,thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].copy()
                except:
                    print('get gdepth exception')
                    pdb.set_trace()
                #hov_dat[tmp_datstr] = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var][:,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']][:,:,jj,ii].load()).T
                hov_dat[tmp_datstr] = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].load())
                hov_dat['Sec Grid'][tmp_datstr]['data'] = hov_dat[tmp_datstr].copy() #np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].load())
            




            #print(tmp_datstr, hov_dat['Sec Grid'][tmp_datstr]['data'].shape, hov_dat['Sec Grid'][tmp_datstr]['x'].shape, hov_dat['Sec Grid'][tmp_datstr]['y'].shape, (hov_dat['Sec Grid'][tmp_datstr]['data'].mask == False).sum())
    
            if do_mask_dict[tmp_datstr]:
                try:
                
                    if np.ma.is_masked(ii*jj) == False:
                        #tmp_mask = grid_dict[tmp_datstr]['tmask'][:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']][:,orig_jj,orig_ii] == 0
                        tmp_mask = grid_dict[tmp_datstr]['tmask'][:,orig_jj,orig_ii] == 0
                        if var_dim[var] == 4:
                            hov_dat[tmp_datstr][tmp_mask,:] = np.ma.masked
                            hov_dat['Sec Grid'][tmp_datstr]['data'][tmp_mask,:] = np.ma.masked
                        else:    
                            hov_dat[tmp_datstr][tmp_mask[0]] = np.ma.masked
                            hov_dat['Sec Grid'][tmp_datstr]['data'][tmp_mask[0]] = np.ma.masked
                        
                except:
                    print('hov_time masked exception')
                    pdb.set_trace()


            
            #if the same config, extract same point. 
            #if configd[th_d_ind] == configd[1]: 
            #if (configd[th_d_ind].upper() == configd[1].upper())|(configd[th_d_ind].split('_')[0].upper() == configd[1].split('_')[0].upper()):
            # 
            #    print('')
            #if differnet config
            #else:

            # if the config is different from the first one, we need to interpolate the depths (and time)
            if ((configd[th_d_ind].upper() == configd[1].upper())|(configd[th_d_ind].split('_')[0].upper() == configd[1].split('_')[0].upper()))==False:
                #pdb.set_trace()
                ## find equivalent iijj coord
                #ii_2nd_ind,jj_2nd_ind = iijj_ind[tmp_datstr]['ii'],iijj_ind[tmp_datstr]['jj']

                

                # Create a dummy array (effectively copy of Dataset 1)
                #hov_dat[tmp_datstr] = np.ma.zeros(xarr_dict['Dataset 1'][var_grid['Dataset 1'][var][0]][ldi].variables[var][:,:,thd[1]['y0']:thd[1]['y1']:thd[1]['dy'],thd[1]['x0']:thd[1]['x1']:thd[1]['dx']].shape[1::-1])*np.ma.masked

                if not np.ma.is_masked(ii*jj):
                
                    # extract data for current dataset
                    #tmpdat_hov = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var][:,:,thd[2]['y0']:thd[2]['y1']:thd[2]['dy'],thd[2]['x0']:thd[2]['x1']:thd[2]['dx']][:,:,jj,ii].load())
                    #tmpdat_hov = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var][:,:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']][:,:,jj,ii].load())
                    tmpdat_hov = np.ma.masked_invalid(xarr_dict[tmp_datstr][cur_var_grid][ldi].variables[var].T[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx'],thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']][ii,jj].load()).T
                
                    #hov_dat_2d = True
                    if var_dim[var] == 4:#if hov_dat_2d: #len(tmpdat_hov.shape)==2:
                        # mask if necessary

                        hov_dat[tmp_datstr] = np.ma.zeros((nz,ntime))*np.ma.masked

                        if do_mask_dict[tmp_datstr]:
                            tmp_mask = grid_dict[tmp_datstr]['tmask'][:,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']][:,orig_jj,orig_ii] == 0
                            tmpdat_hov[tmp_mask,:] = np.ma.masked
                            #pdb.set_trace()

                        #pdb.set_trace()
                        tmpdat_hov_zlev = np.ma.zeros((hov_dat['y'].size,tmpdat_hov.shape[0]))*np.ma.masked


                        # need to regrid vertically to the original grid
                        #   by filling a dummy array, you effectively ensure current dataset is the same size as the new one. 
                        tmpdat_hov_gdept =  grid_dict[tmp_datstr]['gdept'][:,orig_jj,orig_ii]               
                        #for i_i,(tmpdat) in enumerate(tmpdat_hov):hov_dat[tmp_datstr][:,i_i] = np.ma.masked_invalid(np.interp(hov_dat['y'], tmpdat_hov_gdept, tmpdat.filled(np.nan)))
                        for i_i,(tmpdat) in enumerate(tmpdat_hov):tmpdat_hov_zlev[:,i_i] = np.ma.masked_invalid(np.interp(hov_dat['y'], tmpdat_hov_gdept, tmpdat.filled(np.nan)))
                        
                        hov_dat[tmp_datstr]= tmpdat_hov_zlev
                        #hov_dat['Sec Grid'][tmp_datstr]['x']= time_d[tmp_datstr][cur_var_grid]['datetime'].copy()
                        #hov_dat['Sec Grid'][tmp_datstr]['y']= tmpdat_hov_gdept.copy()
                        #hov_dat['Sec Grid'][tmp_datstr]['data']= tmpdat_hov.copy()
                    else: #elif len(tmpdat_hov.shape)==1:

                        if do_mask_dict[tmp_datstr]:
                            tmp_mask = grid_dict[tmp_datstr]['tmask'][0,thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']][:,orig_jj,orig_ii] == 0
                            tmpdat_hov[tmp_mask] = np.ma.masked
                        hov_dat[tmp_datstr]= tmpdat_hov
                else:
                    print('iijj masked',tmp_datstr)
                    #hov_dat['Sec Grid'][tmp_datstr]['x'] = hov_dat['x'].copy()
                    #hov_dat['Sec Grid'][tmp_datstr]['y']= tmpdat_hov_gdept.copy()
                    if var_dim[var] == 4:#if hov_dat_2d:
                        hov_dat[tmp_datstr] = np.ma.zeros((nz,ntime))*np.ma.masked
                        #hov_dat['Sec Grid'][tmp_datstr]['data'] = np.ma.zeros((nz,ntime))*np.ma.masked
                    else:
                        hov_dat[tmp_datstr] = np.ma.zeros((ntime))*np.ma.masked
                        #hov_dat['Sec Grid'][tmp_datstr]['data'] = np.ma.zeros((ntime))*np.ma.masked

                #hov_dat['Sec Grid'][tmp_datstr]['data'] = hov_dat[tmp_datstr].copy()
            #else:
            #    print('I think we can now natively show hov_time from other configs')
            #    pdb.set_trace()
    else: # var not in  var_mat or deriv_var

        for tmp_datstr in Dataset_lst: 
            if var_dim[var] == 4:#if hov_dat_2d:
                hov_dat[tmp_datstr] = np.ma.zeros((nz,ntime))*np.ma.masked
            else:
                hov_dat[tmp_datstr] = np.ma.zeros((ntime))*np.ma.masked
        
    hov_stop = datetime.now()
    

    '''
    for tmp_datstr in Dataset_lst:
        if 'data' not in hov_dat['Sec Grid'][tmp_datstr].keys(): 
            print("Adding hov_dat['Sec Grid'][tmp_datstr]['data']")
            hov_dat['Sec Grid'][tmp_datstr]['data'] = hov_dat[tmp_datstr].copy()
    '''


    #hov_dat_2d = True
    #if len(hov_dat['Dataset 1'].shape) == 1:
    #    hov_dat_2d = False




    #print('hov var_dim[var]',var,var_dim[var])
    # check that the size of dataset1 matchs the time data
    if var_dim[var] == 4: # if Hov_dat is 2d
        if hov_dat['Dataset 1'].shape[1] != hov_dat['x'].size:
            print("hov_dat['Dataset 1'] is 2d, and doesn't match hov_dat['x'].size",hov_dat['Dataset 1'].shape,hov_dat['x'].size )
            pdb.set_trace()
    else: # if Hov_dat is 1d
        if hov_dat['Dataset 1'].size != hov_dat['x'].size:
            print("hov_dat['Dataset 1'] is 1d, and doesn't match hov_dat['x'].size",hov_dat['Dataset 1'].shape,hov_dat['x'].size )
            pdb.set_trace()




    for tmp_datstr in Dataset_lst:
        print(tmp_datstr, hov_dat['Sec Grid'][tmp_datstr]['data'].shape, hov_dat['Sec Grid'][tmp_datstr]['x'].shape, hov_dat['Sec Grid'][tmp_datstr]['y'].shape, (hov_dat['Sec Grid'][tmp_datstr]['data'].mask == False).sum())
            


        if 'data' not in hov_dat['Sec Grid'][tmp_datstr].keys():
            pdb.set_trace()

        if var_dim[var] == 4: # if Hov_dat is 2d
            if hov_dat['Sec Grid'][tmp_datstr]['data'].shape[1] != hov_dat['Sec Grid'][tmp_datstr]['x'].size:
                print("hov_dat['Sec Grid'][tmp_datstr]['data'] is 2d, and doesn't match hov_dat['Sec Grid'][tmp_datstr]['x']",tmp_datstr,hov_dat['Sec Grid'][tmp_datstr]['data'].shape,hov_dat['Sec Grid'][tmp_datstr]['x'].size )
                for tmp_datstr in Dataset_lst:tmp_datstr,hov_dat['Sec Grid'][tmp_datstr]['x'].shape, hov_dat['Sec Grid'][tmp_datstr]['data'].shape
                pdb.set_trace()
        else: # if Hov_dat is 1d
            if hov_dat['Sec Grid'][tmp_datstr]['data'].size != hov_dat['Sec Grid'][tmp_datstr]['x'].size:
                print("hov_dat['Sec Grid'][tmp_datstr]['data'] is 1d, and doesn't match hov_dat['Sec Grid'][tmp_datstr]['x']",tmp_datstr,hov_dat['Sec Grid'][tmp_datstr]['data'].shape,hov_dat['Sec Grid'][tmp_datstr]['x'].size )
                for tmp_datstr in Dataset_lst:tmp_datstr,hov_dat['Sec Grid'][tmp_datstr]['x'].shape, hov_dat['Sec Grid'][tmp_datstr]['data'].shape
                pdb.set_trace()
    
    # temporally regrid the hov data onto the the Dataset 1
    tmpx_1 = hov_dat['x']
    #pdb.set_trace()
    # create a time stamp, time since an origin.
    #if 360 day calendar, hov_dat['x'] isn';'t a datetime
    #do_match_time = False

    hov_date_datetime = True
    if isinstance(hov_dat['x'][0],float):
        hov_date_datetime = False

    # if not 360days, we can use timestamps, otherwise not, 
    if hov_date_datetime:
        tmp_timestamp_1 = np.array([ss.timestamp() for ss in hov_dat['x']])
    else:
        tmp_timestamp_1 = hov_dat['x'].copy()

    
    #Estimate a threshold of allowable time differences.     
    curr_d_offset_threshold = np.median(np.diff(tmp_timestamp_1))
    if curr_d_offset_threshold!=curr_d_offset_threshold:
        curr_d_offset_threshold = 86400


    #nhovt = tmpx_1# hov_dat['Dataset 1'].shape[1]

    #Cyle through the datasets
    for tmp_datstr in Dataset_lst[1:]: 
        #take the time array for that dataset
        tmpx = hov_dat['Sec Grid'][tmp_datstr]['x']
        # convert to timestamp, dependng on calendar
        if hov_date_datetime:
            tmp_timestamp = np.array([ss.timestamp() for ss in tmpx])
        else:
            tmp_timestamp =tmpx.copy()


        # if the 2 time series are the same length, and the same, don't need to regrid. 
        if (hov_dat['Sec Grid']['Dataset 1']['x'].size == tmpx.size):
            if (hov_dat['Sec Grid']['Dataset 1']['x'] == tmpx).all():
                continue


        
        tmpdat = hov_dat['Sec Grid'][tmp_datstr]['data']
        tmpdat_tint = hov_dat['Dataset 1'].copy()*np.ma.masked
        #tmpdat_tint = np.ma.ones(hov_dat['Sec Grid'][tmp_datstr]['y'].shape + hov_dat['x'].shape)*np.ma.masked


        #pdb.set_trace()
        
        for curr_tind,curr_timestamp in enumerate(tmp_timestamp_1): #curr_tind = 3; curr_timestamp = tmp_timestamp_1[curr_tind]
            #if Dataset 1 timeseries is longer than Dataset 2, 
            #if curr_tind>=tmpdat_tint.shape[1]:
            #    continue


            abs_d_offset = np.abs(tmp_timestamp - curr_timestamp)

            if do_match_time:
                curr_ti = abs_d_offset.argmin()
                curr_d_offset = abs_d_offset[curr_ti]

                curr_load_data = curr_d_offset<curr_d_offset_threshold
            else:
                curr_ti = curr_tind
                if curr_ti<len(abs_d_offset):
                    curr_load_data = True
                else:
                    curr_load_data = False

            try:
                tmp_vert_interp = True
                if hov_dat['Sec Grid'][tmp_datstr]['y'].size == hov_dat['y'].size:
                    if (hov_dat['Sec Grid'][tmp_datstr]['y'] == hov_dat['y']).all():
                        tmp_vert_interp = False

                if tmp_vert_interp == False:
                    if curr_load_data:
                        if var_dim[var] == 4: # if Hov_dat is 2d
                            tmpdat_tint[:,curr_tind] = tmpdat[:,curr_ti]
                        else:
                            tmpdat_tint[curr_tind] = tmpdat[curr_ti]
                else:
                    if curr_load_data:
                        if var_dim[var] == 4: # if Hov_dat is 2d

                            #np.ma.masked_invalid(np.interp(hov_dat['y'], hov_dat['Sec Grid'][tmp_datstr]['y'], tmpdat[:,curr_ti].filled(np.nan)))
                        
                            tmpdat_tint[:,curr_tind] = np.ma.masked_invalid(np.interp(hov_dat['y'], hov_dat['Sec Grid'][tmp_datstr]['y'], tmpdat[:,curr_ti].filled(np.nan)))
                        else:
                            tmpdat_tint[curr_tind] = np.ma.masked_invalid(np.interp(hov_dat['y'], hov_dat['Sec Grid'][tmp_datstr]['y'], tmpdat[curr_ti].filled(np.nan)))
            #else:
            #    pdb.set_trace()
            except: 
                pdb.set_trace()
        hov_dat[tmp_datstr] = tmpdat_tint

    
    for tmp_datstr in Dataset_lst[1:]:
        if hov_dat[tmp_datstr].size != hov_dat['Dataset 1'].size:
            print('hov_dat[' + tmp_datstr +'] size should match hov_dat[''Dataset 1'']')
            pdb.set_trace()





    #pdb.set_trace()
    if EOS_d is None:
        EOS_d = {}
        EOS_d['do_TEOS_EOS_conv'] = False

    if EOS_d['do_TEOS_EOS_conv']:
        if var =='votemper':
            if EOS_d['T']:
                
                hov_dat_S_dict = reload_hov_data_comb_time('vosaline',var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)

            
        for tmp_datstr in Dataset_lst:
            th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])




            tmp_jj,tmp_ii = jj,ii

            if tmp_datstr in Dataset_lst_secondary:
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                if configd[th_d_ind] != configd[1]: 
                    tmp_jj,tmp_ii = iijj_ind[tmp_datstr]['jj'],iijj_ind[tmp_datstr]['ii']


            #dep = grid_dict[tmp_datstr]['gdept'][:,tmp_jj,tmp_ii]
            dep = np.tile(grid_dict[tmp_datstr]['gdept'][:,tmp_jj,tmp_ii],(ntime,1)).T
            lon = lon_d[th_d_ind][tmp_jj,tmp_ii]
            lat = lat_d[th_d_ind][tmp_jj,tmp_ii]

            #pdb.set_trace()

            if var =='vosaline':
                if EOS_d['S']:

                    if EOS_d[th_d_ind] == 'TEOS10_2_EOS80':
                        hov_dat[tmp_datstr] = EOS_convert_TEOS10_2_EOS80_S(hov_dat[tmp_datstr], dep, lon, lat,tmp_datstr = tmp_datstr)
                    elif EOS_d[th_d_ind] == 'EOS80_2_TEOS10':
                        hov_dat[tmp_datstr] = EOS_convert_EOS80_2_TEOS10_S(hov_dat[tmp_datstr], dep, lon, lat,tmp_datstr = tmp_datstr)
                    

            elif var =='votemper':
                if EOS_d['T']:

                    if EOS_d[th_d_ind] == 'TEOS10_2_EOS80':
                        hov_dat[tmp_datstr] = EOS_convert_TEOS10_2_EOS80_T(hov_dat[tmp_datstr],hov_dat_S_dict[tmp_datstr], dep, lon, lat,tmp_datstr = tmp_datstr)
                    elif EOS_d[th_d_ind] == 'EOS80_2_TEOS10':
                        hov_dat[tmp_datstr] = EOS_convert_EOS80_2_TEOS10_T(hov_dat[tmp_datstr],hov_dat_S_dict[tmp_datstr], dep, lon, lat,tmp_datstr = tmp_datstr)
                        

    return hov_dat


def reload_ts_data_comb_time(var,var_dim,var_grid,ii_in,jj_in,iijj_ind,ldi,hov_dat_dict,time_datetime,time_d,z_meth,zz,zi,lon_d,lat_d,
                             xarr_dict,do_mask_dict,grid_dict,thd,var_mat,deriv_var,nz,ntime,configd,Dataset_lst,load_2nd_files,
                             do_LBC = None, do_LBC_d = None,LBC_coord_d = None, EOS_d = None,do_match_time = True,tide_harm_d = None):
    """
    Load the time series at the selected location, for every dataset.

    Where a Hovmoller (depth/time) array is available the series is taken from it
    (using z_meth, zz or zi to pick the depth); otherwise the values are read from the
    files for each time. Secondary datasets use their own grid indices (iijj_ind).

    Parameters
    ----------
    var : str
        Variable name.
    var_dim, var_grid : dict
        Number of dimensions and grids per variable.
    ii_in, jj_in : int
        Selected location on the Dataset 1 grid.
    iijj_ind : dict
        Matching i, j indices on each secondary dataset's grid.
    ldi : int
        Index of the first file to load.
    hov_dat_dict : dict
        Hovmoller data from reload_hov_data_comb_time ('x' holds the times).
    time_datetime : array-like
        Datetimes of all times.
    time_d : dict
        Time information per dataset and grid.
    z_meth : str
        Depth method ('ss', 'nb', 'z_slice', 'z_index', ...).
    zz : float
        Depth for 'z_slice'.
    zi : int
        Level for 'z_index'.
    lon_d, lat_d : dict
        Longitude / latitude per dataset number.
    xarr_dict : dict
        xarray datasets per dataset and grid.
    do_mask_dict : dict
        {dataset: bool}, whether to apply tmask.
    grid_dict : dict
        Grid metrics per dataset.
    thd : dict
        Thinning options.
    var_mat : array-like
        All variables of Dataset 1.
    deriv_var : list of str
        Derived variables (var_d['d']).
    nz, ntime : int
        Number of depth levels and times.
    configd : dict
        Configuration per dataset number.
    Dataset_lst : list of str
        Dataset names.
    load_2nd_files : bool
        Whether further datasets are loaded.
    do_LBC, do_LBC_d, LBC_coord_d, EOS_d, do_match_time, tide_harm_d
        As for reload_data_instances_time.

    Returns
    -------
    dict
        ts_dat_dict['x'] = times and ts_dat_dict['Dataset N'] = time series.

    Example
    -------
    >>> ts_dat_dict = reload_ts_data_comb_time(var, var_dim, var_grid, ii, jj, iijj_ind, ldi,
    ...     hov_dat_dict, time_datetime, time_d, z_meth, zz, zi, lon_d, lat_d, xarr_dict, do_mask_dict,
    ...     grid_dict, thd, var_d[1]['mat'], var_d['d'], nz, ntime, configd, Dataset_lst,
    ...     load_second_files, do_LBC=do_LBC, do_LBC_d=do_LBC_d, LBC_coord_d=LBC_coord_d,
    ...     EOS_d=EOS_d, do_match_time=do_match_time)
    """
    #do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d
    #Dataset_lst = [ss for ss in hov_dat_dict.keys()]      
    #Dataset_lst.remove('x')       
    #Dataset_lst.remove('y')    


    ii,jj = ii_in,jj_in
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')    
    #        
    ts_dat_dict = {}
    ts_dat_dict['x'] = time_datetime
            
    ts_dat_dict['Sec Grid'] = {}
    for tmp_datstr in Dataset_lst:
        ts_dat_dict['Sec Grid'][tmp_datstr] = {}
        tmp_grid = var_grid[tmp_datstr][var][0]
        tmp_cur_var_grid = update_cur_var_grid(var,tmp_datstr,ldi, var_grid[tmp_datstr], xarr_dict )
        #if len(tmp_cur_var_grid)!=1:
        #    #pdb.set_trace()
        #    
        #    tmp_cur_var_grid = tmp_cur_var_grid[0]
        #else:
        #    tmp_cur_var_grid = tmp_cur_var_grid[0]
            
        ts_dat_dict['Sec Grid'][tmp_datstr]['x'] = time_d[tmp_datstr][tmp_grid]['datetime']




    if var_grid['Dataset 1'][var][0] == 'WW3':
        if var in ['wnd_mag']:
            #pdb.set_trace()

            #ts_dat_U_1 = reload_ts_data_comb_time('uwnd',var_dim,var_grid,ii,jj,iijj_ind,ldi,hov_dat_dict,time_datetime,time_d,z_meth,zz,zi,xarr_dict,do_mask_dict,grid_dict,thd,var_mat,deriv_var,nz,ntime,configd,Dataset_lst,load_2nd_files)
            #ts_dat_V_1 = reload_ts_data_comb_time('vwnd',var_dim,var_grid,ii,jj,iijj_ind,ldi,hov_dat_dict,time_datetime,time_d,z_meth,zz,zi,xarr_dict,do_mask_dict,grid_dict,thd,var_mat,deriv_var,nz,ntime,configd,Dataset_lst,load_2nd_files)


            ts_dat_U_1 = reload_ts_data_comb_time('uwnd',var_dim,var_grid,ii,jj,iijj_ind,ldi,hov_dat_dict,time_datetime,time_d,z_meth,zz,zi,lon_d,lat_d,xarr_dict,do_mask_dict,grid_dict,thd,var_mat,deriv_var,nz,ntime,configd,Dataset_lst,load_2nd_files,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            ts_dat_V_1 = reload_ts_data_comb_time('vwnd',var_dim,var_grid,ii,jj,iijj_ind,ldi,hov_dat_dict,time_datetime,time_d,z_meth,zz,zi,lon_d,lat_d,xarr_dict,do_mask_dict,grid_dict,thd,var_mat,deriv_var,nz,ntime,configd,Dataset_lst,load_2nd_files,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            
            
            if var == 'wnd_mag': 
                for tmp_datstr in Dataset_lst: ts_dat_dict[tmp_datstr] = np.sqrt(ts_dat_U_1[tmp_datstr]**2 + ts_dat_V_1[tmp_datstr]**2)
            del(ts_dat_U_1)
            del(ts_dat_V_1)

        else:
            for tmp_datstr in Dataset_lst: # _secondary:
                tmp_jj,tmp_ii = jj,ii
                th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                if tmp_datstr in Dataset_lst_secondary:
                    #th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                    #pdb.set_trace()
                    if configd[th_d_ind] != configd[1]: #if configd[th_d_ind] is not None:
                        tmp_jj,tmp_ii = iijj_ind[tmp_datstr]['jj'],iijj_ind[tmp_datstr]['ii']
                
                tmpind = grid_dict['WW3']['NWS_WW3_nn_ind'][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy'],thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']][tmp_jj,tmp_ii]

                #print('WW3 ind:',tmp_jj,tmp_ii,tmpind)
                if grid_dict['WW3']['AMM15_mask'][tmp_jj,tmp_ii]:
                    ts_dat_dict[tmp_datstr] = np.ma.zeros((xarr_dict[tmp_datstr]['WW3'][ldi].variables[var].shape[0]))*np.ma.masked
                else:
                    ts_dat_dict[tmp_datstr] = np.ma.masked_invalid(xarr_dict[tmp_datstr]['WW3'][ldi].variables[var][:,tmpind].load())

    
        for tmp_datstr in Dataset_lst:
            ts_dat_dict['Sec Grid'][tmp_datstr]['data'] = ts_dat_dict[tmp_datstr].copy()
        #pdb.set_trace()

        return ts_dat_dict 

    if var_dim[var] == 3:
        if var in deriv_var:
            if var.upper() in ['PEA', 'PEAT','PEAS','Pync_Z'.upper(),'Pync_Th'.upper(),'N2max'.upper()]:
                try:

                    hov_dat_T_dict = reload_hov_data_comb_time('votemper',var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
                    hov_dat_S_dict = reload_hov_data_comb_time('vosaline',var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)

                    for tmp_datstr in Dataset_lst: # _secondary:

                        tmp_jj,tmp_ii = jj,ii

                        if tmp_datstr in Dataset_lst_secondary:
                            th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
                            if configd[th_d_ind] != configd[1]: 
                                tmp_jj,tmp_ii = iijj_ind[tmp_datstr]['jj'],iijj_ind[tmp_datstr]['ii']


                        #reload_hov interpolates it onto the depths of the dataset 1 profile, so 
                        #   need to use Dataset 1 for gdept and dz_mat
                        #   and to use there original iijj

                        #gdept_mat = grid_dict[tmp_datstr]['gdept'][:,tmp_jj,tmp_ii]
                        #dz_mat = grid_dict[tmp_datstr]['e3t'][:,tmp_jj,tmp_ii]

                        gdept_mat = grid_dict['Dataset 1']['gdept'][:,jj,ii]
                        dz_mat = grid_dict['Dataset 1']['e3t'][:,jj,ii]
                        
                        nt_ts = hov_dat_T_dict[tmp_datstr].T.shape[0]

                        gdept_mat_ts = np.tile(gdept_mat[np.newaxis,:,np.newaxis,np.newaxis].T,(1,1,1,nt_ts)).T
                        dz_mat_ts = np.tile(dz_mat[np.newaxis,:,np.newaxis,np.newaxis].T,(1,1,1,nt_ts)).T

                        if var.upper() in ['PEA', 'PEAT','PEAS']:
                            tmppea_1, tmppeat_1, tmppeas_1 = pea_TS(hov_dat_T_dict[tmp_datstr].T[:,:,np.newaxis,np.newaxis],
                                                                    hov_dat_S_dict[tmp_datstr].T[:,:,np.newaxis,np.newaxis],
                                                                    gdept_mat_ts,dz_mat_ts,calc_TS_comp = True )
                            if var.upper() == 'PEA':
                                ts_dat_dict[tmp_datstr] = tmppea_1[:,0,0] 
                            elif var.upper() == 'PEAT':
                                ts_dat_dict[tmp_datstr] = tmppeat_1[:,0,0] 
                            elif var.upper() == 'PEAS':
                                ts_dat_dict[tmp_datstr] = tmppeas_1[:,0,0] 

                        elif var.upper() in ['Pync_Z'.upper(),'Pync_Th'.upper(),'N2max'.upper()]:
                    
                            tmp_rho  = sw_dens(hov_dat_T_dict[tmp_datstr], hov_dat_S_dict[tmp_datstr])
                            tmp_rho_ts = tmp_rho.T[:,:,np.newaxis,np.newaxis]

                            #pdb.set_trace()
                            #tmpN2,tmpPync_Z,tmpPync_Th,tmpN2_max,tmpN2_maxz = pycnocline_params_time(tmp_rho_ts,gdept_mat_ts,dz_mat_ts )
                            tmpN2,tmpPync_Z,tmpPync_Th,tmpN2_max,tmpN2_maxz = pycnocline_params(tmp_rho_ts,gdept_mat_ts,dz_mat_ts )
                        
                            if var.upper() =='N2'.upper():ts_dat_dict[tmp_datstr]=tmpN2[:,0,0] 
                            elif var.upper() =='Pync_Z'.upper():ts_dat_dict[tmp_datstr]=tmpPync_Z[:,0,0] 
                            elif var.upper() =='Pync_Th'.upper():ts_dat_dict[tmp_datstr]=tmpPync_Th[:,0,0] 
                            elif var.upper() =='N2max'.upper():ts_dat_dict[tmp_datstr]=tmpN2_max[:,0,0] 

               
                except:
                    print('Problem with reload_ts_data_comb derived 2d vars')
                    pdb.set_trace()

            else:

                for tmp_datstr in Dataset_lst: ts_dat_dict[tmp_datstr] = np.ma.zeros((ntime))*np.ma.masked
                

        else:
            
            hov_dat_dict = reload_hov_data_comb_time(var,var_mat,var_grid,var_dim,deriv_var,ldi,thd,time_datetime,time_d,ii,jj,iijj_ind,nz,ntime,grid_dict,lon_d,lat_d,xarr_dict,do_mask_dict,load_2nd_files,Dataset_lst,configd,do_LBC = do_LBC, do_LBC_d = do_LBC_d,LBC_coord_d = LBC_coord_d, EOS_d=EOS_d,do_match_time=do_match_time,tide_harm_d = tide_harm_d)
            #pdb.set_trace()

    
            for tmp_datstr in Dataset_lst[1:]:
                if hov_dat_dict[tmp_datstr].size != hov_dat_dict['Dataset 1'].size:
                    print('hov_dat[' + tmp_datstr +'] size should match hov_dat[''Dataset 1'']')
                    pdb.set_trace()



            for tmp_datstr in Dataset_lst:  ts_dat_dict[tmp_datstr] = hov_dat_dict[tmp_datstr].copy()
            for tmp_datstr in Dataset_lst:  ts_dat_dict['Sec Grid'][tmp_datstr]['data'] = hov_dat_dict['Sec Grid'][tmp_datstr]['data'].copy()
            #tmp_hov_dat = hov_dat_dict['Sec Grid'][tmp_datstr]['data']


    elif var_dim[var] == 4:



        #tmp_hov_dat = hov_dat_dict['Sec Grid'][tmp_datstr]['data']

        for hov_ext_ind in range(2):

            for tmp_datstr in Dataset_lst:
                if hov_ext_ind == 0:
                    tmp_hov_dat = hov_dat_dict[tmp_datstr]
                else:
                    tmp_hov_dat = hov_dat_dict['Sec Grid'][tmp_datstr]['data']

                #print('reload ts from hov 3d',hov_ext_ind,tmp_datstr)
                #tmp_hov_dat = hov_dat_dict[tmp_datstr]
                #this should be done on the native time grid
                #tmp_hov_dat = hov_dat_dict['Sec Grid'][tmp_datstr]['data']


                if z_meth in ['ss','nb','df','zm','zx','zn','zd','zs']:
                    if z_meth == 'ss':
                        ss_ts_dat_1 = tmp_hov_dat[0,:].ravel()
                    elif z_meth == 'nb':
                        hov_nb_ind_1 = (tmp_hov_dat[:,0].mask == False).sum()-1
                        nb_ts_dat_1 = tmp_hov_dat[hov_nb_ind_1,:].ravel()
                    elif z_meth == 'df':
                        ss_ts_dat_1 = tmp_hov_dat[0,:].ravel()
                        hov_nb_ind_1 = (tmp_hov_dat[:,0].mask == False).sum()-1
                        nb_ts_dat_1 = tmp_hov_dat[hov_nb_ind_1,:].ravel()
                        df_ts_dat_1 = ss_ts_dat_1 - nb_ts_dat_1
                    elif z_meth == 'zm':
                        # We are working on the native time grid, but we have interpolated to Dataset 1 depths, so 
                        # we should use e3t from Dataset 1
                        ts_e3t_1 = np.ma.array(grid_dict[ 'Dataset 1' ]['e3t'][:,jj,ii], mask = tmp_hov_dat[:,0].mask)
                        ts_dm_wgt_1 = ts_e3t_1/ts_e3t_1.sum()
                        zm_ts_dat_1 = ((tmp_hov_dat.T*ts_dm_wgt_1).T).sum(axis = 0)
                    elif z_meth == 'zx':
                        zx_ts_dat_1 = tmp_hov_dat[:].max(axis = 0).ravel()
                        #mx_ts_dat_1 = tmp_hov_dat[:-3].max(axis = 0).ravel()
                    elif z_meth == 'zn':
                        zn_ts_dat_1 = tmp_hov_dat.min(axis = 0).ravel()
                    elif z_meth == 'zd': #z depsike
                        #effectively high pass filter the data
                        tmp_hov_dat_1_hpf = tmp_hov_dat[1:-1] - ((tmp_hov_dat[0:-2] + 2*tmp_hov_dat[1:-1] + tmp_hov_dat[2:])/4)
                        
                        zzzwgt = np.ones((tmp_hov_dat_1_hpf.shape[0]))
                        zzzwgt[1::2] = -1
                        zd_ts_dat_1 = np.abs((tmp_hov_dat_1_hpf.T*zzzwgt).T.mean(axis = 0))
                        del(tmp_hov_dat_1_hpf)
                    elif z_meth == 'zs':
                        zs_ts_dat_1 = tmp_hov_dat.std(axis = 0).ravel()
                    

                    if z_meth == 'ss':
                        tmp_ts_dat_dict_out = ss_ts_dat_1
                    elif z_meth == 'nb':
                        tmp_ts_dat_dict_out = nb_ts_dat_1
                    elif z_meth == 'df':
                        tmp_ts_dat_dict_out = df_ts_dat_1
                    elif z_meth == 'zm':
                        # We are working on the native time grid, but we have interpolated to Dataset 1 depths, so 
                        # we should use e3t from Dataset 1
                        #ts_e3t_1 = np.ma.array(grid_dict['Dataset 1']['e3t'][:,jj,ii], mask = tmp_hov_dat[:,0].mask)
                        #ts_dm_wgt_1 = ts_e3t_1/ts_e3t_1.sum()
                        #ts_dat_dict[tmp_datstr] = ((tmp_hov_dat.T*ts_dm_wgt_1).T).sum(axis = 0)
                        tmp_ts_dat_dict_out = zm_ts_dat_1
                    elif z_meth == 'zx':
                        tmp_ts_dat_dict_out = zx_ts_dat_1
                    elif z_meth == 'zn':
                        tmp_ts_dat_dict_out = zn_ts_dat_1
                    elif z_meth == 'zd':
                        tmp_ts_dat_dict_out = zd_ts_dat_1
                    elif z_meth == 'zs':
                        tmp_ts_dat_dict_out = zs_ts_dat_1

                elif z_meth == 'z_slice':
                    #for tmp_datstr in Dataset_lst:
                    #tmp_hov_dat = hov_dat_dict['Sec Grid'][tmp_datstr]['data']
                    hov_zi = (np.abs(zz - hov_dat_dict['y'])).argmin()
                    #ts_dat_dict[tmp_datstr] = tmp_hov_dat[hov_zi,:].ravel()
                    tmp_ts_dat_dict_out = tmp_hov_dat[hov_zi,:].ravel()


                elif z_meth == 'z_index':
                    #for tmp_datstr in Dataset_lst:

                    #tmp_hov_dat = hov_dat_dict['Sec Grid'][tmp_datstr]['data']

                    #ts_dat_dict[tmp_datstr] = tmp_hov_dat[zi,:]
                    tmp_ts_dat_dict_out = tmp_hov_dat[zi,:]
                else:
                    print('reload_ts_data_comb_time z_meth not recognised')
                    pdb.set_trace()

            
                if hov_ext_ind == 0:
                    ts_dat_dict[tmp_datstr] = tmp_ts_dat_dict_out.copy()
                else:
                    ts_dat_dict['Sec Grid'][tmp_datstr]['data'] = tmp_ts_dat_dict_out.copy()
                del(tmp_ts_dat_dict_out)
                    

    #`pdb.set_trace()
    

    #ts_dat_dict['Sec Grid'][tmp_datstr]['x'] = time_d[tmp_datstr][tmp_grid]['datetime']
    for tmp_datstr in Dataset_lst:
        ts_dat_dict['Sec Grid'][tmp_datstr]['data'] = ts_dat_dict[tmp_datstr].copy()



    #pdb.set_trace()
    for tmp_datstr in Dataset_lst[:]: 
        if ts_dat_dict['Sec Grid'][tmp_datstr]['x'].size !=  ts_dat_dict['Sec Grid'][tmp_datstr]['data'].size: 


            #pdb.set_trace()

            ts_dat_dict['Sec Grid'][tmp_datstr]['x'] = hov_dat_dict['x']
            ts_dat_dict['x'] = hov_dat_dict['x']

            #pdb.set_trace()







    
    ts_dat_2d = True
    if len(ts_dat_dict['Dataset 1'].shape) == 1:
        ts_dat_2d = False




    #print('ts_dat_2d',var,ts_dat_2d)

    if ts_dat_2d:
        pdb.set_trace()
    # check that the size of dataset1 matchs the time data
    if ts_dat_2d: # if ts_dat_dict is 2d
        if ts_dat_dict['Dataset 1'].shape[1] != ts_dat_dict['x'].size:
            print("ts_dat_dict['Dataset 1'] is 2d, and doesn't match ts_dat_dict['x'].size",ts_dat_dict['Dataset 1'].shape,ts_dat_dict['x'].size )
            pdb.set_trace()
    else: # if ts_dat_dict is 1d
        if ts_dat_dict['Dataset 1'].size != ts_dat_dict['x'].size:
            print("ts_dat_dict['Dataset 1'] is 1d, and doesn't match ts_dat_dict['x'].size",ts_dat_dict['Dataset 1'].shape,ts_dat_dict['x'].size )
            pdb.set_trace()




    for tmp_datstr in Dataset_lst:
        if ts_dat_2d: # if ts_dat_dict is 2d
            if ts_dat_dict['Sec Grid'][tmp_datstr]['data'].shape[1] != ts_dat_dict['Sec Grid'][tmp_datstr]['x'].size:
                print("ts_dat_dict['Sec Grid'][tmp_datstr]['data'] is 2d, and doesn't match ts_dat_dict['Sec Grid'][tmp_datstr]['x']",tmp_datstr,ts_dat_dict['Sec Grid'][tmp_datstr]['data'].shape,ts_dat_dict['Sec Grid'][tmp_datstr]['x'].size )
                pdb.set_trace()
        else: # if ts_dat_dict is 1d
            if ts_dat_dict['Sec Grid'][tmp_datstr]['data'].size != ts_dat_dict['Sec Grid'][tmp_datstr]['x'].size:
                print("ts_dat_dict['Sec Grid'][tmp_datstr]['data'] is 2d, and doesn't match ts_dat_dict['Sec Grid'][tmp_datstr]['x']",tmp_datstr,ts_dat_dict['Sec Grid'][tmp_datstr]['data'].shape,ts_dat_dict['Sec Grid'][tmp_datstr]['x'].size )
                pdb.set_trace()
    



    return ts_dat_dict 


def add_default_nice_varname(nice_varname_dict_in):
    """
    Add the default human-readable names (for plot titles and labels) of known variables.

    Maps NEMO variable names to descriptive names, e.g. 'votemper' -> 'Temperature',
    'vosaline' -> 'Salinity', 'pea' -> 'Potential Energy Anomaly'. The input dictionary
    is copied, not changed.

    Parameters
    ----------
    nice_varname_dict_in : dict
        Existing {variable name: descriptive name}, possibly empty.

    Returns
    -------
    dict
        Copy of the input with the default names added.

    Example
    -------
    >>> nice_varname_dict = add_default_nice_varname(nice_varname_dict)
    """

    nice_varname_dict = nice_varname_dict_in.copy()


    nice_varname_dict['thetao'] = 'Temperature'
    nice_varname_dict['thetao'] = 'Temperature'
    nice_varname_dict['votemper'] = 'Temperature'
    nice_varname_dict['vosaline'] = 'Salinity'
    nice_varname_dict['pea'] = 'Potential Energy Anomaly'
    nice_varname_dict['peat'] = 'Potential Energy Anomaly (T component)'
    nice_varname_dict['peas'] = 'Potential Energy Anomaly (S component)'
    nice_varname_dict['rho'] = 'Density'
    nice_varname_dict['N2'] = 'Brunt-Väisäla frequency'
    nice_varname_dict['N2max'] = 'Brunt-Väisäla frequency - depth of max'
    nice_varname_dict['Pync_Z'] = 'Depth of pycnocline'
    nice_varname_dict['Pync_Th'] = 'Thickness of pycnocline '

    nice_varname_dict['baroc_mag'] = 'Baroclinic current magnitude'
    nice_varname_dict['barot_mag'] = 'Barotropic current magnitude'
    nice_varname_dict['baroc_phi'] = 'Baroclinic current phase (degrees)'
    nice_varname_dict['barot_phi'] = 'Barotropic current phase (degrees)'


    nice_varname_dict['dUdz'] = 'Baroclinic U current difference with depth'
    nice_varname_dict['dVdz'] = 'Baroclinic V current difference with depth'
    nice_varname_dict['absdUdz'] = 'Absolute Baroclinic U current difference with depth'
    nice_varname_dict['absdVdz'] = 'Absolute Baroclinic V current difference with depth'

    nice_varname_dict['baroc_curl'] = 'Baroclinic current curl'
    nice_varname_dict['barot_curl'] = 'Barotropic current curl'

    nice_varname_dict['baroc_div'] = 'Baroclinic current divergence'
    nice_varname_dict['barot_div'] = 'Barotropic current divergence'

    nice_varname_dict['vozocrtx'] = 'Baroclinic current (eastward component)'
    nice_varname_dict['vomecrty'] = 'Baroclinic current (northward component)'

    nice_varname_dict['sossheig'] = 'Sea surface height'
    nice_varname_dict['temper_bot'] = 'Bottom temperature'
    nice_varname_dict['tempis_bot'] = 'Bottom (in situ) temperature'
    nice_varname_dict['votempis'] = 'Temperature (in situ)'
    nice_varname_dict['mld25h_1'] = 'Mixed layer depth (version 1)'
    nice_varname_dict['mld25h_2'] = 'Mixed layer depth (version 2)'
    nice_varname_dict['karamld'] = 'Mixed layer depth (Kara)'
    nice_varname_dict['somxl010'] = 'Mixed Layer Depth (dsigma = 0.01 wrt 10m)'
    nice_varname_dict['somxzint'] = 'Mixed Layer Depth interpolated'
    nice_varname_dict['sokaraml'] = 'Mixed Layer Depth interpolated'

    # ERSEM
    nice_varname_dict['pCO2'] = 'Carbonate pCO2'
    nice_varname_dict['CHL'] = 'Total Chlorophyll'
    nice_varname_dict['netPP'] = 'Net Primary Production'
    nice_varname_dict['N1p'] = 'Phosphate'
    nice_varname_dict['N3n'] = 'Nitrate'
    nice_varname_dict['N5s'] = 'Silicate'
    nice_varname_dict['N4n'] = 'Ammonium Nitrogen'
    nice_varname_dict['O2o'] = 'Oxygen'

    nice_varname_dict['N:P'] = 'Nitrate to Phosphate Ratio'


    nice_varname_dict['pH'] = 'Carbonate pH'
    nice_varname_dict['PhytoC'] = 'Phytoplankton (carbon)'
    nice_varname_dict['Visib'] = 'Secchi depth '
    nice_varname_dict['spCO2'] = 'Surface Carbonate pCO2'

    # Increment values
    nice_varname_dict['wnd_mag'] = 'Wind speed'
    nice_varname_dict['bckint'] = 'Temperature Increment'
    nice_varname_dict['bckins'] = 'Salinity Increment'
    nice_varname_dict['bckinu'] = 'Velocity (eastward component) Increment'
    nice_varname_dict['bckinv'] = 'Velocity (northward component) Increment'
    nice_varname_dict['bckineta'] = 'Sea-surface height Increment'
    nice_varname_dict['bckinSST_28_OBIAS'] = 'SST (#28) Increment'
    nice_varname_dict['bckinSST_24_OBIAS'] = 'SST (#24) Increment'
    nice_varname_dict['bckinSST_44_OBIAS'] = 'SST (#44) Increment'
    nice_varname_dict['bckinSST_38_OBIAS'] = 'SST (#38) Increment'
    nice_varname_dict['bckinSLA_ALL1_OBIAS'] = 'SLA (All) Increment'

    # CICE Sea Ice Variables
    nice_varname_dict['hs'] = 'grid cell mean snow thickness'
    nice_varname_dict['Tsfc'] = 'snow/ice surface temperature'
    nice_varname_dict['aice'] = 'ice area  (aggregate)'
    nice_varname_dict['uvel'] = 'ice velocity (x)'
    nice_varname_dict['vvel'] = 'ice velocity (y)'
    nice_varname_dict['snow_ai'] = 'snowfall rate'
    nice_varname_dict['fswabs_ai'] = 'snow/ice/ocn absorbed solar flux'
    nice_varname_dict['alvdr'] = 'visible direct albedo'
    nice_varname_dict['alidr'] = 'near IR direct albedo'
    nice_varname_dict['flat_ai'] = 'latent heat flux'
    nice_varname_dict['fsens_ai'] = 'sensible heat flux'
    nice_varname_dict['flwup_ai'] = 'upward longwave flux'
    nice_varname_dict['evap_ai'] = 'evaporative water flux'
    nice_varname_dict['congel'] = 'congelation ice growth'
    nice_varname_dict['frazil'] = 'frazil ice growth'
    nice_varname_dict['snoice'] = 'snow-ice formation'
    nice_varname_dict['meltt'] = 'top ice melt'
    nice_varname_dict['melts'] = 'top snow melt'
    nice_varname_dict['meltb'] = 'basal ice melt'
    nice_varname_dict['meltl'] = 'lateral ice melt'
    nice_varname_dict['strairx'] = 'atm/ice stress (x)'
    nice_varname_dict['strairy'] = 'atm/ice stress (y)'
    nice_varname_dict['shear'] = 'strain rate (shear)'
    nice_varname_dict['dvidtt'] = 'ice volume tendency thermo'
    nice_varname_dict['dvsdtt'] = 'snow volume tendency thermo'
    nice_varname_dict['dvidtd'] = 'ice volume tendency dynamics'
    nice_varname_dict['dvsdtd'] = 'snow volume tendency dynamics'
    nice_varname_dict['dvidti'] = 'ice volume tendency assimilation'
    nice_varname_dict['dvsdti'] = 'snow volume tendency assimilation'
    nice_varname_dict['dardg1dt'] = 'ice area ridging rate'
    nice_varname_dict['dardg2dt'] = 'ridge area formation rate'
    nice_varname_dict['dvirdgdt'] = 'ice volume ridging rate'
    nice_varname_dict['opening'] = 'lead area opening rate'
    nice_varname_dict['apond'] = 'melt pond fraction of sea ice'
    nice_varname_dict['apond_ai'] = 'melt pond fraction of grid cell'
    nice_varname_dict['hpond'] = 'mean melt pond depth over sea ice'
    nice_varname_dict['hpond_ai'] = 'mean melt pond depth over grid cell'
    nice_varname_dict['ipond'] = 'mean pond ice thickness over sea ice'
    nice_varname_dict['ipond_ai'] = 'mean pond ice thickness over grid cell'
    nice_varname_dict['apeff'] = 'radiation-effective pond area fraction of sea ice'
    nice_varname_dict['apeff_ai'] = 'radiation-effective pond area fraction over grid cell'
    nice_varname_dict['aicen'] = 'ice area, categories'
    nice_varname_dict['vicen'] = 'ice volume, categories'
    nice_varname_dict['vsnon'] = 'snow depth on ice, categories'
    nice_varname_dict['fsurfn_ai'] = 'net surface heat flux, categories'
    nice_varname_dict['fcondtopn_ai'] = 'top sfc conductive heat flux, cat'
    nice_varname_dict['apondn'] = 'melt pond fraction, category'
    nice_varname_dict['hpondn'] = 'melt pond depth, category'
    nice_varname_dict['apeffn'] = 'effective melt pond fraction, category'
    nice_varname_dict['Sinz'] = 'ice internal bulk salinity'



    #WW3 var names:
    nice_varname_dict['dpt'] = 'depth'
    nice_varname_dict['ucur'] = 'eastward current'
    nice_varname_dict['vcur'] = 'northward current'
    nice_varname_dict['uwnd'] = 'eastward_wind'
    nice_varname_dict['vwnd'] = 'northward_wind'
    nice_varname_dict['hs'] = 'significant height of wind and swell waves'
    nice_varname_dict['t02'] = 'mean period T02'
    nice_varname_dict['t0m1'] = 'mean period T0m1'
    nice_varname_dict['t01'] = 'mean period T01'
    nice_varname_dict['dir'] = 'wave mean direction'
    nice_varname_dict['spr'] = 'directional spread'
    nice_varname_dict['dp'] = 'peak direction'
    nice_varname_dict['tp'] = 'wave peak period'
    nice_varname_dict['phs0'] = 'wave significant height partition 0'
    nice_varname_dict['phs1'] = 'wave significant height partition 1'
    nice_varname_dict['phs2'] = 'wave significant height partition 2'
    nice_varname_dict['phs3'] = 'wave significant height partition 3'
    nice_varname_dict['ptp0'] = 'peak period partition 0'
    nice_varname_dict['ptp1'] = 'peak period partition 1'
    nice_varname_dict['ptp2'] = 'peak period partition 2'
    nice_varname_dict['ptp3'] = 'peak period partition 3'
    nice_varname_dict['pdir0'] = 'wave mean direction partition 0'
    nice_varname_dict['pdir1'] = 'wave mean direction partition 1'
    nice_varname_dict['pdir2'] = 'wave mean direction partition 2'
    nice_varname_dict['pdir3'] = 'wave mean direction partition 3'
    nice_varname_dict['pspr0'] = 'directional spread partition 0'
    nice_varname_dict['pspr1'] = 'directional spread partition 1'
    nice_varname_dict['pspr2'] = 'directional spread partition 2'
    nice_varname_dict['pspr3'] = 'directional spread partition 3'
    nice_varname_dict['pt01c0'] = 'mean period T01 partition 0'
    nice_varname_dict['pt01c1'] = 'mean period T01 partition 1'
    nice_varname_dict['pt01c2'] = 'mean period T01 partition 2'
    nice_varname_dict['pt01c3'] = 'mean period T01 partition 3'
    nice_varname_dict['pt02c0'] = 'mean period T02 partition 0'
    nice_varname_dict['pt02c1'] = 'mean period T02 partition 1'
    nice_varname_dict['pt02c2'] = 'mean period T02 partition 2'
    nice_varname_dict['pt02c3'] = 'mean period T02 partition 3'
    nice_varname_dict['pep0'] = 'energy at peak frequency partition 0'
    nice_varname_dict['pep1'] = 'energy at peak frequency partition 1'
    nice_varname_dict['pep2'] = 'energy at peak frequency partition 2'
    nice_varname_dict['pep3'] = 'energy at peak frequency partition 3'
    nice_varname_dict['uust'] = 'eastward friction velocity'
    nice_varname_dict['vust'] = 'northward friction velocity'
    nice_varname_dict['cha'] = 'charnock coefficient for surface roughness length for momentum in air'
    nice_varname_dict['utaw'] = 'eastward wave supported wind stress'
    nice_varname_dict['vtaw'] = 'northward wave supported wind stress'
    nice_varname_dict['utwo'] = 'eastward wave to ocean stress'
    nice_varname_dict['vtwo'] = 'northward wave to ocean stress'
    nice_varname_dict['uuss'] = 'eastward surface stokes drift'
    nice_varname_dict['vuss'] = 'northward surface stokes drift'



    return nice_varname_dict


def add_derived_vars(var_d,var_dim, var_grid,Dataset_lst):
    """
    Add the variables that can be calculated from the variables present in each dataset.

    For each dataset, derived variables are appended to its variable list when the
    inputs exist: from votemper and vosaline: pea, peat, peas, rho, N2, N2max, Pync_Th,
    Pync_Z; from velocities (vozocrtx/vomecrty, ubar/vobtcrtx, transports):
    barotropic, baroclinic and volume transport magnitude, direction (phi),
    divergence and curl, and stream functions; and wnd_mag from uwnd and vwnd.
    Their dimensions and grids are recorded as well.

    Parameters
    ----------
    var_d : dict
        Variable names per dataset number ('mat') and the list of derived names ('d');
        updated in place.
    var_dim : dict
        {variable: number of dimensions}; updated in place.
    var_grid : dict
        var_grid['Dataset N'][variable] = grids; updated in place.
    Dataset_lst : list of str
        Dataset names.

    Returns
    -------
    var_d, var_dim, var_grid : dict
        The updated dictionaries.

    Example
    -------
    >>> var_d, var_dim, var_grid = add_derived_vars(var_d, var_dim, var_grid, Dataset_lst)
    """

    print(Dataset_lst)
    for tmp_datstr in Dataset_lst: # xarr_dict.keys():
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])

        if ('votemper' in var_d[th_d_ind]['mat']) & ('vosaline' in var_d[th_d_ind]['mat']):
            for ss in ['pea','peat','peas']:
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 3
                    #pdb.set_trace()
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['votemper'] # 'T'
                    var_d['d'].append(ss)



            for ss in ['rho']:
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 4
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['votemper'] # 'T'
                    var_d['d'].append(ss)


            for ss in ['N2']:
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 4
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['votemper'] # 'T'
                    var_d['d'].append(ss)


            for ss in ['N2max']:
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 3
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['votemper'] # 'T'
                    var_d['d'].append(ss)


            for ss in ['Pync_Z']:
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 3
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['votemper'] # 'T'
                    var_d['d'].append(ss)


            for ss in ['Pync_Th']:
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 3
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['votemper'] # 'T'
                    var_d['d'].append(ss)


        if ('vozocrtx' in var_d[th_d_ind]['mat']) & ('vomecrty' in var_d[th_d_ind]['mat']):
            for ss in ['baroc_mag','baroc_phi', 'baroc_div', 'baroc_curl']: #,'dUdz','dVdz','abs_dUdz','abs_dVdz']: 
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 4
                    #var_grid[tmp_datstr][ss] = 'UV'
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['vozocrtx'] #'U'
                    var_d['d'].append(ss)

        if (('ubar' in var_d[th_d_ind]['mat']) & ('vbar' in var_d[th_d_ind]['mat'])) | (('vobtcrtx' in var_d[th_d_ind]['mat']) & ('vobtcrty' in var_d[th_d_ind]['mat'])) :
            for ss in ['barot_mag', 'barot_phi', 'barot_div', 'barot_curl']: 
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 3
                    if 'ubar' in var_d[th_d_ind]['mat']:
                        var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['ubar'] # 'U'
                    elif 'vobtcrtx' in var_d[th_d_ind]['mat']:
                        var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['vobtcrtx'] # 'U'
                    var_d['d'].append(ss)



        if ('vocetr_eff_e3v' in var_d[th_d_ind]['mat']) :
            for ss in ['StreamFunction_e3']: 
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 3
                    #var_grid[tmp_datstr][ss] = 'UV'
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['vocetr_eff_e3v'] # 'U'
                    var_d['d'].append(ss)


        if ('vocetr_eff' in var_d[th_d_ind]['mat']) :
            for ss in ['StreamFunction']: 
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 3
                    #var_grid[tmp_datstr][ss] = 'UV'
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['vocetr_eff'] # 'U'
                    var_d['d'].append(ss)


        if ('uocetr_eff_e3u' in var_d[th_d_ind]['mat']) & ('vocetr_eff_e3v' in var_d[th_d_ind]['mat']):
            for ss in ['VolTran_e3_mag', 'VolTran_e3_phi', 'VolTran_e3_div', 'VolTran_e3_curl']: 
                if ss not in var_d[th_d_ind]['mat']:
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 3
                    #var_grid[tmp_datstr][ss] = 'UV'
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['uocetr_eff_e3u'] # 'U'
                    var_d['d'].append(ss)



        if ('vocetr_eff' in var_d[th_d_ind]['mat']) & ('uocetr_eff' in var_d[th_d_ind]['mat']):
            for ss in ['VolTran_mag', 'VolTran_phi', 'VolTran_div', 'VolTran_curl']: 
                if ss not in var_d[th_d_ind]['mat']:
                    #ss = 'barot_mag'
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 3
                    #var_grid[tmp_datstr][ss] = 'UV'
                    var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['vocetr_eff'] #'U'
                    var_d['d'].append(ss)




        if ('uwnd' in var_d[th_d_ind]['mat']) & ('vwnd' in var_d[th_d_ind]['mat']):
            for ss in ['wnd_mag']:#, 'barot_div', 'barot_curl']: 
                if ss not in var_d[th_d_ind]['mat']:
                    #ss = 'barot_mag'
                    var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                    var_dim[ss] = 3
                    var_grid[tmp_datstr][ss] = 'WW3'
                    var_d['d'].append(ss)


        if ('N3n' in var_d[th_d_ind]['mat']) & ('N1p' in var_d[th_d_ind]['mat']):
            ss = 'N:P'
            if ss not in var_d[th_d_ind]['mat']:
                var_d[th_d_ind]['mat'] = np.append(var_d[th_d_ind]['mat'],ss)
                var_dim[ss] = 4
                var_grid[tmp_datstr][ss] = var_grid[tmp_datstr]['N3n'] # 'T'
                var_d['d'].append(ss)


    return var_d,var_dim, var_grid



__all__ = ['reload_data_instances_time', 'reload_time_dist_data_comb_time', 'reload_hov_data_comb_time', 'reload_ts_data_comb_time', 'add_default_nice_varname', 'add_derived_vars']
