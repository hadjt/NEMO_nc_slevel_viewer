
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
    from .NEMO_nc_slevel_viewer_lib_physics import interp1dmat_create_weight, interp1dmat_wgt, nearbed_int_index_val, weighted_depth_mean_masked_var
except ImportError:
    from NEMO_nc_slevel_viewer_lib_physics import interp1dmat_create_weight, interp1dmat_wgt, nearbed_int_index_val, weighted_depth_mean_masked_var


def update_cur_var_grid(var,tmp_datstr,ldi, var_grid, xarr_dict):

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


    
    return map_dat_dict


def reload_map_data_comb_zmeth_ss_3d(data_inst,regrid_params,regrid_meth,thd,configd,Dataset_lst,Sec_regrid = False):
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


    return map_dat_dict


def reload_map_data_comb_zmeth_nb_df_zm_3d(z_meth, data_inst,grid_dict,regrid_params,regrid_meth,thd,configd,Dataset_lst,Sec_regrid = False):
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
        
    return map_dat_dict


def reload_map_data_comb_zmeth_zslice(zz, data_inst,interp1d_ZwgtT,grid_dict,regrid_params,regrid_meth,thd,configd,Dataset_lst,use_xarray_gdept = False,Sec_regrid = False):
    #Dataset_lst = [ss for ss in data_inst.keys()]
    Dataset_lst_secondary = Dataset_lst.copy()
    if 'Dataset 1' in Dataset_lst_secondary: Dataset_lst_secondary.remove('Dataset 1')  

    map_dat_dict= {}


    if zz not in interp1d_ZwgtT['Dataset 1'].keys():
        interp1d_ZwgtT['Dataset 1'][zz] = interp1dmat_create_weight(grid_dict['Dataset 1']['gdept'],zz,use_xarray_gdept = use_xarray_gdept)


    map_dat_3d_1 = np.ma.masked_invalid(data_inst['Dataset 1'].copy())


    map_dat_dict['Dataset 1'] =  interp1dmat_wgt(np.ma.masked_invalid(map_dat_3d_1),interp1d_ZwgtT['Dataset 1'][zz])

    #if load_2nd_files:
    #    map_dat_3d_2 = np.ma.masked_invalid(data_inst['Dataset 2'])
    #else:
    #    map_dat_3d_2 = map_dat_3d_1


    
    for tmp_datstr in Dataset_lst_secondary:
        map_dat_3d_2 = np.ma.masked_invalid(data_inst[tmp_datstr].copy())
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
    
        if zz not in interp1d_ZwgtT[tmp_datstr].keys(): 
            interp1d_ZwgtT[tmp_datstr][zz] = interp1dmat_create_weight(grid_dict[tmp_datstr]['gdept'],zz,use_xarray_gdept = use_xarray_gdept)
        #pdb.set_trace()
        tmp_map_data = interp1dmat_wgt(np.ma.masked_invalid(map_dat_3d_2),interp1d_ZwgtT[tmp_datstr][zz])
        #pdb.set_trace()
        map_dat_dict[tmp_datstr] = np.ma.masked_invalid(regrid_2nd(regrid_params[tmp_datstr],regrid_meth,thd,configd,th_d_ind,tmp_map_data))
        if Sec_regrid: map_dat_dict[tmp_datstr + '_Sec_regrid'] = tmp_map_data
       

    return map_dat_dict


def reload_map_data_comb_zmeth_zindex(data_inst,zi,regrid_params,regrid_meth,thd,configd,Dataset_lst,Sec_regrid = False):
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


    return map_dat_dict


def reload_ew_data_comb(ii_in,jj_in, data_inst, lon_d, lat_d, grid_dict,n_dim_in,regrid_meth, iijj_ind,Dataset_lst,configd):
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
            NWS_amm_wgt_out.mask = NWS_amm_wgt_out.mask | dat_in_selected_corners.mask

            dat_out = (dat_in_selected_corners*NWS_amm_wgt_out).sum(axis = 0)/(NWS_amm_wgt_out).sum(axis = 0)
            

        else:
            print('config and configd_in must be AMM15 and AMM7')
            pdb.set_trace()
    
    #if verbose_debugging:  print ('Regrid timer for method #%i: '%regrid_meth, datetime.now() - start_regrid_timer)
    return dat_out



def grad_horiz_ns_data(thd,grid_dict,ii, iijj_ind, ns_slice_dict, meth=0, abs_pre = False, abs_post = False, regrid_xy = False,dx_d_dx = False,
                       grad_horiz_vert_wgt = False,Sec_regrid_slice = False):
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
