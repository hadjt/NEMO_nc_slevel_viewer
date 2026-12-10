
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


def Obs_set_empty_dict(Obs_fname):
    """
    Create the observation dictionary with empty placeholders for each observation file.

    Only the date of each file is read (from JULD and JULD_REFERENCE, truncated to
    the day); the observations themselves are loaded later, on demand, by Obs_reload_obs.

    Parameters
    ----------
    Obs_fname : dict
        Obs_fname['Dataset N'][obs variable] = list of observation file names.

    Returns
    -------
    dict
        Obs_dict['Dataset N'][obs variable]['Obs'] = list of empty dicts (one per file),
        and ['JULD'] = numpy array of datetimes, one per file.

    Example
    -------
    >>> Obs_dict = Obs_set_empty_dict(Obs_fname)
    """


    Obs_dict = {}
    for tmp_datstr in Obs_fname.keys():
        Obs_dict[tmp_datstr] = {}
        for ob_var in Obs_fname[tmp_datstr].keys():
            print(datetime.now(),tmp_datstr,ob_var)
            Obs_dict[tmp_datstr][ob_var] = {}
            Obs_dict[tmp_datstr][ob_var]['Obs'] = []
            Obs_dict[tmp_datstr][ob_var]['JULD'] = []

            #for tmpObsfname in np.sort(glob.glob(Obs_fname[tmp_datstr][ob_var])):
            for tmpObsfname in Obs_fname[tmp_datstr][ob_var]:
                Obs_dict[tmp_datstr][ob_var]['Obs'].append({})  


                rootgrp_obs = Dataset(tmpObsfname, 'r')
                #pdb.set_trace()
                tmpObs_JULD =  rootgrp_obs.variables['JULD'][0:1].data[0]
                try:
                    JULD_REFERENCE_str = str(chartostring(rootgrp_obs.variables['JULD_REFERENCE'][:]))
                    if JULD_REFERENCE_str == '':
                        tmpObs_JULD_REFERENCE = datetime(1950,1,1)
                    else:   

                        JULD_REFERENCE_fmt = '%Y%m%d%H%M%S'
                        if 'Conventions' in rootgrp_obs.variables['JULD_REFERENCE'].ncattrs():
                            if rootgrp_obs.variables['JULD_REFERENCE'].Conventions == "YYYYMMDDHHMMSS":
                                JULD_REFERENCE_fmt = '%Y%m%d%H%M%S'
                        elif 'long_name' in rootgrp_obs.variables['JULD_REFERENCE'].ncattrs():
                            if 'YYYYMMDDHHMMSS' in rootgrp_obs.variables['JULD_REFERENCE'].long_name:
                                JULD_REFERENCE_fmt = '%Y%m%d%H%M%S'
                        tmpObs_JULD_REFERENCE = datetime.strptime(JULD_REFERENCE_str,JULD_REFERENCE_fmt)
                except:
                    print('problem with Obs_set_empty_dict, reading JULD_REFERENCE')
                    print('JULD_REFERENCE_fmt',JULD_REFERENCE_fmt)
                    print("str(chartostring(rootgrp_obs.variables['JULD_REFERENCE'][:]))",str(chartostring(rootgrp_obs.variables['JULD_REFERENCE'][:])))
                    pdb.set_trace()
                tmpObs_JULD_datetime = tmpObs_JULD_REFERENCE + timedelta(tmpObs_JULD)


                Obs_dict[tmp_datstr][ob_var]['JULD'].append(datetime(tmpObs_JULD_datetime.year, tmpObs_JULD_datetime.month, tmpObs_JULD_datetime.day))   
                rootgrp_obs.close()

            Obs_dict[tmp_datstr][ob_var]['JULD'] = np.array(Obs_dict[tmp_datstr][ob_var]['JULD'])

    return Obs_dict


def Obs_setup_Obs_vis_d(Obs_varlst):
    """
    Create the dictionary of default plotting options for the observations.

    Holds, for each observation variable, visibility (SST_sat is hidden by default),
    scatter symbol size and edge colour, plus line/marker styles for observation and
    model profiles (Prof_obs_* and Prof_mod_*).

    Parameters
    ----------
    Obs_varlst : list of str
        Observation variables, e.g. ['ProfT', 'ProfS', 'SST_ins', 'SST_sat', 'SLA', 'ChlA'].

    Returns
    -------
    dict
        Obs_vis_d['visible'][ob_var], ['Scat_symsize'][ob_var], ['Scat_edgecol'][ob_var],
        and the Prof_obs_* / Prof_mod_* style entries.

    Example
    -------
    >>> Obs_vis_d = Obs_setup_Obs_vis_d(Obs_varlst)
    """
    #Obs_vis_d = Obs_setup_Obs_vis_d(Obs_varlst)

    Obs_vis_d = {}
    Obs_vis_d['Scat_symsize'] ={}
    Obs_vis_d['Scat_edgecol'] = {}
    Obs_vis_d['visible'] = {}
    for ob_var in Obs_varlst:   

        Obs_vis_d['visible'][ob_var]= True
        
        if ob_var in ['SST_sat']:
            Obs_vis_d['visible'][ob_var] = False

        Obs_vis_d['Scat_symsize'][ob_var] = 250
        Obs_vis_d['Scat_edgecol'][ob_var] = 'k'

        if ob_var in ['SLA', 'ChlA', 'SST_sat']:
            Obs_vis_d['Scat_symsize'][ob_var] = 100
            Obs_vis_d['Scat_edgecol'][ob_var] = None

    Obs_vis_d['Prof_obs_col'] = 'k'
    Obs_vis_d['Prof_obs_ms'] = '.'
    Obs_vis_d['Prof_obs_ls'] = '-'
    Obs_vis_d['Prof_obs_lw'] = 2
    Obs_vis_d['Prof_obs_lw_2d'] = 1
    Obs_vis_d['Prof_obs_ls_2d'] = '--'

    Obs_vis_d['Prof_mod_col'] = 'm'
    Obs_vis_d['Prof_mod_ms'] = '.'
    Obs_vis_d['Prof_mod_ls'] = '-'
    Obs_vis_d['Prof_mod_lw'] = 2
    Obs_vis_d['Prof_mod_lw_2d'] = 1
    Obs_vis_d['Prof_mod_ls_2d'] = '--'

    return Obs_vis_d


def Obs_setup_Obs_JULD_datetime_dict(Dataset_lst,Obs_varlst,Obs_dict):
    """
    Extract the observation dates from Obs_dict into a dictionary by dataset and variable.

    Parameters
    ----------
    Dataset_lst : list of str
        Dataset names, e.g. ['Dataset 1', 'Dataset 2'].
    Obs_varlst : list of str
        Observation variables.
    Obs_dict : dict
        Output of Obs_set_empty_dict or Obs_load_init_files_dict.

    Returns
    -------
    dict
        Obs_JULD_datetime_dict[dataset][ob_var] = array of datetimes (one per file).

    Example
    -------
    >>> Obs_JULD_datetime_dict = Obs_setup_Obs_JULD_datetime_dict(Dataset_lst, Obs_varlst, Obs_dict)
    """
    # Obs_JULD_datetime_dict = Obs_setup_Obs_vis_d(Dataset_lst,Obs_varlst,Obs_dict)
    # a dictionary of Obs datetimes, assuming midday of each day. 
    Obs_JULD_datetime_dict = {}
    for tmp_datstr in Dataset_lst:
        Obs_JULD_datetime_dict[tmp_datstr] = {} #{'ProfT':Obs_dict[tmp_datstr]['ProfT']['JULD']}
        for ob_var in Obs_varlst:
            Obs_JULD_datetime_dict[tmp_datstr][ob_var] = Obs_dict[tmp_datstr][ob_var]['JULD']

    return Obs_JULD_datetime_dict


def obs_get_Obs_Type_load_lst():
    """
    Return the list of observation types that can be switched on or off.

    Returns
    -------
    list of str
        ['T_argo','T_ships','T_gliders','T_other','S_argo','S_ships','S_gliders',
        'S_other','SST_ships','SST_drifter','SST_moored'].

    Example
    -------
    >>> Obs_Type_load_lst = obs_get_Obs_Type_load_lst()
    """
    #Obs_Type_load_lst = ['TS_argo','TS_ships','TS_gliders','TS_other','SST_ships','SST_drifter','SST_moored']
    Obs_Type_load_lst = ['T_argo','T_ships','T_gliders','T_other',
                         'S_argo','S_ships','S_gliders','S_other',
                         'SST_ships','SST_drifter','SST_moored']

    return Obs_Type_load_lst


def Obs_load_init_files_dict(Obs_fname,Obs_Type_load_dict,
                             cur_xlim = None, cur_ylim = None):
    """
    Create the observation dictionary and read the date of each observation file.

    Like Obs_set_empty_dict, but also accepts the observation type selection and the
    current plot limits, so the observations can be loaded for the displayed region.

    Parameters
    ----------
    Obs_fname : dict
        Obs_fname['Dataset N'][obs variable] = list of observation file names.
    Obs_Type_load_dict : dict or None
        Which observation types to use (see process_argparse_Obs_type_hide).
    cur_xlim, cur_ylim : sequence of float, optional
        Current longitude / latitude plot limits.

    Returns
    -------
    dict
        Obs_dict['Dataset N'][obs variable]['Obs' / 'JULD'].

    Example
    -------
    >>> Obs_dict = Obs_load_init_files_dict(Obs_fname, Obs_Type_load_dict,
    ...                                     cur_xlim=cur_xlim, cur_ylim=cur_ylim)
    """
    #pdb.set_trace()
    Obs_dict = {}
    for tmp_datstr in Obs_fname.keys():
        Obs_dict[tmp_datstr] = {}
        for ob_var in Obs_fname[tmp_datstr].keys():
            print(datetime.now(),tmp_datstr,ob_var)
            Obs_dict[tmp_datstr][ob_var] = {}
            Obs_dict[tmp_datstr][ob_var]['Obs'] = []
            Obs_dict[tmp_datstr][ob_var]['JULD'] = []
            for tmpObsfname in Obs_fname[tmp_datstr][ob_var]:    
                if ob_var in ['ProfT']:
                    #tmp_stat_type_lst = None
                    tmp_stat_type_lst = []
                    if Obs_Type_load_dict['T_argo']: 
                        tmp_stat_type_lst.append(831)
                    if Obs_Type_load_dict['T_other']: 
                        tmp_stat_type_lst.append(405)
                        tmp_stat_type_lst.append(820)
                    if Obs_Type_load_dict['T_gliders']: 
                        tmp_stat_type_lst.append(741)
                    if Obs_Type_load_dict['T_ships']:  
                        tmp_stat_type_lst.append(402)
                        tmp_stat_type_lst.append(403)
                    tmp_stat_type_lst_exc = True
                    Obs_dict[tmp_datstr][ob_var]['Obs'].append(load_ops_prof_TS(tmpObsfname,ob_var[-1],excl_qc = Obs_Type_load_dict['Obs_excl_qc_prof'] ,stat_type_lst = tmp_stat_type_lst,stat_type_lst_exc = tmp_stat_type_lst_exc,cur_xlim = cur_xlim, cur_ylim = cur_ylim))
  
                elif ob_var in ['ProfS']:
                    #tmp_stat_type_lst = None
                    tmp_stat_type_lst = []
                    if Obs_Type_load_dict['S_argo']: 
                        tmp_stat_type_lst.append(831)
                    if Obs_Type_load_dict['S_other']: 
                        tmp_stat_type_lst.append(405)
                        tmp_stat_type_lst.append(820)
                    if Obs_Type_load_dict['S_gliders']: 
                        tmp_stat_type_lst.append(741)
                    if Obs_Type_load_dict['S_ships']:  
                        tmp_stat_type_lst.append(402)
                        tmp_stat_type_lst.append(403)
                    tmp_stat_type_lst_exc = True
                    Obs_dict[tmp_datstr][ob_var]['Obs'].append(load_ops_prof_TS(tmpObsfname,ob_var[-1],excl_qc = Obs_Type_load_dict['Obs_excl_qc_prof'],stat_type_lst = tmp_stat_type_lst,stat_type_lst_exc = tmp_stat_type_lst_exc,cur_xlim = cur_xlim, cur_ylim = cur_ylim))

                elif ob_var in ['SST_ins','SST_sat','SLA','ChlA']:
                    tmp_stat_type_lst = None
                    if ob_var in ['SST_ins']:
                        tmp_stat_type_lst = []
                        if Obs_Type_load_dict['SST_ships']: tmp_stat_type_lst.append(50)
                        if Obs_Type_load_dict['SST_drifter']: tmp_stat_type_lst.append(53)
                        if Obs_Type_load_dict['SST_moored']: tmp_stat_type_lst.append(55)
                    tmp_stat_type_lst_exc = True
                    #Obs_dict[tmp_datstr][ob_var]['Obs'].append(load_ops_2D_xarray(tmpObsfname,ob_var,excl_qc = False,stat_type_lst = tmp_stat_type_lst,stat_type_lst_exc = tmp_stat_type_lst_exc))
                    Obs_dict[tmp_datstr][ob_var]['Obs'].append(load_ops_2D_xarray(tmpObsfname,ob_var,excl_qc = Obs_Type_load_dict['Obs_excl_qc_sat'],stat_type_lst = tmp_stat_type_lst,stat_type_lst_exc = tmp_stat_type_lst_exc))

                if ob_var in ['ProfT','ProfS','SST_ins','SST_sat','SLA','ChlA']:
                    tmptimetupel = datetime(*(Obs_dict[tmp_datstr][ob_var]['Obs'][-1]['JULD_datetime'][0]).timetuple()[:3])
                    Obs_dict[tmp_datstr][ob_var]['JULD'].append(  tmptimetupel  )

            Obs_dict[tmp_datstr][ob_var]['JULD'] = np.array(Obs_dict[tmp_datstr][ob_var]['JULD'])

    
    #pdb.set_trace()

    return Obs_dict


def Obs_reload_obs(var,Dataset_lst,tmp_current_time,ob_ti,
                   Obs_dict,Obs_fname,Obs_JULD_datetime_dict,Obs_vis_d,
                   Obs_varlst,Obs_reloadmeth,Obs_Type_load_dict,
                   cur_xlim = None, cur_ylim = None):
    """
    Load the observations relevant to the current variable and time, if not already loaded.

    Chooses the observation types for var (e.g. temperature uses ProfT, SST_ins and
    SST_sat), finds the observation file for the current time, and loads it into
    Obs_dict with load_ops_prof_TS or load_ops_2D_xarray, honouring Obs_Type_load_dict.

    Parameters
    ----------
    var : str
        Model variable being plotted, e.g. 'votemper'.
    Dataset_lst : list of str
        Dataset names.
    tmp_current_time : datetime
        Current time shown.
    ob_ti : int
        Index of the observation file for the current time.
    Obs_dict, Obs_fname, Obs_JULD_datetime_dict, Obs_vis_d : dict
        Observation dictionaries created at set-up (see Obs_set_empty_dict,
        Obs_setup_Obs_JULD_datetime_dict, Obs_setup_Obs_vis_d).
    Obs_varlst : list of str
        Observation variables available.
    Obs_reloadmeth : int
        Method controlling when observations are reloaded.
    Obs_Type_load_dict : dict or None
        Which observation types to use.
    cur_xlim, cur_ylim : sequence of float, optional
        Current plot limits.

    Returns
    -------
    Obs_dat_dict : dict
        Obs_dat_dict[dataset][ob_var] = loaded observations (with a 'loaded' flag).
    Obs_var_lst_sub : list of str
        Observation variables that apply to var.

    Example
    -------
    >>> Obs_dat_dict, Obs_var_lst_sub = Obs_reload_obs(var, Dataset_lst, tmp_current_time, ob_ti,
    ...     Obs_dict, Obs_fname, Obs_JULD_datetime_dict, Obs_vis_d, Obs_varlst,
    ...     Obs_reloadmeth, Obs_Type_load_dict, cur_xlim=cur_xlim, cur_ylim=cur_ylim)
    """
                  
    #for a given variable, what obs types to use
    if var.lower() in ['votemper','votempis','votemper_bot','votempis_bot']:
        #Obs_var_lst_sub	 = ['ProfT']#,'SST_ins']#,'SST_sat']
        Obs_var_lst_sub = [ss for ss in Obs_varlst if ss in ['ProfT','SST_ins','SST_sat']]
    elif var.lower() in ['vosaline']:
        Obs_var_lst_sub = [ss for ss in Obs_varlst if ss in ['ProfS']]
    elif var.lower() in ['sossheig']:
        Obs_var_lst_sub = [ss for ss in Obs_varlst if ss in ['SLA']]
        #Obs_var_lst_sub = [ss for ss in Obs_varlst if ss in ['ProfS']]
    elif var.lower() in ['chl']:
        Obs_var_lst_sub = [ss for ss in Obs_varlst if ss in ['ChlA']]

    elif (var.lower() in ['bckint','bckins']):
        if Obs_Type_load_dict['show_with_diff_var']:
            if var.lower() == 'bckint':
                Obs_var_lst_sub = [ss for ss in Obs_varlst if ss in ['ProfT','SST_ins','SST_sat']]
            elif var.lower() == 'bckins':
                Obs_var_lst_sub = [ss for ss in Obs_varlst if ss in ['ProfS']]
            #pdb.set_trace()
    else: 
        Obs_var_lst_sub	 = []

    #if Obs_Type_load_dict['show_with_diff_var']:
    #    Obs_var_lst_sub = [ss for ss in Obs_varlst if ss in ['ProfT','SST_ins','SST_sat','ProfS','SLA','ChlA']]
    
    
    # exclude obs types that have been excluded
    #Obs_var_lst_sub = [ss for ss in Obs_var_lst_sub if ss not in Obs_obstype_hide]
    #Obs_var_lst_sub = [ss for ss in Obs_var_lst_sub if ss not in Obs_obstype_hide]
        
        

    #pdb.set_trace()
    try:
        Obs_var_lst_sub = [ob_var for ob_var in Obs_var_lst_sub if Obs_vis_d['visible'][ob_var]]
    except:
        pdb.set_trace()


    print(Obs_var_lst_sub,Obs_vis_d['visible'])


    #extract relevant day of obs, for each data type, and selected Obs types
    Obs_dat_dict = {} 
    for tmp_datstr in Dataset_lst:
        Obs_dat_dict[tmp_datstr] = {}
        for ob_var in Obs_var_lst_sub:
            #pdb.set_trace()

            # for a give model data time (ti) find nearest Obs data time (ob_ti)
            Obs_noon_time_minus_current_time =  [(tmpObsdatetime - tmp_current_time).total_seconds() +86400/2  
                                                 for tmpObsdatetime in  Obs_JULD_datetime_dict[tmp_datstr][ob_var]]
            
            ob_ti = np.abs(Obs_noon_time_minus_current_time).argmin()
            ob_ti_diff = np.abs(Obs_noon_time_minus_current_time).min()

            ob_ti_curr_d_offset_threshold = 86400
            if len(Obs_noon_time_minus_current_time)>1:
                ob_ti_curr_d_offset_threshold = np.median(np.diff(Obs_noon_time_minus_current_time))

            if ob_ti_diff>ob_ti_curr_d_offset_threshold:
                ob_ti = None

            
            '''
                    if curr_d_offset_threshold!=curr_d_offset_threshold:
                        curr_d_offset_threshold = 1

                    curr_load_data = curr_d_offset<=curr_d_offset_threshold

                    if curr_load_data == False:
                        print('\nNot Loading data instance for %s as current time is %.2f days from available data, greater than the threshold of %.2f\n\n'%(tmp_datstr,curr_d_offset,curr_d_offset_threshold))

            
            '''
            Obs_dat_dict[tmp_datstr][ob_var] = {}

            if ob_ti is None:
                Obs_dat_dict[tmp_datstr][ob_var]['loaded'] = False
            else:
                # If Obs Method is to replace, set the old OPS to zero. 
                if Obs_reloadmeth == 2:
                    try:
                        Obs_dict[tmp_datstr][ob_var]['Obs'][ob_ti] = {}
                    except:
                        pdb.set_trace()



                # If Obs Method is to fill or replace, load the current OPS data now.  
                if (Obs_reloadmeth > 0):

                    tmpObsfname = Obs_fname[tmp_datstr][ob_var][ob_ti]


    
                    if ob_var in ['ProfT']:
                        #tmp_stat_type_lst = None
                        tmp_stat_type_lst = []
                        if Obs_Type_load_dict['T_argo']: 
                            tmp_stat_type_lst.append(831)
                        if Obs_Type_load_dict['T_other']: 
                            tmp_stat_type_lst.append(405)
                            tmp_stat_type_lst.append(820)
                        if Obs_Type_load_dict['T_gliders']: 
                            tmp_stat_type_lst.append(741)
                        if Obs_Type_load_dict['T_ships']:  
                            tmp_stat_type_lst.append(402)
                            tmp_stat_type_lst.append(403)
                        tmp_stat_type_lst_exc = True
                        Obs_dict[tmp_datstr][ob_var]['Obs'][ob_ti] = load_ops_prof_TS(tmpObsfname,ob_var[-1],excl_qc = Obs_Type_load_dict['Obs_excl_qc_prof'],
                                                                                      stat_type_lst = tmp_stat_type_lst,stat_type_lst_exc = tmp_stat_type_lst_exc,cur_xlim = cur_xlim ,cur_ylim = cur_ylim)
    
                    elif ob_var in ['ProfS']:
                        #tmp_stat_type_lst = None
                        tmp_stat_type_lst = []
                        if Obs_Type_load_dict['S_argo']: 
                            tmp_stat_type_lst.append(831)
                        if Obs_Type_load_dict['S_other']: 
                            tmp_stat_type_lst.append(405)
                            tmp_stat_type_lst.append(820)
                        if Obs_Type_load_dict['S_gliders']: 
                            tmp_stat_type_lst.append(741)
                        if Obs_Type_load_dict['S_ships']:  
                            tmp_stat_type_lst.append(402)
                            tmp_stat_type_lst.append(403)
                        tmp_stat_type_lst_exc = True
                        Obs_dict[tmp_datstr][ob_var]['Obs'][ob_ti] = load_ops_prof_TS(tmpObsfname,ob_var[-1],excl_qc = Obs_Type_load_dict['Obs_excl_qc_prof'],stat_type_lst = tmp_stat_type_lst,stat_type_lst_exc = tmp_stat_type_lst_exc,cur_xlim = cur_xlim ,cur_ylim = cur_ylim)

                    elif ob_var in ['SST_ins','SST_sat','SLA','ChlA']:
                        tmp_stat_type_lst = None
                        if ob_var in ['SST_ins']:
                            tmp_stat_type_lst = []
                            if Obs_Type_load_dict['SST_ships']: tmp_stat_type_lst.append(50)
                            if Obs_Type_load_dict['SST_drifter']: tmp_stat_type_lst.append(53)
                            if Obs_Type_load_dict['SST_moored']: tmp_stat_type_lst.append(55)
                        tmp_stat_type_lst_exc = True
                        #Obs_dict[tmp_datstr][ob_var]['Obs'][ob_ti] = load_ops_2D_xarray(tmpObsfname,ob_var,excl_qc = False,stat_type_lst = tmp_stat_type_lst,stat_type_lst_exc = tmp_stat_type_lst_exc)   
                        Obs_dict[tmp_datstr][ob_var]['Obs'][ob_ti] = load_ops_2D_xarray(tmpObsfname,ob_var,excl_qc = Obs_Type_load_dict['Obs_excl_qc_sat'],stat_type_lst = tmp_stat_type_lst,stat_type_lst_exc = tmp_stat_type_lst_exc)   
                        #if len(Obs_dict[tmp_datstr][ob_var]['Obs'][ob_ti]['JULD']) == 0: Obs_dict[tmp_datstr][ob_var]['Obs'][ob_ti] = []

                Obs_dat_dict[tmp_datstr][ob_var] = Obs_dict[tmp_datstr][ob_var]['Obs'][ob_ti]

                Obs_dat_dict[tmp_datstr][ob_var]['loaded'] = True
    #once reloaded, set to False
    return Obs_dat_dict,Obs_var_lst_sub


def load_ops_2D_xarray(OPSfname,vartype,stat_type_lst = None, stat_type_lst_exc = True, nlon = 1458, nlat = 1345,
                       excl_qc = False, timing_in = 1):
    """
    Load 2D (surface/satellite) observations from an OPS feedback file.

    Used for 'SST_ins', 'SST_sat', 'SLA' and 'ChlA'. Optionally selects by station
    type and excludes observations failing quality control.

    Parameters
    ----------
    OPSfname : str
        OPS observation feedback file.
    vartype : str
        Observation variable: 'SST_ins', 'SST_sat', 'SLA' or 'ChlA'.
    stat_type_lst : list of int, optional
        Station types to keep (or to drop, if stat_type_lst_exc is False).
    stat_type_lst_exc : bool
        If True, stat_type_lst lists the types to include.
    nlon, nlat : int
        Size of the model grid the observations are matched to.
    excl_qc : bool
        Exclude observations failing quality control.
    timing_in : int
        Timing/diagnostic option.

    Returns
    -------
    dict
        Observation fields, e.g. 'LONGITUDE', 'LATITUDE', 'OBS', 'MOD_HX',
        'STATION_TYPE' and 'JULD_datetime'.

    Example
    -------
    >>> Obs = load_ops_2D_xarray(OPSfname, 'SST_ins', excl_qc=True,
    ...                          stat_type_lst=[50, 53, 55])
    """

    #excl_qc = False
    #vartype = ['SST_ins','SST_sat','SLA','ChlA']

    timing = False
    timing_details = False

    if timing_in >0:
        timing = True
    if timing_in>1:
        timing_details =True
    tstart = datetime.now()

    if timing: 
        tim_lst = []

    if vartype == 'ChlA':
        if stat_type_lst is None: stat_type_lst = [389]
        ops_qc_var_good_1_lst = ['OBSERVATION_QC','SLCHLTOT_QC']#,'SLA_LEVEL_QC']
        iobsi = 'SLCHLTOT_IOBSI'
        iobsj = 'SLCHLTOT_IOBSJ'
        ops_output_var_mat = ['LONGITUDE', 'LATITUDE', 'DEPTH', 'JULD', 'SLCHLTOT_OBS', 'SLCHLTOT_Hx', 'SLCHLTOT_STD']#,'SLCHLTOT_GRID','MDT']
        ops_output_ind_mat = ['SLCHLTOT_IOBSI', 'SLCHLTOT_IOBSJ', 'SLCHLTOT_IOBSK']
    elif vartype == 'SST_ins':
        if stat_type_lst is None: stat_type_lst = [50,53,55]
        # 50 = ship, 53 = drifting buoy, 55 = moored buoy
        ops_qc_var_good_1_lst = ['OBSERVATION_QC','SST_QC']#,'SST_LEVEL_QC']
        iobsi = 'SST_IOBSI'
        iobsj = 'SST_IOBSJ'
        ops_output_var_mat = ['LONGITUDE', 'LATITUDE', 'DEPTH', 'JULD', 'SST_OBS', 'SST_Hx', 'SST_STD']
        ops_output_ind_mat = ['SST_IOBSI', 'SST_IOBSJ', 'SST_IOBSK']
    elif vartype == 'SST_sat':
        if stat_type_lst is None: stat_type_lst = np.arange(50)
        ops_qc_var_good_1_lst = ['OBSERVATION_QC','SST_QC']#,'SST_LEVEL_QC']
        iobsi = 'SST_IOBSI'
        iobsj = 'SST_IOBSJ'
        ops_output_var_mat = ['LONGITUDE', 'LATITUDE', 'DEPTH', 'JULD', 'SST_OBS', 'SST_Hx', 'SST_STD']
        ops_output_ind_mat = ['SST_IOBSI', 'SST_IOBSJ', 'SST_IOBSK']

    elif vartype == 'SLA':
        if stat_type_lst is None: stat_type_lst = [  61,   65, 66,  262,  441, 1005]
        ops_qc_var_good_1_lst = ['OBSERVATION_QC','SLA_QC']#,'SLA_LEVEL_QC']
        iobsi = 'SLA_IOBSI'
        iobsj = 'SLA_IOBSJ'
        ops_output_var_mat = ['LONGITUDE', 'LATITUDE', 'DEPTH', 'JULD', 'SLA_OBS', 'SLA_Hx', 'SLA_SSH','MDT']#,'SLA_GRID','MDT']
        ops_output_ind_mat = ['SLA_IOBSI', 'SLA_IOBSJ', 'SLA_IOBSK']

    if timing: tim_lst.append(('Selected options',datetime.now()))

    #https://code.metoffice.gov.uk/trac/ops/browser/main/trunk/src/code/OpsMod_SatSST/Ops_SSTFeedbackWriteNetCDF.inc#L204


    #50 = ship, 53 = drifting buoy, 55 = moored buoy.

    # OPSfname = '/scratch/hadjt/SSF/flx/fdbk.obsop.daym2/mi-bb024_amm15finalps45trial4_ctrl/20210408_sst_UnBiasCorrfb_01.nc'
 

    root_x = xarray.open_dataset(OPSfname, engine="netcdf4", decode_cf= False)


    if timing: tim_lst.append(('Opened file with xarray',datetime.now()))
    ops_var_mat =[ss for ss in root_x.variables.keys() ]
    if timing: tim_lst.append(('Read Var names',datetime.now()))
    ops_dim_mat = [ss for ss in root_x.dims.keys() ]
    if timing: tim_lst.append(('Read Dim names',datetime.now()))



    ops_dim_dict = {}
    for ss in ops_dim_mat: ops_dim_dict[ss] = root_x.dims[ss]

    if timing: tim_lst.append(('Read Dim sizes',datetime.now()))




    # find obs where all qc flags are zero.

    #QC flags, where 0 indicates good data
    ops_qc_var_good_0_lst = ['DEPTH_QC','POSITION_QC','JULD_QC']

    #QC flags, where 1 indicates good data

    #ops_qc_var_good_1_lst = ['OBSERVATION_QC','SLCHLTOT_QC']#,'SLA_LEVEL_QC']

    #pdb.set_trace()

    comb_qc_flag = np.zeros((ops_dim_dict['N_OBS']), dtype = 'int')

    for ss in ops_qc_var_good_0_lst:  comb_qc_flag += (root_x.variables[ss].load().data[:].ravel() != 0).astype('int')
    if timing: tim_lst.append(('Read default QC flags',datetime.now()))
    #print(100*comb_qc_flag.mean())
    for ss in ops_qc_var_good_1_lst:  comb_qc_flag += (root_x.variables[ss].load().data[:].ravel() != 1).astype('int')
    if timing: tim_lst.append(('Read specific QC flags',datetime.now()))
    #print(100*comb_qc_flag.mean())
    #comb_qc_flag += (rootgrp.variables['OBSERVATION_QC'][:].ravel() != 1).astype('int')



    #pdb.set_trace()
    # Need to read about nemovar 'NEMOVAR flag conventions'
    #comb_qc_flag = np.zeros((ops_dim_dict['N_OBS']), dtype = 'int')
    
    
    #pdb.set_trace()
    # find obs with correct station types.
    # obs  station types.
    #stat_type = np.array(chartostring(rootgrp.variables['STATION_TYPE'][:])).astype('float')
    stat_type = np.array(chartostring(root_x.variables['STATION_TYPE'].load().data[:])).astype('float')
    #stat_identifier = np.array([ss.strip()  for ss in chartostring(root_x.variables['STATION_IDENTIFIER'][:])])

    if timing: tim_lst.append(('Read Station types',datetime.now()))

    #pdb.set_trace()
    stat_type_ind = np.isin(stat_type,stat_type_lst)


    if stat_type_lst_exc:
        stat_type_ind = np.isin(stat_type,stat_type_lst)
    else:
        stat_type_ind = np.isin(stat_type,stat_type_lst) == False

    if timing: tim_lst.append(('Selected Station types',datetime.now()))

    #pdb.set_trace()

    # find obs within domain

    #loc_ind = (root_x.variables['SLCHLTOT_IOBSI'].load().data[:]>=0) & (root_x.variables['SLCHLTOT_IOBSI'].load().data[:]<nlon) & (root_x.variables['SLCHLTOT_IOBSJ'].load().data[:]>=0) & (root_x.variables['SLCHLTOT_IOBSJ'].load().data[:]<nlat)
    loc_ind = (root_x.variables[iobsi].load().data[:]>=0) & (root_x.variables[iobsi].load().data[:]<nlon) & (root_x.variables[iobsj].load().data[:]>=0) & (root_x.variables[iobsj].load().data[:]<nlat)

    if timing: tim_lst.append(('Selected location indices types',datetime.now()))
    
    # combine all indices

    if excl_qc:
        comb_ind =  stat_type_ind & loc_ind
    else:
        comb_ind = (comb_qc_flag==0) & stat_type_ind & loc_ind

        

    if timing: tim_lst.append(('Combined QC flags',datetime.now()))

    ops_output_dict = {}
    for ss in ops_output_var_mat: 
        ops_output_dict[ss] = np.ma.masked_equal(root_x.variables[ss][comb_ind].load().data[:],root_x.variables[ss].attrs['_Fillvalue'])
        if timing: tim_lst.append(('Read var:'+ss,datetime.now()))
    for ss in ops_output_ind_mat:
        ops_output_dict[ss] = root_x.variables[ss][comb_ind].load().data[:]
        if timing: tim_lst.append(('Read ind:'+ss,datetime.now()))
  
    if timing: tim_lst.append(('Read in Ind and vars',datetime.now()))


    JULD_REFERENCE = datetime.strptime(str(chartostring(root_x.variables['JULD_REFERENCE'].load().data[:])),'%Y%m%d%H%M%S')


    if timing: tim_lst.append(('Converted Juld Ref to date time',datetime.now()))



    ops_output_dict['JULD_datetime'] = np.array([JULD_REFERENCE + timedelta(ss) for ss in root_x.variables['JULD'][comb_ind].load().data[:]])


    if timing: tim_lst.append(('JULD_datetime',datetime.now()))

    ops_output_dict['STATION_IDENTIFIER'] = np.array([str(ss) for ss in chartostring(root_x.variables['STATION_IDENTIFIER'][comb_ind,:].load().data[:])])

    if timing: tim_lst.append(('STATION_IDENTIFIER',datetime.now()))
    ops_output_dict['STATION_TYPE'] = stat_type[comb_ind]
    if timing: tim_lst.append(('STATION_TYPE',datetime.now()))


    root_x.close()

    if timing: tim_lst.append(('Finished',datetime.now()))

    if timing:
        if timing_details:
            tprev = tstart
            for (tmplab,tmptime) in tim_lst: 
                print('    %35s'%tmplab, tmptime, tmptime - tstart, tmptime-tprev)
                tprev = tmptime

            print()
        print('    Total time:',tim_lst[-1][1]-tstart)







    if  vartype =='SST_ins' :
        ops_output_dict['OBS'] = ops_output_dict['SST_OBS'] 
        ops_output_dict['MOD_HX'] = ops_output_dict['SST_Hx'] 
    elif  vartype =='SST_sat' :
        ops_output_dict['OBS'] = ops_output_dict['SST_OBS'] 
        ops_output_dict['MOD_HX'] = ops_output_dict['SST_Hx'] 
    elif  vartype =='SLA' :
        ops_output_dict['OBS'] = ops_output_dict['SLA_OBS']  + ops_output_dict['MDT']
        ops_output_dict['MOD_HX'] = ops_output_dict['SLA_SSH']  
    elif  vartype == 'ChlA':
        ops_output_dict['OBS'] = 10**ops_output_dict['SLCHLTOT_OBS']
        ops_output_dict['MOD_HX'] = 10**ops_output_dict['SLCHLTOT_Hx'] 





    required_output_vars = ['LONGITUDE','LATITUDE','OBS','MOD_HX','DEPTH','STATION_IDENTIFIER','STATION_TYPE','JULD_datetime','DEPTH']

    # Only Keep useful variables in obs output dictionary
    out_ops_output_dict = {}
    for ss in required_output_vars: out_ops_output_dict[ss] = ops_output_dict[ss].copy()
    del(ops_output_dict)
    ops_output_dict = out_ops_output_dict




    return ops_output_dict


def load_ops_prof_TS(OPSfname, TS_str_in,stat_type_lst = None,stat_type_lst_exc = True,nlon = 1458, nlat = 1345,
                     excl_qc = False,
                     cur_xlim = None, cur_ylim = None):
    '''
    argo = stat_type_lst = [831]
    nlon = 1458
    nlat = 1345
    excl_qc = True    
    '''


    #if excl_qc is true, don't do QC check, so accept all obs, to so more Obs
    #if excl_qc is False, do QC check, and don't load obs that fail QC test, to so less Obs


    print('load_ops_prof_TS:excl_qc',excl_qc)

    if TS_str_in.upper() in ['T','POTM','VOTEMPER','TEMPERATURE']:
        TnotS = True
    elif TS_str_in.upper() in ['S','PSAL','VOSALINE','SALINITY']:
        TnotS = False
        #pdb.set_trace()
    else:
        print('TS_str_in must be T or S, not ',TS_str_in)
        pdb.set_trace()


    #https://code.metoffice.gov.uk/trac/ops/browser/main/trunk/src/code/OpsMod_SatSST/Ops_SSTFeedbackWriteNetCDF.inc#L204


    #50 = ship, 53 = drifting buoy, 55 = moored buoy.

    # OPSfname = '/scratch/hadjt/SSF/flx/fdbk.obsop.daym2/mi-bb024_amm15finalps45trial4_ctrl/20210408_sst_UnBiasCorrfb_01.nc'
 

    
    rootgrp = Dataset(OPSfname, 'r', format='NETCDF4')
    ops_var_mat = [ ss for ss in rootgrp.variables.keys() ]
    ops_dim_mat = [ ss for ss in rootgrp.dimensions.keys() ]


    #ops_var_dict = {}
    #for ss in ops_var_mat: ops_var_dict[ss] = rootgrp.variables[ss][:]
    ops_dim_dict = {}
    for ss in ops_dim_mat: ops_dim_dict[ss] = rootgrp.dimensions[ss].size


    '''
    'VARIABLES'
    'ENTRIES'
    'EXTRA'
    'STATION_IDENTIFIER'
    'STATION_TYPE'
    'LONGITUDE'
    'LATITUDE'
    'DEPTH'
    'DEPTH_QC'
    'DEPTH_QC_FLAGS'
    'JULD'
    'JULD_REFERENCE'
    'OBSERVATION_QC'
    'OBSERVATION_QC_FLAGS'
    'POSITION_QC'
    'POSITION_QC_FLAGS'
    'JULD_QC'
    'JULD_QC_FLAGS'
    'ORIGINAL_FILE_INDEX'
    'POTM_OBS'
    'POTM_Hx'
    'POTM_QC'
    'POTM_QC_FLAGS'
    'POTM_LEVEL_QC'
    'POTM_LEVEL_QC_FLAGS'
    'POTM_IOBSI'
    'POTM_IOBSJ'
    'POTM_IOBSK'
    'POTM_GRID'
    'PSAL_OBS'
    'PSAL_Hx'
    'PSAL_QC'
    'PSAL_QC_FLAGS'
    'PSAL_LEVEL_QC'
    'PSAL_LEVEL_QC_FLAGS'
    'PSAL_IOBSI'
    'PSAL_IOBSJ'
    'PSAL_IOBSK'
    'PSAL_GRID'
    'TEMP'
    '''
    '''
    # find obs where all qc flags are zero.

    #QC flags, where 0 indicates good data
    ops_qc_var_good_0_lst = ['DEPTH_QC','POSITION_QC','JULD_QC']

    #QC flags, where 1 indicates good data
    #ops_qc_var_good_1_lst = ['OBSERVATION_QC','SST_QC']#,'SST_LEVEL_QC']
    #ops_qc_var_good_1_lst = ['OBSERVATION_QC','POTM_QC','PSAL_QC']#,'SST_LEVEL_QC']


    ops_qc_var_good_POTM_lst = ['OBSERVATION_QC','POTM_QC']#,'SST_LEVEL_QC']
    ops_qc_var_good_PSAL_lst = ['OBSERVATION_QC','PSAL_QC']#,'SST_LEVEL_QC']


    #pdb.set_trace()
    comb_qc_flag = np.zeros((ops_dim_dict['N_OBS']), dtype = 'int')
    for ss in ops_qc_var_good_0_lst:  comb_qc_flag =  comb_qc_flag + (rootgrp.variables[ss][:] != 0).astype('int').T
    #for ss in ops_qc_var_good_1_lst:  comb_qc_flag = comb_qc_flag +  (rootgrp.variables[ss][:] != 1).astype('int').T


    comb_qc_flag_POTM = np.zeros((ops_dim_dict['N_OBS']), dtype = 'int')
    comb_qc_flag_PSAL = np.zeros((ops_dim_dict['N_OBS']), dtype = 'int')

    for ss in ops_qc_var_good_0_lst:  comb_qc_flag_POTM =  comb_qc_flag_POTM + (rootgrp.variables[ss][:] != 0).astype('int').T
    for ss in ops_qc_var_good_POTM_lst:  comb_qc_flag_POTM = comb_qc_flag_POTM +  (rootgrp.variables[ss][:] != 1).astype('int').T
    for ss in ops_qc_var_good_0_lst:  comb_qc_flag_PSAL =  comb_qc_flag_PSAL + (rootgrp.variables[ss][:] != 0).astype('int').T
    for ss in ops_qc_var_good_PSAL_lst:  comb_qc_flag_PSAL = comb_qc_flag_PSAL +  (rootgrp.variables[ss][:] != 1).astype('int').T

    '''
    '''

    comb_qc_flag = np.zeros((ops_dim_dict['N_OBS'],ops_dim_dict['N_LEVELS']), dtype = 'int')
    comb_qc_flag =  comb_qc_flag + (rootgrp.variables['DEPTH_QC'][:] != 1).astype('int')  # good data (1) added as a zero
    comb_qc_flag =  comb_qc_flag + np.tile((rootgrp.variables['POSITION_QC'][:] != 1).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T # good data (1) added as a zero
    #comb_qc_flag =  comb_qc_flag + np.tile((rootgrp.variables['OBSERVATION_QC'][:] != 0).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T # good data (0) added as a zero
    
    
    
    ##OPS work, suggest should  be !=1... but !=0 seems better.
    ## though Toby said only just POTM and PSAL qc flags??
    comb_qc_flag =  comb_qc_flag + np.tile((rootgrp.variables['OBSERVATION_QC'][:] != 0).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T # good data (0) added as a zero
    #comb_qc_flag =  comb_qc_flag + np.tile((rootgrp.variables['OBSERVATION_QC'][:] != 1).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T # good data (0) added as a zero


    comb_qc_flag_POTM = comb_qc_flag.copy() + (rootgrp.variables['POTM_LEVEL_QC'][:] != 1).astype('int') # good data (1) added as a zero
    comb_qc_flag_PSAL = comb_qc_flag.copy() + (rootgrp.variables['PSAL_LEVEL_QC'][:] != 1).astype('int') # good data (1) added as a zero
    comb_qc_flag_POTM =  comb_qc_flag_POTM.copy() + np.tile((rootgrp.variables['POTM_QC'][:] != 1).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T  # good data (1) added as a zero
    comb_qc_flag_PSAL =  comb_qc_flag_PSAL.copy() + np.tile((rootgrp.variables['PSAL_QC'][:] != 1).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T  # good data (1) added as a zero



    '''





    qc_flag_mat = np.zeros((ops_dim_dict['N_OBS'],ops_dim_dict['N_LEVELS'],7), dtype = 'int')
    comb_qc_flag = np.zeros((ops_dim_dict['N_OBS'],ops_dim_dict['N_LEVELS']), dtype = 'int')

    tmp_depth_qc = (rootgrp.variables['DEPTH_QC'][:] != 1).astype('int')  # good data (1) added as a zero
    comb_qc_flag =  comb_qc_flag + tmp_depth_qc
    qc_flag_mat[:,:,0] = tmp_depth_qc


    #comb_qc_flag =  comb_qc_flag + np.tile((rootgrp.variables['POSITION_QC'][:] != 1).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T # good data (1) added as a zero
    #comb_qc_flag =  comb_qc_flag + np.tile((rootgrp.variables['OBSERVATION_QC'][:] != 0).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T # good data (0) added as a zero
    

    tmp_pos_qc =  np.tile((rootgrp.variables['POSITION_QC'][:] != 1).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T # good data (1) added as a zero
    comb_qc_flag =  comb_qc_flag + tmp_pos_qc
    qc_flag_mat[:,:,1] = tmp_pos_qc

    
    
    
    ##OPS work, suggest should  be !=1... but !=0 seems better.
    ## though Toby said only just POTM and PSAL qc flags??
    #comb_qc_flag =  comb_qc_flag + np.tile((rootgrp.variables['OBSERVATION_QC'][:] != 0).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T # good data (0) added as a zero
    #comb_qc_flag =  comb_qc_flag + np.tile((rootgrp.variables['OBSERVATION_QC'][:] != 1).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T # good data (0) added as a zero

    tmp_obs_qc =  np.tile((rootgrp.variables['OBSERVATION_QC'][:] != 0).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T # good data (0) added as a zero
    comb_qc_flag =  comb_qc_flag + tmp_obs_qc
    qc_flag_mat[:,:,2] = tmp_obs_qc

    tmp_obs_Tlev_qc = (rootgrp.variables['POTM_LEVEL_QC'][:] != 1).astype('int') # good data (1) added as a zero
    tmp_obs_Slev_qc = (rootgrp.variables['PSAL_LEVEL_QC'][:] != 1).astype('int') # good data (1) added as a zero
    tmp_obs_T_qc = np.tile((rootgrp.variables['POTM_QC'][:] != 1).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T  # good data (1) added as a zero
    tmp_obs_S_qc = np.tile((rootgrp.variables['PSAL_QC'][:] != 1).astype('int'),(ops_dim_dict['N_LEVELS'],1)).T  # good data (1) added as a zero



    comb_qc_flag_POTM = comb_qc_flag.copy() + tmp_obs_Tlev_qc
    comb_qc_flag_PSAL = comb_qc_flag.copy() + tmp_obs_Slev_qc
    comb_qc_flag_POTM =  comb_qc_flag_POTM.copy() + tmp_obs_T_qc
    comb_qc_flag_PSAL =  comb_qc_flag_PSAL.copy() + tmp_obs_S_qc


    qc_flag_mat[:,:,3] = tmp_obs_Tlev_qc
    qc_flag_mat[:,:,4] = tmp_obs_T_qc
    
    qc_flag_mat[:,:,5] = tmp_obs_Slev_qc
    qc_flag_mat[:,:,6] = tmp_obs_S_qc


    qc_flag_mat_POTM = qc_flag_mat[:,:,[0,1,2,3,4]]
    qc_flag_mat_PSAL = qc_flag_mat[:,:,[0,1,2,5,6]]
    comb_qc_flag_POTM_2 = qc_flag_mat_POTM.sum(axis = 2)
    comb_qc_flag_PSAL_2 = qc_flag_mat_PSAL.sum(axis = 2)

    qc_flag_mat_POTM_good = (qc_flag_mat_POTM == 0).all(axis = 2)
    qc_flag_mat_POTM_good_2d = qc_flag_mat_POTM_good.any(axis = 1)
    qc_flag_mat_PSAL_good = (qc_flag_mat_PSAL == 0).all(axis = 2)
    qc_flag_mat_PSAL_good_2d = qc_flag_mat_PSAL_good.any(axis = 1)
    #pdb.set_trace()




    POTM_Obs_ind = (rootgrp.variables['POTM_OBS'][:]<1000).any(axis = 1)
    PSAL_Obs_ind = (rootgrp.variables['PSAL_OBS'][:]<1000).any(axis = 1)

    print('POTM_Obs_ind.sum(): ',POTM_Obs_ind.sum())
    print('PSAL_Obs_ind.sum(): ',PSAL_Obs_ind.sum())


    comb_qc_flag_POTM = (qc_flag_mat_POTM[:,:,-1])
    comb_qc_flag_PSAL = (qc_flag_mat_PSAL[:,:,-1])






    #comb_qc_flag_POTM_2d = (comb_qc_flag_POTM==0).any(axis = 1)
    #comb_qc_flag_PSAL_2d = (comb_qc_flag_PSAL==0).any(axis = 1)

    #pdb.set_trace()
    # Need to read about nemovar 'NEMOVAR flag conventions'
    #comb_qc_flag = np.zeros((ops_dim_dict['N_OBS']), dtype = 'int')
    
    #pdb.set_trace()
    # find obs with correct station types.
    # obs  station types.
    stat_type = np.array(chartostring(rootgrp.variables['STATION_TYPE'][:])).astype('float')
    stat_identifier = np.array([ss.strip()  for ss in chartostring(rootgrp.variables['STATION_IDENTIFIER'][:])])

    #print('\n\n\nTS_profile types:',np.unique(stat_type))
    #print('\n\n\n')

    any_other_profile_types = np.isin(stat_type,np.array([402., 403., 405., 741., 820., 831.])) == False
    if any_other_profile_types.all():
        print('\n\n\nNew TS_profile types:',np.unique(stat_type[any_other_profile_types]))
        print('\n\n\n')

    if (stat_type_lst is not None):
        if stat_type_lst_exc:
            stat_type_ind = np.isin(stat_type,stat_type_lst)
        else:
            stat_type_ind = np.isin(stat_type,stat_type_lst) == False

    #pdb.set_trace()

    # find obs within domain
 

    if TnotS:
        loc_ind = (rootgrp.variables['POTM_IOBSI'][:]>=0) & (rootgrp.variables['POTM_IOBSI'][:]<nlon) & (rootgrp.variables['POTM_IOBSJ'][:]>=0) & (rootgrp.variables['POTM_IOBSJ'][:]<nlat)
    else:
        loc_ind = (rootgrp.variables['PSAL_IOBSI'][:]>=0) & (rootgrp.variables['PSAL_IOBSI'][:]<nlon) & (rootgrp.variables['PSAL_IOBSJ'][:]>=0) & (rootgrp.variables['PSAL_IOBSJ'][:]<nlat)
    


    if (rootgrp.variables['POTM_IOBSI'][:] == -99999).all():
        print('need to add lon lat inds')   
        #pdb.set_trace()
        if cur_xlim is None:
    
            loc_ind = (((rootgrp.variables['PSAL_IOBSI'][:]).copy()*0)+1).astype('bool')
        else:
            loc_ind = ((rootgrp.variables['LONGITUDE'][:]>=cur_xlim[0]) &
                       (rootgrp.variables['LONGITUDE'][:]<=cur_xlim[1]) &
                       (rootgrp.variables['LATITUDE'][:]>=cur_ylim[0]) &
                       (rootgrp.variables['LATITUDE'][:]<=cur_ylim[1]))

               #pdb.set_trace()

        '''



         sel_jj,sel_ii,__ = ind_from_lon_lat('Dataset 1',configd,xypos_dict, lon_d,lat_d, thd,rot_dict,loni,latj)


        '''


    n_levels = ops_dim_dict['N_LEVELS']
    if (stat_type_lst is not None):
        #if len(stat_type_lst)>0:
        loc_ind =  stat_type_ind & loc_ind
    try:
        #if excl_qc is true, don't do QC check, so accept all obs
        if excl_qc:
            loc_ind = np.tile(loc_ind,(n_levels,1)).T
            comb_ind = loc_ind
            comb_ind_T = loc_ind
            comb_ind_S = loc_ind

            print('excl_qc', excl_qc)
            print('comb_ind.shape:', comb_ind.shape)
            print('comb_ind_T.shape:', comb_ind_T.shape)
            print('comb_ind_S.shape:', comb_ind_S.shape)


        #if excl_qc is False, do QC check, and don't load obs that fail QC test
        else:
            loc_ind = np.tile(loc_ind,(n_levels,1)).T
            comb_ind = loc_ind
            comb_ind_T = (comb_qc_flag_POTM==0)  & loc_ind
            comb_ind_S = (comb_qc_flag_PSAL==0)  & loc_ind
            #comb_ind_T = ((comb_qc_flag_POTM==0).T  & loc_ind).T
            #comb_ind_S = ((comb_qc_flag_PSAL==0).T  & loc_ind).T

            print('excl_qc', excl_qc)
            print('comb_ind.shape:', comb_ind.shape)
            print('comb_ind_T.shape:', comb_ind_T.shape)
            print('comb_ind_S.shape:', comb_ind_S.shape)
    except:
        print('load_ops_prof_TS failed in excl_qc check')
        pdb.set_trace()
    #pdb.set_trace()
        
    if TnotS:
        comb_ind = comb_ind_T
    else:
        comb_ind = comb_ind_S
        #pdb.set_trace()
    print('POTM_Obs_ind[comb_ind_T.any(axis = 1)].sum(): ',POTM_Obs_ind[comb_ind_T.any(axis = 1)].sum())
    print('PSAL_Obs_ind[comb_ind_S.any(axis = 1)].sum(): ',PSAL_Obs_ind[comb_ind_S.any(axis = 1)].sum())
    #pdb.set_trace()

    #ops_output_var_3d_mat = ['DEPTH', 'OBSERVATION_QC','POTM_QC','PSAL_QC','POTM_OBS', 'POTM_Hx', 'PSAL_OBS', 'PSAL_Hx',]
    ops_output_var_3d_mat = ['DEPTH', 'OBSERVATION_QC']
    ops_output_var_3d_T_mat =['POTM_QC','POTM_OBS', 'POTM_Hx']
    ops_output_var_3d_S_mat =['PSAL_QC','PSAL_OBS', 'PSAL_Hx',]
    #ops_output_ind_3d_mat = ['POTM_IOBSK','PSAL_IOBSK']
    ops_output_ind_3d_T_mat = ['POTM_IOBSK']
    ops_output_ind_3d_S_mat = ['PSAL_IOBSK']
    ops_output_var_2d_mat = ['LONGITUDE', 'LATITUDE',  'JULD','POSITION_QC','JULD_QC']
    #ops_output_ind_2d_mat = ['POTM_IOBSI', 'POTM_IOBSJ','PSAL_IOBSI', 'PSAL_IOBSJ']
    ops_output_ind_2d_mat = ['DEPTH_QC']
    ops_output_ind_2d_T_mat = ['POTM_IOBSI', 'POTM_IOBSJ']
    ops_output_ind_2d_S_mat = ['PSAL_IOBSI', 'PSAL_IOBSJ']
    ops_output_dict = {}
   # for ss in ops_output_var_mat: ss, rootgrp.variables[ss][comb_ind].shape
    
    #pdb.set_trace()
    '''
    
    ('DEPTH', (8, 556))
    ('OBSERVATION_QC', (8,))
    ('LONGITUDE', (9,))
    ('LATITUDE', (9,))
    ('JULD', (9,))
    ('POSITION_QC', (9,))
    ('JULD_QC', (9,))
    ('DEPTH_QC', (9, 556))
    ('POTM_QC', (8,))
    ('POTM_OBS', (8, 556))
    ('POTM_Hx', (8, 556))
    ('POTM_IOBSK', (8, 556))
    ('POTM_IOBSI', (9,))
    ('POTM_IOBSJ', (9,))
    ('JULD_datetime', (8,))
    ('STATION_TYPE', (9,))
    ('STATION_IDENTIFIER', (8,))

    
    '''




    #pdb.set_trace()
    '''
    for ss in ops_output_var_3d_mat:   ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],rootgrp.variables[ss]._Fillvalue )[comb_ind.T]
    for ss in ops_output_var_2d_mat:   ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],rootgrp.variables[ss]._Fillvalue )[comb_ind.T]
    for ss in ops_output_ind_2d_mat:   ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],-99999 )[comb_ind.T]
    
    if TnotS:
        for ss in ops_output_var_3d_T_mat:   ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],rootgrp.variables[ss]._Fillvalue )[comb_ind_T.T]
        for ss in ops_output_ind_3d_T_mat: ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],-99999,)[comb_ind_T.T]
        for ss in ops_output_ind_2d_T_mat: ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],-99999,)[comb_ind_T.T]
    else:
        for ss in ops_output_var_3d_S_mat:   ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],rootgrp.variables[ss]._Fillvalue )[comb_ind_S.T]
        for ss in ops_output_ind_3d_S_mat: ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],-99999,)[comb_ind_S.T]
        for ss in ops_output_ind_2d_S_mat: ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],-99999,)[comb_ind_S.T]
    '''
    try:
        for ss in ops_output_var_3d_mat:   ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],rootgrp.variables[ss]._Fillvalue )[comb_ind.any(axis = 1)]
        for ss in ops_output_var_2d_mat:   ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],rootgrp.variables[ss]._Fillvalue )[comb_ind.any(axis = 1)]
        for ss in ops_output_ind_2d_mat:   ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],-99999 )[comb_ind.any(axis = 1)]

        if TnotS:
            #pdb.set_trace()
            for ss in ops_output_var_3d_T_mat:   ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],rootgrp.variables[ss]._Fillvalue )[comb_ind_T.any(axis = 1)]
            for ss in ops_output_ind_3d_T_mat: ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],-99999,)[comb_ind_T.any(axis = 1)]
            for ss in ops_output_ind_2d_T_mat: ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],-99999,)[comb_ind_T.any(axis = 1)]
        else:
            for ss in ops_output_var_3d_S_mat:   ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],rootgrp.variables[ss]._Fillvalue )[comb_ind_S.any(axis = 1)]
            for ss in ops_output_ind_3d_S_mat: ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],-99999,)[comb_ind_S.any(axis = 1)]
            for ss in ops_output_ind_2d_S_mat: ops_output_dict[ss] = np.ma.masked_equal(rootgrp.variables[ss],-99999,)[comb_ind_S.any(axis = 1)]
    except:
        pdb.set_trace()
    #'pdb.set_trace()
    # need to mask['POTM_IOBSI', 'POTM_IOBSJ','PSAL_IOBSI', 'PSAL_IOBSJ']

    JULD_REFERENCE = datetime.strptime(str(chartostring(rootgrp.variables['JULD_REFERENCE'][:])),'%Y%m%d%H%M%S')
    #pdb.set_trace()

    ops_output_dict['JULD_datetime'] = np.array([JULD_REFERENCE + timedelta(ss) for ss in rootgrp.variables['JULD'][:][comb_ind.any(axis = 1)].ravel()])

    #ops_output_dict['STATION_TYPE'] = stat_type[comb_ind.any(axis = 0)]
    ops_output_dict['STATION_TYPE'] = stat_type[comb_ind.any(axis = 1)]
    '''
    #old slower method
    STATION_IDENTIFIER = []
    for ss, tmperr in zip(rootgrp.variables['STATION_IDENTIFIER'],comb_ind):
        if tmperr:STATION_IDENTIFIER.append(str(chartostring(ss)))
    ops_output_dict['STATION_IDENTIFIER'] = np.array(STATION_IDENTIFIER)
    '''
    ops_output_dict['STATION_IDENTIFIER'] = np.array([str(ss) for ss in chartostring(rootgrp.variables['STATION_IDENTIFIER'][comb_ind.any(axis = 1),:])])


    #for ss in ops_output_dict.keys(): ss, ops_output_dict[ss].shape

    #for ss in ops_output_dict.keys(): ops_output_dict[ss] = ops_output_dict[ss].ravel()
    #pdb.set_trace()


    rootgrp.close()

    #pdb.set_trace()
    #  for ss in ops_output_dict.keys(): ss, ops_output_dict[ss].shape

    '''
    outputvar_ravel = ['LONGITUDE','LATITUDE','JULD','POSITION_QC','JULD_QC','POTM_IOBSI','POTM_IOBSJ','PSAL_IOBSI','PSAL_IOBSJ','STATION_TYPE']
    outputvar_ravel_T = ['LONGITUDE','LATITUDE','JULD','POSITION_QC','JULD_QC','POTM_IOBSI','POTM_IOBSJ','STATION_TYPE']
    outputvar_ravel_S = ['LONGITUDE','LATITUDE','JULD','POSITION_QC','JULD_QC','PSAL_IOBSI','PSAL_IOBSJ','STATION_TYPE']

    if TnotS:
        outputvar_ravel = outputvar_ravel_T
    else:
        outputvar_ravel = outputvar_ravel_S

    for ss in outputvar_ravel: ops_output_dict[ss] = ops_output_dict[ss].ravel()
    ops_output_dict['DEPTH_QC'] = ops_output_dict['DEPTH_QC'][0,:,:]

    '''


    if TnotS:
        ops_output_dict['OBS'] = ops_output_dict['POTM_OBS'] 
        ops_output_dict['MOD_HX'] = ops_output_dict['POTM_Hx'] 

    else:
            
        ops_output_dict['OBS'] = ops_output_dict['PSAL_OBS'] 
        ops_output_dict['MOD_HX'] = ops_output_dict['PSAL_Hx']

    #pdb.set_trace()


    # only pass on points that have T/S values
    if TnotS:
        for ss in ops_output_dict.keys():ops_output_dict[ss] = ops_output_dict[ss][POTM_Obs_ind[comb_ind_T.any(axis = 1)]]
    else:
        #pdb.set_trace()
        for ss in ops_output_dict.keys():ops_output_dict[ss] = ops_output_dict[ss][PSAL_Obs_ind[comb_ind_S.any(axis = 1)]]
    #pdb.set_trace()



    required_output_vars = ['LONGITUDE','LATITUDE','OBS','MOD_HX','DEPTH','STATION_IDENTIFIER','STATION_TYPE','JULD_datetime','DEPTH']


    # Only Keep useful variables in obs output dictionary
    out_ops_output_dict = {}
    for ss in required_output_vars: out_ops_output_dict[ss] = ops_output_dict[ss].copy()
    del(ops_output_dict)
    ops_output_dict = out_ops_output_dict

    return ops_output_dict


def obs_reset_sel(Dataset_lst, Fill = True): #,reset_datstr = None):
    """
    Create empty dictionaries describing the currently selected observation, one entry per dataset.

    Parameters
    ----------
    Dataset_lst : list of str
        Dataset names.
    Fill : bool
        Not used.

    Returns
    -------
    tuple of dict
        obs_z_sel, obs_obs_sel, obs_mod_sel, obs_lon_sel, obs_lat_sel (masked arrays),
        obs_stat_id_sel (''), obs_stat_type_sel (None), obs_stat_time_sel ('') and
        obs_load_sel (False), each keyed by dataset name.

    Example
    -------
    >>> (obs_z_sel, obs_obs_sel, obs_mod_sel, obs_lon_sel, obs_lat_sel, obs_stat_id_sel,
    ...  obs_stat_type_sel, obs_stat_time_sel, obs_load_sel) = obs_reset_sel(Dataset_lst)
    """


    obs_z_sel,obs_obs_sel,obs_mod_sel,obs_lon_sel,obs_lat_sel = {},{},{},{},{}
    obs_stat_id_sel,obs_stat_type_sel,obs_stat_time_sel,obs_load_sel = {},{},{},{}

    for tmp_datstr in Dataset_lst:
        #if reset_datstr is not None:
        #    if tmp_datstr != reset_datstr: continue
        obs_z_sel[tmp_datstr] = np.ma.zeros((1))*np.ma.masked
        obs_obs_sel[tmp_datstr] = np.ma.zeros((1))*np.ma.masked
        obs_mod_sel[tmp_datstr] = np.ma.zeros((1))*np.ma.masked
        obs_lon_sel[tmp_datstr] = np.ma.zeros((1))*np.ma.masked
        obs_lat_sel[tmp_datstr] = np.ma.zeros((1))*np.ma.masked

        obs_stat_id_sel[tmp_datstr] = ''
        obs_stat_type_sel[tmp_datstr] = None
        obs_stat_time_sel[tmp_datstr] = ''
    
        obs_load_sel[tmp_datstr] = False
    
    return obs_z_sel,obs_obs_sel,obs_mod_sel,obs_lon_sel,obs_lat_sel,obs_stat_id_sel,obs_stat_type_sel,obs_stat_time_sel,obs_load_sel


def obs_load_selected_point(secdataset_proc, Dataset_lst, Obs_var_lst_sub, Obs_dat_dict, obs_lon, obs_lat):
    """
    Find the observation nearest to a clicked location, for each dataset.

    For each observation variable and dataset, picks the observation closest to
    (obs_lon, obs_lat), then keeps the closest variable per dataset, returning its
    depth, observed and model values, position, station id, type and time.

    Parameters
    ----------
    secdataset_proc : str
        Name of the secondary dataset being processed.
    Dataset_lst : list of str
        Dataset names.
    Obs_var_lst_sub : list of str
        Observation variables to search (from Obs_reload_obs).
    Obs_dat_dict : dict
        Loaded observations (from Obs_reload_obs).
    obs_lon, obs_lat : float
        Location of the click.

    Returns
    -------
    tuple of dict
        obs_z_sel, obs_obs_sel, obs_mod_sel, obs_lon_sel, obs_lat_sel, obs_stat_id_sel,
        obs_stat_type_sel, obs_stat_time_sel, obs_load_sel, keyed by dataset name
        (same layout as obs_reset_sel).

    Example
    -------
    >>> (obs_z_sel, obs_obs_sel, obs_mod_sel, obs_lon_sel, obs_lat_sel, obs_stat_id_sel,
    ...  obs_stat_type_sel, obs_stat_time_sel, obs_load_sel) = obs_load_selected_point(
    ...     secdataset_proc, Dataset_lst, Obs_var_lst_sub, Obs_dat_dict, obs_lon, obs_lat)
    """
     
    (tmpobs_z_sel,tmpobs_obs_sel,tmpobs_mod_sel,tmpobs_lon_sel,tmpobs_lat_sel,
        tmpobs_stat_id_sel,tmpobs_stat_type_sel,tmpobs_stat_time_sel,tmpobs_load_sel) = obs_reset_sel(Dataset_lst, Fill = False)

    
    (obs_z_sel,obs_obs_sel,obs_mod_sel,obs_lon_sel,obs_lat_sel,
        obs_stat_id_sel,obs_stat_type_sel,obs_stat_time_sel,obs_load_sel) = obs_reset_sel(Dataset_lst, Fill = False)

#, 

    tmpobs_dist_sel = {}

    # cycle through available Obs types
    for ob_var in Obs_var_lst_sub:
        tmpobs_z_sel[ob_var] = {}
        tmpobs_obs_sel[ob_var] = {}
        tmpobs_mod_sel[ob_var] = {}
        tmpobs_lon_sel[ob_var] = {}
        tmpobs_lat_sel[ob_var] = {}
        tmpobs_dist_sel[ob_var] = {}

        tmpobs_stat_id_sel[ob_var] = {}
        tmpobs_stat_type_sel[ob_var] = {}
        tmpobs_stat_time_sel[ob_var] = {}
        # and data sets.

        for tmp_datstr in Dataset_lst:


            if Obs_dat_dict[tmp_datstr][ob_var]['loaded']:
                # extract Obs: lon, lat, z OBS, mod,, stations info 

                tmpobsx = Obs_dat_dict[tmp_datstr][ob_var]['LONGITUDE']
                tmpobsy = Obs_dat_dict[tmp_datstr][ob_var][ 'LATITUDE']
                tmpobs_obs = Obs_dat_dict[tmp_datstr][ob_var]['OBS'][:] 
                tmpobs_mod = Obs_dat_dict[tmp_datstr][ob_var]['MOD_HX'][:] 
                tmpobs_z = Obs_dat_dict[tmp_datstr][ob_var]['DEPTH'][:] 
                tmpobs_stat_id = Obs_dat_dict[tmp_datstr][ob_var]['STATION_IDENTIFIER'][:] 
                tmpobs_stat_type = Obs_dat_dict[tmp_datstr][ob_var]['STATION_TYPE'][:] 
                tmpobs_stat_time = Obs_dat_dict[tmp_datstr][ob_var]['JULD_datetime'][:] 
                tmpobs_z = Obs_dat_dict[tmp_datstr][ob_var]['DEPTH'][:] 

                if len(tmpobsx) == 0: continue

                # if Obs data is 2d data, reshape to match 3d profile data. 
                if len(tmpobs_obs.shape) == 1:
                    tmpobs_obs = tmpobs_obs.reshape(-1,1)
                    tmpobs_mod = tmpobs_mod.reshape(-1,1)
                    tmpobs_z = tmpobs_z.reshape(-1,1)
                # find distance from selected point to all obs in this Obs type    
                tmp_obs_dist = np.sqrt((tmpobsx - obs_lon)**2 +(tmpobsy - obs_lat)**2)
            
                # find the minimum value and index
                tmp_obs_obs_dist = tmp_obs_dist.min()
                tmp_obs_obs_ind = tmp_obs_dist.argmin()

                #record the profile and distance for that Obs
                tmpobs_z_sel[ob_var][tmp_datstr] = tmpobs_z[tmp_obs_obs_ind]
                tmpobs_obs_sel[ob_var][tmp_datstr] = tmpobs_obs[tmp_obs_obs_ind]
                tmpobs_mod_sel[ob_var][tmp_datstr] = tmpobs_mod[tmp_obs_obs_ind]
                tmpobs_lon_sel[ob_var][tmp_datstr] = tmpobsx[tmp_obs_obs_ind]
                tmpobs_lat_sel[ob_var][tmp_datstr] = tmpobsy[tmp_obs_obs_ind]
                #pdb.set_trace()
                tmpobs_stat_id_sel[ob_var][tmp_datstr] = tmpobs_stat_id[tmp_obs_obs_ind].strip()
                tmpobs_stat_type_sel[ob_var][tmp_datstr] = tmpobs_stat_type[tmp_obs_obs_ind]
                tmpobs_stat_time_sel[ob_var][tmp_datstr] = tmpobs_stat_time[tmp_obs_obs_ind]

                tmpobs_dist_sel[ob_var][tmp_datstr] = tmp_obs_obs_dist
            #if Obs_dat_dict[secdataset_proc][ob_var]['loaded']:
            #pdb.set_trace()
            # put all distances into one array

    
    for tmp_datstr in Dataset_lst: 

        obs_dist_sel_cf_lst = []
        for ob_var in Obs_var_lst_sub:
            if Obs_dat_dict[tmp_datstr][ob_var]['loaded']:
                if len(Obs_dat_dict[tmp_datstr][ob_var]['LONGITUDE'])>0:
                    obs_dist_sel_cf_lst.append(tmpobs_dist_sel[ob_var][tmp_datstr])
                else:
                    obs_dist_sel_cf_lst.append(np.ma.masked)
            else:
                obs_dist_sel_cf_lst.append(np.ma.masked)

        obs_dist_sel_cf_mat = np.ma.array(obs_dist_sel_cf_lst)
        '''
        if tmp_datstr in tmpobs_dist_sel[ob_var].keys():
            #continue
            #pdb.set_trace()  
            #try:
            obs_dist_sel_cf_mat = np.ma.array([tmpobs_dist_sel[ob_var][tmp_datstr] for ob_var in Obs_var_lst_sub])
            #except:
            #    pdb.set_trace()
        '''
        '''
        obs_dist_sel_cf_lst = []
        for ob_var in Obs_var_lst_sub:
            if Obs_dat_dict[secdataset_proc][ob_var]['loaded']:
                obs_dist_sel_cf_lst.append(tmpobs_dist_sel[ob_var][secdataset_proc])
            else:
                obs_dist_sel_cf_lst.append(np.ma.masked)
        obs_dist_sel_cf_mat = np.ma.array(obs_dist_sel_cf_lst)
        '''

        #obs_dist_sel_cf_dict = {}
        #for tmp_datstr in Dataset_lst:obs_dist_sel_cf_dict[tmp_datstr] = np.array([tmpobs_dist_sel[ob_var][tmp_datstr] for ob_var in Obs_var_lst_sub])

        
        #if  secdataset_proc == 'Dataset 2': pdb.set_trace()

        if ((obs_dist_sel_cf_mat).size>0):
    
            if not obs_dist_sel_cf_mat.mask.all():

                sel_Obs_var = Obs_var_lst_sub[obs_dist_sel_cf_mat.argmin()]
                
                #select obs data from Obs type closest to the selected point
                obs_z_sel[tmp_datstr] = tmpobs_z_sel[sel_Obs_var][tmp_datstr]
                obs_obs_sel[tmp_datstr] = tmpobs_obs_sel[sel_Obs_var][tmp_datstr]
                obs_mod_sel[tmp_datstr] = tmpobs_mod_sel[sel_Obs_var][tmp_datstr]
                obs_lon_sel[tmp_datstr] = tmpobs_lon_sel[sel_Obs_var][tmp_datstr]
                obs_lat_sel[tmp_datstr] = tmpobs_lat_sel[sel_Obs_var][tmp_datstr]

                obs_stat_id_sel[tmp_datstr] = tmpobs_stat_id_sel[sel_Obs_var][tmp_datstr]
                obs_stat_type_sel[tmp_datstr] = tmpobs_stat_type_sel[sel_Obs_var][tmp_datstr]
                obs_stat_time_sel[tmp_datstr] = tmpobs_stat_time_sel[sel_Obs_var][tmp_datstr]

                obs_load_sel[tmp_datstr] = True


    del(tmpobs_z_sel)
    del(tmpobs_obs_sel)
    del(tmpobs_mod_sel)
    del(tmpobs_lon_sel)
    del(tmpobs_lat_sel)
    del(tmpobs_dist_sel)

    del(tmpobs_stat_id_sel)
    del(tmpobs_stat_type_sel)
    del(tmpobs_stat_time_sel)



    return obs_z_sel,obs_obs_sel,obs_mod_sel,obs_lon_sel,obs_lat_sel,obs_stat_id_sel,obs_stat_type_sel,obs_stat_time_sel,obs_load_sel



__all__ = ['Obs_set_empty_dict', 'Obs_setup_Obs_vis_d', 'Obs_setup_Obs_JULD_datetime_dict', 'obs_get_Obs_Type_load_lst', 'Obs_load_init_files_dict', 'Obs_reload_obs', 'load_ops_2D_xarray', 'load_ops_prof_TS', 'obs_reset_sel', 'obs_load_selected_point']
