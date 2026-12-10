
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


def calc_ens_stat_3d(ns_slice_dat, ew_slice_dat,hov_dat,ns_slice_dict,ew_slice_dict,hov_dat_dict,ts_dat_dict, Ens_stat,Dataset_lst):

    #pdb.set_trace()
    if Ens_stat is None:
        ens_ns_slice_dat, ens_ew_slice_dat,ens_hov_dat = ns_slice_dat, ew_slice_dat,hov_dat
    elif Ens_stat == 'EnsMean':
        ens_ns_slice_dat = np.ma.array([ns_slice_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).mean(axis = 0)
        ens_ew_slice_dat = np.ma.array([ew_slice_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).mean(axis = 0)
        ens_hov_dat = np.ma.array([hov_dat_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).mean(axis = 0)
    elif Ens_stat == 'EnsVar':
        ens_ns_slice_dat = np.ma.array([ns_slice_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).var(axis = 0)
        ens_ew_slice_dat = np.ma.array([ew_slice_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).var(axis = 0)
        ens_hov_dat = np.ma.array([hov_dat_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).var(axis = 0)
    elif Ens_stat == 'EnsStd':
        ens_ns_slice_dat = np.ma.array([ns_slice_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).std(axis = 0)
        ens_ew_slice_dat = np.ma.array([ew_slice_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).std(axis = 0)
        ens_hov_dat = np.ma.array([hov_dat_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).std(axis = 0)
    elif Ens_stat == 'EnsCnt':
        ens_ns_slice_dat = (np.ma.array([ns_slice_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).mask==False).sum(axis = 0)
        ens_ew_slice_dat = (np.ma.array([ew_slice_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).mask==False).sum(axis = 0)
        ens_hov_dat = (np.ma.array([hov_dat_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).mask==False).sum(axis = 0)
    else:
        pdb.set_trace()


    ts_dat_dat = np.ma.array([ts_dat_dict[tmpdatstr] for tmpdatstr in Dataset_lst ])

    ens_ts_dat = np.ma.array((ts_dat_dat.mean(axis = 0)-2*ts_dat_dat.std(axis = 0),
                                    ts_dat_dat.mean(axis = 0),
                                    ts_dat_dat.mean(axis = 0)+2*ts_dat_dat.std(axis = 0)))
    
    return  ens_ns_slice_dat, ens_ew_slice_dat,ens_hov_dat, ens_ts_dat


def calc_ens_stat_2d(ns_slice_dict,ew_slice_dict,ts_dat_dict, Ens_stat,Dataset_lst):



    ens_ns_slice_dat = np.ma.array([ns_slice_dict[tmpdatstr] for tmpdatstr in Dataset_lst ])
    ens_ew_slice_dat = np.ma.array([ew_slice_dict[tmpdatstr] for tmpdatstr in Dataset_lst ])
    ts_dat_dat = np.ma.array([ts_dat_dict[tmpdatstr] for tmpdatstr in Dataset_lst ])


    ens_ns_slice_dat = np.ma.array((ens_ns_slice_dat.mean(axis = 0)-2*ens_ns_slice_dat.std(axis = 0),
                                    ens_ns_slice_dat.mean(axis = 0),
                                    ens_ns_slice_dat.mean(axis = 0)+2*ens_ns_slice_dat.std(axis = 0)))
    
    ens_ew_slice_dat = np.ma.array((ens_ew_slice_dat.mean(axis = 0)-2*ens_ew_slice_dat.std(axis = 0),
                                    ens_ew_slice_dat.mean(axis = 0),
                                    ens_ew_slice_dat.mean(axis = 0)+2*ens_ew_slice_dat.std(axis = 0)))
    
    ens_ts_dat = np.ma.array((ts_dat_dat.mean(axis = 0)-2*ts_dat_dat.std(axis = 0),
                                    ts_dat_dat.mean(axis = 0),
                                    ts_dat_dat.mean(axis = 0)+2*ts_dat_dat.std(axis = 0)))
    
        
    return  ens_ns_slice_dat, ens_ew_slice_dat, ens_ts_dat


def calc_ens_stat_map(map_dat_dict, Ens_stat,Dataset_lst):

    if Ens_stat == 'EnsMean':
        map_dat = np.ma.array([map_dat_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).mean(axis = 0)
    elif Ens_stat == 'EnsVar':
        map_dat = np.ma.array([map_dat_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).var(axis = 0)
    elif Ens_stat == 'EnsStd':
        map_dat = np.ma.array([map_dat_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).std(axis = 0)
    elif Ens_stat == 'EnsCnt':
        map_dat = (np.ma.array([map_dat_dict[tmpdatstr] for tmpdatstr in Dataset_lst ]).mask==False).sum(axis = 0)

    return map_dat



__all__ = ['calc_ens_stat_3d', 'calc_ens_stat_2d', 'calc_ens_stat_map']
