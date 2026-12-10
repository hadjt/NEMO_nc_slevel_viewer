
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
    """
    Ensemble statistic of the N-S slice, E-W slice and Hovmoller data (3D variables).

    The per-dataset arrays are stacked in the order of Dataset_lst and reduced
    along the dataset axis. The time series is always returned as
    [mean - 2*std, mean, mean + 2*std] across the datasets.

    Parameters
    ----------
    ns_slice_dat, ew_slice_dat, hov_dat : np.ma.MaskedArray
        Current (single dataset) slices and Hovmoller data; returned
        unchanged when Ens_stat is None.
    ns_slice_dict, ew_slice_dict, hov_dat_dict, ts_dat_dict : dict
        Data arrays keyed by dataset name (entries of Dataset_lst).
    Ens_stat : str or None
        None, 'EnsMean', 'EnsVar', 'EnsStd' or 'EnsCnt' (count of unmasked values).
    Dataset_lst : list of str
        Dataset names to include in the ensemble.

    Returns
    -------
    ens_ns_slice_dat, ens_ew_slice_dat, ens_hov_dat, ens_ts_dat : np.ma.MaskedArray

    Example
    -------
    >>> ns_slice_dat, ew_slice_dat, hov_dat, ens_ts_dat = calc_ens_stat_3d(
    ...     ns_slice_dat, ew_slice_dat, hov_dat, ns_slice_dict, ew_slice_dict,
    ...     hov_dat_dict, ts_dat_dict, 'EnsMean', Dataset_lst)
    """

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
    """
    Ensemble spread of the N-S slice, E-W slice and time series (2D variables).

    Each output is stacked as [mean - 2*std, mean, mean + 2*std] across the
    datasets in Dataset_lst. Ens_stat is accepted but not used.

    Parameters
    ----------
    ns_slice_dict, ew_slice_dict, ts_dat_dict : dict
        Data arrays keyed by dataset name.
    Ens_stat : str
        Ensemble statistic name (unused).
    Dataset_lst : list of str
        Dataset names to include in the ensemble.

    Returns
    -------
    ens_ns_slice_dat, ens_ew_slice_dat, ens_ts_dat : np.ma.MaskedArray
        Each with a leading axis of length 3 (lower, mean, upper).

    Example
    -------
    >>> ens_ns_slice_dat, ens_ew_slice_dat, ens_ts_dat = calc_ens_stat_2d(
    ...     ns_slice_dict, ew_slice_dict, ts_dat_dict, 'EnsMean', Dataset_lst)
    """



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
    """
    Ensemble statistic of the map data across datasets.

    Parameters
    ----------
    map_dat_dict : dict
        Map arrays keyed by dataset name.
    Ens_stat : str
        'EnsMean', 'EnsVar', 'EnsStd' or 'EnsCnt' (count of unmasked values).
        Any other value leaves the result undefined (an error is raised).
    Dataset_lst : list of str
        Dataset names to include in the ensemble.

    Returns
    -------
    map_dat : np.ma.MaskedArray

    Example
    -------
    >>> map_dat = calc_ens_stat_map(map_dat_dict, 'EnsStd', Dataset_lst)
    """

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
