
import pdb,sys,os,cftime,socket

from datetime import datetime, timedelta

from netCDF4 import Dataset,num2date,stringtochar, chartostring

import numpy as np

import xarray
import csv

import matplotlib.pyplot as plt


from matplotlib.colors import LinearSegmentedColormap, ListedColormap

import glob,argparse,textwrap,re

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
    from .NEMO_nc_slevel_viewer_lib_observations import obs_get_Obs_Type_load_lst
except ImportError:
    from NEMO_nc_slevel_viewer_lib_observations import obs_get_Obs_Type_load_lst


class _OnePerLineArgumentParser(argparse.ArgumentParser):
    """ArgumentParser whose usage line (shown with errors and -h) lists one option per line."""

    def format_usage(self):
        formatter = self._get_formatter()
        lines = []
        for action in sorted(self._actions, key=lambda a: bool(a.option_strings)):
            if action.option_strings:
                args = '' if action.nargs == 0 else ' ' + formatter._format_args(action, action.dest.upper())
                lines.append('[%s%s]' % (action.option_strings[-1], args))
            else:
                lines.append(formatter._format_args(action, action.dest))
        return 'usage: %s\n  %s\n' % (self.prog, '\n  '.join(lines))


def load_NEMO_nc_viewer_parser(nemo_slice_zlev_helptext):
    """
    Create the argparse parser for the NEMO netCDF viewer, with all its command line options.

    Parameters
    ----------
    nemo_slice_zlev_helptext : str
        Help text shown at the end of the --help output (see
        load_nemo_slice_zlev_helptext).

    Returns
    -------
    argparse.ArgumentParser
        Parser. Positional arguments are an optional config and required
        fname_lst; everything else is an optional --flag.

    Example
    -------
    >>> parser = load_NEMO_nc_viewer_parser(load_nemo_slice_zlev_helptext())
    >>> args = parser.parse_args()
    """
        
    #https://towardsdatascience.com/a-simple-guide-to-command-line-arguments-with-argparse-6824c30ab1c3
    parser = _OnePerLineArgumentParser(description='An interactive tool for plotting NEMO data',
        formatter_class=argparse.RawDescriptionHelpFormatter,  
        epilog=nemo_slice_zlev_helptext)



    parser.add_argument('config', type=str, nargs='?',
                        help='Optional configuration, e.g. AMM7, AMM15, CO9P2, ORCA025 or ORCA12. '
                        'If omitted, detect recognised full-grid dimensions; AMM15-sized grids assume CO9P2.')
    parser.add_argument('fname_lst', type=str, help='Input file list, enclose in "" if contains wild cards')



    parser.add_argument('--files', action='append', nargs='+',help = 'Files for a given dataset and grid (grids: T, U, V, W, I, Ti, WW3...). Quote wildcards. Requires: int(dataset number), [str(grid)], str(path to files); the grid can be left out if the pattern has the grid letter wildcarded, e.g. --files 2 "/path/*grid[TUVW]*". e.g. --files 1 U "/path/*U.nc". If the pattern also matches other grids (e.g. "*grid_?.nc"), U, V and W files are detected from grid_X / gridX in the file names.')
    parser.add_argument('--configs', action='append', nargs='+',help = 'Override configuration for a dataset, e.g. --configs 2 AMM7. '
                        'An explicit positional config is inherited by all datasets; otherwise each is detected separately. '
                        'Requires: int(dataset number), str(config).')
    parser.add_argument('--th', action='append', nargs='+',help = 'Thinning, subsetting and cut-out options. Requires: [int(dataset number)] str(option) value; dataset 1 settings apply to all datasets unless overridden. '
                        'Options: dxy/dx/dy (every nth point), df/f0/f1 (file step, first, last), x0/x1/y0/y1 (index range), '
                        'cutx0/cutx1/cuty0/cuty1 (cut-out of the full grid; indices stay relative to the full grid, and None is allowed for cutx1/cuty1), '
                        'pxy (max plotted pixels, e.g. 500), lon/lat (four values: min max, min max). '
                        'e.g. --th 1 dxy 5 --th 1 cutx0 3000 --th 1 cutx1 3715')
    parser.add_argument('--find_cutout', action='store_true',
                        help='Find and print full-grid cut-out indices for every dataset, then exit (may load large mesh coordinates)')
    parser.add_argument('--datlabs', action='append', nargs='+',help = 'Label for a dataset, e.g. --datlabs 1 OS46. Requires: int(dataset number), str(Dataset label)')

    parser.add_argument('--var', type=str,help = 'Variable to initialise with . Requires: str(variable)')

    parser.add_argument('--gr_1st', type=str, required=False,
                        help = 'Grid of the positional fname_lst when it is not a T grid file (e.g. WW3, U or I), e.g. --gr_1st I')

    #parser.add_argument('--preload_data', type=str, required=False) # deprecated

    parser.add_argument('--forced_dim', action='append', nargs='+', 
                        help = 'Change the dimension of a netcdf file, for given grid. Can specify a' \
                        ' particular dataset, or apply to all datasets. e.g. '
                        '--forced_dim U x x_grid_U y y_grid_U --forced_dim 1 V x x_grid_V y y_grid_V '
                        '--forced_dim 2 T x x_grid_T y y_grid_T --forced_dim Ti x x_grid_T_inner y y_grid_T_inner')
    parser.add_argument('--rename_var', action='append', nargs='+', 
                        help = 'Rename netcdf variables on load, to a common name, to allow comparison ' \
                        'of differently named variable from different files e.g  to change temperature '
                        'and temp to the more standard votemper --rename_var votemper temperature temp ')
    parser.add_argument('--define_time', action='append', nargs='+',help = 'Allow time variable to be defined (initial time: "%%Y%%m%%d%%H%%M%%S"; interval (hours): 24) for files without usable time metadata (e.g. increment files). Use: <datetime> <hours>, <dataset> <datetime> <hours>, or <dataset> <grid> <datetime> <hours>.')

    # Different Lead Times
    parser.add_argument('--input_mode', choices=['series', 'first-record', 'first-day', 'record-leads', 'first-lead', 'filename-leads'],
                        help='Interpret native NEMO inputs explicitly: series retains all records; '
                        'first-record selects record zero per file; first-day keeps the first 24 hours per file; '
                        'record-leads exposes each record position through the lead button; first-lead '
                        'opens only the lowest numeric filename lead (e.g. -36 h); filename-leads '
                        'groups one-record *YYYYMMDD_HH.LEAD.nc files by lead hours. '
                        'Without this option or --ld_lst, overlapping file times trigger a startup choice. '
                        'Batch plotting requires an explicit mode for overlapping inputs.')
    parser.add_argument('--lead_index', type=int, default=0,
                        help='Initial position in the lead-button list (default 0, not physical lead hours).')
    parser.add_argument('--filename_lead', type=int,
                        help='With --input_mode filename-leads, open only this filename lead in hours '
                        '(e.g. -12 or 36), rather than all leads.')
    parser.add_argument('--ld_lst', type=str, required=False, 
                        help = 'Lead time index numbers - str("0,1,2,3,4,5,6,7")')
    parser.add_argument('--ld_lab_lst', type=str, required=False, 
                        help = 'Lead time labels - str("-36,-12,012,036,060,084,108,132")')
    parser.add_argument('--ld_nctvar', type=str, required=False,default = 'time_counter', 
                        help = 'Lead time netcdf variable time name - str(time_counter)')

    parser.add_argument('--EOS', action='append', nargs='+', 
                        help = 'Change EOS between EOS80 (E) and TEOS10 (T) for a ' \
                        'particular dataset - e.g.  --EOS 1 E2T  or --EOS 2 T2E ')
    parser.add_argument('--resample_freq', type=str, required=False, 
                        help = 'Resample (temporal mean) dataset for a given ' \
                        'period. Required: str(resample period), where resample ' \
                        'period is a number and a letter '
                        '(M, Y, D, Q for Month, year, decade (day??), quarter), e.g. 1d, 1m.')

    parser.add_argument('--trim_extra_files', type=str, required=False,
                        help = 'True/False. Trim dataset file lists to the same length if counts differ. default False')
    parser.add_argument('--trim_files', type=str, required=False,
                        help = 'True/False. Apply the file range and thinning selected with --th. default True')

    #parser.add_argument('--allow_diff_time', type=str, required=False)
    parser.add_argument('--do_match_time', type=str, required=False,
                        help = 'True/False. Match datasets by time. default True')
    parser.add_argument('--do_addtimedim', type=str, required=False,
                        help = 'True/False. Add a time dimension to data that lacks one. default False')

    parser.add_argument('--xarr_load_meth', type=str, required=False, default='nested', choices=['nested','by_coords'],
        help = "How xarray combines the input files. "
        "'nested' (default): FAST. Files are joined in sorted filename order along the time dimension, without checking coordinates; "
        "files must sort chronologically (gaps from missing files are kept as jumps in time). "
        "'by_coords': SLOW but robust. Files are ordered and checked using their coordinate values; use if 'nested' gives wrong or odd results. "
        "Only affects loading a single lead time (not lead time, WW3 or increment loading).")
    parser.add_argument('--WW3_weights', type=str, required=False, help = 'netCDF file mapping WW3 sea points onto the NEMO grid (NWS_WW3_nn_ind, AMM15_mask). Must match the number of sea points in the WW3 files. default: the reference file for the AMM15 or CO9P2 config (see create_WW3_nn_weights to make one)')
    parser.add_argument('--do_all_WW3', type=str, required=False, help = 'True/False. Include all WW3 variables rather than the standard subset. default False')

    parser.add_argument('--use_xarray_gdept', type=str, required=False, help = 'True/False. Use xarray for the gdept depth array. default False')

    parser.add_argument('--tide_harm', action='append', nargs='+',help = 'Load tidal harmonic data, where variables have an extra constituent dimension; '
                        'a "Tide: <const>" button changes the constituent. '
                        'Use --tide_harm True for defaults, or --tide_harm dim NAME to name the dimension.')

    #### Display Options
    #####################
    # plotting limits: xlim, ylim, clim, max depth 
    parser.add_argument('--xlim', type=float, required=False, nargs = 2,help = 'Display Options: xlim. Requires: flt(xlim min) flt(xlim max)')
    parser.add_argument('--ylim', type=float, required=False, nargs = 2,help = 'Display Options: ylim. Requires: flt(ylim min) flt(ylim max)')
    parser.add_argument('--clim', type=float, required=False, nargs = '+',help = 'Display Options: clim. Requires: flt(clim min) flt(clim max) or 2 values for each axis')
    parser.add_argument('--zlim_max', type=int, required=False,help = 'Display Options: zlim_max - to set the maximum depth. Requires: flt(zlim_max)')
    parser.add_argument('--vis_curr', type=int, required=False,default = -1,help = 'Display Options: vis_curr - 1 to visualise currents. Requires: int(vis_curr)')

    parser.add_argument('--clim_sym', type=str, required=False, help = 'True/False. Symmetrical colour limits. default False')
    parser.add_argument('--clim_pair', type=str, required=False, help = 'True/False. Same colour limits between datasets. default True')
    parser.add_argument('--use_cmocean', type=str, required=False, help = 'True/False. Use cmocean colormaps. default False')

    # Display hov_time data, contours, and gradients
    parser.add_argument('--hov_time', type=str, required=False, 
                        help = 'Initially show hov_time? default False. Requires: bool(hov_time)')
    parser.add_argument('--do_cont', type=str, required=False, 
                        help = 'Initially show contours? default False. Requires: bool(do_cont)')
    parser.add_argument('--do_grad', type=int, required=False, default = 0,
                        help = 'Initial spatial gradients: 0 off, 1 horizontal, 2 vertical. '
                        'default 0 Requires: int(do_grad)')

    # Inital location
    parser.add_argument('--ii', type=int, required=False, help = 'Initial Location Options - i index: ii. Requires: int(ii)')
    parser.add_argument('--jj', type=int, required=False, help = 'Initial Location Options - j index:: jj. Requires: int(jj)')
    parser.add_argument('--ti', type=int, required=False, help = 'Initial Location Options - time index: ti. Requires: int(ti)')
    parser.add_argument('--zz', type=int, required=False, help = 'Initial Location Options - depth: zz. Requires: flt(zz)')

    parser.add_argument('--lon', type=float, required=False, help = 'Initial Location Options - longitude: lon. Requires: flt(lon)')
    parser.add_argument('--lat', type=float, required=False, help = 'Initial Location Options - latitude: lat. Requires: flt(lat)')
    parser.add_argument('--date_ind', type=str, required=False, help = 'Initial Location Options - date: date_ind. e.g. "20220101" Requires: str(date_ind)')
    parser.add_argument('--date_fmt', type=str, required=False, default = '%Y%m%d',help = 'Initial Location Options - format of date: date_fmt. default: "%%Y%%m%%d", Requires: str(date_fmt)')

    # Comparing datasets
    parser.add_argument('--secdataset_proc', type=str, required=False,
                        help = 'Initial processing of the second dataset: "Dataset 1", "Dataset 2" or "Dat2-Dat1" (difference). Quote the value.')

    parser.add_argument('--Time_Diff', type=str, required=False,
                        help = 'True/False. Enable time-difference display where supported. default False')
    parser.add_argument('--do_adjacent_map', type=str, required=False,
                        help = 'True/False. Show adjacent maps when comparing regridded datasets of different configs (e.g. NWS, BAL, IBI); otherwise all are cut to the first config. default False')
    # Depreciated, as take in form the config files
    #parser.add_argument('--z_meth', type=str, help="z_slice, ss, nb, df, zm, zx, zn, zs, or z_index for z level models")# Parse the argument

    # Observations
    parser.add_argument('--Obs_dict', action='append', nargs='+',
                        help = 'NEMO feedback (observation) files to compare with dataset N. Requires: int(dataset number), str(type), str(path). '
                        'Types: ProfT, ProfS, SST_ins, SST_sat, SLA, ChlA (SST_sat hidden by default). '
                        'e.g. --Obs_dict 1 ProfT profb_fdbk.nc --Obs_dict 1 ProfS profb_fdbk.nc --Obs_dict 1 SLA slafb_fdbk.nc')
    parser.add_argument('--Obs_type_hide', action='append', nargs='+',help = 'Set which observations are intially hidden, must be in the form of --Obs_type_hide S_argo S_ships S_gliders S_other')
    parser.add_argument('--Obs_hide', type=str, required=False, help = 'True/False. Initially hide observations. default False')
    parser.add_argument('--Obs_show_with_diff_var', type=str, required=False, help = 'True/False. Observation display control. default False')

    parser.add_argument('--Obs_hide_edges', type=str, required=False, help = 'True/False. Observation display control. default False')
    parser.add_argument('--Obs_pair_loc', type=str, required=False, help = 'True/False. Observation display control. default True')
    parser.add_argument('--Obs_AbsAnom', type=str, required=False, help = 'True/False. Observation anomaly control. default True')
    parser.add_argument('--Obs_anom_clim', type=float, required=False, nargs = 2,help = 'Display Options: clim. Requires: flt(ylim min) flt(ylim max)')

    # Output figure options

    parser.add_argument('--fig_dir', type=str, required=False, default = './tmpfigs', 
                        help = 'Output figures: Location of output figures. Default to "$PWD/tmpfigs". ' \
                        'Requires str(fig_dir)')
    parser.add_argument('--fig_lab', type=str, required=False, default = 'figs',
                        help = 'Output figures: Label added to output figures. Default to "figs". ' \
                        'Requires str(fig_lab)')
    parser.add_argument('--fig_cutout', type=str, required=False, 
                        help = 'Output figures: Cutout figures to remove buttons Default to '
                        '"True". Requires bool(fig_cutout)')
    parser.add_argument('--fig_fname_lab', type=str, required=False, help = 'Label added to saved figure file names')

    parser.add_argument('--justplot', type=str, required=False, help = 'True/False. Save figures without interaction, using the justplot_* options. default False')
    parser.add_argument('--justplot_date_ind', type=str, required=False, 
                        help = 'comma separated values')
    parser.add_argument('--justplot_z_meth_zz', type=str, required=False, 
                        help = 'comma separated values, replace space with underscore - e.g. "ss:0,nb:0,df:0"')
    parser.add_argument('--justplot_secdataset_proc', type=str, required=False, 
                        help = "comma separated values, e.g. justplot_secdataset_proc = 'Dataset_1,Dataset_2,Dat2-Dat1'")

    # Debugging and performance
    parser.add_argument('--verbose_debugging', type=str, required=False, help = 'True/False. Print debugging statements. default False')
    parser.add_argument('--do_timer', type=str, required=False, help = 'True/False. Print stage timings and write a CSV timing log (see --timer_csv). default False')
    parser.add_argument('--do_memory', type=str, required=False, help = 'True/False. As do_timer, plus memory use (implies do_timer). default False')
    parser.add_argument('--timer_csv', type=str, required=False, default=None, help = 'CSV file for the per-stage timing log (used when do_timer/do_memory are True). default NEMO_viewer_timing_<timestamp>.csv')

    parser.add_argument('--do_ensemble', type=str, required=False, help = 'True/False. Enable ensemble statistics for supported inputs. default False')

    parser.add_argument('--do_mask', type=str, required=False, help = 'True/False. Apply configured masking where supported. default False')


    return parser


def process_argparse_bool(args,argparse_bool_T,argparse_bool_F):
    """
    Convert the True/False style command line arguments into a dictionary of booleans.

    Arguments that were not given take their default: True for names in
    argparse_bool_T, False for names in argparse_bool_F.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments.
    argparse_bool_T, argparse_bool_F : list of str
        Names of boolean arguments that default to True / False.

    Returns
    -------
    dict
        {argument name: bool}.

    Example
    -------
    >>> argparse_bool_dict = process_argparse_bool(args, argparse_bool_T, argparse_bool_F)
    """
    # Handling of Bool variable types
    #
    # manage the handling of the boolean argpass options, and fill in a dictionary of their values
    argparse_bool_dict = {}
    # separating those that default to True
    #argparse_bool_T = ['clim_pair','fig_cutout','do_match_time','trim_files']
    # from those that default to False
    #argparse_bool_F = ['allow_diff_time','clim_sym','hov_time','justplot','use_cmocean','verbose_debugging','do_timer','do_memory','do_ensemble','do_mask','do_addtimedim','do_all_WW3','do_cont','trim_extra_files','Obs_hide','use_xarray_gdept']
    
    # cycle through all boolean arg parse options
    for argparse_bool in argparse_bool_T + argparse_bool_F:
        
        # find the value within args.
        tmp_arg_val_inp = args.__dict__[argparse_bool]

        # if None is set, use the predefined value:
        if tmp_arg_val_inp is None:
            if argparse_bool in argparse_bool_T:
                tmp_arg_val = True
            if argparse_bool in argparse_bool_F:
                tmp_arg_val = False

        # Otherwise, use the process_argparse_ensure_t_or_f function to interpret the argparse string input:
        else:   
            tmp_arg_val = process_argparse_ensure_t_or_f(tmp_arg_val_inp,argparse_bool)

        #Save the results in argparse_bool_dict
        argparse_bool_dict[argparse_bool] = tmp_arg_val
        
    return argparse_bool_dict


def process_argparse_ensure_t_or_f(bool_text, argparse_arg):
    """
    Interpret an argument as True or False; any abbreviation of 'true' or 'false' (e.g. 'T', 'f') works.

    Prints an error and exits if the text matches neither.

    Parameters
    ----------
    bool_text : str
        Value given on the command line.
    argparse_arg : str
        Argument name, used in the error message.

    Returns
    -------
    bool

    Example
    -------
    >>> process_argparse_ensure_t_or_f('T', 'verbose')
    True
    """
    upperboolstr = str(bool_text).upper()
    if 'TRUE'.startswith(upperboolstr):
        return True
    elif 'FALSE'.startswith(upperboolstr):
        return False
    else:
        print('\n\n')
        print('Argument error for %s - must be a True or False - given %s'%(argparse_arg,bool_text))
        print('\n\n\n')
        print('exiting')
        exit(1)


def split_files_by_grid(file_lst, gr_default):
    """
    Split a file list by the grid letter in the file name (grid_T.nc or gridT.nc).

    Files with no recognised grid letter stay with gr_default. Each pattern is
    handled separately, so different datasets can use different name formats.

    Returns
    -------
    dict : {grid: [files]}, e.g. {'T': [...], 'U': [...]}
    """
    out = {}
    for ss in file_lst:
        basename = os.path.basename(ss)
        # WW3 files are named either ...gridWW3... or e.g. 20260829_amm15w.out_grd.00.-12.nc
        if re.search(r'grid_?WW3(?![A-Za-z])|\.out_grd\.', basename):
            tmp_gr = 'WW3'
        else:
            tmp_match = re.search(r'grid_?([TUVW])(?![A-Za-z])', basename)
            tmp_gr = tmp_match.group(1) if tmp_match else gr_default
        if tmp_gr == gr_default[0]: tmp_gr = gr_default
        out.setdefault(tmp_gr, []).append(ss)
    return out


def process_argparse_fname_dict(args,gr_1st):
    """
    Build the dictionary of input files for every dataset and grid, expanding wildcards.

    Dataset 1 uses args.fname_lst (newline separated patterns) for grid gr_1st.
    Other datasets and grids come from --files (dataset number, grid, file pattern).

    If a pattern matches files for several grids (e.g. "*grid_?.nc"), the files are
    split by the grid letter in the file name (grid_T.nc or gridT.nc), and the U, V
    and W files are added as extra grids of that dataset. Each pattern is split
    independently, so datasets can use different name formats. Grids given
    explicitly with --files are not overwritten by auto-detected ones.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (uses fname_lst and files).
    gr_1st : str
        Grid name (e.g. 'T') of the first dataset's files.

    Returns
    -------
    fname_dict : dict
        fname_dict['Dataset N'][grid] = sorted list of file names.
    load_second_files : bool
        True if more than one dataset is defined.

    Example
    -------
    >>> fname_dict, load_second_files = process_argparse_fname_dict(args, gr_1st)
    """

    load_second_files = False

    #add files into fname_dict, allowing for \n separated lists (not handled by glob.glob)

    fname_lst_in = args.fname_lst
    fname_lst = []
    for sub_fname_lst_in in fname_lst_in.split('\n'):
        sub_fname_lst = glob.glob(sub_fname_lst_in)
        if len(sub_fname_lst) == 0: print('\n\nNo files found in %s\n\n'%sub_fname_lst_in)
        for ss in sub_fname_lst:fname_lst.append(ss)
    

    fname_lst.sort()

    fname_dict = {}
    fname_dict['Dataset 1'] = {}

    # If a pattern matches several grids (e.g. "*grid_?.nc"), the files are split by the
    # grid letter in their names, and U, V, W files become extra grids of the dataset.
    # Grids given explicitly with --files are not overwritten.
    fname_dict['Dataset 1'][gr_1st] = []
    for tmp_gr, tmp_lst in split_files_by_grid(fname_lst, gr_1st).items():
        fname_dict['Dataset 1'][tmp_gr] = tmp_lst
        if tmp_gr != gr_1st: print('Auto-detected Dataset 1 grid %s: %i files'%(tmp_gr,len(tmp_lst)))

    if args.files is not None:
        tmp_explicit_grids = set()
        tmp_auto_grids = []
        # cycle through input argument list elements
        for tmparr in args.files:

            #take the dataset name
            tmp_datstr = 'Dataset ' + tmparr[0]
            #Add sub dictionary if not present 
            if tmp_datstr not in fname_dict.keys():fname_dict[tmp_datstr] = {}
            if len(tmparr)==2:
                # --files N pattern: no grid given, so use T and auto-detect the other grids
                tmparr = [tmparr[0], 'T', tmparr[1]]
            if len(tmparr)!=3:
                print('arg error: (files):', tmparr)

            tmp_grid = tmparr[1]
            tmp_files = tmparr[2]


            
            #add files into fname_dict, allowing for \n separated lists (not handled by glob.glob)
            sec_fname_lst_in = tmp_files
            sec_fname_lst = []
            for sub_sec_fname_lst_in in sec_fname_lst_in.split('\n'):
                sec_sub_fname_lst = glob.glob(sub_sec_fname_lst_in)
                if len(sec_sub_fname_lst) == 0: print('\n\nNo files found in --file %s %s = %s\n\n'%(tmp_grid,tmp_files,sub_sec_fname_lst_in))
                for ss in sec_sub_fname_lst:sec_fname_lst.append(ss)
            

            fname_dict[tmp_datstr][tmp_grid] = np.sort(sec_fname_lst)
            tmp_explicit_grids.add((tmp_datstr,tmp_grid))

            # auto-detect other grids matched by the same pattern, unless given explicitly
            for tmp_gr, tmp_lst in split_files_by_grid(sec_fname_lst, tmp_grid).items():
                if tmp_gr == tmp_grid:
                    fname_dict[tmp_datstr][tmp_grid] = np.sort(tmp_lst)
                else:
                    tmp_auto_grids.append((tmp_datstr,tmp_gr,np.sort(tmp_lst)))
            #pdb.set_trace()

            if len(fname_dict[tmp_datstr][tmp_grid]) == 0: 
                print('\n\nNo Files for %s %s = %s\n\n'%(tmp_datstr,tmp_grid,tmp_files))
                pdb.set_trace()
        for tmp_datstr,tmp_gr,tmp_lst in tmp_auto_grids:
            if (tmp_datstr,tmp_gr) in tmp_explicit_grids: continue
            fname_dict[tmp_datstr][tmp_gr] = tmp_lst
            print('Auto-detected %s grid %s: %i files'%(tmp_datstr,tmp_gr,len(tmp_lst)))
        if len(fname_dict.keys()) > 1:load_second_files = True

    return fname_dict, load_second_files


def process_argparse_configd(args,dataset_lst,fname_dict=None):
    """
    Build the dictionary of configuration names (e.g. 'AMM15') for each dataset.

    An explicit args.config is inherited by all datasets; --configs entries
    override it. Otherwise infer each unspecified dataset independently from
    its first T-grid file, or another supplied grid if T is absent.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (uses config and configs).
    dataset_lst : list of str
        Dataset names, e.g. ['Dataset 1', 'Dataset 2'].
    fname_dict : dict, optional
        Expanded input files by dataset/grid, required for automatic detection.

    Returns
    -------
    dict
        {dataset number (int): configuration name}.

    Example
    -------
    >>> configd = process_argparse_configd(args, dataset_lst)
    """
    configd = {}
    dataset_lab_d = {}
        #for tmp_datstr in dataset_lst:
    for ii, tmp_datstr in enumerate(dataset_lst):
        configd[ii+1] = args.config
        dataset_lab_d['Dataset %i'%(ii+1) ] = None

    if args.configs is not None:
        
        for tmparr in args.configs:
            if len(tmparr)!=2:
                print('arg error: (configs):', tmparr)
            #pdb.set_trace()
            configd[int(tmparr[0])] = tmparr[1]
    for ii, dataset in enumerate(dataset_lst, start=1):
        if configd[ii] is None:
            # Grid helpers import argument defaults, so defer this import.
            try:
                from .NEMO_nc_slevel_viewer_lib_nc_io import detect_config_from_netcdf
            except ImportError:
                from NEMO_nc_slevel_viewer_lib_nc_io import detect_config_from_netcdf
            grids = fname_dict[dataset] if fname_dict is not None else {}
            grid_names = ['T'] + [name for name in grids if name != 'T']
            data_file = next(
                (grids[name][0] for name in grid_names
                 if name in grids and len(grids[name]) > 0),
                None,
            )
            if data_file is None:
                raise ValueError('No input files available to detect configuration for %s.' % dataset)
            configd[ii] = detect_config_from_netcdf(data_file)
            print('Auto-detected %s configuration: %s (%s)' % (dataset, configd[ii], data_file))
        configd[ii] = configd[ii].upper()
    return configd


def process_argparse_dataset_lab_d(args):
    """
    Build the dictionary of dataset labels from the --datlabs argument.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (uses datlabs: pairs of dataset number and label).

    Returns
    -------
    dict
        {'Dataset N': label}. Empty if --datlabs was not given; 'Dataset 1' is None
        unless labelled.

    Example
    -------
    >>> dataset_lab_d = process_argparse_dataset_lab_d(args)
    """
    
    dataset_lab_d = {}
    if args.datlabs is not None:
        dataset_lab_d['Dataset 1'] = None

        for tmparr in args.datlabs:
            if len(tmparr)!=2:
                print('arg error: (datlabs):', tmparr)
            tmp_datstr = 'Dataset ' + tmparr[0]
            #pdb.set_trace()
            dataset_lab_d[tmp_datstr] = tmparr[1]
    return dataset_lab_d


def create_empty_thd(Dataset_lst):
    """
    Create the default thinning and cut-out dictionary, with an entry for each dataset.

    Defaults are no thinning (steps of 1, starting at 0) and no sub-domain or
    cut-out limits (None). Keys per dataset: df, f0, f1, dx, dy, x0, x1, y0, y1,
    lat0, lat1, lon0, lon1, pxy, cutx0, cutx1, cuty0, cuty1.

    Parameters
    ----------
    Dataset_lst : list of str
        Dataset names; one entry is made for each, numbered from 1.

    Returns
    -------
    dict
        thd[dataset number][option].

    Example
    -------
    >>> thd = create_empty_thd(Dataset_lst)
    >>> thd[1]['dx']
    1
    """
    
    thd = {}
    thd[1] = {}
    thd[1]['df'] = 1
    thd[1]['f0'] = 0
    thd[1]['f1'] = None

    thd[1]['dx'] = 1
    thd[1]['dy'] = 1
    thd[1]['x0'] = 0
    thd[1]['x1'] = None
    thd[1]['y0'] = 0
    thd[1]['y1'] = None
    thd[1]['lat0'] = None
    thd[1]['lat1'] = None
    thd[1]['lon0'] = None
    thd[1]['lon1'] = None

    thd[1]['pxy'] = None

    thd[1]['cutx0'] = 0
    thd[1]['cutx1'] = None
    thd[1]['cuty0'] = 0
    thd[1]['cuty1'] = None
        
    # lat0, lat1, lon0, lon1, cutx0, cutx1, cuty0, cuty1
    #pdb.set_trace()

    # Copy dummy values for all datasets
    for ii in range(len(Dataset_lst)-1):
        thd[ii+2] = thd[1].copy()

    return thd


def process_argparse_thd(args,configd, dataset_lst, nDataset):

    #pdb.set_trace() 
    # set up empty th dictionary
    '''
    thd = {}
    thd[1] = {}
    thd[1]['df'] = 1
    thd[1]['f0'] = 0
    thd[1]['f1'] = None

    thd[1]['dx'] = 1
    thd[1]['dy'] = 1
    thd[1]['x0'] = 0
    thd[1]['x1'] = None
    thd[1]['y0'] = 0
    thd[1]['y1'] = None
    thd[1]['lat0'] = None
    thd[1]['lat1'] = None
    thd[1]['lon0'] = None
    thd[1]['lon1'] = None

    thd[1]['pxy'] = None

    thd[1]['cutx0'] = 0
    thd[1]['cutx1'] = None
    thd[1]['cuty0'] = 0
    thd[1]['cuty1'] = None
        
    # lat0, lat1, lon0, lon1, cutx0, cutx1, cuty0, cuty1
    #pdb.set_trace()

    # Copy dummy values for all datasets
    for ii in range(len(dataset_lst)-1):
        thd[ii+2] = thd[1].copy()
    '''
    thd = create_empty_thd(dataset_lst)

    # update with arguements.
    # if argument entered for one dataset, copy to all subsequent datasets with the same config
    if args.th is not None:
        th_args = (args.th)
        th_args.sort()

        print('th arguments:',th_args)
        #for tmparr in args.th:
        for tmparr in th_args:
            #pdb.set_trace()
            if len(tmparr)<3:
                print('arg error: (th):', tmparr)
            #take the dataset name
            tmp_datstr = int(tmparr[0])
            tmpconfig = configd[tmp_datstr]
            tmp_thvar = tmparr[1]
            tmp_thval = tmparr[2]
            if tmp_thvar.upper() in ['LON','LAT']:
                if len(tmparr)!=4:
                    print('arg error: (th):', tmparr)
                
                tmp_thval_2 = tmparr[3]
            else:
                if len(tmparr)!=3:
                    print('arg error: (th):', tmparr)

            if tmp_thval.lower() == 'none':
                tmp_thval = None
            #else:
            #    tmp_thval = int(tmp_thval)

            for dsi in range(tmp_datstr,nDataset+1):
                if configd[dsi] == tmpconfig:
                    #pdb.set_trace()
                    if tmp_thvar.lower() in ['dxy','dx','dy']:
                        thd[dsi]['dx'] = int(tmp_thval)
                        thd[dsi]['dy'] = int(tmp_thval)
                    elif tmp_thvar.upper() in ['LON']:
                        thd[dsi]['lon0'] = float(tmp_thval)
                        thd[dsi]['lon1'] = float(tmp_thval_2)
                    elif tmp_thvar.upper() in ['LAT']:
                        thd[dsi]['lat0'] = float(tmp_thval)
                        thd[dsi]['lat1'] = float(tmp_thval_2)
                    elif tmp_thvar.upper() in ['LON0','LON1','LAT0','LAT1']:
                        thd[dsi][tmp_thvar.lower()] = float(tmp_thval)
                    elif tmp_thval is None:
                        if tmp_thvar.lower() not in ['cutx1', 'cuty1']:
                            raise ValueError(
                                'None is only valid for cutx1 and cuty1 in --th options'
                            )
                        thd[dsi][tmp_thvar.lower()] = None
                    else:
                        thd[dsi][tmp_thvar.lower()] = int(tmp_thval)
    
    # of orca model cut off upper values as non incrementing longitude
    for cfi in configd.keys():
        if configd[cfi] is None: continue
        if configd[cfi].upper() in ['ORCA025','ORCA025EXT','ORCA025ICE']: 
            if thd[cfi]['y1'] is None: thd[cfi]['y1'] = -2
        if configd[cfi].upper() in ['ORCA12','ORCA12ICE']: 
            if thd[cfi]['y1'] is None: thd[cfi]['y1'] = -200

    #pdb.set_trace()
    # print out thd
    #for dsi in range(1,nDataset+1): print(thd[dsi])

    # ensure all configs have same thinning, use lowest dataset value
    #if nDataset > 1:
    #    for tmpconfig in uniqconfig:
    #        tmpconfigind = np.where(configlst == tmpconfig)[0] + 1
    #        for dsi in tmpconfigind[1:]:
    #            thd[dsi] = thd[tmpconfigind[0]]
    return thd 


def process_argparse_tide_harm_dict(args):
    """
    Build the tidal harmonic options dictionary from the --tide_harm argument.

    Without --tide_harm, do_addtideharm is False. Otherwise the defaults are the
    constituents M2, S2, N2, K1, O1, M4 and Q1, which can be changed with
    key/value pairs.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (uses tide_harm).

    Returns
    -------
    dict
        Options including 'do_addtideharm', 'dim', 'const', 'tide_ii', 'tide_var'
        and 'n_tide'.

    Example
    -------
    >>> tide_harm_d = process_argparse_tide_harm_dict(args)
    """

    if args.tide_harm is None:
        tide_harm_d = {'do_addtideharm':False,'dim':'per', 'tide_ii':0,'tide_var':[]}
    else:
        tide_harm_d = {'do_addtideharm':True,'dim':'per','const':['M2','S2','N2','K1','O1','M4','Q1'], 'tide_ii':0,'tide_var':[]}

        for tmparr in args.tide_harm:

            # if no arguments, just True, use default values.
            #pdb.set_trace()
            if (len(tmparr)==1) & (tmparr[0].upper() in ['TRUE', 'T']):
                continue
            # otherwise must have a key: value pair      

            elif len(tmparr)!=2:
                print('arg error: (tide_harm_d):', tmparr)

            tmp_key = tmparr[0]
            tmp_val = tmparr[1]
            tide_harm_d[tmp_key]= tmp_val

            if tmp_key == 'const':
                tide_harm_d[tmp_key] = tmp_val.split(',')
            elif tmp_key == 'tide_ii':
                tide_harm_d[tmp_key] = int(tmp_val)


        if 'n_tide' not in tide_harm_d.keys():
            tide_harm_d['n_tide'] = len(tide_harm_d['const'])
    return tide_harm_d


def process_argparse_Obs_dict(args):
    """
    Build the dictionary of observation files from the --Obs_dict argument.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (uses Obs_dict: triples of dataset number, observation
        dataset name, file pattern).

    Returns
    -------
    dict or None
        {'Dataset N': {observation dataset: files}}, or None if not given.

    Example
    -------
    >>> Obs_dict_in = process_argparse_Obs_dict(args)
    """


    if args.Obs_dict is None:
        Obs_dict_in = None
    else:
        Obs_dict_in = {}
        #for ss in np.unique([tmparr[0] for tmparr in args.Obs_dict])
        # cycle through input argument list elements
        for tmparr in args.Obs_dict:

            #take the dataset name
            tmp_datstr = 'Dataset ' + tmparr[0]
            #Add sub dictionary if not present 
            if tmp_datstr not in Obs_dict_in.keys():Obs_dict_in[tmp_datstr] = {}

            if len(tmparr)!=3:
                print('arg error: (Obs_dict):', tmparr)

            tmp_datset = tmparr[1]
            tmp_files = tmparr[2]
            Obs_dict_in[tmp_datstr][tmp_datset] = tmp_files

        #pdb.set_trace()

    return Obs_dict_in


def process_argparse_rename_var(args):
    """
    Build a dictionary to rename variables, from the --rename_var argument.

    Each entry gives the standard name followed by the names to be renamed to it.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (uses rename_var).

    Returns
    -------
    dict or None
        {old name: new name}, or None if not given.

    Example
    -------
    >>> xarr_rename_master_dict = process_argparse_rename_var(args)
    """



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


    ## xarr_rename_master_dict = {'votemper':'temperature','vosaline':'salinity'}

    xarr_rename_master_dict = None
    if args.rename_var is not None:
        xarr_rename_master_dict = {}
        for tmpvarrenlst in args.rename_var:
            
            if len(tmpvarrenlst)<2:
                print('arg error: (rename_var):', tmpvarrenlst) 
            for tvr in tmpvarrenlst[1:]: xarr_rename_master_dict[tvr] = tmpvarrenlst[0]


    return xarr_rename_master_dict


def process_argparse_forced_dim(args, dataset_lst, nDataset):
    """
    Build the dictionary of forced dimension names, from the --forced_dim argument.

    Each entry gives a grid (optionally preceded by a dataset number, otherwise
    applied to all datasets) followed by pairs of dimension name and replacement.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (uses forced_dim).
    dataset_lst : list of str
        Dataset names (not used).
    nDataset : int
        Number of datasets.

    Returns
    -------
    dict or None
        force_dim_d_in[dataset number][grid][dimension] = value, or None if not given.

    Example
    -------
    >>> force_dim_d_in = process_argparse_forced_dim(args, dataset_lst, nDataset)
    """


    # If files have more than grid, with differing dimension for each, you can enforce the dimenson for each grid.
    # For example, the SMHI BAL-MFC NRT system (BALMFCorig) hourly surface files hvae the T, U, V and T_inner grid in the same file. 
    # Load the smae file in for each grid:
    # Nslvdev BALMFCorig NS01_SURF_2025020912_1-24H.nc 
    # --files 1 U NS01_SURF_2025020912_1-24H.nc --files 1 V NS01_SURF_2025020912_1-24H.nc --files 1 Ti NS01_SURF_2025020912_1-24H.nc 
    # .....   --th 1 dxy 
    # and enforce which dimensions are used for the T, U, V and T_inner grid (x,y,z and T)
    #--forced_dim U x x_grid_U y y_grid_U --forced_dim V x x_grid_V y y_grid_V --forced_dim T x x_grid_T y y_grid_T --forced_dim Ti x x_grid_T_inner y y_grid_T_inner
    #
    # force_dim_d_in = 
    # {'U': {'x': 'x_grid_U', 'y': 'y_grid_U'}, 'V': {'x': 'x_grid_V', 'y': 'y_grid_V'}, 'T': {'x': 'x_grid_T', 'y': 'y_grid_T'}, 'x': {'x_grid_T_inner': 'y'}}
    #
    # If you are comparing different domains, and this only needs to be added to one dataset, add the dataset number before the grid:
    #
    # --forced_dim 1 U x x_grid_U y y_grid_U --forced_dim 1 V x x_grid_V y y_grid_V --forced_dim 1 T x x_grid_T y y_grid_T --forced_dim 1 Ti x x_grid_T_inner y y_grid_T_inner
    # force_dim_d_in =
    #   {1: {'1': {'Ti': 'x', 'x_grid_T_inner': 'y'}}, 2: {'1': {'Ti': 'x', 'x_grid_T_inner': 'y'}}}


    #for ii, tmp_datstr in enumerate(dataset_lst):
    #pdb.set_trace() 
    force_dim_d_in = None
    if args.forced_dim is not None:
        force_dim_d_in = {}
        for dsi in np.arange(1,nDataset+1): 
            force_dim_d_in[dsi] = {}
        #force_dim_d['all_grid'] = True
        for tmpfdimlst in args.forced_dim:
            
            #if (len(tmpfdimlst)%2 != 1) | len(tmpfdimlst)<2:
            #    print('arg error: (forced_dim):', tmpvarrenlst) 


            if len(tmpfdimlst)<2:
                print('arg error: (forced_dim):', tmpfdimlst) 
            
            
            #if the first entry is not a dataset number
            if tmpfdimlst[0] not in np.arange(nDataset):#
                tmpdimgrid = tmpfdimlst[0]
                tmp_dsi_lst = np.arange(1,nDataset+1)
            # if the first entry is a datatset number:
            else:
                tmpdimgrid = tmpfdimlst[1]
                tmp_dsi_lst = [tmpfdimlst[0]]
                tmpdimgrid = tmpdimgrid[1:]
            
            for dsi in tmp_dsi_lst: 
                force_dim_d_in[dsi][tmpdimgrid] = {}
                nfdimlst=len(tmpfdimlst[1:])/2
                for tfdi in range(int(nfdimlst)): force_dim_d_in[dsi][tmpdimgrid][tmpfdimlst[(tfdi*2)+1]] = tmpfdimlst[(tfdi*2)+2]
            print(tmpfdimlst, force_dim_d_in)    

    #pdb.set_trace()

    return force_dim_d_in


def process_argparse_define_time(args, dataset_lst, fname_dict):
    """
    Build the dictionary of user defined time axes, from the --define_time argument.

    Accepted forms (datetime as YYYYmmddHHMMSS, followed by a time step in seconds):
        <datetime> <step>                    all datasets and grids
        <dataset> <datetime> <step>          all grids of one dataset
        <dataset> <grid> <datetime> <step>   one grid of one dataset
    Anything else prints an error and drops into the debugger.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (uses define_time).
    dataset_lst : list of str
        Dataset names.
    fname_dict : dict
        File names per dataset and grid (from process_argparse_fname_dict).

    Returns
    -------
    dict
        define_time_dict[dataset][grid] = (datetime, step) or None.

    Example
    -------
    >>> define_time_dict = process_argparse_define_time(args, dataset_lst, fname_dict)
    """


    # If files dont have a useable time variable, you can define it, by giving a first time, 
    # and a time spacing (in hours). This be for all datasets, a specific dataset, or a specific grid and dataset.
    #
    # initial date in the form of '20220101000000', temporal resolution in form of 24

    #for ii, tmp_datstr in enumerate(dataset_lst):
    #pdb.set_trace() 

    #initialise time_init_dict
    define_time_dict = {}
    for tmp_datstr in dataset_lst:
        define_time_dict[tmp_datstr] = {}
        for tmpgrid in fname_dict[tmp_datstr].keys():
            define_time_dict[tmp_datstr][tmpgrid] = None
        
    if args.define_time is not None:
        for tmpfdimlst in args.define_time:
            #if len(tmpfdimlst) is 2, one time definition of all dataset and grid
            try:

                if len(tmpfdimlst) == 2:
                    for tmp_datstr in dataset_lst:
                        for tmpgrid in fname_dict[tmp_datstr].keys():
                            define_time_dict[tmp_datstr][tmpgrid] = (datetime.strptime(tmpfdimlst[0],'%Y%m%d%H%M%S'),float(tmpfdimlst[1]))
                #if len(tmpfdimlst) is 3, one time definition of all grid for each dataset.
                elif len(tmpfdimlst) == 3:
                    #tmp_datstr = 'Dataset %i'%tmpfdimlst[0]
                    tmp_datstr = 'Dataset %i'%int(tmpfdimlst[0])
                    for tmpgrid in fname_dict[tmp_datstr].keys():
                        define_time_dict[tmp_datstr][tmpgrid] = (datetime.strptime(tmpfdimlst[1],'%Y%m%d%H%M%S'),float(tmpfdimlst[2]))
                #if len(tmpfdimlst) is 3, one time definition of all grid for each dataset.
                elif len(tmpfdimlst) == 4:
                    #tmp_datstr = 'Dataset %i'%tmpfdimlst[0]
                    tmp_datstr = 'Dataset %i'%int(tmpfdimlst[0])
                    tmpgrid = tmpfdimlst[1]
                    define_time_dict[tmp_datstr][tmpgrid] = (datetime.strptime(tmpfdimlst[2],'%Y%m%d%H%M%S'),float(tmpfdimlst[3]))
            except:
                print('\n\n')
                print('Argument error: --define_time given as %s, so not implemented'%tmpfdimlst)
                print('must be of the format:')
                print('    --define_time 20220101000000 24 to apply to all datasets and grids')
                print('    --define_time 1 20220101000000 24 to apply to all grids of one dataset')
                print('    --define_time 1 T 20220101000000 24 to apply to one dataset and grid')
                pdb.set_trace()


    return define_time_dict


def process_argparse_EOS(args, dataset_lst):
    """
    Build the temperature/salinity equation of state conversion options, from the --EOS argument.

    Entries are pairs: 'T' or 'S' with True/False to switch the conversion of
    temperature or salinity on or off, and a dataset number with
    'TEOS10_2_EOS80' ('T2E') or 'EOS80_2_TEOS10' ('E2T') to set its direction.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (uses EOS).
    dataset_lst : list of str
        Dataset names.

    Returns
    -------
    dict
        'do_TEOS_EOS_conv' (False if --EOS not given), 'T', 'S', and the
        conversion for each dataset number.

    Example
    -------
    >>> EOS_d = process_argparse_EOS(args, dataset_lst)
    """

    # set up empty EOS dictionary
    EOS_d = {}
    EOS_d['do_TEOS_EOS_conv'] = False
    if args.EOS is not None:
        
        EOS_d['do_TEOS_EOS_conv'] = 1==1
        #EOS_d[1]='TEOS10_2_EOS80'
        #EOS_d[1]='EOS80_2_TEOS10'
        EOS_d['T']=2==2
        EOS_d['S']=3==3

        for ii in range(len(dataset_lst)):      EOS_d[ii+1] = ('' + '.')[:-1]
        #for ii in range(len(dataset_lst)): id(EOS_d[ii+1])
        #for ss in EOS_d.keys():ss,id(EOS_d[ss])


        #pdb.set_trace()

        EOS_args = (args.EOS)
        EOS_args.sort()

        print('EOS arguments:',EOS_args)
        #for tmparr in args.th:
        for tmparr in EOS_args:
            #pdb.set_trace()
            if len(tmparr)!=2:
                print('arg error: (EOS):', tmparr)


            if tmparr[0].upper() in ['T','S']:
                tmp_EOS_TS = tmparr[0].upper()
                if tmparr[1].upper() in ['TRUE','T']:
                    EOS_d[tmp_EOS_TS] = bool(True)
                elif tmparr[1].upper() in ['FALSE','F']:
                    EOS_d[tmp_EOS_TS] = bool(False)
            else:
                tmp_datstr = int(tmparr[0])
                if tmparr[1].upper() in ['TEOS10_2_EOS80', 'T2E']:
                    EOS_d[tmp_datstr] = 'TEOS10_2_EOS80'
                elif tmparr[1].upper() in ['EOS80_2_TEOS10', 'E2T']:
                    EOS_d[tmp_datstr] = 'EOS80_2_TEOS10'

    #--EOS 1 T2E


    return EOS_d


def process_argparse_Obs_type_hide(args,argparse_bool_dict):
    """
    Build the dictionary of observation types to hide, from the --Obs_type_hide argument.

    Each listed type is set to False. Types not in the valid list (see
    obs_get_Obs_Type_load_lst) print an error and drop into the debugger.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments (uses Obs_type_hide).
    argparse_bool_dict : dict
        Output of process_argparse_bool (uses 'Obs_show_with_diff_var').

    Returns
    -------
    dict or None
        {'show_with_diff_var': bool, observation type: False, ...}, or None if
        --Obs_type_hide was not given.

    Example
    -------
    >>> Obs_Type_load_dict = process_argparse_Obs_type_hide(args, argparse_bool_dict)
    """
    #pdb.set_trace()

    Obs_show_with_diff_var = argparse_bool_dict['Obs_show_with_diff_var']

    #if argparse_bool_dict['Obs_show_with_diff_var'] is None:
    #    Obs_show_with_diff_var = False
    #else:
    #    Obs_show_with_diff_var = argparse_bool_dict['Obs_show_with_diff_var']

    Obs_Type_load_lst = obs_get_Obs_Type_load_lst()
    if args.Obs_type_hide is None:
        Obs_Type_load_dict = None
    else:
        Obs_Type_load_dict = {}
        Obs_Type_load_dict['show_with_diff_var'] = Obs_show_with_diff_var
        for Obs_Type_var in np.ravel(args.Obs_type_hide): #args.Obs_type_hide:
            if Obs_Type_var not in Obs_Type_load_lst:
                
                print('\n\n')
                print('Argument error: --Obs_type_hide entry %s is not in'%Obs_Type_var)
                print(Obs_Type_load_lst)
                print('must be in the form of --Obs_type_hide S_argo S_ships S_gliders S_other, instead give as:')
                print(args.Obs_type_hide)
                pdb.set_trace()
            else:
                Obs_Type_load_dict[Obs_Type_var] = False

    return Obs_Type_load_dict



__all__ = ['load_NEMO_nc_viewer_parser', 'process_argparse_bool', 'process_argparse_ensure_t_or_f', 'process_argparse_fname_dict', 'process_argparse_configd', 'process_argparse_dataset_lab_d', 'create_empty_thd', 'process_argparse_thd', 'process_argparse_tide_harm_dict', 'process_argparse_Obs_dict', 'process_argparse_rename_var', 'process_argparse_forced_dim', 'process_argparse_define_time', 'process_argparse_EOS', 'process_argparse_Obs_type_hide']
