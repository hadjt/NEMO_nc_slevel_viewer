NEMO_nc_slevel_viewer readme
=========================================
(Jonathan Tinker, Met Office, 23/10/2024)
=========================================

NEMO_nc_slevel_viewer: command-line guide
=========================================

This guide covers the command-line options most often used to load, compare,
and plot NEMO netCDF files. The current parser is in
NEMO_nc_slevel_viewer_lib_argument_processing.py. For the parser's option
list and interactive help, run:

    python NEMO_nc_slevel_viewer_dev.py --help

The viewer uses an interactive Matplotlib interface. Start with a simple
command, then add options as needed.


1. Basic invocation
-------------------

    python NEMO_nc_slevel_viewer_dev.py CONFIG "FILE_PATTERN"

Required positional arguments:

    CONFIG
        Model/configuration name. Common examples include AMM7, AMM15,
        CO9P2, ORCA12, ORCA025 and BALMFCORIG. A matching
        NEMO_nc_slevel_viewer_config_<CONFIG>.csv must be available.

    FILE_PATTERN
        File path or quoted wildcard pattern for Dataset 1's first grid.
        For example:

            python NEMO_nc_slevel_viewer_dev.py amm7 "/data/run_*/grid_T.nc"

Quote wildcard patterns. The viewer expands and sorts the file matches.
Configuration CSV files contain paths to mesh and vertical-coordinate data;
check that these point to files available on your system.

The first grid defaults to T, but it can be selected explicitly with
--gr_1st. T-grid files are not mandatory when another first grid is selected.


2. Load more grids or compare datasets
--------------------------------------

Repeat --files to add grid files. Each instance has three values:

    --files DATASET_NUMBER GRID FILE_PATTERN

For example, load T, U and V grids:

    python NEMO_nc_slevel_viewer_dev.py amm7 "/data/run_*/grid_T.nc" \
        --files 1 U "/data/run_*/grid_U.nc" \
        --files 1 V "/data/run_*/grid_V.nc"

Shortcut: use a wildcard in the grid letter, and the viewer sorts the files
into grids itself. The letter is read from the file name (grid_T.nc or gridT.nc,
grids T, U, V and W), and U, V and W files are added to the dataset:

    python NEMO_nc_slevel_viewer_dev.py amm7 "/data/run_*/grid_?.nc"

This works for every dataset, and each pattern is read separately, so datasets
can use different name formats:

    python NEMO_nc_slevel_viewer_dev.py amm7 "/data/amm7/*grid_?.nc" \
        --files 2 T "/data/amm15/*grid?.nc" --configs 2 amm15

Auto-detected grids are reported at start up ("Auto-detected Dataset 1 grid U").
Files with no grid letter stay in the grid you named, and a grid given
explicitly with --files replaces an auto-detected one.

To compare AMM7 and AMM15:

    python NEMO_nc_slevel_viewer_dev.py amm7 "/data/amm7/run_*/grid_T.nc" \
        --files 1 U "/data/amm7/run_*/grid_U.nc" \
        --files 2 T "/data/amm15/run_*/grid_T.nc" \
        --files 2 U "/data/amm15/run_*/grid_U.nc" \
        --configs 2 amm15 \
        --datlabs 1 "AMM7" \
        --datlabs 2 "AMM15"

    --configs DATASET_NUMBER CONFIG
        Override the positional configuration for a dataset.

    --datlabs DATASET_NUMBER LABEL
        Give a dataset a readable label in the interface and output.

Corresponding datasets should have compatible file coverage and chronological
ordering. When the same files contain variables from multiple grids, provide
the file under each grid and use --forced_dim to identify that grid's
dimensions (see section 5).


3. Important loading options
----------------------------

    --gr_1st GRID
        Grid used for the positional file pattern. Defaults to T (or T_1 for
        configuration names ending in LBC). For example:

            --gr_1st I

        This is useful when the positional files are not T-grid files, for
        example a WW3-only or U-grid-only dataset, or increment-only input,
        where there is no T-grid dataset to provide the first usable time
        axis.

    --var VARIABLE
        Select the variable to display initially:

            --var votemper

    --rename_var NEW_NAME OLD_NAME [OLD_NAME ...]
        Rename one or more input variable names to a common name. Repeat this
        option for additional variables. This is useful when comparing models
        that use different names for equivalent fields:

            --rename_var votemper temperature temp \
            --rename_var vosaline salinity sal

    --th DATASET_NUMBER OPTION VALUE
        Thin the data, or load a reduced region or file range. Repeat the
        option for each setting. Every setting takes three values, except
        lon and lat, which take four (DATASET lon MIN MAX). Common examples:

            --th 1 dxy 2
                Use every second horizontal grid point (dx and dy set
                the x and y steps separately).

            --th 1 pxy 500
                Plot at most 500 x 500 pixels on the map; this speeds up
                plotting of large grids such as AMM15.

            --th 1 df 2
                Use every second file.

            --th 1 f0 10  --th 1 f1 20
                Load only files 10 to 20 of the file list.

            --th 1 x0 100  --th 1 x1 400
            --th 1 y0 50   --th 1 y1 300
                Load only a block of the grid, by grid index (x = i,
                y = j).

            --th 1 lon -10 5
                Restrict the longitude range.

            --th 1 lat 45 60
                Restrict the latitude range.

        Settings given for one dataset also apply to later datasets that
        use the same configuration; give a later dataset its own --th to
        override them.

        Cut-outs of a larger grid (cutx0, cutx1, cuty0, cuty1)
            These are grid-index limits of the cut-out region (x = i,
            y = j), applied when the data are loaded. For example, the
            operational North West Shelf (NWS) cut-out of the ORCA12 grid
            was previously:

                --th 1 cutx0 3093 --th 1 cutx1 3596 \
                --th 1 cuty0 2527 --th 1 cuty1 3224

            and from January it is:

                --th 1 cutx0 3000 --th 1 cutx1 3715 \
                --th 1 cuty0 2500 --th 1 cuty1 3200

            used as, for example:

                python NEMO_nc_slevel_viewer_dev.py orca12 \
                    "/data/orca12/run_*/grid_T.nc" \
                    --th 1 cutx0 3000 --th 1 cutx1 3715 \
                    --th 1 cuty0 2500 --th 1 cuty1 3200

    --trim_files True|False
        Apply the file range and thinning selected with --th. Defaults to
        True.

    --trim_extra_files True|False
        Trim dataset file lists to the same length if counts differ. Defaults
        to False.


4. Time and forecast lead times
-------------------------------

Increment files sometimes have no usable time metadata. For first-dataset
increment input, select the increment grid explicitly:

    python NEMO_nc_slevel_viewer_dev.py amm7 \
        "/data/run_*/amm7vx.increments_01.daym2.nc" \
        --gr_1st I

When increment files contain a valid scalar `time` value in YYYYMMDD form,
the viewer uses those per-file dates. If they do not, use --define_time:

    --define_time START_DATETIME INTERVAL_HOURS

The datetime format is YYYYMMDDHHMMSS. The interval is in hours. The
definition can apply to all datasets/grids, one dataset, or one dataset/grid:

    --define_time 20261201000000 24
    --define_time 1 20261201000000 24
    --define_time 1 I 20261201000000 24

For files containing multiple forecast lead times:

    --ld_lst "0,1,2,3,4,5,6,7" \
    --ld_lab_lst "-36,-12,012,036,060,084,108,132" \
    --ld_nctvar time_counter

    --ld_lst
        Comma-separated indices of the time records to load.

    --ld_lab_lst
        Comma-separated labels corresponding one-for-one with --ld_lst.
        Keep the counts and order aligned.

    --ld_nctvar
        Name of the netCDF time variable used for lead-time selection.
        Defaults to time_counter.

WW3 lead labels currently supported by the loader are -36, -12, 012, 036,
060, 084, 108, 132, 156, 180, 204 and 228.


5. Files containing several grids
---------------------------------

If one netCDF file contains more than one grid, pass that same file as the
positional input and for each additional grid. Then map the dimensions with
--forced_dim:

    python NEMO_nc_slevel_viewer_dev.py BALMFCORIG "/data/NS01_SURF.nc" \
        --files 1 U "/data/NS01_SURF.nc" \
        --files 1 V "/data/NS01_SURF.nc" \
        --files 1 Ti "/data/NS01_SURF.nc" \
        --forced_dim T x x_grid_T y y_grid_T \
        --forced_dim U x x_grid_U y y_grid_U \
        --forced_dim V x x_grid_V y y_grid_V \
        --forced_dim Ti x x_grid_T_inner y y_grid_T_inner

    --forced_dim GRID DIMENSION_KEY DIMENSION_NAME [KEY NAME ...]
        Map viewer dimensions x, y, z or t to names used in the file. Repeat
        for each grid that needs an override. The example maps the horizontal
        dimensions for T, U, V and inner T (Ti).


6. Display and initial view
---------------------------

    --xlim MIN MAX
        Initial horizontal/map x limits (usually longitude).

    --ylim MIN MAX
        Initial horizontal/map y limits (usually latitude).

    --clim MIN MAX
        Explicit colour limits. Multiple values can be supplied for
        panel-specific limits.

    --zlim_max DEPTH
        Maximum depth shown.

    --ii INDEX  --jj INDEX
        Initial horizontal grid indices.

    --zz INDEX
        Initial vertical-level index.

    --ti INDEX
        Initial time index.

    --lon VALUE  --lat VALUE
        Start at the nearest grid point to the specified coordinates.

    --date_ind DATE  --date_fmt FORMAT
        Select the initial date. The default format is %Y%m%d:

            --date_ind 20261210
            --date_fmt %Y%m%d

    --vis_curr VALUE
        Set to 1 to request current-vector display where supported.

    --hov_time True|False
        Initially show the time/depth (Hovmöller) view.

    --do_cont True|False
        Initially show contours where supported.

    --do_grad VALUE
        Initially show gradients of the displayed variable:

            0   no gradients (default)
            1   horizontal gradients
            2   vertical gradients

        For example, --do_grad 2 starts with vertical gradients. The "Grad"
        button in the viewer cycles through the same three states.


7. Dataset comparisons
----------------------

    --secdataset_proc VALUE
        Choose which dataset, or which difference between datasets, is
        shown initially. By default the first dataset is shown. Valid
        values are:

            "Dataset 1"   show dataset 1 (the value contains a space, so
                          quote it)
            "Dataset 2"   show dataset 2
            Dat2-Dat1     show dataset 2 minus dataset 1

        For example, with two datasets loaded:

            --secdataset_proc "Dat2-Dat1"

        Difference names use the form Dat<N>-Dat<M>, where N is a later
        dataset than M; "dataset1", "d1-d2" and similar spellings are not
        recognised. The same selection can be changed in the viewer with
        its dataset buttons. With --justplot, the related option
        --justplot_secdataset_proc takes a comma-separated list, using
        underscores instead of spaces:

            --justplot True \
            --justplot_secdataset_proc "Dataset_1,Dataset_2,Dat2-Dat1"

    --clim_pair True|False
        Use paired/shared colour limits when comparing datasets. Defaults to
        True.

    --clim_sym True|False
        Make automatically calculated colour limits symmetric about zero.

    --Time_Diff True|False
        Enable time-difference display where supported.

    --do_match_time True|False
        Match datasets by time. Defaults to True.

    --do_adjacent_map True|False
        When datasets on different grids overlap (for example the CMEMS
        MFC systems NWS, BAL and IBI), show each dataset on its own grid
        and extent, side by side. Without this option every dataset is
        cut down to the area of the first one. It applies when a single
        dataset is displayed (not a difference), and the dataset buttons
        change which one is drawn on top:

            python NEMO_nc_slevel_viewer_dev.py nws "/data/nws/*.nc" \
                --configs 2 bal --configs 3 ibi \
                --files 2 T "/data/bal/*.nc" \
                --files 3 T "/data/ibi/*.nc" \
                --do_adjacent_map True

    --resample_freq FREQUENCY
        Calculate temporal means at a new frequency, for example 1D (daily)
        or 1M (monthly).


8. Output and specialist options
--------------------------------

    --fig_dir DIRECTORY
        Output directory for saved figures. Defaults to ./tmpfigs.

    --fig_lab LABEL
        Main label included in output figure names. Defaults to figs.

    --fig_fname_lab LABEL
        Additional label appended to generated figure names.

    --fig_cutout True|False
        Remove interactive controls from saved figures. Defaults to True.

    --justplot True|False
        Save requested plots without entering the interactive viewer. Related
        comma-separated options are --justplot_date_ind,
        --justplot_z_meth_zz and --justplot_secdataset_proc.

    --do_all_WW3 True|False
        Include all WW3 variables rather than the standard subset.

    --do_addtimedim True|False
        Request adding a time dimension to data that lacks one.

    --do_ensemble True|False
        Enable ensemble statistics for supported inputs.

    --do_mask True|False
        Apply configured masking where supported.

    --use_cmocean True|False
        Use cmocean colour maps when available.

    --do_memory True|False
        Include memory usage in diagnostics.

    --EOS DATASET T2E|E2T
        Convert equation of state for a dataset between TEOS-10 and EOS-80.
        Example: --EOS 1 T2E.

    --tide_harm True
        Load and compare tidal harmonic data. These variables have an
        extra dimension for the tidal constituent: 3D variables are
        (time, constituent, y, x) and 4D variables are (time, constituent,
        z, y, x). The constituent dimension is called "per" by default.
        When this option is on, a "Tide: <constituent>" button appears in
        the viewer; left and right clicks step through the constituents
        (the defaults are M2, S2, N2, K1, O1, M4 and Q1), and the maps,
        sections and time series update. The button is greyed out for
        variables without a constituent dimension. If the constituent
        dimension has another name, give it with:

            --tide_harm True --tide_harm dim NAME

    --Obs_dict DATASET OBS_TYPE FILE_PATTERN
        Compare a model dataset with observations, read from NEMO feedback
        (observation operator) files. Repeat the option for each
        observation type. OBS_TYPE selects what is read from the file:

            ProfT      temperature profiles
            ProfS      salinity profiles
            SST_ins    in situ sea surface temperature
            SST_sat    satellite sea surface temperature (hidden at start)
            SLA        sea level anomaly
            ChlA       chlorophyll

        One file can serve several types: the profile feedback file gives
        both ProfT and ProfS, and the SST feedback file gives both SST_ins
        and SST_sat. Observations are plotted over the model maps, and
        profiles are shown with the model profile at the selected point.
        Example, AMM7 against its operational feedback files:

            python NEMO_nc_slevel_viewer_dev.py amm7 "$AMM7_T" \
                --files 1 U "$AMM7_U" --files 1 V "$AMM7_V" \
                --th 1 pxy 500 --ti 0 --fig_dir . --datlabs 1 OS46 \
                --Obs_dict 1 ProfT "$FBK/profb_fdbk.nc" \
                --Obs_dict 1 ProfS "$FBK/profb_fdbk.nc" \
                --Obs_dict 1 SST_ins "$FBK/sstfb_fdbk.nc" \
                --Obs_dict 1 SST_sat "$FBK/sstfb_fdbk.nc" \
                --Obs_dict 1 SLA "$FBK/slafb_fdbk.nc"

        The feedback files can have different names for different
        systems; for AMM15 they are profb_01.nc, sst_UnBiasCorrfb_01.nc
        and sla_UnBiasCorrfb_01.nc. Quote the paths if they contain
        wildcards.

    --Obs_type_hide TYPE [TYPE ...]
        Initially hide observation platform categories. The valid types
        are T_argo, T_ships, T_gliders, T_other (temperature profiles),
        S_argo, S_ships, S_gliders, S_other (salinity profiles),
        and SST_ships, SST_drifter, SST_moored (sea surface temperature):

            --Obs_type_hide S_argo S_ships S_gliders S_other

    --Obs_hide True|False
    --Obs_hide_edges True|False
    --Obs_pair_loc True|False
    --Obs_AbsAnom True|False
    --Obs_anom_clim MIN MAX
    --Obs_show_with_diff_var True|False
        Observation display and anomaly controls.

    --verbose_debugging True|False
    --do_timer True|False
    --do_memory True|False
        Debugging and diagnostic options. See --help for current details.

Boolean options are passed with a value, for example `--clim_sym True` or
`--clim_sym False`; they are not bare switches. True/False is case-insensitive,
and abbreviations such as T/F are accepted. Omitted values use the viewer's
internal defaults.


9. Practical reminders
----------------------

* Quote wildcard patterns so the viewer receives the pattern and expands it.
* Use --gr_1st when the positional files are not T-grid files, for example
  when loading only WW3 files, only U-grid files, or only increment (I)
  files.
* For multi-dataset comparisons, check file counts, ordering and time coverage.
* Ensure the chosen configuration CSV points to locally available mesh and
  vertical-coordinate files.
* Run `python NEMO_nc_slevel_viewer_dev.py --help` for the options shipped
  with your checked-out version. The appended interactive-help text still
  contains some legacy examples; use this guide for current command syntax.




