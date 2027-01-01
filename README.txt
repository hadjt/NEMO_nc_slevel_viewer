NEMO_nc_slevel_viewer readme
=========================================
(Jonathan Tinker, Met Office, 23/10/2024)
=========================================

Thanks you for downloading NEMO_nc_slevel_viewer!
The main code is in NEMO_nc_slevel_viewer.py, the only real entry point (edit that file).
NEMO_nc_slevel_viewer_dev.py is a thin wrapper kept for old scripts, aliases and imports.
NEMO_nc_slevel_viewer_lib.py is a library, containing most of the functions.

Code layout (research/development software)
-------------------------------------------
NEMO_nc_slevel_viewer.py                   main(): parses arguments, then nemo_slice_zlev() builds the figure and runs
                                           the interactive loop (load data -> regrid/slice -> plot -> wait for click/key).
NEMO_nc_slevel_viewer_lib.py               re-exports all the lib_* modules below, so old imports keep working.
  lib_argument_processing                  command line options and config (NEMO_nc_slevel_viewer_config_*.csv) handling.
  lib_nc_io / lib_data_loading             opening netCDF files, variable and dimension lookup, loading time slices.
  lib_input_modes                          explicit native analysis/forecast interpretations and overlap checks;
                                           imported directly by the viewer and loader.
  lib_grid_coordinates                     grid/coordinate helpers, thinning indices, lon/lat <-> i/j.
  lib_regrid                               depth interpolation (zslice), Dataset 2 -> Dataset 1 regridding, gradients.
  lib_xsect                                cross-sections and Hovmoller-style panels.
  lib_physics, lib_ensemble, lib_observations   derived variables, ensemble statistics, observation overlays.
  lib_plotting_ui                          matplotlib figure layout, buttons and event handling.
                                           VariableButtonPanel keeps fixed-width variable buttons in at most two columns.
                                           Extra variables use Previous/Next pages below the list; paging does not reload plot data.
                                           Labels are fitted to rendered widths; hover shows the original full name.
                                           Fitted labels are cached across redraws/pages and refitted only when width, font or renderer scale changes.
                                           Blitting backends repaint only the controls; others repaint the canvas without reloading data.
                                            create_ts_diagram loads profiles, draws/saves the T-S diagnostic and returns its figure.
                                            The main loop still handles its button press and closes the previous T-S window.
                                           indices_from_ginput_ax converts figure clicks into panel/grid/time/depth selections.
                                           Its grid dictionaries and time coordinates are passed explicitly by the main loop.
                                           save_figure_funct saves the full/map-only images and a .txt recipe with a draft
                                           current-plot command above the unchanged legacy text (see COMMAND_LINE_GUIDE.txt).
                                           Map-only exports fit the map, its labels/colourbar and in-map overlays;
                                           other axes are hidden temporarily and their original visibility is restored.
  lib_timing                               --do_timer / --do_memory CSV timing and memory log (see COMMAND_LINE_GUIDE.txt).
                                           timed_user_wait records marks around input waits using the supplied timer list and flags.
Tests: module load scitools && PYTHONPATH=. python tests/test_regrid.py   (likewise the other tests/test_*.py).
Rule of thumb: stored regrid weights and cached arrays must never be modified in place; copy first.

When running at the command line, supply a file path or quoted wildcard pattern.
The leading configuration is optional; both forms work:

python NEMO_nc_slevel_viewer.py amm15 "*.nc"
python NEMO_nc_slevel_viewer.py "*.nc"

Without a configuration, recognised full-grid dimensions are detected using
file headers only. AMM15-sized grids assume CO9P2, with a printed explanation;
give AMM15 explicitly to override. Explicit --configs overrides are respected.
With no positional configuration each dataset is detected independently;
otherwise additional datasets inherit it as before.
Cutouts, specialist variants and unstructured WW3 grids may still need an
explicit configuration. WW3 files with a seapoint dimension default to CO9P2;
the WW3 weights file (AMM15 or CO9P2) is chosen from the config, then switched
if the other reference matches the input sea-point count. Explicit
--WW3_weights files must match and are never switched.
Weights are made with create_WW3_nn_weights
(lib_grid_coordinates). If no T files are found, the first WW3 grid is used as
the first dataset. Usage errors list one option per line.
See COMMAND_LINE_GUIDE.txt for details.

Analysis and forecast inputs
---------------------------
Ordinary non-overlapping time series retain every record, including all 24
samples in an hourly analysis-day file. If times overlap and neither a mode
nor the existing --ld_lst selection was given, a startup chooser asks how to
interpret the inputs. No forecast convention or analysis window is guessed.
Small time-coordinate probes ask before a bulk open when they establish an
overlap; choices known not to resolve it are hidden. Filename-lead inputs are
grouped without a separate full header scan, then validated as each group
opens, with progress messages.
Use explicit modes in scripts (especially batch/headless runs):

    --input_mode series          all records in an ordinary time series
    --input_mode first-record    first record per run file (daily Mersea view)
    --input_mode first-day       first 24 hours per file, preserving subdaily samples
    --input_mode record-leads    selectable record positions in Mersea-style files
    --input_mode first-lead      only the lowest filename lead from *YYYYMMDD_HH.LEAD.nc
    --input_mode filename-leads  all selectable leads from *YYYYMMDD_HH.LEAD.nc files

The chooser lists every available filename lead separately, plus "Load all
lead times (enable lead switching)". Choosing one opens only that lead's files.
The hours come from the supplied filename tags, not an assumed starting lead based on the
model/grid. To select one explicitly, use --input_mode filename-leads
--filename_lead -12 (or another available hour tag). Saved commands retain it.

The lead button cycles forwards on left-click and backwards on right-click,
wrapping at either end. The forecast diagram uses actual file dates.
For run_YYYYMMDD/*.mersea.* files, record-lead labels show hours from the
run-directory date, provided they agree across all supplied files/grids.
Other layouts retain r0, r1, ... rather than inventing forecast hours. The CF
time-units epoch is not a run date. See COMMAND_LINE_GUIDE.txt for conventions,
missing-run behaviour, validation, --lead_index and the retained --ld* options.

The configuration name pulls in the correct configuration csv file (e.g. NEMO_nc_slevel_viewer_config_AMM15.csv), 
which contains the (local) location of the model mesh file, the name of the gdept variable within the mesh, and 
the default z sliceing methodology (effectively whether model z or s levels). There are also regridding files for 
the AMM configs (these are in the github repo).

The configuration files will have to be changed to point to your local copy the mesh file.

The code does not (currently?) cope with mesh files with land suppression.

if passing any wildcards, embed in ""

You (currently) always need to provide the T grid files, but then can add other grids.

If the file name has the grid in it (grid_T.nc or gridT.nc), put a wildcard in place of the grid letter, 
and the U, V and W files are found automatically (for any dataset, see COMMAND_LINE_GUIDE.txt):

python NEMO_nc_slevel_viewer.py amm7  "/path/to/files*grid_?.nc"

Time can be controlled with the |< << < ■ > >> >| buttons (first, loop back, step back, stop, step forward, loop forward, last), as in ncview. 
Clicking anywhere else stops the playing and is actioned.

The Axis button cycles forwards with left-click and backwards with right-click:
Auto -> Equal -> Geo X -> Geo Y. Auto fills the map axes; Equal uses equal
longitude/latitude degree scaling. Geo X keeps longitude limits and adjusts
latitude limits; Geo Y keeps latitude limits and adjusts longitude limits.
The Geo modes approximate equal distances in kilometres at the central
latitude, using the axes' physical dimensions, without an extra canvas draw.

Example useage:
====================

Simple case
-------------

python NEMO_nc_slevel_viewer.py amm7  /path/to/file.nc


python NEMO_nc_slevel_viewer.py amm7  "/path/to/files*.nc"
  
flist_ammT=$(echo "/path/to/files*.nc")
python NEMO_nc_slevel_viewer.py amm7  "$flist_ammT" 


Advanced case
-------------

flist_amm15_T_1=$(echo "/path/to/amm15/files/amm15.grid_T.nc")
flist_amm15_U_1=$(echo "/path/to/amm15/files/amm15.grid_U.nc")
flist_amm15_V_1=$(echo "/path/to/amm15/files/amm15.grid_V.nc")
flist_amm7_T_1=$(echo "/path/to/amm7/files/amm7vx.grid_T.nc")
flist_amm7_U_1=$(echo "/path/to/amm7/files/amm7vx.grid_U.nc")
flist_amm7_V_1=$(echo "/path/to/amm7/files/amm7vx.grid_V.nc")


fig_fname_lab_amm15=OS44_amm15
fig_fname_lab_amm7=OS44_amm7



##AMM7 and BGC (ERSEM)
python /home/h01/hadjt/workspace/python3/NEMO_nc_slevel_viewer/NEMO_nc_slevel_viewer_dev.py amm7  "$flist_amm7_T_1"    --U_fname_lst "$flist_amm7_U_1" --V_fname_lst "$flist_amm7_V_1"  --fig_fname_lab $fig_fname_lab_amm7  
  

##AMM15 
python /home/h01/hadjt/workspace/python3/NEMO_nc_slevel_viewer/NEMO_nc_slevel_viewer_dev.py amm15  "$flist_amm15_T_1"    --U_fname_lst "$flist_amm15_U_1" --V_fname_lst "$flist_amm15_V_1"  --fig_fname_lab $fig_fname_lab_amm15 --thin 5