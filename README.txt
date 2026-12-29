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

When running at the command line, at the very least, you need to give the configuration your using 
(AMM7, AMM15, CO9p2, ORCA12, ORCA025) and some NEMO NC files. 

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