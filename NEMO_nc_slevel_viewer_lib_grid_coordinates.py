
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
    from .NEMO_nc_slevel_viewer_lib_argument_processing import create_empty_thd
except ImportError:
    from NEMO_nc_slevel_viewer_lib_argument_processing import create_empty_thd


def rotated_grid_transform(grid_in, option, SP_coor):
    """
    Transform lon/lat between a regular and a rotated-pole grid.

    Parameters
    ----------
    grid_in : tuple of (lon, lat)
        Longitudes and latitudes (degrees) to transform.
    option : int
        1 = regular to rotated, anything else = rotated to regular.
    SP_coor : array-like [lon, lat]
        Location of the rotated South Pole (degrees).

    Returns
    -------
    lon_new, lat_new : arrays
        Transformed longitude and latitude (degrees).

    Example
    -------
    >>> rot_lon, rot_lat = rotated_grid_transform((lon, lat), 1, SP_coor)
    """

    #https://gis.stackexchange.com/questions/10808/manually-transforming-rotated-lat-lon-to-regular-lat-lon/14445#14445


    lon = grid_in[0]
    lat = grid_in[1];

    lon = (lon*np.pi)/180; # Convert degrees to radians
    lat = (lat*np.pi)/180;

    SP_lon = SP_coor[0];
    SP_lat = SP_coor[1];

    theta = 90+SP_lat; # Rotation around y-axis
    phi = SP_lon; # Rotation around z-axis

    theta = (theta*np.pi)/180;
    phi = (phi*np.pi)/180; # Convert degrees to radians

    x = np.cos(lon)*np.cos(lat); # Convert from spherical to cartesian coordinates
    y = np.sin(lon)*np.cos(lat);
    z = np.sin(lat);

    if option == 1: # Regular -> Rotated

        x_new = np.cos(theta)*np.cos(phi)*x + np.cos(theta)*np.sin(phi)*y + np.sin(theta)*z;
        y_new = -np.sin(phi)*x + np.cos(phi)*y;
        z_new = -np.sin(theta)*np.cos(phi)*x - np.sin(theta)*np.sin(phi)*y + np.cos(theta)*z;

    else:  # Rotated -> Regular

        phi = -phi;
        theta = -theta;

        x_new = np.cos(theta)*np.cos(phi)*x + np.sin(phi)*y + np.sin(theta)*np.cos(phi)*z;
        y_new = -np.cos(theta)*np.sin(phi)*x + np.cos(phi)*y - np.sin(theta)*np.sin(phi)*z;
        z_new = -np.sin(theta)*x + np.cos(theta)*z;



    lon_new = np.arctan2(y_new,x_new); # Convert cartesian back to spherical coordinates
    lat_new = np.arcsin(z_new);

    lon_new = (lon_new*180)/np.pi; # Convert radians back to degrees
    lat_new = (lat_new*180)/np.pi;

    return lon_new,lat_new


def rotated_grid_from_amm15(lon_in,lat_in, SP_coor = np.array([ -2.5, -37.5])):
    """
    Convert AMM15 regular lon/lat to rotated-pole lon/lat (inputs are copied, not modified).

    Parameters
    ----------
    lon_in, lat_in : arrays
        Longitude and latitude (degrees).
    SP_coor : array-like [lon, lat]
        Rotated South Pole location (default is the AMM15 pole).

    Returns
    -------
    lon_new, lat_new : arrays
        Rotated-grid longitude and latitude.

    Example
    -------
    >>> rot_lon, rot_lat = rotated_grid_from_amm15(nav_lon, nav_lat)
    """
    lon_new,lat_new = rotated_grid_transform((lon_in.copy(),lat_in.copy()), 1, SP_coor)
    return lon_new,lat_new


def rotated_grid_to_amm15(lon_in,lat_in, SP_coor = np.array([ -2.5, -37.5])):
    """
    Convert rotated-pole lon/lat to AMM15 regular lon/lat (inputs are copied, not modified).

    Parameters
    ----------
    lon_in, lat_in : arrays
        Rotated-grid longitude and latitude (degrees).
    SP_coor : array-like [lon, lat]
        Rotated South Pole location (default is the AMM15 pole).

    Returns
    -------
    lon_old, lat_old : arrays
        Regular longitude and latitude.

    Example
    -------
    >>> lon, lat = rotated_grid_to_amm15(rot_lon, rot_lat)
    """
    lon_old,lat_old = rotated_grid_transform((lon_in.copy(),lat_in.copy()), 0, SP_coor)
    return lon_old,lat_old


def create_WW3_nn_weights(WW3_fname, NEMO_T_fname, outputfname, t_var='votemper'):
    """
    Create the nearest-neighbour index and mask file used to show WW3 sea points on the NEMO grid.

    Replaces the old script routine, and is fast (a k-d tree, rather than a loop over every
    NEMO point). For every NEMO grid cell it finds the nearest WW3 sea point, measured in
    degrees of lon/lat, as before. A new file is needed whenever the WW3 sea points change,
    e.g. for a new grid such as CO9P2. Use the result with --WW3_weights.

    Parameters
    ----------
    WW3_fname : str
        A WW3 file with a seapoint dimension and longitude/latitude (rotated pole) variables.
    NEMO_T_fname : str
        A NEMO T grid file with nav_lon, nav_lat and t_var, whose land mask is used.
    outputfname : str
        New netCDF file, holding NWS_WW3_nn_ind and AMM15_mask on (y, x).
    t_var : str
        2D or 3D variable on the NEMO grid whose first level/time is masked on land.

    Returns
    -------
    NWS_WW3_nn_ind, AMM15_mask : arrays (y, x)

    Example
    -------
    >>> create_WW3_nn_weights('20260829_amm15w.out_grd.00.-12.nc', 'gridT.nc', 'regrid_WW3_nn_mask.nc')
    """
    from scipy.spatial import cKDTree

    with Dataset(WW3_fname) as rootgrp:
        lon_WW3_raw = rootgrp.variables['longitude'][:]
        lat_WW3_raw = rootgrp.variables['latitude'][:]
        # rotated pole in the file is the north pole; the transform wants the south pole
        SP_coor = np.array([-2.5, -37.5])
        if 'rotated_pole' in rootgrp.variables:
            pole = rootgrp.variables['rotated_pole']
            SP_coor = np.array([float(pole.grid_north_pole_longitude) - 180., -float(pole.grid_north_pole_latitude)])
    lon_WW3, lat_WW3 = rotated_grid_to_amm15(np.asarray(lon_WW3_raw), np.asarray(lat_WW3_raw), SP_coor=SP_coor)

    with Dataset(NEMO_T_fname) as rootgrp:
        nav_lon = rootgrp.variables['nav_lon'][:]
        nav_lat = rootgrp.variables['nav_lat'][:]
        tdata = rootgrp.variables[t_var]
        T_mask = np.ma.getmaskarray(tdata[(0,) * (tdata.ndim - 2) + (slice(None), slice(None))])
    ny, nx = nav_lon.shape

    tree = cKDTree(np.column_stack([lat_WW3, lon_WW3]))
    _, nn_ind = tree.query(np.column_stack([np.asarray(nav_lat).ravel(), np.asarray(nav_lon).ravel()]))
    nn_ind = nn_ind.reshape(ny, nx)

    with Dataset(outputfname, 'w', format='NETCDF4') as rootgrp_out:
        rootgrp_out.createDimension('x', nx)
        rootgrp_out.createDimension('y', ny)
        rootgrp_out.n_seapoint = int(lon_WW3.size)
        ind_nc = rootgrp_out.createVariable('NWS_WW3_nn_ind', 'i4', ('y', 'x'), fill_value=-999., zlib=True)
        mask_nc = rootgrp_out.createVariable('AMM15_mask', 'i4', ('y', 'x'), fill_value=-999., zlib=True)
        ind_nc[:, :] = nn_ind
        mask_nc[:, :] = T_mask
    print('Output:', outputfname)
    return nn_ind, T_mask


def reduce_rotamm15_grid(nav_lon, nav_lat):
    """
    Reduce the 2D AMM15 lon/lat arrays to 1D axes in the rotated grid.

    Converts to rotated coordinates (using the module-level SP_coor) and
    averages over rows/columns, since the rotated grid is regular.

    Parameters
    ----------
    nav_lon, nav_lat : 2D arrays
        AMM15 longitude and latitude (ny, nx).

    Returns
    -------
    rot_lon_axis : 1D array (nx)
    rot_lat_axis : 1D array (ny)

    Example
    -------
    >>> rot_lon_axis, rot_lat_axis = reduce_rotamm15_grid(nav_lon, nav_lat)
    """
    lon_orig = nav_lon
    lat_orig = nav_lat
    lon_new,lat_new = rotated_grid_from_amm15(lon_orig.copy(),lat_orig.copy(),  SP_coor)

    rot_lon_axis = lon_new.mean(axis = 0)
    rot_lat_axis = lat_new.mean(axis = 1)

    return rot_lon_axis,rot_lat_axis


def testing_rot_pole(nav_lon, nav_lat):
    """
    Development test of the rotated-pole transforms (not used in normal operation).

    Round-trips a subsampled AMM15 grid through the rotation, prints a
    reference point (to compare with an online converter), plots the results,
    then drops into the debugger (pdb.set_trace).

    Parameters
    ----------
    nav_lon, nav_lat : 2D arrays
        AMM15 longitude and latitude.

    Example
    -------
    >>> testing_rot_pole(nav_lon, nav_lat)
    """
    import matplotlib.pyplot as plt
    lon_orig = nav_lon[::4,::4]
    lat_orig = nav_lat[::4,::4]
    #SP_coor = np.array([177.5-180.,-37.5,])
    lon_new,lat_new = rotated_grid_transform((lon_orig.copy(),lat_orig.copy()), 1, SP_coor)
    lon_old,lat_old = rotated_grid_transform((lon_new.copy(),lat_new.copy()), 0, SP_coor)
    ii,jj = 0,0
    print (RotNPole_lon,RotNPole_lat)
    print (lon_orig[jj,ii],lat_orig[jj,ii])
    print (lon_new[jj,ii]+360,lat_new[jj,ii])
    print (lon_old[jj,ii],lat_old[jj,ii])
    print('Tested with: https://agrimetsoft.com/Cordex%20Coordinate%20Rotation.aspx')
    print('Converted Longitude = 349.11')
    print('Converted Latitude = -7.29')

    lon_new,lat_new = rotated_grid_from_amm15(lon_orig.copy(),lat_orig.copy(),  SP_coor)
    lon_old,lat_old = rotated_grid_to_amm15(lon_new.copy(),lat_new.copy(),  SP_coor)

    plt.figure()
    plt.subplot(2,3,1)
    plt.pcolormesh(lon_orig)
    plt.colorbar()
    plt.contour(lon_orig,colors = 'k')
    plt.subplot(2,3,2)
    plt.pcolormesh(lon_new)
    plt.colorbar()
    plt.contour(lon_new,colors = 'k')
    plt.subplot(2,3,3)
    plt.pcolormesh(lon_old)
    plt.colorbar()
    plt.contour(lon_old,colors = 'k')
    plt.subplot(2,3,4)
    plt.pcolormesh(lat_orig)
    plt.colorbar()
    plt.contour(lat_orig,colors = 'k')
    plt.subplot(2,3,5)
    plt.pcolormesh(lat_new)
    plt.colorbar()
    plt.contour(lat_new,colors = 'k')
    plt.subplot(2,3,6)
    plt.pcolormesh(lat_old)
    plt.colorbar()
    plt.contour(lat_old,colors = 'k')


    plt.figure()
    plt.subplot(2,2,1)
    plt.plot(lon_new.T)
    plt.plot(lon_new.mean(axis = 0),'k', lw = 2)
    plt.subplot(2,2,2)
    plt.plot(lat_new)
    plt.plot(lat_new.mean(axis = 1),'k', lw = 2)
    plt.subplot(2,2,3)
    plt.plot(lon_new.T-lon_new.mean(axis = 0).reshape(365,1))
    plt.subplot(2,2,4)
    plt.plot(lat_new-lat_new.mean(axis = 1).reshape(337,1))
    plt.show()



    pdb.set_trace()


def lon_lat_to_str(lon,lat,lonlatstr_format = '%.2f'):
    """
    Format a longitude/latitude as strings, with degree signs and N/S/E/W.

    Parameters
    ----------
    lon, lat : float
        Longitude and latitude (degrees).
    lonlatstr_format : str
        Number format, e.g. '%.2f'.

    Returns
    -------
    lat_lon_str : str
        e.g. '57.40°N 10.67°E'.
    lonstr, latstr : str
        Individual strings, e.g. '10.67°E'.
    lat_lon_strfname : str
        Filename-safe version without degree signs, e.g. '57.40N_10.67E'.

    Example
    -------
    >>> lat_lon_str, lonstr, latstr, lat_lon_strfname = lon_lat_to_str(10.67, 57.4)
    """
    
    degree_sign= u'\N{DEGREE SIGN}'
    #pdb.set_trace()
    
    if lat>=0:
        latstr = (lonlatstr_format+'%sN')%(abs(lat),degree_sign)
        latstrfname = (lonlatstr_format+'N')%(abs(lat))
    else:
        latstr = (lonlatstr_format+'%sS')%(abs(lat),degree_sign)
        latstrfname = (lonlatstr_format+'S')%(abs(lat))
    
    if lon>=0:
        lonstr = (lonlatstr_format+'%sE')%(abs(lon),degree_sign)
        lonstrfname = (lonlatstr_format+'E')%(abs(lon))
    else:
        lonstr = (lonlatstr_format+'%sW')%(abs(lon),degree_sign)
        lonstrfname = (lonlatstr_format+'W')%(abs(lon))

    lat_lon_str = '%s %s'%(latstr, lonstr)
    lat_lon_strfname = '%s_%s'%(latstrfname, lonstrfname)

    return lat_lon_str,lonstr,latstr,lat_lon_strfname


def profile_line(xlim,ylim,nint = 2000,ni = 375,plotting = False):
    """
    Build a cross-section path between two grid points using only N/S/E/W steps.

    Points are interpolated between the end points, rounded to integers, and
    any diagonal steps are split into two horizontal/vertical steps.

    Parameters
    ----------
    xlim, ylim : sequences of 2 numbers
        Start and end grid indices in x and y.
    nint : int
        Number of interpolation points used for the first guess.
    ni : int
        Grid size used to combine the two indices into one value (must exceed
        the largest y index).
    plotting : bool
        Plot the intermediate steps.

    Returns
    -------
    i_out, j_out : 1D int arrays
        Grid indices along the path.

    Example
    -------
    >>> i_out, j_out = profile_line([10, 50], [20, 60])
    """

    # Create a cross-section between two points, containing only N/S/E/W segements.
    # Also give the direction of each segment, using the DIA/diadct.F90 convention (0:E,1:W,2:S,3:N)
    #   This is one shorter than the the points. it is zero padded at the end.
    #
    #                       Jonathan Tinker 02/09/2018
    #
    # ni = number of lat, perhaps should be nj. i.e.
    # AMM7: ni = 375
    # AMM15: ni = 375
    # ORCA25

    #plotting = False


    if plotting: plt.plot( xlim,ylim,'r')

    # First, simply interpolate 100 points between the line, and round them to integers - this is a simple first guess
    #   however, it will also include the occasional diagonal

    #i_int, j_int = np.linspace(xlim[0],xlim[1],nint),np.linspace(ylim[0],ylim[1],nint)
    #i_int, j_int = np.linspace(xlim[0],xlim[1],nint).astype('int'),np.linspace(ylim[0],ylim[1],nint).astype('int')
    i_int, j_int = np.linspace(xlim[0],xlim[1],nint).round().astype('int'),np.linspace(ylim[0],ylim[1],nint).round().astype('int')

    if plotting: plt.plot( i_int, j_int,'b.-')

    #Convert the integer indexes into a single value
    ij_int = i_int*ni + j_int

    if plotting: plt.plot(ij_int//ni,ij_int%ni, 'rx-')



    # initialise the output directions, and point array (with the first point)
    #dirn = []
    ij_out = []
    ij_out.append(ij_int[0])



    # Loop throug points.
    for ij in ij_int[1:]:
        #note the previous point, and different between it
        pij = ij_out[-1]
        dij = ij-ij_out[-1]


        # If there is no different, skip the point
        if dij in [0]:
            continue
        # If the difference is not horizontal or vertical, add a point (and direction)
        # to fill the gap first
        if dij in [ni-1,ni+1,-ni-1, -ni+1]:
            if dij in [ni-1,ni+1]:
                ij_out.append(pij+ni)
                #dirn.append(1)# West
            elif dij in [-ni-1, -ni+1]:
                ij_out.append(pij-ni)
                #dirn.append(0)# East
            else:
                print('should never stop here')
                pdb.set_trace()
        # if the dij is vertical or horizontal (or diagonal if added the point)
        # add the point
        if  dij in [ni-1,ni+1,-ni-1, -ni+1,ni,-ni,1,-1]:

            ij_out.append(ij)

            #if   dij ==   1: dirn.append(3)# North
            #elif dij ==  -1: dirn.append(2)# South
            #elif dij ==  ni: dirn.append(1)# West
            #elif dij == -ni: dirn.append(0)# East
            #else:
            #    print 'incorrect dir!'


    # convert the 1d index back to 2d indexes
    i_out,j_out = np.array(ij_out)//ni, np.array(ij_out)%ni


    # increment the direction with a zero at the end.
    #dirn.append(0)


    if plotting: plt.plot(i_out,j_out,'ms-')
    if plotting: plt.show()


    #print len(i_out),len(dirn)


    #exterally_calc_dirn = create_dir_from_path(i_out,j_out)


    #pdb.set_trace()
    return i_out,j_out#, exterally_calc_dirn


def jjii_from_lon_lat(lon_in, lat_in, lon_d_in,lat_d_in,config = 'orca12', predict_out_of_domain = False):
    """
    Find the nearest grid box (j, i) to a lon/lat, by minimum distance in degrees.

    Parameters
    ----------
    lon_in, lat_in : float
        Target longitude and latitude.
    lon_d_in, lat_d_in : 2D arrays
        Grid longitude and latitude (ny, nx).
    config : str
        Not used.
    predict_out_of_domain : bool
        If True, also return whether the point lies within about one grid
        box of the domain (distance to the nearest box < median diagonal grid spacing).

    Returns
    -------
    sel_jj, sel_ii : int
        Nearest grid indices (and valid_point : bool, if predict_out_of_domain).

    Example
    -------
    >>> jj, ii = jjii_from_lon_lat(-3.5, 52.0, nav_lon, nav_lat)
    >>> jj, ii, valid = jjii_from_lon_lat(-3.5, 52.0, nav_lon, nav_lat, predict_out_of_domain=True)
    """
    
    tmp_distmat = np.sqrt((lon_in - lon_d_in)**2 + (lat_in - lat_d_in)**2)


    sel_jj,sel_ii = tmp_distmat.argmin()//tmp_distmat.shape[1], tmp_distmat.argmin()%tmp_distmat.shape[1]

    if predict_out_of_domain: 
        # distance from point to nearest grid box
        mindist = tmp_distmat.min()
        #median diag grid box distance... 
        pred_med_diag_gridspace = np.median(np.sqrt((lon_d_in[1:,:-1] - lon_d_in[1:,1:] )**2 + (lat_d_in[:-1,1:] - lat_d_in[1:,1:])**2))
        
    
        # if the distance from point to nearest grid box (mindist) 
        # is less than the median diag grid box distance (pred_med_diag_gridspace)
        # the estimate is a valid point
        if mindist < pred_med_diag_gridspace:
            valid_point = True 
        else:
            valid_point = False     
        return sel_jj,sel_ii,valid_point
    else:
        return sel_jj,sel_ii


def load_xypos_dict(Dataset_lst,configd,config_fnames_dict):
    """
    Load the XYPOS files (mapping from a regular lon/lat grid to model grid indices) for each dataset.

    For each dataset whose config defines an 'xypos_file', all variables are
    read, grid minimum and spacing are added, and nearest-neighbour filled
    XPOS_NN / YPOS_NN fields are created. Other datasets get do_xypos = False.

    Parameters
    ----------
    Dataset_lst : list of str
        Dataset names, e.g. ['Dataset 1', 'Dataset 2'].
    configd : dict
        Configuration name for each dataset number.
    config_fnames_dict : dict
        File names for each configuration (may contain 'xypos_file').

    Returns
    -------
    dict
        xypos_dict[dataset_name] holding the XYPOS variables and 'do_xypos'.

    Example
    -------
    >>> xypos_dict = load_xypos_dict(Dataset_lst, configd, config_fnames_dict)
    """


    #from scipy.interpolate import griddata

    xypos_dict = {}
    
    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:]) # int(tmp_datstr[-1])
        tmpconfig = configd[th_d_ind]
        xypos_dict[tmp_datstr] = {}
        xypos_dict[tmp_datstr]['do_xypos'] = False
        
        if 'xypos_file' in config_fnames_dict[tmpconfig].keys():

            xypos_dict[tmp_datstr]['do_xypos'] = True
            rootgrp = Dataset(config_fnames_dict[tmpconfig]['xypos_file'], 'r')
            for xy_var in rootgrp.variables.keys(): xypos_dict[tmp_datstr][xy_var] = rootgrp.variables[xy_var][:]
            xypos_dict[tmp_datstr]['lon_min'] = xypos_dict[tmp_datstr]['LON'].min()
            xypos_dict[tmp_datstr]['lat_min'] = xypos_dict[tmp_datstr]['LAT'].min()
            xypos_dict[tmp_datstr]['dlon'] =  (np.diff(xypos_dict[tmp_datstr]['LON'][0,:])).mean()
            xypos_dict[tmp_datstr]['dlat'] =  (np.diff(xypos_dict[tmp_datstr]['LAT'][:,0])).mean()
            
            rootgrp.close()



            nxylat, nxylon = xypos_dict[tmp_datstr]['LAT'].shape
            xypos_mask =  np.ma.getmaskarray(xypos_dict[tmp_datstr]['XPOS'])

            xypos_xmat, xypos_ymat = np.meshgrid(np.arange(nxylon), np.arange(nxylat))

            points = (xypos_xmat[~xypos_mask], xypos_ymat[~xypos_mask])
            values_X = xypos_dict[tmp_datstr]['XPOS'][~xypos_mask]
            values_Y = xypos_dict[tmp_datstr]['YPOS'][~xypos_mask]

            
            xypos_dict[tmp_datstr]['XPOS_NN'] = griddata(points, values_X, (xypos_xmat, xypos_ymat), method='nearest')
            xypos_dict[tmp_datstr]['YPOS_NN'] = griddata(points, values_Y, (xypos_xmat, xypos_ymat), method='nearest')

    return xypos_dict


def load_xypos(xypos_fname):
    """
    Load a single XYPOS file (mapping from a regular lon/lat grid to model grid indices).

    Reads all variables, adds 'lon_min', 'lat_min', 'dlon', 'dlat' and
    nearest-neighbour filled 'XPOS_NN' / 'YPOS_NN' fields. 'do_xypos' is set True.

    Parameters
    ----------
    xypos_fname : str
        Path of the XYPOS netCDF file (variables LON, LAT, XPOS, YPOS).

    Returns
    -------
    dict
        The XYPOS fields for one dataset.

    Example
    -------
    >>> xypos_dict = load_xypos(config_fnames_dict[config]['xypos_file'])
    """
    #xypos_dict = {}
    #xypos_dict[tmp_datstr] =  load_xypos(config_fnames_dict[tmpconfig]['xypos_file'])
    #xypos_dict = load_xypos(xypos_fname)
            




    xypos_dict = {}

    xypos_dict['do_xypos'] = True
    rootgrp = Dataset(xypos_fname, 'r')
    for xy_var in rootgrp.variables.keys(): xypos_dict[xy_var] = rootgrp.variables[xy_var][:]
    xypos_dict['lon_min'] = xypos_dict['LON'].min()
    xypos_dict['lat_min'] = xypos_dict['LAT'].min()
    xypos_dict['dlon'] =  (np.diff(xypos_dict['LON'][0,:])).mean()
    xypos_dict['dlat'] =  (np.diff(xypos_dict['LAT'][:,0])).mean()
    
    rootgrp.close()



    nxylat, nxylon = xypos_dict['LAT'].shape
    xypos_mask =  np.ma.getmaskarray(xypos_dict['XPOS'])

    xypos_xmat, xypos_ymat = np.meshgrid(np.arange(nxylon), np.arange(nxylat))

    points = (xypos_xmat[~xypos_mask], xypos_ymat[~xypos_mask])
    values_X = xypos_dict['XPOS'][~xypos_mask]
    values_Y = xypos_dict['YPOS'][~xypos_mask]

    #plt.plot(points[0],points[1],'x')
    #plt.show()
    #pdb.set_trace()
    
    xypos_dict['XPOS_NN'] = griddata(points, values_X, (xypos_xmat, xypos_ymat), method='nearest')
    xypos_dict['YPOS_NN'] = griddata(points, values_Y, (xypos_xmat, xypos_ymat), method='nearest')

    return xypos_dict


def cut_down_xypos(xypos_dict, lonmin, latmin,lonmax, latmax):
    


    '''
    (Pdb) for ss in ['LON', 'LAT', 'XPOS', 'YPOS', 'lon_min', 'lat_min', 'dlon', 'dlat', 'XPOS_NN', 'YPOS_NN']:ss,xypos_dict[ss].shape
    ('LON', (1801, 3601))
    ('LAT', (1801, 3601))
    ('XPOS', (1801, 3601))
    ('YPOS', (1801, 3601))
    ('lon_min', ())
    ('lat_min', ())
    ('dlon', ())
    ('dlat', ())
    ('XPOS_NN', (1801, 3601))
    ('YPOS_NN', (1801, 3601))

    
    '''

    x0 = np.abs(xypos_dict['LON'][0,:]  - lonmin).argmin()-1
    y0 = np.abs(xypos_dict['LAT'][:,0] - latmin).argmin()-1
    x1 = np.abs(xypos_dict['LON'][0,:] - lonmax).argmin()+1
    y1 = np.abs(xypos_dict['LAT'][:,0]  - latmax).argmin()+1

    #pdb.set_trace()

    reduced_xypos_dict = {}
    
    reduced_xypos_dict['LON'] = xypos_dict['LON'][y0:y1+1,x0:x1+1]
    reduced_xypos_dict['LAT'] = xypos_dict['LAT'][y0:y1+1,x0:x1+1]
    reduced_xypos_dict['XPOS'] = xypos_dict['XPOS'][y0:y1+1,x0:x1+1]
    reduced_xypos_dict['YPOS'] = xypos_dict['YPOS'][y0:y1+1,x0:x1+1]
    reduced_xypos_dict['XPOS_NN'] = xypos_dict['XPOS_NN'][y0:y1+1,x0:x1+1]
    reduced_xypos_dict['dlon'] = xypos_dict['dlon']
    reduced_xypos_dict['dlat'] = xypos_dict['dlat']
    reduced_xypos_dict['lon_min'] = reduced_xypos_dict['LON'].min()
    reduced_xypos_dict['lat_min'] = reduced_xypos_dict ['LAT'].min()
    reduced_xypos_dict['do_xypos'] = xypos_dict['do_xypos']


    #pdb.set_trace()

    return reduced_xypos_dict


def int_ind_wgt_from_xypos(tmp_datstr,configd,xypos_dict, lon_d,lat_d, thd,rot_dict,loni,latj):
    """
    Interpolation indices and weights from one grid to another, using XYPOS.

    Unpacks the thinning/cut-out settings of a dataset and calls
    int_ind_wgt_from_xypos_func.

    Parameters
    ----------
    tmp_datstr : str
        Dataset name, e.g. 'Dataset 2'.
    configd : dict
        Configuration name of each dataset (not used here).
    xypos_dict : dict
        XYPOS fields for each dataset (from load_xypos_dict).
    lon_d, lat_d : dict
        Grid longitude and latitude for each dataset number.
    thd : dict
        Thinning and cut-out settings for each dataset number.
    rot_dict : dict
        Rotated grid information (not used here).
    loni, latj : array
        Target longitudes and latitudes.

    Returns
    -------
    sel_bl_jj_out, sel_bl_ii_out, NWS_wgt, sel_jj_out, sel_ii_out
        Bilinear indices (j, i), bilinear weights, and nearest-neighbour indices (j, i).

    Example
    -------
    >>> bl_jj, bl_ii, wgt, nn_jj, nn_ii = int_ind_wgt_from_xypos(
    ...     'Dataset 2', configd, xypos_dict, lon_d, lat_d, thd, rot_dict, loni, latj)
    """
    # use xypos to regrid between configs.

    #Numeric code of the dataset
    th_d_ind = int(tmp_datstr[8:])
    tmp_xypos_dict = xypos_dict[tmp_datstr]
    tmp_thd = thd[th_d_ind]
    tmp_thd_x0 = tmp_thd['x0']
    tmp_thd_y0 = tmp_thd['y0']
    tmp_thd_dx = tmp_thd['dx']
    tmp_thd_dy = tmp_thd['dy']
    tmp_thd_cutx0 = tmp_thd['cutx0']
    tmp_thd_cuty0 = tmp_thd['cuty0']
    #tmp_lat_d_2 = lat_d[2]
    #tmp_lon_d_2 = lon_d[2]
    tmp_lat_d_2 = lat_d[th_d_ind]
    tmp_lon_d_2 = lon_d[th_d_ind]
    #pdb.set_trace()

    sel_bl_jj_out, sel_bl_ii_out, NWS_wgt, sel_jj_out, sel_ii_out = int_ind_wgt_from_xypos_func(tmp_xypos_dict,
        loni,latj, tmp_lon_d_2,tmp_lat_d_2, tmp_thd_x0 = tmp_thd_x0,tmp_thd_y0 = tmp_thd_y0,tmp_thd_dx = tmp_thd_dx,tmp_thd_dy = tmp_thd_dy,tmp_thd_cutx0=tmp_thd_cutx0, tmp_thd_cuty0=tmp_thd_cuty0)

    return sel_bl_jj_out, sel_bl_ii_out, NWS_wgt, sel_jj_out, sel_ii_out


def int_ind_wgt_from_xypos_func(tmp_xypos_dict, loni,latj, tmp_lon_d_2,tmp_lat_d_2, tmp_thd_x0 = 0,tmp_thd_y0 = 0,tmp_thd_dx = 1,tmp_thd_dy = 1,tmp_thd_cutx0=0, tmp_thd_cuty0=0):
    '''
    #sel_bl_jj_out, sel_bl_ii_out, NWS_wgt, sel_jj_out, sel_ii_out = int_ind_wgt_from_xypos_func(tmp_xypos_dict, loni,latj, tmp_lon_d_2,tmp_lat_d_2, tmp_thd_x0 = 0,tmp_thd_y0 = 0,tmp_thd_dx = 1,tmp_thd_dy = 1):
    
    For a given lon and lat (loni, latj), find the ii,jj index of a given dataset.

    If the xypos files are available, use them, otherwise, the method depends on the config.                   
    '''

    


    test_plot = False
 
    #        test_plot = True
    if test_plot:
        plt.plot(loni.ravel(),latj.ravel(),'k.')
        plt.plot(tmp_lon_d_2.ravel(),tmp_lat_d_2.ravel(),'bx')

    # if using xypos files:
    
    #Find size of xypos and config lat arrays. 
    nxylat, nxylon = tmp_xypos_dict['LAT'].shape
    #ncurlat, ncurlon = lat_d[th_d_ind].shape
    ncurlat, ncurlon = tmp_lat_d_2.shape  
    ndatlat, ndatlon = loni.shape

    # find nearest grid box in the xypos arrays using a y = mx + c method
    # first for a given lon/lat array, find the index in the xypos file
    xy_i_ind = ((loni-tmp_xypos_dict['lon_min'])/tmp_xypos_dict['dlon']).astype('int')
    xy_j_ind = ((latj-tmp_xypos_dict['lat_min'])/tmp_xypos_dict['dlat']).astype('int')
    xy_i_ind = np.ma.minimum(np.ma.maximum(xy_i_ind,0),nxylon-1)
    xy_j_ind = np.ma.minimum(np.ma.maximum(xy_j_ind,0),nxylat-1)


    if test_plot:plt.plot(tmp_xypos_dict['LON'][xy_j_ind,xy_i_ind].ravel(), tmp_xypos_dict['LAT'][xy_j_ind,xy_i_ind].ravel(),'rx')

    # having found the index in the xypos file of the nearest grid box
    #   find its i,j for the Dataset 2 lon/lat array
    sel_ii_out = np.floor((tmp_xypos_dict['XPOS'][xy_j_ind,xy_i_ind] - tmp_thd_x0)/tmp_thd_dx).astype('int')
    sel_jj_out = np.floor((tmp_xypos_dict['YPOS'][xy_j_ind,xy_i_ind] - tmp_thd_y0)/tmp_thd_dy).astype('int')
    #pdb.set_trace()
    # As were in the indices of the Dataset 2 lon/lat array, we need to consider cut outs
    sel_ii_out-=tmp_thd_cutx0
    sel_jj_out-=tmp_thd_cuty0
    #
    #ensure its with the domain.
    sel_ii_out = np.ma.minimum(np.ma.maximum(sel_ii_out,0),ncurlon-1)
    sel_jj_out = np.ma.minimum(np.ma.maximum(sel_jj_out,0),ncurlat-1)

    if test_plot:plt.plot(tmp_lon_d_2[sel_jj_out,sel_ii_out].ravel(), tmp_lat_d_2[sel_jj_out,sel_ii_out].ravel(),'c+')


    test_sel_ii_out = sel_ii_out.copy()
    test_sel_jj_out = sel_jj_out.copy()
    


    # find nearest grid box in the xypos arrays using a y = mx + c method
    # first for a given lon/lat array, find the index in the xypos file
    #   treat this an a bilinear float, and as a nn int
    #   (indices in the xypos file)
    
    NWS_flt_ii_ind = ((loni-tmp_xypos_dict['lon_min'])/tmp_xypos_dict['dlon'])#.astype('int')
    NWS_flt_jj_ind = ((latj-tmp_xypos_dict['lat_min'])/tmp_xypos_dict['dlat'])#.astype('int')

    NWS_nn_ii_ind = NWS_flt_ii_ind.astype('int')
    NWS_nn_jj_ind = NWS_flt_jj_ind.astype('int')

    #make an array for the surrounding corners
    NWS_lrbt_dist = np.zeros((4,ndatlat, ndatlon), dtype = 'float')
    NWS_wgt = np.ma.zeros((4,ndatlat, ndatlon), dtype = 'float')

    NWS_bl_ii_ind = np.zeros((4,ndatlat, ndatlon), dtype = 'int')
    NWS_bl_jj_ind = np.zeros((4,ndatlat, ndatlon), dtype = 'int')

    # pick the indices for the surrounding corners
    #   (indices in the xypos file)
    NWS_bl_ii_ind[0,:,:] = np.floor(NWS_flt_ii_ind[:,:]).astype('int') # BL, BR, TL, TR
    NWS_bl_jj_ind[0,:,:] = np.floor(NWS_flt_jj_ind[:,:]).astype('int') # BL, BR, TL, TR
    NWS_bl_ii_ind[1,:,:] = np.ceil( NWS_flt_ii_ind[:,:]).astype('int') # BL, BR, TL, TR
    NWS_bl_jj_ind[1,:,:] = np.floor(NWS_flt_jj_ind[:,:]).astype('int') # BL, BR, TL, TR
    NWS_bl_ii_ind[2,:,:] = np.floor(NWS_flt_ii_ind[:,:]).astype('int') # BL, BR, TL, TR
    NWS_bl_jj_ind[2,:,:] = np.ceil( NWS_flt_jj_ind[:,:]).astype('int') # BL, BR, TL, TR
    NWS_bl_ii_ind[3,:,:] = np.ceil( NWS_flt_ii_ind[:,:]).astype('int') # BL, BR, TL, TR
    NWS_bl_jj_ind[3,:,:] = np.ceil( NWS_flt_jj_ind[:,:]).astype('int') # BL, BR, TL, TR

    # and the distace to them (in degrees within the XYPOS file)
    NWS_lrbt_dist[0,:,:] = (NWS_flt_ii_ind[:,:] - NWS_bl_ii_ind[0,:,:])/(NWS_bl_ii_ind[1,:,:] - NWS_bl_ii_ind[0,:,:]) # distance from left handside
    NWS_lrbt_dist[1,:,:] = (NWS_bl_ii_ind[1,:,:] - NWS_flt_ii_ind[:,:])/(NWS_bl_ii_ind[1,:,:] - NWS_bl_ii_ind[0,:,:]) # distance from right handside
    NWS_lrbt_dist[2,:,:] = (NWS_flt_jj_ind[:,:] - NWS_bl_jj_ind[0,:,:])/(NWS_bl_jj_ind[2,:,:] - NWS_bl_jj_ind[0,:,:]) # distance from bottom handside
    NWS_lrbt_dist[3,:,:] = (NWS_bl_jj_ind[2,:,:] - NWS_flt_jj_ind[:,:])/(NWS_bl_jj_ind[2,:,:] - NWS_bl_jj_ind[0,:,:]) # distance from top handside
    
    #################################################################################
    # to catch when NWS_flt_ii_ind%1 == 0
    #################################################################################
    NWS_lrbt_dist[0,:,:][NWS_bl_ii_ind[1,:,:] == NWS_bl_ii_ind[0,:,:]] = 0.5
    NWS_lrbt_dist[1,:,:][NWS_bl_ii_ind[1,:,:] == NWS_bl_ii_ind[0,:,:]] = 0.5
    NWS_lrbt_dist[2,:,:][NWS_bl_jj_ind[2,:,:] == NWS_bl_jj_ind[0,:,:]] = 0.5
    NWS_lrbt_dist[3,:,:][NWS_bl_jj_ind[2,:,:] == NWS_bl_jj_ind[0,:,:]] = 0.5
    #################################################################################
    
    NWS_wgt[0,:,:] = (NWS_lrbt_dist[1,:,:]*NWS_lrbt_dist[3,:,:]) # BL: dist to TR
    NWS_wgt[1,:,:] = (NWS_lrbt_dist[0,:,:]*NWS_lrbt_dist[3,:,:]) # BR: dist to TL
    NWS_wgt[2,:,:] = (NWS_lrbt_dist[1,:,:]*NWS_lrbt_dist[2,:,:]) # TL: dist to BR
    NWS_wgt[3,:,:] = (NWS_lrbt_dist[0,:,:]*NWS_lrbt_dist[2,:,:]) # TR: dist to BR
 

    '''
    if (np.floor(NWS_flt_ii_ind[:,:]) == np.ceil(NWS_flt_ii_ind[:,:])).any():
        print('NWS_flt_ii_ind%0 == 0')
        pdb.set_trace()
    if (np.floor(NWS_flt_jj_ind[:,:]) == np.ceil(NWS_flt_jj_ind[:,:])).any():
        print('NWS_flt_ii_ind%0 == 0')
        pdb.set_trace()
    '''

    #mask weightings
    NWS_bl_jj_ind_final,NWS_bl_ii_ind_final = np.ma.array(NWS_bl_jj_ind.copy()),np.ma.array(NWS_bl_ii_ind.copy())
    NWS_wgt[:,(NWS_bl_jj_ind_final<0).any(axis = 0)] = np.ma.masked
    NWS_wgt[:,(NWS_bl_ii_ind_final<0).any(axis = 0)] = np.ma.masked
    #NWS_wgt[:,(NWS_bl_jj_ind_final>=ndatlat).any(axis = 0)] = np.ma.masked
    #NWS_wgt[:,(NWS_bl_ii_ind_final>=ndatlon).any(axis = 0)] = np.ma.masked
    #NWS_wgt[:,(NWS_bl_jj_ind_final>=ncurlat).any(axis = 0)] = np.ma.masked
    #NWS_wgt[:,(NWS_bl_ii_ind_final>=ncurlon).any(axis = 0)] = np.ma.masked
    NWS_wgt[:,(NWS_bl_jj_ind_final>=nxylat).any(axis = 0)] = np.ma.masked
    NWS_wgt[:,(NWS_bl_ii_ind_final>=nxylon).any(axis = 0)] = np.ma.masked

    NWS_bl_jj_ind_final[NWS_wgt.mask == True] = 0
    NWS_bl_ii_ind_final[NWS_wgt.mask == True] = 0


    if test_plot:plt.plot(tmp_xypos_dict['LON'][NWS_bl_jj_ind_final,NWS_bl_ii_ind_final].ravel(), tmp_xypos_dict['LAT'][NWS_bl_jj_ind_final,NWS_bl_ii_ind_final].ravel(),'.') 

    '''
    NWS_nn_ii_ind = np.ma.minimum(np.ma.maximum(NWS_nn_ii_ind,0),ncurlon-1)
    NWS_nn_jj_ind = np.ma.minimum(np.ma.maximum(NWS_nn_jj_ind,0),ncurlat-1)

    NWS_bl_ii_ind_final = np.ma.minimum(np.ma.maximum(NWS_bl_ii_ind_final,0),ncurlon-1)
    NWS_bl_jj_ind_final = np.ma.minimum(np.ma.maximum(NWS_bl_jj_ind_final,0),ncurlat-1)
    '''

    #NWS_nn_ii_ind-=tmp_thd_cutx0
    #NWS_bl_ii_ind_final-=tmp_thd_cutx0
    #NWS_nn_jj_ind-=tmp_thd_cuty0
    #NWS_bl_jj_ind_final-=tmp_thd_cuty0
    
    NWS_nn_ii_ind = np.ma.minimum(np.ma.maximum(NWS_nn_ii_ind,0),nxylon-1)
    NWS_nn_jj_ind = np.ma.minimum(np.ma.maximum(NWS_nn_jj_ind,0),nxylat-1)

    NWS_bl_ii_ind = np.ma.minimum(np.ma.maximum(NWS_bl_ii_ind_final,0),nxylon-1)
    NWS_bl_jj_ind = np.ma.minimum(np.ma.maximum(NWS_bl_jj_ind_final,0),nxylat-1)


    #   ncurlat, ncurlon

    #pdb.set_trace()

    '''

    NWS_bl_ii_ind_out = np.floor((NWS_bl_ii_ind_final - tmp_thd_x0)).astype('int')  #/tmp_thd_dx).astype('int')
    NWS_bl_jj_ind_out = np.floor((NWS_bl_jj_ind_final - tmp_thd_y0)).astype('int')  #/tmp_thd_dy).astype('int')
    NWS_nn_ii_ind_out = np.floor((NWS_nn_ii_ind - tmp_thd_x0)).astype('int')  #/tmp_thd_dx).astype('int')
    NWS_nn_jj_ind_out = np.floor((NWS_nn_jj_ind - tmp_thd_y0)).astype('int')  #/tmp_thd_dy).astype('int')

    '''
    NWS_bl_jj_ind_out,NWS_bl_ii_ind_out = NWS_bl_jj_ind,NWS_bl_ii_ind
    NWS_nn_jj_ind_out,NWS_nn_ii_ind_out = NWS_nn_jj_ind,NWS_nn_ii_ind

    #return NWS_bl_jj_ind_out, NWS_bl_ii_ind_out, NWS_wgt, NWS_nn_jj_ind_out, NWS_nn_ii_ind_out
    
    if test_plot:plt.plot(tmp_xypos_dict['LON'][NWS_bl_jj_ind,NWS_bl_ii_ind].ravel(), tmp_xypos_dict['LAT'][NWS_bl_jj_ind,NWS_bl_ii_ind].ravel(),'.') 
    if test_plot:plt.plot(tmp_xypos_dict['LON'][NWS_nn_jj_ind,NWS_nn_ii_ind].ravel(), tmp_xypos_dict['LAT'][NWS_nn_jj_ind,NWS_nn_ii_ind].ravel(),'.') 

    sel_ii_out = np.floor((tmp_xypos_dict['XPOS'][NWS_nn_jj_ind_out,NWS_nn_ii_ind_out] - tmp_thd_x0)/tmp_thd_dx).astype('int')
    sel_jj_out = np.floor((tmp_xypos_dict['YPOS'][NWS_nn_jj_ind_out,NWS_nn_ii_ind_out] - tmp_thd_y0)/tmp_thd_dy).astype('int')
    sel_ii_out-=tmp_thd_cutx0
    sel_jj_out-=tmp_thd_cuty0
    #
    sel_ii_out = np.ma.minimum(np.ma.maximum(sel_ii_out,0),ncurlon-1)
    sel_jj_out = np.ma.minimum(np.ma.maximum(sel_jj_out,0),ncurlat-1)

    sel_bl_ii_out = np.floor((tmp_xypos_dict['XPOS'][NWS_bl_jj_ind_out,NWS_bl_ii_ind_out] - tmp_thd_x0)/tmp_thd_dx).astype('int')
    sel_bl_jj_out = np.floor((tmp_xypos_dict['YPOS'][NWS_bl_jj_ind_out,NWS_bl_ii_ind_out] - tmp_thd_y0)/tmp_thd_dy).astype('int')
    sel_bl_ii_out-=tmp_thd_cutx0
    sel_bl_jj_out-=tmp_thd_cuty0
    #
    sel_bl_ii_out = np.ma.minimum(np.ma.maximum(sel_bl_ii_out,0),ncurlon-1)
    sel_bl_jj_out = np.ma.minimum(np.ma.maximum(sel_bl_jj_out,0),ncurlat-1)


    if test_plot:plt.plot(tmp_lon_d_2[sel_jj_out,sel_ii_out].ravel(), tmp_lat_d_2[sel_jj_out,sel_ii_out].ravel(),'+')
    if test_plot:plt.plot(tmp_lon_d_2[sel_bl_jj_out,sel_bl_ii_out].ravel(), tmp_lat_d_2[sel_bl_jj_out,sel_bl_ii_out].ravel(),'x')


    ##   check that all points are inside available data - otherwise skip
    edge_ii = np.concatenate((tmp_lon_d_2[0,:], tmp_lon_d_2[:,-1], tmp_lon_d_2[-1,::-1], tmp_lon_d_2[::-1,0]))
    edge_jj = np.concatenate((tmp_lat_d_2[0,:], tmp_lat_d_2[:,-1], tmp_lat_d_2[-1,::-1], tmp_lat_d_2[::-1,0]))
    polygon = [[edii,edjj] for edii,edjj in zip(edge_ii,edge_jj)]
    points = np.array(([loni.ravel(),latj.ravel()])).T

    # https://stackoverflow.com/questions/36399381/whats-the-fastest-way-of-checking-if-a-point-is-inside-a-polygon-in-python

    import matplotlib.path as mpltPath

    path = mpltPath.Path(polygon)
    inside2 = path.contains_points(points)
    
    mask_out_of_area =  inside2.reshape(latj.shape) == False
    
    NWS_wgt.mask = NWS_wgt.mask | np.repeat(mask_out_of_area[np.newaxis],4,axis = 0)

    #pdb.set_trace()




    #sel_ii_out-=tmp_thd_cutx0
    #sel_jj_out-=tmp_thd_cuty0
    #sel_bl_ii_out-=tmp_thd_cutx0
    #sel_bl_jj_out-=tmp_thd_cuty0

    return sel_bl_jj_out, sel_bl_ii_out, NWS_wgt, sel_jj_out, sel_ii_out


def ind_from_lon_lat(tmp_datstr,configd,xypos_dict, lon_d,lat_d, thd,rot_dict,loni,latj, XYPOS_ind_extended_NN = True,meth = 'bilin', verbose = False):
    '''
    For a given lon and lat (loni, latj), find the ii,jj index of a given dataset.

    If the xypos files are available, use them, otherwise, the method depends on the config.                   
    
    
    '''
    XYPOS_ind_extended_NN = True


    #meth = 'nearest'


    #Numeric code of the dataset
    th_d_ind = int(tmp_datstr[8:])
    #pdb.set_trace() 
    # if using xypos files:
    if xypos_dict[tmp_datstr]['do_xypos'] == True:
        
        #Find size of xypos and config lat arrays. 
        nxylat, nxylon = xypos_dict[tmp_datstr]['LAT'].shape
        ndatlat, ndatlon = lat_d[th_d_ind].shape

        # find nearest grid box in the xypos arrays using a y = mx + c method
        xy_i_ind = ((loni-xypos_dict[tmp_datstr]['lon_min'])/xypos_dict[tmp_datstr]['dlon']).astype('int')
        xy_j_ind = ((latj-xypos_dict[tmp_datstr]['lat_min'])/xypos_dict[tmp_datstr]['dlat']).astype('int')

        #is point in the xypos array?
        xy_in_xypos_arr = (xy_i_ind >= 0) & (xy_i_ind <= nxylon-1) & (xy_j_ind >= 0) & (xy_j_ind <= nxylat-1)

        #ensure the indices are in the array
        xy_i_ind = np.ma.minimum(np.ma.maximum(xy_i_ind,0),nxylon-1)
        xy_j_ind = np.ma.minimum(np.ma.maximum(xy_j_ind,0),nxylat-1)




        '''
        print(xypos_dict[tmp_datstr]['LON'][xy_j_ind,xy_i_ind],loni,xypos_dict[tmp_datstr]['XPOS'][xy_j_ind,xy_i_ind])
        print(xypos_dict[tmp_datstr]['LAT'][xy_j_ind,xy_i_ind],latj,xypos_dict[tmp_datstr]['YPOS'][xy_j_ind,xy_i_ind])

        '''

        #pdb.set_trace()
        # Convert indices to lon and lats with the XYPOS file
        #
        try:
            # default output of True
            xy_xypos_arr_unmasked = np.ones(xypos_dict[tmp_datstr]['XPOS'][xy_j_ind,xy_i_ind].shape).astype('bool')

            # if its a masked array
            if np.ma.isMA(xypos_dict[tmp_datstr]['XPOS']):
                # if its a single value, just use the mask
                if xypos_dict[tmp_datstr]['XPOS'].size==1:
                    xy_xypos_arr_unmasked = xypos_dict[tmp_datstr]['XPOS'].mask == False
                else:
                    # if its not a single value, and the mask the same size, use the correct value in the mask.
                    if xypos_dict[tmp_datstr]['XPOS'].size == xypos_dict[tmp_datstr]['XPOS'].mask.size:
                        xy_xypos_arr_unmasked = xypos_dict[tmp_datstr]['XPOS'].mask[xy_j_ind,xy_i_ind] == False
                    else:
                        # if its not a single value, but the mask is use the mask.
                        xy_xypos_arr_unmasked = xypos_dict[tmp_datstr]['XPOS'].mask == False


        except:
            print("need to handle unmasked xypos_dict[tmp_datstr]['XPOS']")
            pdb.set_trace()

        sel_valid_out = xy_in_xypos_arr & xy_xypos_arr_unmasked

        if meth == 'nearest':
            
            #xy_xypos_arr_unmasked = xypos_dict[tmp_datstr]['XPOS'][xy_j_ind,xy_i_ind].mask == False

            #xy_in_xypos_arr & xy_xypos_arr_unmasked

            #pdb.set_trace()


            if XYPOS_ind_extended_NN:
                #Use XYPOS ind array extended with a nearest neighbour interpolation - so no masked values
                sel_ii_out = np.floor((xypos_dict[tmp_datstr]['XPOS_NN'][xy_j_ind,xy_i_ind] - thd[th_d_ind]['x0'] - thd[th_d_ind]['cutx0'] )/thd[th_d_ind]['dx']).astype('int')
                sel_jj_out = np.floor((xypos_dict[tmp_datstr]['YPOS_NN'][xy_j_ind,xy_i_ind] - thd[th_d_ind]['y0'] - thd[th_d_ind]['cuty0'])/thd[th_d_ind]['dy']).astype('int')
            else:
                sel_ii_out = np.floor((xypos_dict[tmp_datstr]['XPOS'][xy_j_ind,xy_i_ind] - thd[th_d_ind]['x0'] - thd[th_d_ind]['cutx0'])/thd[th_d_ind]['dx']).astype('int')
                sel_jj_out = np.floor((xypos_dict[tmp_datstr]['YPOS'][xy_j_ind,xy_i_ind] - thd[th_d_ind]['y0'] - thd[th_d_ind]['cuty0'])/thd[th_d_ind]['dy']).astype('int')
            #pdb.set_trace()
            
        elif meth == 'bilin':


            # xypos i,j flt indexes for a given lon/lat
            xy_i_ind_flt = ((loni-xypos_dict[tmp_datstr]['lon_min'])/xypos_dict[tmp_datstr]['dlon'])
            xy_j_ind_flt = ((latj-xypos_dict[tmp_datstr]['lat_min'])/xypos_dict[tmp_datstr]['dlat'])
            if verbose: print(xy_i_ind_flt,xy_j_ind_flt)

            # previous and subsequent xypos indices with ceil and floor
            #try:
            '''
            xy_i_ind_flt_0 = int(np.floor(xy_i_ind_flt))
            xy_i_ind_flt_1 = int(np.ceil(xy_i_ind_flt))
            xy_j_ind_flt_0 = int(np.floor(xy_j_ind_flt))
            xy_j_ind_flt_1 = int(np.ceil(xy_j_ind_flt))
            '''
            #except:
            xy_i_ind_flt_0 = (np.floor(xy_i_ind_flt)).astype('int')
            xy_i_ind_flt_1 = (np.ceil(xy_i_ind_flt)).astype('int')
            xy_j_ind_flt_0 = (np.floor(xy_j_ind_flt)).astype('int')
            xy_j_ind_flt_1 = (np.ceil(xy_j_ind_flt)).astype('int')
            if verbose: print(xy_i_ind_flt_0,xy_i_ind_flt_1,xy_j_ind_flt_0,xy_j_ind_flt_1)

            # ensure the indices are within the xypos matrix
            xy_i_ind_flt_0 = np.ma.minimum(np.ma.maximum(xy_i_ind_flt_0,0),nxylon-1)
            xy_j_ind_flt_0 = np.ma.minimum(np.ma.maximum(xy_j_ind_flt_0,0),nxylat-1)
            xy_i_ind_flt_1 = np.ma.minimum(np.ma.maximum(xy_i_ind_flt_1,0),nxylon-1)
            xy_j_ind_flt_1 = np.ma.minimum(np.ma.maximum(xy_j_ind_flt_1,0),nxylat-1)
            if verbose: print(xy_i_ind_flt_0,xy_i_ind_flt_1,xy_j_ind_flt_0,xy_j_ind_flt_1)

            # distance from flt ind and edges 
            xy_i_ind_flt_d = xy_i_ind_flt_1 - xy_i_ind_flt_0
            xy_j_ind_flt_d = xy_j_ind_flt_1 - xy_j_ind_flt_0
            if verbose: print(xy_i_ind_flt_d,xy_j_ind_flt_d)

            # Distance from flt index to grid box edges (horiz and vert)
            '''
            xy_lrbt_dist_0 = (xy_i_ind_flt - xy_i_ind_flt_0)/(xy_i_ind_flt_d) # from left
            xy_lrbt_dist_1 = (xy_i_ind_flt_1 - xy_i_ind_flt)/(xy_i_ind_flt_d) # from right
            xy_lrbt_dist_2 = (xy_j_ind_flt - xy_j_ind_flt_0)/(xy_j_ind_flt_d) # from bottom
            xy_lrbt_dist_3 = (xy_j_ind_flt_1 - xy_j_ind_flt)/(xy_j_ind_flt_d) # from top
            '''

            xy_lrbt_dist_0 = np.array((xy_i_ind_flt - xy_i_ind_flt_0)/(xy_i_ind_flt_d)) # from left
            xy_lrbt_dist_1 = np.array((xy_i_ind_flt_1 - xy_i_ind_flt)/(xy_i_ind_flt_d)) # from right
            xy_lrbt_dist_2 = np.array((xy_j_ind_flt - xy_j_ind_flt_0)/(xy_j_ind_flt_d)) # from bottom
            xy_lrbt_dist_3 = np.array((xy_j_ind_flt_1 - xy_j_ind_flt)/(xy_j_ind_flt_d)) # from top
            if verbose: print(xy_lrbt_dist_0,xy_lrbt_dist_1,xy_lrbt_dist_2,xy_lrbt_dist_3,xy_lrbt_dist_0+xy_lrbt_dist_1,xy_lrbt_dist_2+xy_lrbt_dist_3 )

            # if the flt ind is exactly an int, floor and ceil is the same, and so the xy_i_ind_flt_d == 0
            #       if so, set weighting to 0.5 (otherwise nan and masked)
            '''
            if xy_i_ind_flt_d == 0:
                xy_lrbt_dist_0 = 0.5
                xy_lrbt_dist_1 = 0.5
            if xy_j_ind_flt_d == 0:
                xy_lrbt_dist_2 = 0.5
                xy_lrbt_dist_3 = 0.5
            '''
            xy_lrbt_dist_0[xy_i_ind_flt_d==0] = 0.5
            xy_lrbt_dist_1[xy_i_ind_flt_d==0] = 0.5
            xy_lrbt_dist_2[xy_j_ind_flt_d==0] = 0.5
            xy_lrbt_dist_3[xy_j_ind_flt_d==0] = 0.5

            if verbose: print(xy_lrbt_dist_0,xy_lrbt_dist_1,xy_lrbt_dist_2,xy_lrbt_dist_3,xy_lrbt_dist_0+xy_lrbt_dist_1,xy_lrbt_dist_2+xy_lrbt_dist_3)


            # Weightings for each of the edges.
            xy_wgt_0 = xy_lrbt_dist_1*xy_lrbt_dist_3 # BL: dist to TR
            xy_wgt_1 = xy_lrbt_dist_0*xy_lrbt_dist_3 # BR: dist to TL
            xy_wgt_2 = xy_lrbt_dist_1*xy_lrbt_dist_2 # TL: dist to BR
            xy_wgt_3 = xy_lrbt_dist_0*xy_lrbt_dist_2 # TR: dist to BR
            if verbose: print(xy_wgt_0,xy_wgt_1,xy_wgt_2,xy_wgt_3,xy_wgt_0+xy_wgt_1+xy_wgt_2+xy_wgt_3 )

            #if (xy_wgt_0 + xy_wgt_1 + xy_wgt_2 + xy_wgt_3) != 1:
            #try:
                #if np.isclose(xy_wgt_0 + xy_wgt_1 + xy_wgt_2 + xy_wgt_3, 1) == False:
            if np.isclose(xy_wgt_0 + xy_wgt_1 + xy_wgt_2 + xy_wgt_3, 1).all() == False:
            
                print('XYPOS Weigthing not adding to 1', (xy_wgt_0 + xy_wgt_1 + xy_wgt_2 + xy_wgt_3))
                pdb.set_trace()
            #except:
            #    pdb.set_trace()

            # (BL lon*BL wgt) + (BR lon*BR wgt) + (TL lon*TL wgt) + (TR lon*TR wgt)
            if XYPOS_ind_extended_NN:
                #Use XYPOS ind array extended with a nearest neighbour interpolation - so no masked values
                sel_ii_out_flt = xypos_dict[tmp_datstr]['XPOS_NN'][xy_j_ind_flt_0,xy_i_ind_flt_0]*xy_wgt_0 + xypos_dict[tmp_datstr]['XPOS_NN'][xy_j_ind_flt_0,xy_i_ind_flt_1]*xy_wgt_1 + xypos_dict[tmp_datstr]['XPOS_NN'][xy_j_ind_flt_1,xy_i_ind_flt_0]*xy_wgt_2 + xypos_dict[tmp_datstr]['XPOS_NN'][xy_j_ind_flt_1,xy_i_ind_flt_1]*xy_wgt_3
                sel_jj_out_flt = xypos_dict[tmp_datstr]['YPOS_NN'][xy_j_ind_flt_0,xy_i_ind_flt_0]*xy_wgt_0 + xypos_dict[tmp_datstr]['YPOS_NN'][xy_j_ind_flt_0,xy_i_ind_flt_1]*xy_wgt_1 + xypos_dict[tmp_datstr]['YPOS_NN'][xy_j_ind_flt_1,xy_i_ind_flt_0]*xy_wgt_2 + xypos_dict[tmp_datstr]['YPOS_NN'][xy_j_ind_flt_1,xy_i_ind_flt_1]*xy_wgt_3
            else:
                sel_ii_out_flt = xypos_dict[tmp_datstr]['XPOS'][xy_j_ind_flt_0,xy_i_ind_flt_0]*xy_wgt_0 + xypos_dict[tmp_datstr]['XPOS'][xy_j_ind_flt_0,xy_i_ind_flt_1]*xy_wgt_1 + xypos_dict[tmp_datstr]['XPOS'][xy_j_ind_flt_1,xy_i_ind_flt_0]*xy_wgt_2 + xypos_dict[tmp_datstr]['XPOS'][xy_j_ind_flt_1,xy_i_ind_flt_1]*xy_wgt_3
                sel_jj_out_flt = xypos_dict[tmp_datstr]['YPOS'][xy_j_ind_flt_0,xy_i_ind_flt_0]*xy_wgt_0 + xypos_dict[tmp_datstr]['YPOS'][xy_j_ind_flt_0,xy_i_ind_flt_1]*xy_wgt_1 + xypos_dict[tmp_datstr]['YPOS'][xy_j_ind_flt_1,xy_i_ind_flt_0]*xy_wgt_2 + xypos_dict[tmp_datstr]['YPOS'][xy_j_ind_flt_1,xy_i_ind_flt_1]*xy_wgt_3
           
            sel_ii_out_flt-=thd[th_d_ind]['cutx0'] #JT 
            sel_jj_out_flt-=thd[th_d_ind]['cuty0'] #JT 



            sel_ii_out = np.floor((sel_ii_out_flt - thd[th_d_ind]['x0'])/thd[th_d_ind]['dx']).astype('int')
            sel_jj_out = np.floor((sel_jj_out_flt - thd[th_d_ind]['y0'])/thd[th_d_ind]['dy']).astype('int')



            if verbose: print(sel_ii_out_flt,sel_jj_out_flt)
            # round and set to ind.
            #sel_ii_out = np.round(sel_ii_out_flt).astype('int')
            #sel_jj_out = np.round(sel_jj_out_flt).astype('int')
            if verbose: print(sel_ii_out,sel_jj_out)

        else:
            print('meth not recogised:', meth)
            pdb.set_trace()
        #JT sel_ii_out-=thd[th_d_ind]['cutx0']
        #JT sel_jj_out-=thd[th_d_ind]['cuty0']


        #Offset added as selected grid box is adjacent the clicked grid box
        #sel_ii_out-=1
        #sel_jj_out-=1
        
        #ensure the indices are in the array
        sel_ii_out = np.ma.minimum(np.ma.maximum(sel_ii_out,0),ndatlon-1)
        sel_jj_out = np.ma.minimum(np.ma.maximum(sel_jj_out,0),ndatlat-1)


        #loni,latj,lon_d[th_d_ind][sel_jj_out,sel_ii_out],lat_d[th_d_ind][sel_jj_out,sel_ii_out]
        #loni,latj,lon_d[1][sel_jj_out,sel_ii_out],lat_d[1][sel_jj_out,sel_ii_out]

    else:
        

        if configd[th_d_ind].upper() in ['AMM7','GULF18']:
            lon = lon_d[th_d_ind][0,:]
            lat = lat_d[th_d_ind][:,0]
                
            sel_ii_out = (np.abs(lon[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']] - loni)).argmin()
            sel_jj_out = (np.abs(lat[thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']] - latj)).argmin()

        elif configd[th_d_ind].upper() in ['AMM15','CO9P2']:
            lon_mat_rot, lat_mat_rot  = rotated_grid_from_amm15(loni,latj)
            #sel_ii_out = np.minimum(np.maximum( np.round((lon_mat_rot - lon_rotamm15[thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].min())/(dlon_rotamm15*thd[th_d_ind]['dx'])).astype('int') ,0),nlon_rotamm15//thd[th_d_ind]['dx']-1)
            #sel_jj_out = np.minimum(np.maximum( np.round((lat_mat_rot - lat_rotamm15[thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']].min())/(dlat_rotamm15*thd[th_d_ind]['dx'])).astype('int') ,0),nlat_rotamm15//thd[th_d_ind]['dx']-1)
            sel_ii_out = np.minimum(np.maximum( np.round((lon_mat_rot - rot_dict[configd[1]]['lon_rot'][thd[th_d_ind]['x0']:thd[th_d_ind]['x1']:thd[th_d_ind]['dx']].min())/(rot_dict[configd[1]]['dlon']*thd[th_d_ind]['dx'])).astype('int') ,0),rot_dict[configd[1]]['nlon']//thd[th_d_ind]['dx']-1)
            sel_jj_out = np.minimum(np.maximum( np.round((lat_mat_rot - rot_dict[configd[1]]['lat_rot'][thd[th_d_ind]['y0']:thd[th_d_ind]['y1']:thd[th_d_ind]['dy']].min())/(rot_dict[configd[1]]['dlat']*thd[th_d_ind]['dx'])).astype('int') ,0),rot_dict[configd[1]]['nlat']//thd[th_d_ind]['dx']-1)
        elif configd[th_d_ind].upper() in ['ORCA025','ORCA025EXT','ORCA12','ORCA025ICE','ORCA12ICE']:
            sel_dist_mat = np.sqrt((lon_d[th_d_ind][:,:] - loni)**2 + (lat_d[th_d_ind][:,:] - latj)**2 )
            sel_jj_out,sel_ii_out = sel_dist_mat.argmin()//sel_dist_mat.shape[th_d_ind], sel_dist_mat.argmin()%sel_dist_mat.shape[th_d_ind]

        else:
            print('config not supported:', configd[th_d_ind], 'Using brute force')
            sel_dist_mat = np.sqrt((lon_d[th_d_ind][:,:] - loni)**2 + (lat_d[th_d_ind][:,:] - latj)**2 )
            sel_jj_out,sel_ii_out = sel_dist_mat.argmin()//sel_dist_mat.shape[th_d_ind], sel_dist_mat.argmin()%sel_dist_mat.shape[th_d_ind]

            #pdb.set_trace()

    if np.ma.is_masked((sel_jj_out*sel_ii_out).any()):
        print('XYPOS indices are masked')
        pdb.set_trace()

    return sel_jj_out,sel_ii_out,sel_valid_out


def ind_from_lon_lat_ext(xypos_dict,AMM,nav_lon,nav_lat,tmplon, tmplat):
    # function to use ind_from_lon_lat outside NEMO_nc_slevel_viewer evironment.
    '''
    if AMM.lower() == 'amm15':
        xypos_fname = '/data/users/jonathan.tinker/reffiles/NEMO_nc_slevel_viewer/AMM15/xypos_amm15_dlonlat_0.050000.nc'
    elif AMM.lower() == 'amm7':
        xypos_file = '/data/users/jonathan.tinker/reffiles/NEMO_nc_slevel_viewer/AMM7/xypos_amm7.nc'
    elif AMM.lower() == 'co9p2':
        xypos_file = '/data/users/jonathan.tinker/reffiles/NEMO_nc_slevel_viewer/CO9p2/xypos_amm15.nc'
    
    from NEMO_nc_slevel_viewer_lib import load_xypos,ind_from_lon_lat_ext
    
    xypos_dict = load_xypos(xypos_fname)


    ind_from_lon_lat_ext(xypos_dict,AMM,nav_lon,nav_lat,tmplon, tmplat)


    '''
    #xypos_fname = 
    # xypos_dict = load_xypos(xypos_fname)

    thd = create_empty_thd(['Dataset 1'])# {1:{'cutx0':0,}}
    
    sel_jj,sel_ii,sel_valid_out = ind_from_lon_lat('Dataset 1',{1:AMM},{'Dataset 1':xypos_dict}, {1:nav_lon},{1:nav_lat}, thd,None,tmplon, tmplat)
    
    return sel_jj,sel_ii,sel_valid_out


def lonlat_iijj_amm15(loni_in,latj_in):
    """
    Convert lon/lat to indices on the regular rotated AMM15 grid.

    Note: this imports rotated_grid_from_amm15 and reduce_rotamm15_grid from an
    external 'rotated_pole_grid' module, and calls reduce_rotamm15_grid with no
    arguments, so it needs that module on the path.

    Parameters
    ----------
    loni_in, latj_in : array-like
        Longitude and latitude (degrees); may be arrays.

    Returns
    -------
    ii, jj : int arrays
        Rotated-grid x and y indices, clipped to the grid.

    Example
    -------
    >>> ii, jj = lonlat_iijj_amm15(lon_array, lat_array)
    """
    
    loni,latj  =np.ma.array(loni_in),np.ma.array(latj_in)
    from rotated_pole_grid import rotated_grid_from_amm15,reduce_rotamm15_grid #rotated_grid_to_amm15, 
    lon_rotamm15,lat_rotamm15 = reduce_rotamm15_grid()

    dlon_rotamm15 = (np.diff(lon_rotamm15)).mean()
    dlat_rotamm15 = (np.diff(lat_rotamm15)).mean()
    nlon_rotamm15 = lon_rotamm15.size
    nlat_rotamm15 = lat_rotamm15.size

    #do this for each set of loni and lati you need to convert... 
    # these can be arrays
    lon_mat_rot, lat_mat_rot  = rotated_grid_from_amm15(loni,latj)
    ii = np.minimum(np.maximum(np.round((lon_mat_rot - lon_rotamm15.min())/dlon_rotamm15).astype('int'),0),nlon_rotamm15-1)
    jj = np.minimum(np.maximum(np.round((lat_mat_rot - lat_rotamm15.min())/dlat_rotamm15).astype('int'),0),nlat_rotamm15-1)

    return ii,jj



__all__ = ['rotated_grid_transform', 'rotated_grid_from_amm15', 'rotated_grid_to_amm15', 'create_WW3_nn_weights', 'reduce_rotamm15_grid', 'testing_rot_pole', 'lon_lat_to_str', 'profile_line', 'jjii_from_lon_lat', 'load_xypos_dict', 'load_xypos', 'cut_down_xypos', 'int_ind_wgt_from_xypos', 'int_ind_wgt_from_xypos_func', 'ind_from_lon_lat', 'ind_from_lon_lat_ext', 'lonlat_iijj_amm15']
