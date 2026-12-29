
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

try:
    from .NEMO_nc_slevel_viewer_lib_grid_coordinates import ind_from_lon_lat
except ImportError:
    from NEMO_nc_slevel_viewer_lib_grid_coordinates import ind_from_lon_lat


RotNPole_lon = 177.5
RotNPole_lat = 37.5
RotSPole_lon = RotNPole_lon-180
RotSPole_lat = RotNPole_lat*-1
NP_coor = np.array([RotNPole_lon,RotNPole_lat])
SP_coor = np.array([RotSPole_lon,RotSPole_lat])


def indices_from_ginput_ax(ax,clii,cljj,thd,ew_line_x = None,ew_line_y = None,ns_line_x = None,ns_line_y = None,
                          *,configd,xypos_dict,lon_d,lat_d,rot_dict,domsize,time_datetime_since_1970):


    '''
    ginput doesn't tell you which subplot you are clicking, only the position within that subplot.
    we need which axis is clicked as well as the cooridinates within that axis
    
    we therefore trick ginput to give use figure coordinate (with a dummy, invisible full figure size subplot
    in front of everything, and then use this function to turn those coordinates into the coordinates within the 
    the subplot, and the which axis/subplot it is ax,

    NB   indices_from_ginput_ax hard coded to return indices for Dataset 1.
        because uses configd[1], and lon_d[1]

    '''
    sel_ii,sel_jj,sel_ti ,sel_zz = None,None,None,None
    sel_ax = None
    xlocval, ylocval  = None, None
    for ai,tmpax in enumerate(ax): # ai = 0; tmpax = ax[ai]
        tmppos =  tmpax.get_position()
        # was click within extent
        if (clii >= tmppos.x0) & (clii <= tmppos.x1) & (cljj >= tmppos.y0) & (cljj <= tmppos.y1):
            sel_ax = ai

            #convert figure coordinate of click, into location with the axes, using data coordinates
            clxlim = np.array(tmpax.get_xlim())
            clylim = np.array(tmpax.get_ylim())
            normxloc = (clii - tmppos.x0 ) / (tmppos.x1 - tmppos.x0)
            normyloc = (cljj - tmppos.y0 ) / (tmppos.y1 - tmppos.y0)
            #xlocval = normxloc*clxlim.ptp() + clxlim.min()
            #ylocval = normyloc*clylim.ptp() + clylim.min()
            xlocval = normxloc*np.ptp(clxlim) + clxlim.min()
            ylocval = normyloc*np.ptp(clylim) + clylim.min()

            # what do the local coordiantes of the click mean in terms of the data to plot.
            # if on the map, or the slices, need to covert from lon and lat to ii and jj, which is complex for amm15.
            # if in map, covert lon lat to ii,jj
            if ai == 0:
                loni,latj= xlocval,ylocval

                #print(sel_ii,sel_jj)
                
                sel_jj,sel_ii,__ = ind_from_lon_lat('Dataset 1',configd,xypos_dict, lon_d,lat_d, thd,rot_dict,loni,latj)

                if (sel_ii<0)|(sel_jj<0):
                    pdb.set_trace()
                if (sel_ii>=domsize[1][1]):
                    sel_ii=domsize[1][1]-1
                if (sel_jj>=domsize[1][0]):
                    sel_jj=domsize[1][0]-1
                if (sel_jj<0):sel_jj=0
                if (sel_ii<0):sel_ii=0
                if (sel_jj<0):sel_jj=0
                # and reload slices, and hovmuller/time series

            elif ai in [1]: 
                # if in ew slice, change ns slice, and hov/time series
                loni= xlocval
                sel_ii = (np.abs(ew_line_x - loni)).argmin()

                sel_zz = int( (1-normyloc)*np.ptp(clylim) + clylim.min() )
                
                
            elif ai in [2]:
                # if in ns slice, change ew slice, and hov/time series
                latj= xlocval
                sel_jj = (np.abs(ns_line_y - latj)).argmin()
                sel_zz = int( (1-normyloc)*np.ptp(clylim) + clylim.min() )

            elif ai in [3]:
                # if in hov/time series, change map, and slices

                # re calculate depth values, as y scale reversed, 
                #sel_zz = int( (1-normyloc)*clylim.ptp() + clylim.min() )
                sel_zz = int( (1-normyloc)*np.ptp(clylim) + clylim.min() )
                #pdb.set_trace()


            elif ai in [4]:
                # if in hov/time series, change map, and slices
                sel_ti = np.abs(xlocval - time_datetime_since_1970).argmin()
                
            elif ai in [5]:
                #print('No action for Profiles axes')
                sel_zz = int( (1-normyloc)*np.ptp(clylim) + clylim.min() )
            else:
                print('clicked in another axes??')
                return
                pdb.set_trace()


    return sel_ax,sel_ii,sel_jj,sel_ti,sel_zz,xlocval,ylocval


def scale_color_map(base_cmap):
    """
    Create low- and high-weighted versions of a colour map, following ncview.

    The colour map is resampled to 256 colours and remapped with a 4th-order
    polynomial (and its inverse), to emphasise the low or high end of the range.

    Parameters
    ----------
    base_cmap : matplotlib colormap
        Colour map to rescale.

    Returns
    -------
    curr_cmap_low, curr_cmap_high : ListedColormap
        Colour maps weighted to the low and high end of the data range.

    Example
    -------
    >>> cmap_low, cmap_high = scale_color_map(plt.cm.viridis)
    """
    # scales the colourmap with a 4th order polynomial folling ncview, for high, low and linear scales

    defcolmap_lst = [] 
    for i_i in range(256):defcolmap_lst.append(base_cmap(i_i))
    defcolmap_mat = np.array(defcolmap_lst)

    linind = np.linspace(0,1,256)
    polyind = np.linspace(0,1,256)**4
    invpolyind = np.linspace(0,1,256)**(1/4)


    poly_defcolmap_mat = defcolmap_mat.copy()
    invpoly_defcolmap_mat = defcolmap_mat.copy()

    for i_i in range(4):poly_defcolmap_mat[:,i_i] = np.interp(linind, polyind, defcolmap_mat[:,i_i])
    for i_i in range(4):invpoly_defcolmap_mat[:,i_i] = np.interp(linind, invpolyind, defcolmap_mat[:,i_i])

    curr_cmap_low = ListedColormap(poly_defcolmap_mat)
    curr_cmap_high = ListedColormap(invpoly_defcolmap_mat)
    
    return curr_cmap_low,curr_cmap_high


def get_clim_pcolor(ax = None):
    """
    Get the colour limits of the pcolor / pcolormesh on an axes.

    Parameters
    ----------
    ax : matplotlib Axes, optional
        Axes to inspect (default: current axes). Assumes one PolyCollection or QuadMesh.

    Returns
    -------
    tuple
        (vmin, vmax) of the last pcolor/pcolormesh found.

    Example
    -------
    >>> clim = get_clim_pcolor(ax = ax[0])
    """

    if ax is None:
        ax = plt.gca()
    #    plt.sca(ax)
    #else:
    #    plt.sca(ax)
    # find the 'PolyCollection' associated with the the current ax (i.e. pcolor - assume only has one). find the data assoicated with it. Find the percentile values associated with it. Set the colour clims to these values
    #for child in plt.gca().get_children():
    for child in ax.get_children():
        
        #if child.__class__.__name__ == 'PolyCollection':
        if child.__class__.__name__ in ['PolyCollection','QuadMesh']: # for pcolor and pcolormesh
            clim_out = child.get_clim()
    return clim_out


def set_clim_pcolor(clim_in_tuple,ax = None):
    """
    Set the colour limits of the pcolor / pcolormesh on an axes.

    Parameters
    ----------
    clim_in_tuple : tuple
        (vmin, vmax).
    ax : matplotlib Axes, optional
        Axes to change (default: current axes).

    Example
    -------
    >>> set_clim_pcolor((0, 20), ax = ax[0])
    """
    if ax is None:
        ax = plt.gca()
        #plt.sca(ax)
    #else:
    #    plt.sca(ax)
    #clim_in_tuple = (clim_in_min,clim_in_max)
    # find the 'PolyCollection' associated with the the current ax (i.e. pcolor - assume only has one). find the data assoicated with it. Find the percentile values associated with it. Set the colour clims to these values
    #for child in plt.gca().get_children():
    #print(id(ax), get_clim_pcolor(ax = ax), clim_in_tuple)
    #pdb.set_trace()
    for child in ax.get_children():
        #if child.__class__.__name__ == 'PolyCollection':
        if child.__class__.__name__ in ['PolyCollection','QuadMesh']: # for pcolor and pcolormesh
            child.set_clim(clim_in_tuple)


def shared_percentile_clim(arrays, sym=False):
    """Return shared 5th-95th percentile limits for an iterable of arrays.

    Compute percentiles separately for each array, then take the lowest lower
    and highest upper endpoint. Ignore masked and nonfinite values, and exclude
    arrays with fewer than three usable values. Return None if none qualify;
    callers should then leave the existing plot limits unchanged.
    If sym is True, expand the limits symmetrically about zero.
    """
    percentiles = []
    for array in arrays:
        values = np.ma.asarray(array).compressed()
        values = values[np.isfinite(values)]
        if values.size > 2:
            percentiles.append(np.percentile(values, (5, 95)))
    if not percentiles:
        return None

    endpoints = np.asarray(percentiles)
    limits = np.array([endpoints[:, 0].min(), endpoints[:, 1].max()])
    if sym:
        limits = np.array([-1, 1]) * np.abs(limits).max()
    return limits


def set_perc_clim_pcolor(perc_in_min,perc_in_max, sym = False,ax = None):
    """
    Set the colour limits of the pcolor / pcolormesh on an axes to percentiles of its data.

    Parameters
    ----------
    perc_in_min, perc_in_max : float
        Lower and upper percentiles (0-100).
    sym : bool
        If True, make the limits symmetric about zero.
    ax : matplotlib Axes, optional
        Axes to change (default: current axes, which is also made active).

    Example
    -------
    >>> set_perc_clim_pcolor(5, 95, sym = True, ax = ax[0])
    """
    if ax is None:
        ax = plt.gca()
        plt.sca(ax)
    #else:
    #    plt.sca(ax)
    perc_in_tuple = (perc_in_min,perc_in_max)
    # find the 'PolyCollection' associated with the the current ax (i.e. pcolor - assume only has one). find the data assoicated with it. Find the percentile values associated with it. Set the colour clims to these values
    for child in ax.get_children():
        #if child.__class__.__name__ == 'PolyCollection':
        if child.__class__.__name__ in ['PolyCollection','QuadMesh']: # for pcolor and pcolormesh
            tmp_data_mat = child.get_array()
            if np.ma.isMA(tmp_data_mat):
                perc_out = np.percentile(tmp_data_mat[tmp_data_mat.mask == False],perc_in_tuple)
            else:
                perc_out = np.percentile(tmp_data_mat,perc_in_tuple)

            if sym == True:
                perc_out = np.abs(perc_out).max()*np.array([-1,1])
            child.set_clim(perc_out)


def set_perc_clim_pcolor_in_region(perc_in_min,perc_in_max, illtype = 'pcolor', perc = True, set_not_get = True,ax = None,sym = False):
    """
    Set (or get) colour limits from percentiles of only the data visible in the axes limits.

    Parameters
    ----------
    perc_in_min, perc_in_max : float
        Lower and upper percentiles (0-100), or the limits themselves if perc is False.
    illtype : str
        'pcolor' / 'pcolormesh' for mesh plots, or 'scatter' for scatter plots.
    perc : bool
        If True use percentiles of the visible data; if False use the values directly.
    set_not_get : bool
        If True apply the limits to the plot; if False return them.
    ax : matplotlib Axes, optional
        Axes to use (default: current axes, which is also made active).
    sym : bool
        If True, make the limits symmetric about zero.

    Returns
    -------
    array or None
        The limits, only if set_not_get is False. Returns None without
        changing anything if no unmasked data is visible.

    Example
    -------
    >>> set_perc_clim_pcolor_in_region(5, 95, ax = ax[0], sym = clim_sym)
    """

    if ax is None:
        ax = plt.gca()
        plt.sca(ax)
    else:
        plt.sca(ax)


    perc_in_tuple = (perc_in_min,perc_in_max)
    # find the 'PolyCollection' associated with the the current ax (i.e. pcolor - assume only has one). find the data assoicated with it. Find the percentile values associated with it. Set the colour clims to these values
    xlim = np.array(plt.gca().get_xlim()).copy()
    ylim = np.array(plt.gca().get_ylim()).copy()
    # incase e.g. ax.invert_yaxis()
    xlim.sort()
    ylim.sort()

    if illtype.lower() in ['pcolor','pcolormesh']:

        for child in plt.gca().get_children():
            #if child.__class__.__name__ == 'PolyCollection':
            if child.__class__.__name__ in ['PolyCollection','QuadMesh']: # for pcolor and pcolormesh


                if perc:

                    tmp_data_mat = child.get_array()

                    #xylocs = plt.gca().get_children()[0]._coordinates

                    xylocs = child._coordinates
                    xs = xylocs[:-1,:-1,0].ravel()
                    ys = xylocs[:-1,:-1,1].ravel()

                    tmpdata_in_screen_ind = (xs>xlim[0]) &  (xs<xlim[1]) & (ys>ylim[0]) &  (ys<ylim[1])
                    tmpdata_in_screen = tmp_data_mat.ravel()[tmpdata_in_screen_ind]

                    if np.ma.isMA(tmpdata_in_screen):
                        tmp_data_in_screen = tmpdata_in_screen[tmpdata_in_screen.mask == False]
                        if len(tmp_data_in_screen) == 0: 
                            return
                            pdb.set_trace()
                        perc_out = np.percentile(tmp_data_in_screen,perc_in_tuple)
                    else:
                        perc_out = np.percentile(tmpdata_in_screen,perc_in_tuple)

                else:
                    perc_out = (perc_in_min,perc_in_max)


                if sym == True:
                    perc_out = np.abs(perc_out).max()*np.array([-1,1])

                if set_not_get:

                    child.set_clim(perc_out)

                else:
                    return perc_out

    elif (illtype.lower() == 'scatter'):
        for child in plt.gca().get_children():
            if child.__class__.__name__ == 'PathCollection':




                if perc:


                    tmp_data_mat = child.get_array()


                    xs = child.get_offsets()[:,0]
                    ys = child.get_offsets()[:,1]

                    tmpdata_in_screen_ind = (xs>xlim[0]) &  (xs<xlim[1]) & (ys>ylim[0]) &  (ys<ylim[1])
                    tmpdata_in_screen = tmp_data_mat[tmpdata_in_screen_ind]


                    if np.ma.isMA(tmpdata_in_screen):
                        perc_out = np.percentile(tmpdata_in_screen[tmpdata_in_screen.mask == False],perc_in_tuple)
                    else:
                        perc_out = np.percentile(tmpdata_in_screen,perc_in_tuple)



                else:
                    perc_out = (perc_in_min,perc_in_max)


                if sym == True:
                    perc_out = np.abs(perc_out).max()*np.array([-1,1])

                if set_not_get:

                    child.set_clim(perc_out)

                else:
                    return perc_out


def get_colorbar_values(cb, verbose = False):
    """
    Return the tick values of a vertical colour bar.

    Parameters
    ----------
    cb : matplotlib Colorbar
        Vertical colour bar.
    verbose : bool
        Not used.

    Returns
    -------
    array
        y tick values of the colour bar axes.

    Example
    -------
    >>> tick_vals = get_colorbar_values(cax[0])
    """



    #print ('Think this is simpler with Python3')
    return cb.ax.get_yticks()


def get_pnts_pcolor_in_region(illtype = 'pcolor', ax = None):
    """
    Count the data points of a pcolor / scatter plot that lie within the visible axes limits.

    Parameters
    ----------
    illtype : str
        'pcolor' / 'pcolormesh' or 'scatter'.
    ax : matplotlib Axes, optional
        Axes to use (default: current axes, which is also made active).

    Returns
    -------
    int or float
        Number of visible points (NaN if no matching plot is found).

    Example
    -------
    >>> npnts = get_pnts_pcolor_in_region(ax = ax[0])
    """

    if ax is None:
        ax = plt.gca()
        plt.sca(ax)
    else:
        plt.sca(ax)


    # find the 'PolyCollection' associated with the the current ax (i.e. pcolor - assume only has one). find the data assoicated with it. Find the percentile values associated with it. Set the colour clims to these values
    xlim = np.array(plt.gca().get_xlim()).copy()
    ylim = np.array(plt.gca().get_ylim()).copy()
    # incase e.g. ax.invert_yaxis()
    xlim.sort()
    ylim.sort()
    npnts = np.nan
    #pdb.set_trace()
    if illtype.lower() in ['pcolor','pcolormesh']:

        for child in plt.gca().get_children():
            #if child.__class__.__name__ == 'PolyCollection':
            if child.__class__.__name__ in ['PolyCollection','QuadMesh']: # for pcolor and pcolormesh

                    tmp_data_mat = child.get_array()

                    #xylocs = plt.gca().get_children()[0]._coordinates

                    xylocs = child._coordinates
                    xs = xylocs[:-1,:-1,0].ravel()
                    ys = xylocs[:-1,:-1,1].ravel()

                    tmpdata_in_screen_ind = (xs>xlim[0]) &  (xs<xlim[1]) & (ys>ylim[0]) &  (ys<ylim[1])
                    tmpdata_in_screen = tmp_data_mat.ravel()[tmpdata_in_screen_ind]
                    npnts = tmpdata_in_screen.size

    elif (illtype.lower() == 'scatter'):
        for child in plt.gca().get_children():
            if child.__class__.__name__ == 'PathCollection':

                    tmp_data_mat = child.get_array()

                    xs = child.get_offsets()[:,0]
                    ys = child.get_offsets()[:,1]

                    tmpdata_in_screen_ind = (xs>xlim[0]) &  (xs<xlim[1]) & (ys>ylim[0]) &  (ys<ylim[1])
                    tmpdata_in_screen = tmp_data_mat[tmpdata_in_screen_ind]
                    npnts = tmpdata_in_screen.size

    #pdb.set_trace()
    return npnts


def current_barb(x1,y1,u_in,v_in,evx = 2,evy = 2,x0 = 0,y0 = 2,arrow_style = 'barb',fixed_len = 0.05,scf = 4,cutoff_perc = [10., 20., 30., 40., 50., 60., 70., 80., 90.], cutoff = None, no_zero_vel = True,ax = None,**kwargs):

    '''
    evx = 2
    evy = 2
    x0 = 0
    y0 = 2
    arrow_style = 'barb'
    fixed_len = 0.05
    scf = 4
    cutoff_perc = [10., 20., 30., 40., 50., 60., 70., 80., 90.]
    cutoff = None
    no_zero_vel = True
    ax = None
    '''

    if ax is not None: plt.sca(ax)


    u = np.ma.array(u_in.copy())
    v = np.ma.array(v_in.copy())

    if (x1.shape == y1.shape == u.shape == v.shape) == False:
        print('not all inputs the same shape')
        return None
    #x1,y1,u,v = nav_lon,nav_lat, nt_dmu_djf,nt_dmv_djf

    if no_zero_vel:
        ma = (np.ma.masked_equal(u,0.)*np.ma.masked_equal(v,0.)).mask
    else:
        ma = (u*v).mask

    u.mask = ma
    v.mask = ma
    u.data[u.mask] =0.
    v.data[v.mask] =0.

    uv = np.sqrt(u**2 + v**2)

    if fixed_len is None:
        uvlen = uv.copy()
    else:
        uvlen = uv.copy()*0. + fixed_len


    if uv.mask.all():
        print('UV fully masked')
        return None

    ang = np.arctan2(v,u)
    ang2 = ang + np.pi/2.

    dx = uvlen * np.cos(ang)*scf
    dy = uvlen * np.sin(ang)*scf
    dx2 = uvlen * np.cos(ang2)*scf
    dy2 = uvlen * np.sin(ang2)*scf
    x2 = x1+dx
    y2 = y1+dy

    uvlenr = (uvlen)[y0::evy,x0::evx].ravel().reshape(1,-1)
    uvr = (uv)[y0::evy,x0::evx].ravel().reshape(1,-1)
    x1r = (x1)[y0::evy,x0::evx].ravel().reshape(1,-1)
    x2r = (x2)[y0::evy,x0::evx].ravel().reshape(1,-1)
    dxr = (dx)[y0::evy,x0::evx].ravel().reshape(1,-1)
    dx2r = (dx2)[y0::evy,x0::evx].ravel().reshape(1,-1)
    y1r = (y1)[y0::evy,x0::evx].ravel().reshape(1,-1)
    y2r = (y2)[y0::evy,x0::evx].ravel().reshape(1,-1)
    dyr = (dy)[y0::evy,x0::evx].ravel().reshape(1,-1)
    dy2r = (dy2)[y0::evy,x0::evx].ravel().reshape(1,-1)


    hw = 0.15
    hl = 0.25
    hl1 = 1.-hl
    bsp = 0.15


    #lines
    if arrow_style.lower() == 'lines':
        x12 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr)    ),axis =0).T.ravel()
        y12 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr)    ),axis =0).T.ravel()

    if arrow_style.lower() == 'flick':
        x12 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*hl1+hw*dx2r)    ),axis =0).T.ravel()
        y12 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*hl1+hw*dy2r)    ),axis =0).T.ravel()

    #triangles
    if arrow_style.lower() == 'triangles':
        x12 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr*hl1),(x1r+dxr*hl1+hw*dx2r),(x1r+dxr),(x1r+dxr*hl1-hw*dx2r),( x1r+dxr*hl1)    ),axis =0).T.ravel()
        y12 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr*hl1),(y1r+dyr*hl1+hw*dy2r),(y1r+dyr),(y1r+dyr*hl1-hw*dy2r),( y1r+dyr*hl1)    ),axis =0).T.ravel()
    #hollow triangles
    elif arrow_style.lower() == 'hollowtriangles':
        x12 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*hl1+hw*dx2r),(x1r+dxr*hl1-hw*dx2r),(x1r+dxr)   ),axis =0).T.ravel()
        y12 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*hl1+hw*dy2r),(y1r+dyr*hl1-hw*dy2r),(y1r+dyr)   ),axis =0).T.ravel()
    #arrows
    elif arrow_style.lower() == 'arrows':
        x12 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*hl1+hw*dx2r),(x1r+dxr),(x1r+dxr*hl1-hw*dx2r),    ),axis =0).T.ravel()
        y12 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*hl1+hw*dy2r),(y1r+dyr),(y1r+dyr*hl1-hw*dy2r),    ),axis =0).T.ravel()

    elif arrow_style.lower() == 'barb':
        # barbs
        x12_barb_00 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr)   ),axis =0).T
        y12_barb_00 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr)   ),axis =0).T
        x12_barb_10 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*hl1+hw*dx2r), (x1r+dxr)   ),axis =0).T
        y12_barb_10 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*hl1+hw*dy2r), (y1r+dyr)   ),axis =0).T
        x12_barb_20 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*hl1+hw*dx2r), (x1r+dxr), (x1r+(1-bsp)*dxr),(x1r+(dxr*(hl1-bsp))+hw*dx2r), (x1r+(1-bsp)*dxr)   ),axis =0).T
        y12_barb_20 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*hl1+hw*dy2r), (y1r+dyr), (y1r+(1-bsp)*dyr),(y1r+(dyr*(hl1-bsp))+hw*dy2r), (y1r+(1-bsp)*dyr)   ),axis =0).T
        x12_barb_30 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*hl1+hw*dx2r), (x1r+dxr), (x1r+(1-bsp)*dxr),(x1r+(dxr*(hl1-bsp))+hw*dx2r), (x1r+(1-bsp)*dxr), (x1r+((1-2*bsp)*dxr)),(x1r+(dxr*(hl1-2*bsp))+hw*dx2r), (x1r+((1-2*bsp)*dxr))   ),axis =0).T
        y12_barb_30 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*hl1+hw*dy2r), (y1r+dyr), (y1r+(1-bsp)*dyr),(y1r+(dyr*(hl1-bsp))+hw*dy2r), (y1r+(1-bsp)*dyr), (y1r+((1-2*bsp)*dyr)),(y1r+(dyr*(hl1-2*bsp))+hw*dy2r), (y1r+((1-2*bsp)*dyr))   ),axis =0).T
        x12_barb_40 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*hl1+hw*dx2r), (x1r+dxr), (x1r+(1-bsp)*dxr),(x1r+(dxr*(hl1-bsp))+hw*dx2r), (x1r+(1-bsp)*dxr), (x1r+((1-2*bsp)*dxr)),(x1r+(dxr*(hl1-2*bsp))+hw*dx2r), (x1r+((1-2*bsp)*dxr)), (x1r+((1-3*bsp)*dxr)),(x1r+(dxr*(hl1-3*bsp))+hw*dx2r), (x1r+((1-3*bsp)*dxr))   ),axis =0).T
        y12_barb_40 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*hl1+hw*dy2r), (y1r+dyr), (y1r+(1-bsp)*dyr),(y1r+(dyr*(hl1-bsp))+hw*dy2r), (y1r+(1-bsp)*dyr), (y1r+((1-2*bsp)*dyr)),(y1r+(dyr*(hl1-2*bsp))+hw*dy2r), (y1r+((1-2*bsp)*dyr)), (y1r+((1-3*bsp)*dyr)),(y1r+(dyr*(hl1-3*bsp))+hw*dy2r), (y1r+((1-3*bsp)*dyr))   ),axis =0).T

        x12_barb_05 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*(1. - hl/2)+hw*dx2r/2), (x1r+dxr)   ),axis =0).T
        y12_barb_05 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*(1. - hl/2)+hw*dy2r/2), (y1r+dyr)   ),axis =0).T
        x12_barb_15 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*(1. - hl)+hw*dx2r), (x1r+dxr), (x1r+(1-bsp)*dxr),(x1r+(dxr*((1. - hl/2)-bsp))+hw*dx2r/2), (x1r+(1-bsp)*dxr)   ),axis =0).T
        y12_barb_15 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*(1. - hl)+hw*dy2r), (y1r+dyr), (y1r+(1-bsp)*dyr),(y1r+(dyr*((1. - hl/2)-bsp))+hw*dy2r/2), (y1r+(1-bsp)*dyr)   ),axis =0).T
        x12_barb_25 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*(1. - hl)+hw*dx2r), (x1r+dxr), (x1r+(1-bsp)*dxr),(x1r+(dxr*((1. - hl)-bsp))+hw*dx2r), (x1r+(1-bsp)*dxr), (x1r+((1-2*bsp)*dxr)),(x1r+(dxr*((1. - hl/2)-2*bsp))+hw*dx2r/2), (x1r+((1-2*bsp)*dxr))   ),axis =0).T
        y12_barb_25 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*(1. - hl)+hw*dy2r), (y1r+dyr), (y1r+(1-bsp)*dyr),(y1r+(dyr*((1. - hl)-bsp))+hw*dy2r), (y1r+(1-bsp)*dyr), (y1r+((1-2*bsp)*dyr)),(y1r+(dyr*((1. - hl/2)-2*bsp))+hw*dy2r/2), (y1r+((1-2*bsp)*dyr))   ),axis =0).T
        x12_barb_35 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*(1. - hl)+hw*dx2r), (x1r+dxr), (x1r+(1-bsp)*dxr),(x1r+(dxr*((1. - hl)-bsp))+hw*dx2r), (x1r+(1-bsp)*dxr), (x1r+((1-2*bsp)*dxr)),(x1r+(dxr*((1. - hl)-2*bsp))+hw*dx2r), (x1r+((1-2*bsp)*dxr)), (x1r+((1-3*bsp)*dxr)),(x1r+(dxr*((1. - hl/2)-3*bsp))+hw*dx2r/2), (x1r+((1-3*bsp)*dxr))   ),axis =0).T
        y12_barb_35 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*(1. - hl)+hw*dy2r), (y1r+dyr), (y1r+(1-bsp)*dyr),(y1r+(dyr*((1. - hl)-bsp))+hw*dy2r), (y1r+(1-bsp)*dyr), (y1r+((1-2*bsp)*dyr)),(y1r+(dyr*((1. - hl)-2*bsp))+hw*dy2r), (y1r+((1-2*bsp)*dyr)), (y1r+((1-3*bsp)*dyr)),(y1r+(dyr*((1. - hl/2)-3*bsp))+hw*dy2r/2), (y1r+((1-3*bsp)*dyr))   ),axis =0).T

        x12_barb_45 = np.concatenate( (  x1r*np.nan,x1r,(x1r+dxr),(x1r+dxr*(1. - hl)+hw*dx2r), (x1r+dxr), (x1r+(1-bsp)*dxr),(x1r+(dxr*((1. - hl)-bsp))+hw*dx2r), (x1r+(1-bsp)*dxr), (x1r+((1-2*bsp)*dxr)),(x1r+(dxr*((1. - hl)-2*bsp))+hw*dx2r), (x1r+((1-2*bsp)*dxr)), (x1r+((1-3*bsp)*dxr)),(x1r+(dxr*((1. - hl)-3*bsp))+hw*dx2r), (x1r+((1-3*bsp)*dxr)), (x1r+((1-4*bsp)*dxr)),(x1r+(dxr*((1. - hl/2)-4*bsp))+hw*dx2r/2), (x1r+((1-4*bsp)*dxr))   ),axis =0).T
        y12_barb_45 = np.concatenate( (  y1r*np.nan,y1r,(y1r+dyr),(y1r+dyr*(1. - hl)+hw*dy2r), (y1r+dyr), (y1r+(1-bsp)*dyr),(y1r+(dyr*((1. - hl)-bsp))+hw*dy2r), (y1r+(1-bsp)*dyr), (y1r+((1-2*bsp)*dyr)),(y1r+(dyr*((1. - hl)-2*bsp))+hw*dy2r), (y1r+((1-2*bsp)*dyr)), (y1r+((1-3*bsp)*dyr)),(y1r+(dyr*((1. - hl)-3*bsp))+hw*dy2r), (y1r+((1-3*bsp)*dyr)), (y1r+((1-4*bsp)*dyr)),(y1r+(dyr*((1. - hl/2)-4*bsp))+hw*dy2r/2), (y1r+((1-4*bsp)*dyr))   ),axis =0).T

        #cutoff_perc = 100.*np.arange(1.,10.)/10.

        if cutoff is None:
            cutoff=np.percentile(uvr[uvr.mask==False], cutoff_perc)

        ind_lst = []
        ind_lst.append(uvr< cutoff[1])
        for ii in range(0,cutoff.size-1): ind_lst.append((uvr >= cutoff[ii]) & (uvr< cutoff[ii+1]))
        ind_lst.append((uvr >= cutoff[-1]))


        x12_lst = []
        y12_lst = []
        for tmpind,xbarb in zip(ind_lst,[x12_barb_00,x12_barb_05,x12_barb_10,x12_barb_15,x12_barb_20,x12_barb_25,x12_barb_30,x12_barb_35,x12_barb_40,x12_barb_45]):x12_lst.append(xbarb[tmpind.ravel(),:].ravel())
        for tmpind,ybarb in zip(ind_lst,[y12_barb_00,y12_barb_05,y12_barb_10,y12_barb_15,y12_barb_20,y12_barb_25,y12_barb_30,y12_barb_35,y12_barb_40,y12_barb_45]):y12_lst.append(ybarb[tmpind.ravel(),:].ravel())
        x12,y12 = [jj for ii in x12_lst for jj in ii ],[jj for ii in y12_lst for jj in ii ]


    #plt.plot(np.ma.array(x1, mask = ma)[::evy,::evx].ravel(),y1[::evy,::evx].ravel(),'ko',ms = 2.5)
    handle = plt.plot(x12,y12,**kwargs)
    #plt.axis('square')
    return handle


def pop_up_opt_window(opt_but_names,opt_but_sw = None):
    '''
    ##example inputs
    

    opt_but_names = ['ProfT','SST_ins','SST_sat','ProfS','SLA','ChlA','Hide_Obs','Edges','Loc','Close']
                        
                        
    # button switches  
    opt_but_sw = {}
    opt_but_sw['Hide_Obs'] = {'v':Obs_hide, 'T':'Show Obs','F': 'Hide Obs'}
    opt_but_sw['Edges'] = {'v':Obs_hide, 'T':'Show Edges','F': 'Hide Edges'}
    opt_but_sw['Loc'] = {'v':Obs_hide, 'T':"Don't Selected point",'F': 'Move Selected point'}
    for ob_var in Obs_var_lst_sub:  opt_but_sw[ob_var] = {'v':Obs_vis_d['visible'][ob_var] , 'T':ob_var,'F': ob_var + ' hidden'}
    for ob_var in Obs_varlst:  opt_but_sw[ob_var] = {'v':Obs_vis_d['visible'][ob_var] , 'T':ob_var,'F': ob_var + ' hidden'}


    example use:

    obbut_sel = pop_up_opt_window(opt_but_names, opt_but_sw = opt_but_sw)


    # Set the main figure and axis to be current
    plt.figure(fig.figure)
    plt.sca(clickax)


    # if the button closed was one of the Obs types, add or remove from the hide list
    for ob_var in ['ProfT','SST_ins','SST_sat','ProfS','SLA','ChlA']:
        if obbut_sel == ob_var:
            Obs_vis_d['visible'][ob_var] = not Obs_vis_d['visible'][ob_var] 
    # if the button closed was one of the Obs types, add or remove from the hide list
                
    if obbut_sel == 'Hide_Obs': Obs_hide = not Obs_hide
    if obbut_sel == 'Edges':    Obs_hide_edges = not Obs_hide_edges
    if obbut_sel == 'Loc':      Obs_pair_loc = not Obs_pair_loc



    '''   
    nbuts = len(opt_but_names)
    

    tmp_obsdx = 0.3 # width of button
    tmp_obsdx_gap = 0.025 # horizontal gap between buttons

    if nbuts<12:
        popup_fig_height = 2.5
        popup_fig_nrow = 4.
        popup_fig_butheight = 1./(popup_fig_nrow+1)#00.2
                            # (1 - 0.8)/(4+1)
        popup_fig_butgap = (1 - (popup_fig_nrow*popup_fig_butheight))/(popup_fig_nrow+1)

    elif nbuts in [13,14,15]:
        popup_fig_height = 3.5
        popup_fig_nrow = 5.
        popup_fig_butheight = 1./(popup_fig_nrow+1)#00.2
                            # (1 - 0.8)/(4+1)
        popup_fig_butgap = (1 - (popup_fig_nrow*popup_fig_butheight))/(popup_fig_nrow+1)
    else:
        popup_fig_height = 5.
        popup_fig_nrow = np.ceil(nbuts/3)
        popup_fig_butheight = 1./(popup_fig_nrow+1)#00.2
                            # (1 - 0.8)/(4+1)
        popup_fig_butgap = (1 - (popup_fig_nrow*popup_fig_butheight))/(popup_fig_nrow+1)
        

    # create Obs options figure
    figobsopt = plt.figure()
    figobsopt.set_figheight(popup_fig_height)
    figobsopt.set_figwidth(6)
    
    #add full screen axes
    obcax = figobsopt.add_axes([0,0,1,1], frameon=False)
    
    # Add buttons
    #pdb.set_trace()
    #Create list of dictionaries with the name, and x and y ranges
    obsobbox_l = []
    for opt_i,opt_ss in enumerate(opt_but_names):
        #tmp_obsx0 = (( opt_i*0.2 + 0.1 )//0.8)*0.45 + 0.05
        #tmp_obsdx = 0.4
        '''
        tmp_obsx0 = (( opt_i*0.2 + 0.1 )//0.8)*(0.3 + 0.025) + 0.025

        tmp_obsx0 = (opt_i//4)*0.325 + 0.025
        tmp_obsx0 = (opt_i//4)*(tmp_obsdx + tmp_obsdx_gap) + tmp_obsdx_gap

        '''

        #
        tmp_obsx0 = (opt_i//popup_fig_nrow)*(tmp_obsdx + tmp_obsdx_gap) + tmp_obsdx_gap



        #tmp_obsy0 = (( opt_i*0.2 + 0.1 )%0.8)
        #tmp_obsdy = 0.15
        #tmp_obsy0 = 1-(( opt_i*0.2 + 0.1 )%0.8)
        #tmp_obsdy = -0.15
        #tmp_obsy0 = 1-(( opt_i*0.16 + 0.04 )%0.8)
        '''
        tmp_obsdy = -0.2
        tmp_obsdy_gap = 0.04
        tmp_obsy0 = 1-(( opt_i*0.24 + 0.04 )%(1-0.04))
        '''


        #tmp_obsdy = -popup_fig_butheight # -0.2
        #tmp_obsdy_gap = popup_fig_butgap # 0.04
        tmp_obsy0 = 1-(( (opt_i*(popup_fig_butheight + popup_fig_butgap)) + popup_fig_butgap) %(1-popup_fig_butgap))

        #obsobbox_l.append({'x':np.array([tmp_obsx0,tmp_obsx0+tmp_obsdx]),'y':np.array([tmp_obsy0,tmp_obsy0+tmp_obsdy]),'name':opt_ss})
        obsobbox_l.append({'x':np.array([tmp_obsx0,tmp_obsx0+tmp_obsdx]),'y':np.array([tmp_obsy0,tmp_obsy0-popup_fig_butheight]),'name':opt_ss})


    # draw buttons
    for tmpoob in obsobbox_l: obcax.plot(tmpoob['x'][[0,1,1,0,0]],tmpoob['y'][[0,0,1,1,0]],'k')

    obcax_tx_hd = {}
    # write button names 
    for tmpoob in obsobbox_l: 
        obcax_tx_hd[tmpoob['name']] = obcax.text(tmpoob['x'].mean(),tmpoob['y'].mean(),tmpoob['name'],ha = 'center', va = 'center')
   

    # if a swich is provided, change button titles based on T/F in switch
    if opt_but_sw is not None:
        for tmpoob in opt_but_sw.keys():
            if isinstance(opt_but_sw[tmpoob]['v'],bool):
                if opt_but_sw[tmpoob]['v']:
                    obcax_tx_hd[tmpoob].set_text(opt_but_sw[tmpoob]['T'])
                    if 'T_col' in opt_but_sw[tmpoob].keys():obcax_tx_hd[tmpoob].set_color(opt_but_sw[tmpoob]['T_col'])
                else:
                    obcax_tx_hd[tmpoob].set_text(opt_but_sw[tmpoob]['F'])
                    if 'F_col' in opt_but_sw[tmpoob].keys():obcax_tx_hd[tmpoob].set_color(opt_but_sw[tmpoob]['F_col'])
            elif isinstance(opt_but_sw[tmpoob]['v'],(int, float)):
                obcax_tx_hd[tmpoob].set_text(opt_but_sw[tmpoob][int(opt_but_sw[tmpoob]['v'])])

    # Set x and y lims
    obcax.set_xlim(0,1)
    obcax.set_ylim(0,1)
    
    # redraw canvas
    figobsopt.canvas.draw()
    
    #flush canvas
    figobsopt.canvas.flush_events()
    
    # Show plot, and set it as the current figure and axis
    figobsopt.show()
    plt.figure(figobsopt.figure)
    plt.sca(obcax)


    # await button press...
    #   keep trying until close_obcax is True
    close_obcax = False
    while close_obcax == False:

        # get click location
        tmpobsbutloc = plt.ginput(1, timeout = 3) #[(0.3078781362007169, 0.19398809523809524)]

        if len(tmpobsbutloc)!=1:
            #print('tmpobsbutloc len != 1',tmpobsbutloc )
            continue
            pdb.set_trace()
        else:
            if len(tmpobsbutloc[0])!=2:
                #print('tmpobsbutloc[0] len != 2',tmpobsbutloc )
                continue
                pdb.set_trace()
        # was a button clicked?
        obbut = []

        # cycle through the buttons, and ask if the click was within there x and y lims
        for tmpoob in obsobbox_l: 

            # if so, record which and allow the window to close
            if (tmpobsbutloc[0][0] >= tmpoob['x'].min()) & (tmpobsbutloc[0][0] <= tmpoob['x'].max()) & (tmpobsbutloc[0][1] >= tmpoob['y'].min()) & (tmpobsbutloc[0][1] <= tmpoob['y'].max()):
                obbut.append(True)

                close_obcax = True
            else:
                obbut.append(False)
                
        # find which button was closed.         
        obbut_mat = np.array(obbut)
        if obbut_mat.any():
            obbut_sel = obsobbox_l[np.where(obbut_mat)[0][0]]['name']
            print('obbut_sel:',obbut_sel)
        else:
            obbut_sel = ''
            close_obcax = False
            
        # quit of option box is closed without button press.
        if plt.fignum_exists(figobsopt) == False:
            close_obcax = True
            
    # close figure
    if figobsopt is not None:
        if plt.fignum_exists(figobsopt.number):
            plt.close(figobsopt)

    return obbut_sel


def pop_up_info_window(help_text): #obs_but_names,obs_but_sw = None
    """
    Open a pop-up figure that displays a block of help text.

    Parameters
    ----------
    help_text : str
        Text to display.

    Example
    -------
    >>> help_text = get_help_text(help_type, help_but)
    >>> pop_up_info_window(help_text)
    """
  
    #pdb.set_trace()

    # create Obs options figure
    fighelp = plt.figure()
    fighelp.set_figheight(6)
    fighelp.set_figwidth(6)
    
    #add full screen axes
    #helpax = fighelp.add_axes([0.05,0.05,0.95,0.95], frameon=False)
    helpax = fighelp.add_axes([0,0,1,1], frameon=False)
  
    # Set x and y lims
    helpax.set_xlim(0,1)
    helpax.set_ylim(0,1)

    helpax.text(0.05,0.95,help_text, ha= 'left', va = 'top', wrap = True)
    
    # redraw canvas
    fighelp.canvas.draw()
    
    #flush canvas
    fighelp.canvas.flush_events()
    
    # Show plot, and set it as the current figure and axis
    fighelp.show()
    plt.figure(fighelp.figure)
    plt.sca(helpax)


    close_helpax = False
    while close_helpax == False:

        # get click location
        tmphelpbutloc = plt.ginput(1, timeout = 3) #[(0.3078781362007169, 0.19398809523809524)]

        if len(tmphelpbutloc)!=1:
            print('tmphelpbutloc len != 1',tmphelpbutloc )
            continue
            pdb.set_trace()
        else:
            if len(tmphelpbutloc[0])!=2:
                print('tmphelpbutloc[0] len != 2',tmphelpbutloc )
                continue
                pdb.set_trace()
            # was a button clicked?
            # if so, record which and allow the window to close
            if (tmphelpbutloc[0][0] >= 0) & (tmphelpbutloc[0][0] <= 1) & (tmphelpbutloc[0][1] >= 0) & (tmphelpbutloc[0][1] <= 1):
                
                close_helpax = True

        # quit of option box is closed without button press.
        if plt.fignum_exists(fighelp) == False:
            close_helpax = True
            

    # close figure
    if close_helpax:
        if fighelp is not None:
            if plt.fignum_exists(fighelp.number):
                plt.close(fighelp)


def get_help_text(help_type,help_but):
    """
    Build the help text for a button or topic of the viewer.

    Parameters
    ----------
    help_type : str
        Category of help requested.
    help_but : str
        Name of the button or topic to describe.

    Returns
    -------
    str
        Help text, starting with a 'Help: <help_but>' header.

    Example
    -------
    >>> help_text = get_help_text(help_type, help_but)
    >>> pop_up_info_window(help_text)
    """
    help_text = 'Help: %s\n===================================\n\n'%help_but
    help_text= help_text + 'When clicking an axes, you select a new point, depth or time, depending on the axis selected.\n\n'
    help_text= help_text + 'When a variable button is clicked (on the left hand side) you change the current varaible.\n'
    help_text= help_text + 'When a function button clicked (on the right hand side) a function is executed.\n'
    help_text= help_text + 'Buttons with a double outline behave differently when right clicked.\n'
        
    help_text = help_text + '\n\n'


    if help_type.lower() == 'axis':
        help_text= help_text + 'Axis selected:\n\n'
        if help_but == 'axis: a':
            help_text= help_text + 'The main axis (a) changes the selected location (latitude and longitude).\n'
        elif help_but == 'axis: b':
            help_text= help_text + 'The main axis (b) changes the selected longitude.\n'
        elif help_but == 'axis: c':
            help_text= help_text + 'The main axis (c) changes the selected latitude.\n'
        elif help_but == 'axis: d':
            help_text= help_text + 'The main axis (d) changes the selected depth.\n'
        elif help_but == 'axis: e':
            help_text= help_text + 'The main axis (e) changes the selected time.\n'
        elif help_but == 'axis: f':
            help_text= help_text + 'The main axis (f) changes the selected depth.\n'   


    elif help_type.lower() == 'var':
        help_text= help_text + 'Variable selected: %s\n\n'%help_but       


    elif help_type.lower() == 'func':
        help_text= help_text + 'Function selected: %s\n\n'%help_but
        if help_but == 'Hov/Time':
            help_text = help_text + 'Shows or hides the Hovmoller/Time axis (d and e) - hiding this data means the time data is '
            help_text = help_text + 'not loaded, which is quicker.'
        elif help_but == 'Show Prof':
            help_text = help_text + 'Shows or hides the profile axis (f), adjusting the size of the cross-section panels.'
        elif help_but == 'Zoom':
            help_text = help_text + 'Zoom in or out or reset (for left or right or middle button click), or setting max depth.\n'
            help_text = help_text + 'If Zoom is clicked with the MIDDLE button:\n'
            help_text = help_text + 'The zoom is reset.\n'
            help_text = help_text + 'If Zoom is clicked with the LEFT button:\n'
            help_text = help_text + 'Click on the main axis (a) twice, to deliniate a square that will then be zoomed into.\n'
            help_text = help_text + 'If Zoom is clicked with the RIGHT button:\n'
            help_text = help_text + 'Click on the main axis (a) twice, to deliniate a square that will then be zoomed out from - '
            help_text = help_text + 'i.e. the corners of the current map will be rescaled to the clicked points. The closer to the '
            help_text = help_text + 'centre you click, more agressive the zoom out will be.\n'
            help_text = help_text + 'or, click on the axis b or c once and the maximum depth will be set.\n'
            help_text = help_text + 'When you click once, the zoom button will turn red (or green for right click), '
            help_text = help_text + 'when you click twice, it will change back to black.'
        #elif help_but == 'Reset zoom':
        #    help_text = help_text + 'Reset the Zoom to default.'
        elif help_but == 'ColScl':
            help_text = help_text + 'Changes the colourmap scale, from linear, to focusing on the high or lower values. '
            help_text = help_text + 'Clicking on this cycles through these options, which is reflected in the button label '
            help_text = help_text + '(Col: Linear Col: High, Col: Low).'
        elif help_but == 'Axis':
            help_text = help_text + 'Changes the x- and y-axis scaling for the map axis (a) between Axis: Auto and Axis: Equal '
            help_text = help_text + '(with button labels updating) where Axis: Auto maximises the x and y ranges, '
            help_text = help_text + 'which can distort the map image, and Axis: Equal where one 1 degree of latitude is '
            help_text = help_text + 'the same size as 1 degree of longitude, which is also a distortion, but sometime less so.'
            help_text = help_text + ''
        #elif help_but == 'Clim: Reset':
        #    help_text = help_text + 'Resets the colour map limits to the default (showing the 5th and 95th percentile values of the image).'
        #    help_text = help_text + ''
        #    help_text = help_text + ''
        elif help_but == 'Clim: Zoom (zooms in, expands or resets colourmap limits for left, right and middle click)':
            help_text = help_text + 'If Clim: Zoom is clicked with the LEFT button:\n'
            help_text = help_text + 'Allows the user to zoom the colormap limits, with two click on the axis a colormap, '
            help_text = help_text + 'one for the desired colourmap minima and one for the desired colourmap maxima.'
            help_text = help_text + 'If Clim: Zoom is clicked with the RIGHT button:\n'
            help_text = help_text + 'Expands the colourmap limit, increasing both the minima and maxima by 50% of the range, '
            help_text = help_text + 'this allows the user to select the colourmap limits outside those shown.'
            help_text = help_text + 'If Clim: Zoom is clicked with the MIDDLE button:\n'
            help_text = help_text + 'Resets the colour map limits to the default (showing the 5th and 95th percentile values of the image).'
            help_text = help_text + ''
        #elif help_but == 'Clim: Expand':
        #    help_text = help_text + 'Expands the colourmap limit, increasing both the minima and maxima by 50% of the range, '
        #    help_text = help_text + 'this allows the user to select the colourmap limits outside those shown.'
        #    help_text = help_text + ''
        elif help_but == 'Clim: pair':
            help_text = help_text + 'When two different datasets are shown, their colourmap limits are optimised for the current view '
            help_text = help_text + 'for each dataset. Clim: pair links these together, so the two dataset can be compared visually.'
            help_text = help_text + ''
        elif help_but == 'Clim: sym':
            help_text = help_text + 'Makes the colourmap symetrical about zero, and uses a blue - white - red colourmap (matplotlib seismic).'
            help_text = help_text + ''
            help_text = help_text + ''
        elif help_but in ['Surface','Near-Bed','Surface-Bed','Depth-Mean','Depth level']:            
            help_text = help_text + 'Surface, Near-Bed, Surface-Bed, Depth-Mean and Depth level '
            help_text = help_text + 'sets the depth level or processing shown in the map axis (a). The current option is colour red. ' 
            help_text = help_text + 'Clicking on axis d changes the depth, and changes the mode to Depth Level.'
        elif help_but == 'Contours':
            help_text = help_text + 'Shows or hides contours based on the colourbar tick values.'
        elif help_but == 'Grad':
            help_text = help_text + 'Gradient of the data, either horizontal or vertical, with options.'
            help_text = help_text + 'Left and right clicks cycles between off (greyed out grad), to the horizontal gradient (Grad: Horiz) and the vertical Gradient (Grad: Vert). '
            help_text = help_text + 'Left clicking moves forward through the sequence (No Grad, Horiz Grad, Vert Grad), right click moves throught the sequence backwards. '
            help_text = help_text + 'Central Click displays options window. These include:\n'
            help_text = help_text + ' - Grad Meth: Centred Diff, or Forward Diff - default is centred difference, but forward differnce is better to show gridscale noise.\n'
            help_text = help_text + ' - Grad 2D Method: magnitude; d/dx; d/dy. For the main map (a); the spatial gradient can be displayed as the magnitude, or the eastward or northward component\n'
            help_text = help_text + ' - Pre-proc: |x| ; x. The absolute of the data can be taken before calculating the gradient (default: off (x)).\n'
            help_text = help_text + ' - Post-proc: |x| ; x. The absolute of the gradient can be taken before after calculating it, before displaying it (default: off (x)).\n'
            help_text = help_text + ' - dx(dy/dx) | dy/dx. The gradient can be multiplied by the spacing, to effectively give the difference between grid boxes.\n'
            #help_text = help_text + ' - grad_regrid_xy (not coded). Option to regrid the lon/lat, as the forward differnece option shifts the data.\n'
        elif help_but == 'T Diff':
            help_text = help_text + 'Shows the difference between the current time and the previous time, '
            help_text = help_text + 'i.e. how much it has change since the previous day etc. Greyed out if the first time of the dataset is selected.'
            help_text = help_text + ''
        elif help_but == 'TS Diag':
            help_text = help_text + 'Produces a Temperature Salinity diagram for the selected point. '
            help_text = help_text + ''
            help_text = help_text + ''
        elif help_but == 'LD time':
            help_text = help_text + 'Cycles through lead times if a series of forecasts are loaded.'
            help_text = help_text + ''
            help_text = help_text + ''
        elif help_but == 'Fcst Diag':
            help_text = help_text + 'Produces a Forecast diagnostic spaghetti diagram in a separate window.'
            help_text = help_text + ''
            help_text = help_text + ''
        elif help_but == 'Vis curr':
            help_text = help_text + 'Show the current field with "current barbs", akin to windbarbs. If 3d currents are available, '
            help_text = help_text + 'the currents are processed the same way as the field shown in the map axes (a), i.e. the surface '
            help_text = help_text + 'currents, the depth slice, the near bottom currents etc. '
        elif help_but == 'Obs':
            help_text = help_text + 'Compare the model to the observations. \n'
            help_text = help_text + '1) After clicking on the Obs button, you can click the map to select an obserations, and it will be displayed on the axes f, the profile window, or\n'
            help_text = help_text + '2) you can right click on the Obs button, and an option window will open, where you can select which obseration type to show, '
            help_text = help_text + 'whether you want show or hide the observations, or their edges.'
        elif help_but == 'Xsect':
            help_text = help_text + 'Plot a user defined cross section. \n'
            help_text = help_text + 'The first click, or subsequent right click allow you to select a cross-section, which is then plotted. Subsequent (left) click '
            help_text = help_text + 'plots the selected cross section of current variable and time. If two datasets, shows both, and their difference, otherwise shows '
            help_text = help_text + 'the current dataset. The cross-section window will close when it is clicked.\n\n'
            help_text = help_text + 'Selecting a cross-section\n'
            help_text = help_text + '---------------------------\n'
            help_text = help_text + 'A cross section is selected with ginput(-1) by left clicking on the map. Each point will appear as a red cross. the last point can be '
            help_text = help_text + 'removed with a right click. When the desired cross section is selected, middle click to exit, and plot. '
        elif help_but == 'Save Figure':
            help_text = help_text + 'Saves a png of the displayed view (excluding the buttons), with a text file containing the current options to allow '
            help_text = help_text + 'the view to be recreated in a batch mode with the just plot options.'
            help_text = help_text + ''
        elif help_but == 'Help':
            help_text = help_text + 'Displays help on the selected option.'
            help_text = help_text + ''
            help_text = help_text + ''
        elif help_but == 'Quit':
            help_text = help_text + 'Quits the programme.'
            help_text = help_text + ''
            help_text = help_text + ''
        elif help_but == 'Sec Grid':
            help_text = help_text + 'When two data sets are from differnt configurations, the second (etc) are interpolated onto the grid of the first config. '
            help_text = help_text + 'This allows you to display the secondary models on there native grids. When showing difference plots, they are still regridded onto the first model grid.'
            help_text = help_text + ''
            help_text = help_text + ''
        elif help_but == 'MLD':
            help_text = help_text + 'Shows the mixed layer depth on the cross section and hovmuller subplots (b, c and d). '
            help_text = help_text + 'Right clicking gives a window where you can select which MLD variable within the file you would like to plot.'
            help_text = help_text + ''
            help_text = help_text + ''
        elif help_but in ['Time: first','Time: back','Time: step back','Time: stop','Time: step fwd','Time: fwd','Time: last']:
            help_text = help_text + 'Time controls (like ncview): |< jumps to the first time, << loops backwards, < steps back one time, ■ stops, '
            help_text = help_text + '> steps forward one time, >> loops forwards and >| jumps to the last time. The active mode is highlighted in yellow. '
            help_text = help_text + 'When stopped, the program waits for the user to click on a button or an axis. '
            help_text = help_text + 'When looping, the times cycle automatically (wrapping at either end) until stopped.\n\n'
            help_text = help_text + 'To stop, click ■, or click anywhere else (that click is then actioned as normal). '
            help_text = help_text + 'Clicking one of the time buttons while looping changes direction, stops, steps or jumps. '
        elif help_but.split(' ')[0] == 'Dataset':
            help_text = help_text + 'Change between Datasets.'
        elif help_but.split('-')[0] == 'Dat':
            help_text = help_text + 'The difference between Datasets.'
        elif help_but == 'regrid_meth':
            help_text = help_text + 'Changes the regridding method when different configurations are compared. '
            help_text = help_text + 'Cycles through Regrid: Bilin for bilinear interpolation and Regrid: NN for nearest neighbour interpolation.'

    help_text = help_text + '\n\nClick on this window to close.'

    return help_text


def load_nemo_slice_zlev_helptext():
    """
    Return the main help text of the interactive NEMO netCDF viewer.

    Returns
    -------
    str
        Multi-line usage text describing the viewer, its arguments and its controls.

    Example
    -------
    >>> nemo_slice_zlev_helptext = load_nemo_slice_zlev_helptext()
    >>> print(nemo_slice_zlev_helptext)
    """

    nemo_slice_zlev_helptext=textwrap.dedent('''\
    Interactive NEMO ncfile viewer.
    ===============================
    Developed by Jonathan Tinker Met Office, UK, December 2023
    ==========================================================
    
    When calling from the command line, it uses a mix of positional values, and keyword value pairs, via argparse.

    The first two positional keywords are the NEMO configuration "config", 
    and the second is the list of input file names "fname_lst" - this is the for the first 
    data set, for the T grid other file list are provided with the --files argument - see later.
    
    config: should be AMM7, AMM15, CO9p2, ORCA025, ORCA12. Other configurations will be supported soon. 
    fname_lst: supports wild cards, but should be  enclosed in quotes.
    e.g.
    python NEMO_nc_slevel_viewer_dev.py amm15 "/directory/to/some/files/prodm_op_am-dm.gridT*-36.nc" 

    if using a variable in the file list use:


        expt1=dataset1
        expt2=dataset2

        flist1=$(echo "/directory/to/some/files/${expt1}/prodm_op_am-dm.gridT*-36.nc)
        flist2=$(echo "/directory/to/some/files/${expt2}/prodm_op_am-dm.gridT*-36.nc)

    Optional arguments are give as keyword value pairs, with the keyword following a double hypen.
    for some argements, (th, files etc.), there are mulitple values given                                         
    We will list the most useful options first.

    
    --files - additional file list for different datasets and grid, e.g. to show the different 
        between two sets of files. 
        
        --files is followed by the data set number, and the grid, before the file list,  
        enclose in quotes. Make sure this has the same number of files, with the same dates as 
        fname_lst. This will be checked in later upgrades, but will currently fail if the files
        are inconsistent

    
    --files 1 U - specify a consistent set of U and V files, to calculate a drived variable current magintude. 
        assumes the variable vozocrtx is present. Later upgrade will allow other current variable names. 
        Must have both U_fname_lst and V_fname_lst.
    --files 1 V - specify a consistent set of U and V files, to calculate a drived variable current magintude. 
        assumes the variable vomecrty is present. Later upgrade will allow other current variable names. 
        Must have both U_fname_lst and V_fname_lst.
        
    --files 2 U as above for a second data set
    --files 2 V as above for a second data set
                                             
    --files 1 WW3 for WW3 data on the AMM15 grid, in netcdf files
    --files 2 WW3 as above for a second data set
                                             
    --files 1 I for NEMOVAR increment data (use --gr_1st I if the positional files are increments) 
    --files 2 I as above for a second data set
                                             
    --configs - it is now possible to compare two differnt amm7 and amm15 data
    the positional config is dataset 1; configs for other datasets are entered as e.g. --configs 2 AMM7
    available configs include:
        AMM7, AMM15, CO9P2, ORCA025, ORCA025EXT,  ORCA12, GCOAST, AMM7CMEMS or AMM15CMEMS
                                             
    --ii            initial ii value
    --jj            initial jj value
    --ti            initial ti value
    --zz            initial zz value
    --lon           initial lon value
    --lat           initial lat value
    --date_ind      initial date value in '%Y%m%d' format, or a differnt format with --date_fmt
    --date_fmt      format for reading dates
    
    When displaying large datasets it can take a long time to load the file (connecting with xarray vis open_mfdataset). 
    When a button press requires new data to be display that can also take time. The slowest part to read new data is 
    when loading time series of data through files - uses in the hovmuller plots and the time series. There is a button
    to turn on and off reloading of these data, which can speed up the response. To speed up the initial display, 
    this can also be turned off at the command line with:
    
    --hov_time False

    --zlim_max - maximum depth to show, often set to 200. Default is None

    Data Thinning
    =============
    To speed up handling of large files and datasets, you can "thin" the data, only loading every x row and column of the data:
        data[thd[1]['y0']:thd[1]['y1']:thd[1]['dy'],thd[1]['x0']:thd[1]['x1']:thd[1]['dx']]

    When commparing two data sets, you can thin them separately

    You can also thin how many files are read in, skipping files, and setting the first and last file in the file list,
    
    The argument is --th, followed by the dataset number (1, 2, 3...), the thinning option, and the value

    the first thinning option for the first data set are applied to all datasets, and then replaced if present.

    use the option --th 1 dxy 5, --th dxy 5, --th 1 df 5

    e.g.
    
    --th 1 dxy 5 thin the data, to only load the 5th row and column
    --th 1 dx 5  thin the data, to only load the 5th row
    --th 1 dy 5  thin the data, to only load the 5th column
                                           
    --th 2 dx 5  thin the data of the second data set, if of a differnt configuration.
    
    or thinned temporally, skipping some of the files: 
    
    --th 1 df    thin the data, to only load the xth file
    --th 1 f0    thin the data, to only load the files after the xth
    --th 1 f1    thin the data, to only load the files before the xth
    
    It is also possible to only load a reduced region:
    
    --th 1 x0    first row to load
    --th 1 x1    last row to load
    --th 1 y0    first column to load
    --th 1 y1    last column to load
    
    --th 2 x0    first row to load of the second data set, if of a differnt configuration.
    --th 2 x1    last row to load of the second data set, if of a differnt configuration.
    --th 2 y0    first column to load of the second data set, if of a differnt configuration.
    --th 2 y1    last column to load of the second data set, if of a differnt configuration.
    
    When displaying large files, it is often the plotting that reduces the responisveness. AMM15 is
    ~1500*1500, but most of this detail is not visible. You can reduce the number of pixels
    displayed in the map plot to pxy pixels x pxy, which often speeds up the plotting.
                                             
    --th 1 pxy    Maximum pixels displayed (500 is a good starting point)

    Cut-outs
    ========
    cutx0/cutx1/cuty0/cuty1 select a sub-region using grid indices of the full grid. e.g. the
    ORCA12 operational NWS cut-out (from January) is:

    --th 1 cutx0 3000 --th 1 cutx1 3715 --th 1 cuty0 2500 --th 1 cuty1 3200

    (previously: cutx0 3093 cutx1 3596 cuty0 2527 cuty1 3224).
    --th 1 lon MIN MAX MIN MAX and --th 1 lat ... take four values.

    Other loading options
    =====================
    --gr_1st GRID   grid of the positional files if not T (e.g. only WW3, U or increment files).
    --forced_dim GRID x XNAME y YNAME   name the x and y dimensions for a grid, e.g.
        --forced_dim U x x_grid_U y y_grid_U
    --rename_var NEWNAME OLD1 OLD2   rename variables on load so datasets can be compared, e.g.
        --rename_var votemper temperature temp
    --define_time "%Y%m%d%H%M%S" HOURS   set time for files with no usable time (e.g. increments).
    --ld_lst 0,1,2  --ld_lab_lst -36,-12,012  --ld_nctvar time_counter   forecast lead times.
    --EOS 1 E2T   convert between EOS80 and TEOS10 for a dataset (or 2 T2E).
    --resample_freq 1m   temporal mean over a period.
    --tide_harm True   tidal harmonic data with an extra constituent dimension; a "Tide: <const>"
        button changes the constituent. --tide_harm dim NAME names the dimension.

    Comparing datasets
    ==================
    --secdataset_proc "Dat2-Dat1"   initial processing of the second dataset ("Dataset 1",
        "Dataset 2" or "Dat2-Dat1"; for justplot use underscores, e.g. Dataset_1).
    --do_grad N   initial gradients: 0 off, 1 horizontal, 2 vertical.
    --do_adjacent_map True   when comparing regridded datasets of different configs (e.g. CMEMS
        MFC NWS, BAL and IBI), show adjacent maps; otherwise all are cut to the first config.
    --datlabs 1 LABEL   dataset labels.

    Observations (NEMO feedback files)
    ==================================
    --Obs_dict DATASET TYPE FILE   with TYPE one of ProfT, ProfS, SST_ins, SST_sat, SLA, ChlA.
    e.g. for AMM7 (profile file holds both T and S):

    --Obs_dict 1 ProfT profb_fdbk.nc --Obs_dict 1 ProfS profb_fdbk.nc --Obs_dict 1 SST_ins sstfb_fdbk.nc
        --Obs_dict 1 SST_sat sstfb_fdbk.nc --Obs_dict 1 SLA slafb_fdbk.nc

    --Obs_type_hide S_argo S_ships ...   initially hidden platform types: T_argo, T_ships,
        T_gliders, T_other, S_argo, S_ships, S_gliders, S_other, SST_ships, SST_drifter, SST_moored.
    Other: --Obs_hide, --Obs_hide_edges, --Obs_pair_loc, --Obs_AbsAnom, --Obs_anom_clim MIN MAX,
        --Obs_show_with_diff_var.

    True/False options take True or False (T/F). Defaults: True for clim_pair, fig_cutout,
    do_match_time, trim_files, Obs_pair_loc, Obs_AbsAnom; False for the rest.
    See COMMAND_LINE_GUIDE.txt for fuller descriptions and examples.
                                             
    
    It is possible to save figures, these will also have text files with the settings to recreate the figure
    at a higher resolution (more files, less thining) with just plot

    --fig_dir - directory for figure output
    --fig_lab - label to add to filesnames, so can compare runs.
    --fig_cutout - save full screen, or cut off the buttons - this is the defaulted to True

    --clim_sym use a symetrical colourbar -defaulted to False
    --clim_pair use the same color limits between datasets. Can be changed with a button click
    --use_cmocean - use cmocean colormaps -defaulted to False

    --verbose_debugging - prints out lots of statements at run time, to help debug -defaulted to False

    
    Overview
    ========
    When the viewer loads, there is a series of variable buttons on the left hand side, fuction buttons on the right hand side, and subplots.
    The main subplot is on the left, which is  2d lon lat surface plot. The right hand plots (top to bottom) show a zonal and meridonial slice, 
    a hovmoller plot and a timeseries. The active location is showns as crosshairs on each subplot. 
                                             
    When you click, text will appear in the top right hand saying waiting, which will then update with the function/variable name.
    this shows that it is working.  When you click zoom, the zoom button with turn red after the first click, and then back to 
    black after the second click. 

    Changing the current location
    =============================
    You can change the horizontal location by clicking on the map, or the either of the slices. YOu can change the depth by clicking on the hovmuller plots, 
    and change the time by clicking on the time series. 

    The viewer initially shows the surface slice, and the viewer is in depth level mode (Note the Depth Level button is red on the right hand side). 
    When you change the depth by clicking on the hovmuller diagram, you take a z slice though AMM scoorinates, therefore the coastline 
    changes when you go deeper. If you want to see the surface, the bed, or the surface minus bed, you can click the buttons on the right hand side.
    these will change to red depending on your choice - remembering to click twice.  When you wnat to go back to the depth level, click back on depth level.
    
    
    Changing variables
    ==================
    You can change variables by clicking (twice) on the variable buttons on the left hand side. the current variable is in red. 3d variables are have black boxes
    2d variables have green boxes, derived variables have blue boxes
    
    Changing Datasets
    ==================
    You can load two data sets using --fname_lst_2nd, and then switch between the dataset, and show there differnce with the "Dataset 1", "Dataset 2", "Dat1-Dat2", "Dat2-Dat1" buttons.

    Time controls: Play and Stop
    ==================
    The buttons at the bottom left (|<  <<  <  ■  >  >>  >|) work like ncview: first time, loop backwards, step back one time, stop, step forward one time, loop forwards, last time.
    When stopped (the default), the program awaits a mouse click to continue. 
    When looping, the timeslices are cycled through, wrapping at either end. The program does not await a mouse click to continue, 
    so clicking on any other button or axis stops the looping, and that click is then actioned as normal. 
    Clicking a time button while looping changes direction, stops, steps, or jumps to the first/last time. 
    
    Zooming
    =======

    You can zoom, by .
        1) clicking on the zoom button, 
        2) clicking on the map at the bottom left hand point of your area of interest, 
        3) clicking on the map at the top right hand point of your area of interest, 
        4) clicking on some white space.

    Yo 

    Colour Zooming
    ==============
    The default colormap limits are based on the 5th and 95th percentile value that occurs within the subplot.
    If you can want tighter colour limits you can zoom the colorbar, reset to the original default values, or zoom out.
    
    To zoom in on the colourbar
        1)  Click Clim: Zoom
        2)  Click on the colorbar of the map (left hand subplot) at the desired lower colour limit
        3)  Click on the desired upper colour limit of the colorbar.
        4)  Click on white space.

    To zoom out of the colorbar (double the colorbar range, with the same middle value)
        1) Click Clim: Expand
        2) Click whitespace
    
    To reset the default colorbar limits
        1) Click Clim: Reset
    
    Colourmap scaling
    =================
    You can set the colorbar to logarithmic or normal.
    However there appears to be a matplotlib bug with logarithmic colorbars
        All the colorbars share the same colour limits when in log scale. 

    It doesn't appear to work when comparing two sets of files.
    It doens't handle negative values very well. 
    


    Saving figures
    ==============
    You can take snap shots of the screen by clicking Save Figure, and then clicking white space. 
    Files will be saved in the dirertory given with the --fig_dir option.
    Figures will be named based on the variable, ii,jj, ti and zz location, and with a figure label
    given with the --fig_lab option. By default, the savedfigure will exclude the buttons. If you want
    the full screen (or the cut out is not optimised) use  the --fig_cutout False option.

    Just plotting
    =============
    When analysing large datasets, the loading and interactivity can be slow. thinnig the data allows 
    reasonable performance at reduce resolution. One approach is to use this low-res option to find 
    intersting features, then save the figure and the options in an text files. These can then be edited
    (e.g. reducing the thinning), and the viewer can be run in "justplot" mode, where it loads the data
    and saves the figures without any interactivity. This can even be run on spice.
    
    --justplot True                 Just plot mode
    --justplot_date_ind             additional dates to plot
    --justplot_secdataset_proc      datasets to plot
    --justplot_z_meth_zz            depths to plot

    Quit
    ====
    Click quit, then white space. The figure should close. 


    Developed by Jonathan Tinker Met Office, UK, December 2023
    ==========================================================
    
    ''')

    return nemo_slice_zlev_helptext



__all__ = ['scale_color_map', 'get_clim_pcolor', 'set_clim_pcolor', 'shared_percentile_clim', 'set_perc_clim_pcolor', 'set_perc_clim_pcolor_in_region', 'get_colorbar_values', 'get_pnts_pcolor_in_region', 'current_barb', 'pop_up_opt_window', 'pop_up_info_window', 'get_help_text', 'load_nemo_slice_zlev_helptext']
