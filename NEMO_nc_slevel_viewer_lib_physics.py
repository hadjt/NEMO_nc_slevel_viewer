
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


def field_gradient_2d(tmpdat_in,e1t_in,e2t_in,
                      do_mask = False,curr_griddict= None,
                      meth_2d=0,meth=0, abs_pre = False, abs_post = False, regrid_xy = False,dx_d_dx = False):
    """
    Horizontal gradient of a 2D field, in units per km.

    Cell widths (e1t, e2t) are cumulatively summed to give distances, and
    the gradient magnitude (or one component) is calculated by finite differences.
    Invalid cell sizes (<0 or >1e6 m) are set to zero.

    Parameters
    ----------
    tmpdat_in : 2D array
        Field to differentiate.
    e1t_in, e2t_in : 2D array
        Grid cell widths in the x and y directions (m).
    do_mask : bool
        If True, mask land points using curr_griddict['tmask'][0].
    curr_griddict : dict
        Grid dictionary containing 'tmask' (needed if do_mask).
    meth_2d : int
        0 = gradient magnitude, 1 = d/dx, 2 = d/dy.
    meth : int
        0 = centred difference, 1 = forward difference.
    abs_pre, abs_post : bool
        Take the absolute value of the data before / the result after differentiating.
    regrid_xy : bool
        Not used.
    dx_d_dx : bool
        If True, return the raw difference without dividing by distance.

    Returns
    -------
    np.ma.MaskedArray
        2D gradient field, masked where the gradient could not be calculated (edges).

    Example
    -------
    >>> grad = field_gradient_2d(map_dat, thd[1]['dx']*grid_dict['Dataset 1']['e1t'],
    ...                          thd[1]['dx']*grid_dict['Dataset 1']['e2t'],
    ...                          do_mask=True, curr_griddict=grid_dict['Dataset 1'])
    """

    # Copy inputs, so can't affect originals.
    e1t = e1t_in.copy()
    e2t = e2t_in.copy()
    
    if abs_pre:
        tmpdat = np.abs(tmpdat_in.copy())
    else:
        tmpdat = tmpdat_in.copy()

    # Where land suppression is used, can have bad values in land processors (i.e. 1e308).
    # if negative cell width/height, set to zero. if greater then 1000km, set to zero
    e1t[e1t<0] = 0
    e1t[e1t>1e6] = 0
    e2t[e2t<0] = 0
    e2t[e2t>1e6] = 0

    # if masking land points, set land cell width/height to zero, and land data points to np.ma.masked
    if do_mask:
        tmpmask = curr_griddict['tmask'][0] == False

        e1t[tmpmask] = 0
        e1t[tmpmask] = 0
        e2t[tmpmask] = 0
        e2t[tmpmask] = 0
        tmpdat = np.ma.array(tmpdat, mask  = tmpmask )



    nlat,nlon = e1t.shape


    xs = e1t.cumsum(axis = 1)
    ys = e2t.cumsum(axis = 0)

    if meth == 0: # centred difference:

        if dx_d_dx:
            dtmpdat_dx_c = (tmpdat[1:-1,2:] - tmpdat[1:-1,:-2])
            dtmpdat_dy_c = (tmpdat[2:,1:-1] - tmpdat[:-2,1:-1])
        else:
            dtmpdat_dx_c = (tmpdat[1:-1,2:] - tmpdat[1:-1,:-2])/(0.001*2*(xs[1:-1,2:] - xs[1:-1,:-2]))
            dtmpdat_dy_c = (tmpdat[2:,1:-1] - tmpdat[:-2,1:-1])/(0.001*2*(ys[2:,1:-1] - ys[:-2,1:-1]))

        dtmpdat_dkm = np.sqrt( (dtmpdat_dx_c)**2 + (dtmpdat_dy_c)**2   )


        dtmpdat_dkm_out = np.ma.zeros((nlat,nlon))
        dtmpdat_dkm_out[:] = np.ma.masked
        if   meth_2d == 0:
            dtmpdat_dkm_out[1:-1,1:-1] = dtmpdat_dkm
        elif meth_2d == 1:
            dtmpdat_dkm_out[1:-1,1:-1] = dtmpdat_dx_c
        elif meth_2d == 2:
            dtmpdat_dkm_out[1:-1,1:-1] = dtmpdat_dy_c

    elif meth == 1:

        if dx_d_dx:
            dtmpdat_dx_c = (tmpdat[:-1,1:] - tmpdat[:-1,:-1])
            dtmpdat_dy_c = (tmpdat[1:,:-1] - tmpdat[:-1,:-1])
        else:
            dtmpdat_dx_c = (tmpdat[:-1,1:] - tmpdat[:-1,:-1])/(0.001*2*(xs[:-1,1:] - xs[:-1,:-1]))
            dtmpdat_dy_c = (tmpdat[1:,:-1] - tmpdat[:-1,:-1])/(0.001*2*(ys[1:,:-1] - ys[:-1,:-1]))

        dtmpdat_dkm = np.sqrt( (dtmpdat_dx_c)**2 + (dtmpdat_dy_c)**2   )


        dtmpdat_dkm_out = np.ma.zeros((nlat,nlon))
        dtmpdat_dkm_out[:] = np.ma.masked

        if   meth_2d == 0:
            dtmpdat_dkm_out[:-1,:-1] = dtmpdat_dkm
        elif meth_2d == 1:
            dtmpdat_dkm_out[:-1,:-1] = dtmpdat_dx_c
        elif meth_2d == 2:
            dtmpdat_dkm_out[:-1,:-1] = dtmpdat_dy_c

    if abs_post:
        dtmpdat_dkm_out = np.abs(dtmpdat_dkm_out)
    
    return dtmpdat_dkm_out


def interp1dmat_wgt(indata, wgt_tuple):
    """
    Interpolate 3D or 4D data to a fixed depth, using precomputed weights.

    Parameters
    ----------
    indata : np.ma.MaskedArray
        Data with shape (nz, ny, nx), or (nt, nz, ny, nx).
    wgt_tuple : tuple
        Output of interp1dmat_create_weight:
        (ind1, ind2, wgt1, wgt2, xind_mat, yind_mat, wgt_mask).

    Returns
    -------
    np.ma.MaskedArray
        Data at the requested depth, shape (ny, nx) or (nt, ny, nx),
        masked where wgt_mask is True.

    Example
    -------
    >>> wgt_tuple = interp1dmat_create_weight(gdept, 100.)
    >>> data_100m = interp1dmat_wgt(data_3d, wgt_tuple)
    """
    # ind1, ind2, wgt1, wgt2, xind_mat,yind_mat, wgt_mask = interp1dmat_create_weight(gdept,z_lev,use_xarray_gdept = False)
    # outdata = interp1dmat_wgt(indata, ind1, ind2, wgt1, wgt2, xind_mat,yind_mat, wgt_mask)
    # wgt_tuple = interp1dmat_create_weight(gdept,z_lev,use_xarray_gdept = False)
    # outdata = interp1dmat_wgt(indata, wgt_tuple)
    
    
    ind1, ind2, wgt1, wgt2, xind_mat,yind_mat, wgt_mask = wgt_tuple
    if len(indata.shape) == 3:
        outdata = np.ma.array(wgt1*indata[ind1,xind_mat,yind_mat] + wgt2*indata[ind2,xind_mat,yind_mat])
        outdata.mask = outdata.mask | wgt_mask
    elif len(indata.shape) == 4:
        nt = indata.shape[0]
        outdata = np.ma.zeros((nt,) + indata.shape[2:])*np.ma.masked
        for ti in range(nt): outdata[ti,:,:] = np.ma.array(wgt1*indata[ti,ind1,xind_mat,yind_mat] + wgt2*indata[ti,ind2,xind_mat,yind_mat])
        for ti in range(nt): outdata[ti,:,:].mask = outdata[ti,:,:].mask | wgt_mask
        #pdb.set_trace()
    return outdata


def interp1dmat_create_weight(gdept,z_lev,use_xarray_gdept = False):
    """
    Create indices and linear weights to interpolate a 3D field to depth z_lev.

    For each water column, the two model levels either side of z_lev are found,
    along with their linear interpolation weights. Points where z_lev is outside
    the column's depth range (or the column is shallower than 1 m thick) are
    flagged in wgt_mask. For z_lev == 0 the surface level is used.

    Parameters
    ----------
    gdept : 3D array
        Depth of each grid box (nz, ny, nx), masked array (or xarray data
        if use_xarray_gdept is True).
    z_lev : float
        Target depth (m).
    use_xarray_gdept : bool
        Set True if gdept is an xarray object.

    Returns
    -------
    tuple
        (ind1, ind2, wgt1, wgt2, xind_mat, yind_mat, wgt_mask), for use
        with interp1dmat_wgt.

    Example
    -------
    >>> wgt_tuple = interp1dmat_create_weight(grid_dict['Dataset 1']['gdept'], 50.)
    >>> data_50m = interp1dmat_wgt(data_3d, wgt_tuple)
    """
    # ind1, ind2, wgt1, wgt2, xind_mat,yind_mat, wgt_mask = interp1dmat_create_weight(gdept,z_lev,use_xarray_gdept = False)

    import socket
    computername = socket.gethostname()
    comp = 'linux'
    if computername in ['xcel00','xcfl00']: comp = 'hpc'

    ## Trouble shooting HPC seg fault
    verbose_debugging = False
    if verbose_debugging: from datetime import datetime
    if verbose_debugging: import pdb
    nz,nlon,nlat = gdept.shape


    

    
    if verbose_debugging: print('gdept_ma', datetime.now())
    if use_xarray_gdept:
        gdept_ma = np.array(gdept)
    else:
        gdept_ma = gdept
    gdept_ma_min = gdept_ma.min(axis = 0)
    gdept_ma_max = gdept_ma.max(axis = 0)
    #gdept_ma_ptp = gdept_ma.ptp(axis = 0)
    gdept_ma_ptp = np.ptp(gdept_ma,axis = 0)

    if verbose_debugging: print('x_mat, y_mat', datetime.now())

    if use_xarray_gdept:
        xind_mat = np.zeros(gdept.shape[1:], dtype = 'int')
        yind_mat = np.zeros(gdept.shape[1:], dtype = 'int')
    else:
        xind_mat = np.zeros(gdept_ma.shape[1:], dtype = 'int')
        yind_mat = np.zeros(gdept_ma.shape[1:], dtype = 'int')
    #for zi in range(nz): zind_mat[zi,:,:] = zi
    for xi in range(nlon): xind_mat[xi,:] = xi
    for yi in range(nlat): yind_mat[:,yi] = yi


    if use_xarray_gdept:
        if verbose_debugging: print('ind1', datetime.now())
        ind1 = (gdept_ma<z_lev).sum(axis = 0).astype('int')
        ind1[ind1 == nz] = 0
        if verbose_debugging: print('ind2', datetime.now())
        ind2 = (nz-1)-(gdept_ma>z_lev).sum(axis = 0).astype('int')

    else:
        if verbose_debugging: print('ind1', datetime.now())
        ind1 = (gdept_ma<z_lev).sum(axis = 0).data.astype('int')
        ind1[ind1 == nz] = 0
        if verbose_debugging: print('ind2', datetime.now())
        ind2 = (nz-1)-(gdept_ma>z_lev).sum(axis = 0).data.astype('int')
    #tmpind2 = (gdept_ma>z_lev).sum(axis = 0).data.astype('int')
    #ind2 = (nz-1)-tmpind2

    #plt.pcolormesh(gdept_ma[ind1,xind_mat,yind_mat]) ; plt.colorbar() ; plt.show()
    #plt.pcolormesh(gdept_ma[ind2,xind_mat,yind_mat]) ; plt.colorbar() ; plt.show()

    if verbose_debugging: print('z_ind1', datetime.now())
    z_ind1 = gdept_ma[ind1,xind_mat,yind_mat]
    if verbose_debugging: print('z_ind2', datetime.now())
    z_ind2 = gdept_ma[ind2,xind_mat,yind_mat]
    dz_ind = z_ind1-z_ind2

    if verbose_debugging: print('zdist', datetime.now())
    zdist1 = z_ind1 - z_lev
    zdist2 = z_lev - z_ind2

    if verbose_debugging: print('zdist_norm', datetime.now())
    if comp == 'hpc':
        zdist1_norm = zdist1.copy()
        zdist2_norm = zdist1.copy()

        for xi in range(nlon):
            for yi in range(nlat): zdist1_norm[xi,yi] = zdist1[xi,yi]/dz_ind[xi,yi]
            for yi in range(nlat): zdist2_norm[xi,yi] = zdist2[xi,yi]/dz_ind[xi,yi]
            
    else:
        zdist1_norm = zdist1/dz_ind
        zdist2_norm = zdist2/dz_ind


    if verbose_debugging: print('wgt', datetime.now())
    wgt1 = zdist2_norm
    wgt2 = zdist1_norm

    if verbose_debugging: print('wgt_mask', datetime.now())

    wgt_mask = (z_lev > gdept_ma_max) | (z_lev < gdept_ma_min) | (gdept_ma_ptp<1)

    if z_lev == 0:
        ind1[:,:]= 1
        ind2[:,:]= 0
        wgt1[:,:]= 0.
        wgt2[:,:]= 1.
        #wgt_mask = gdept_ma[0] == 0.1
        wgt_mask[:] = False

    return ind1, ind2, wgt1, wgt2, xind_mat,yind_mat, wgt_mask

    pdb.set_trace()


def ismask(tmpvar):
    """
    Return True if the input is a numpy masked array.

    Example
    -------
    >>> ismask(np.ma.array([1, 2], mask=[0, 1]))
    True
    """

    ismask_out = False
    if isinstance(tmpvar,np.ma.core.MaskedArray):
        ismask_out = True

    return ismask_out


def nearbed_int_index_val(tmp3dmasknbivar):
    """
    Extract the near-bed value of a 3D masked variable (deepest unmasked level).

    Parameters
    ----------
    tmp3dmasknbivar : np.ma.MaskedArray
        3D data (nz, ny, nx), masked below the sea bed.

    Returns
    -------
    np.ma.MaskedArray
        2D (ny, nx) near-bed values, invalid values masked.

    Example
    -------
    >>> nb_data = nearbed_int_index_val(data_3d)
    """
    nbzindint,nbiindint,nbijndint,tmask = nearbed_int_index_func(tmp3dmasknbivar)

    tmp_nb_mat = nearbed_int_use_index_val(tmp3dmasknbivar,nbzindint,nbiindint,nbijndint,tmask)
    
    return tmp_nb_mat


def nearbed_int_use_index_val(tmp3dmasknbivar,nbzindint,nbiindint,nbijndint,tmask):
    """
    Extract near-bed values of a 3D variable using precomputed indices.

    Parameters
    ----------
    tmp3dmasknbivar : np.ma.MaskedArray
        3D data (nz, ny, nx).
    nbzindint, nbiindint, nbijndint : 2D int arrays
        Near-bed level, and the two horizontal indices, from nearbed_int_index_func.
    tmask : array
        Mask (not used in the calculation).

    Returns
    -------
    np.ma.MaskedArray
        2D near-bed values, with invalid values masked.

    Example
    -------
    >>> nbz, nbi, nbj, tmask = nearbed_int_index_func(data_3d)
    >>> nb_data = nearbed_int_use_index_val(data_3d, nbz, nbi, nbj, tmask)
    """
    
    tmp_nb_mat = np.ma.masked_invalid(tmp3dmasknbivar[nbzindint,nbiindint,nbijndint])
    
    return tmp_nb_mat


def nearbed_int_index_func(tmp3dmasknbivar):
    """
    Find integer indices of the near-bed (deepest unmasked) grid box in each column.

    Parameters
    ----------
    tmp3dmasknbivar : np.ma.MaskedArray
        3D data (nz, ny, nx), masked below the sea bed.

    Returns
    -------
    nbzindint, nbiindint, nbijndint : 2D int arrays
        Vertical index of the near-bed box, and the horizontal index arrays
        for use in fancy indexing.
    tmask : array
        Mask of the input data.

    Example
    -------
    >>> nbz, nbi, nbj, tmask = nearbed_int_index_func(data_3d)
    >>> nb_data = data_3d[nbz, nbi, nbj]
    """

    tmask = tmp3dmasknbivar.mask

    nz, nj, ni = tmask.shape

    nbzindint = np.maximum(((tmask == False).sum(axis = 0)-1),0).astype('int')
    nbiindint,nbijndint = np.meshgrid(np.arange(nj).astype('int'),np.arange(ni).astype('int'))

    #tmpnbt = tmp3dmasknbivar[nbindint.astype('int'),nbiindint.astype('int').T,nbijndint.astype('int').T]

    nbiindint,nbijndint = nbiindint.astype('int').T,nbijndint.astype('int').T


    return nbzindint,nbiindint,nbijndint,tmask


def nearbed_index_func(tmp_var):
    """
    Create a boolean 3D mask that is False only at the near-bed grid box of each column.

    If the input is not a masked array, zeros are treated as land.

    Parameters
    ----------
    tmp_var : array or np.ma.MaskedArray
        3D data (nz, ny, nx).

    Returns
    -------
    nbind : 3D bool array
        True everywhere except the near-bed grid box (i.e. True where data
        should be masked to leave only near-bed values).
    tmask : 3D bool array
        Land/below-bed mask of the input.

    Example
    -------
    >>> nbind, tmask = nearbed_index_func(data_3d)
    >>> nb_data = np.ma.array(data_3d, mask=nbind).max(axis=0)
    """

    if ismask(tmp_var):
        tmask = tmp_var.mask.copy()
    else:
        tmp_var = np.ma.masked_equal(tmp_var, 0)
        tmask = tmp_var.mask.copy()

    nz, nj, ni = tmask.shape


    # make an array of the size of the domain with the level numbers
    #zindmat = np.tile(np.arange(51),(297,375,1)).T
    zindmat = np.tile(np.arange(nz),(ni, nj,1)).T

    # Multiply this by the domain mask, so grid boxes below the sea bed are set to zero
    zindmatT = zindmat*(~tmask)

    # Identify the maximum model level for each grid box.
    zindmax = zindmatT.max(axis = 0)

    # ... and turn this into a 3d array, matching the domain grid size
    #zindmaxmat = np.tile(zindmax,(51,1,1))
    zindmaxmat = np.tile(zindmax,(nz,1,1))

    # Find where the grid boxes are not the near bed values (so True where we want to mask)
    nbind = zindmaxmat != zindmat

    #if ((nbind*1).sum(axis = 0).min() != 50) | ((nbind*1).sum(axis = 0).max() != 50) :
    #if ((nbind.astype('int')).sum(axis = 0).min() != (nz-1)) | ((nbind.astype('int')).sum(axis = 0).max() != (nz-1)) :
    if ((nbind).sum(axis = 0).min() != (nz-1)) | ((nbind).sum(axis = 0).max() != (nz-1)) :
        print("ERROR, nbind has found more than one near bed boxes...")
        pdb.set_trace()


    return nbind,tmask


def weighted_depth_mean_masked_var(tmpvar_in, e3_in,output_weighting = False):
    """
    Depth mean of a masked 3D variable, weighted by grid box thickness.

    Parameters
    ----------
    tmpvar_in : np.ma.MaskedArray
        3D data (nz, ny, nx).
    e3_in : 3D array
        Grid box thickness (nz, ny, nx).
    output_weighting : bool
        If True, also return the weights.

    Returns
    -------
    DM_out : np.ma.MaskedArray
        2D depth-mean field.
    dz_wgt : np.ma.MaskedArray
        Weights (only if output_weighting is True).

    Example
    -------
    >>> depth_mean = weighted_depth_mean_masked_var(data_3d, grid_dict['Dataset 1']['e3t'])
    """
    # tmpvar_in and e3_in must be 3d (nz, ny, nx)
    
    #mask e3 with 3d variable mask
    e3_ma = np.ma.array(e3_in,mask = tmpvar_in.mask)
    e3_ma_sum = e3_ma.sum(axis = 0)

    dz_wgt = e3_ma/e3_ma_sum

    DM_out = (tmpvar_in*dz_wgt).sum(axis = 0)

    
    if output_weighting:
        return DM_out,dz_wgt
    else:
        return DM_out


def interp_UV_vel_to_Tgrid(tmp_DMU_in,tmp_DMV_in):
    """
    Interpolate 2D U and V velocities from the Arakawa C-grid U/V points to T points.

    The first row and column of the outputs are masked.

    Parameters
    ----------
    tmp_DMU_in, tmp_DMV_in : 2D arrays
        Eastward (U-grid) and northward (V-grid) velocity, (ny, nx).

    Returns
    -------
    DMU_T, DMV_T, DMUV_T : np.ma.MaskedArray
        U, V and speed sqrt(U**2 + V**2) on the T grid.

    Example
    -------
    >>> U_T, V_T, speed_T = interp_UV_vel_to_Tgrid(U_depth_mean, V_depth_mean)
    """
    numdim = len(tmp_DMU_in.shape)
    if numdim == 2:
        tmp_DMU = tmp_DMU_in
        tmp_DMV = tmp_DMV_in
    else:
        print('Can only have 2 dimension')
        pdb.set_trace()

    nlat_int, nlon_int = tmp_DMU.shape
    DMU_T = np.ma.zeros((nlat_int, nlon_int)) * np.ma.masked
    DMV_T = np.ma.zeros((nlat_int, nlon_int)) * np.ma.masked
    DMUV_T = np.ma.zeros((nlat_int, nlon_int)) * np.ma.masked

    # Interpolate DMU and DMV from U and V grid, to T grid.
    # Confirmed with Jeff Polton, National Oceanography Centre
    DMU_T[ 1:, 1:] = (
        tmp_DMU[ 1:, :-1] + tmp_DMU[ 1:, 1:]
    ) / 2.0
    DMV_T[ 1:, 1:] = (
        tmp_DMV[ :-1, 1:] + tmp_DMV[ 1:, 1:]
    ) / 2.0

    # Calculate the barotropic current speed
    DMUV_T = np.sqrt(DMU_T**2 + DMV_T**2)

    return DMU_T, DMV_T, DMUV_T


def mask_stats(data,mask,sparse=False):
    """
    Statistics of a masked array within each region of an integer region mask.

    For each unique region value in mask, calculates count, mean, total, sum of
    squares, variance, standard deviation, min, max, mean square and spatial
    variance. Region 0 (the area outside the regions) is evaluated over all
    points where mask != 0.

    Parameters
    ----------
    data : np.ma.MaskedArray
        Data to analyse, same shape as mask.
    mask : int array
        Region number of each point.
    sparse : bool
        Set True for sparse data (e.g. EN4 observations): skips the mask/data
        consistency check and the 'out' statistic (set to NaN), and counts only
        unmasked values.

    Returns
    -------
    ave : np.ndarray
        Mean for each region.
    stats : dict
        Arrays (one value per region) with keys 'cnt', 'ave', 'tot', 'tot_sq',
        'var', 'std', 'out', 'ssq', 'min', 'max', 'spat_var'.

    Example
    -------
    >>> ave, stats = mask_stats(map_dat, region_mask)
    >>> stats['std']
    """
    # MLD in mixed areas are masked out, so doesn't include them in the stats. Therefore MLD the stats are only for stratified regions.
    #  not the case with PEA as unstratified areas have a PEA of 0 J/m3  e.g. # sttmpdata.mask = (sttmpdata.data < 10) | sttmpdata.mask


    #tmpdata.mean() # mean as used
    #tmpdata[tmpdata.mask == False].sum()/tmpdata[tmpdata.mask == False].size # mean from the sum of the un masked areas and number of unmasked gridboxes
    #tmpdata.sum()/tmpdata.size # mean from the sum of the all areas and number of all gridboxes

    # if using sparse data (i.e. EN4) use sparse = True - this stops the mask-data check, and the region = 0 "out" stat, which has memory errors.

    reg = np.unique(mask)

    nreg = reg.size

    tot = np.zeros(nreg)
    tot_sq = np.zeros(nreg)
    ave = np.zeros(nreg)
    var = np.zeros(nreg)
    std = np.zeros(nreg)
    cnt = np.zeros(nreg)
    out = np.zeros(nreg)
    min = np.zeros(nreg)
    max = np.zeros(nreg)
    ssq = np.zeros(nreg)


    for regi,regind in enumerate(reg):
        if regind == 0:
            tmpind = mask!=regind
        else:
            tmpind = mask==regind

        if sparse == False:
            if data[tmpind].mask.any():
                print("stop as mask-data disagreement")
                pdb.set_trace()
        tmpdata = data[tmpind]
        #if regi == 1: pdb.set_trace()


        if sparse == False: # if
            cnt[regi] = tmpdata.size
        else:
            cnt[regi] = (tmpdata.mask == False).sum()
        tot[regi] = tmpdata.sum()
        tot_sq[regi] = (tmpdata**2).sum()
        ave[regi] = tmpdata.mean()
        var[regi] = tmpdata.var()
        min[regi] = tmpdata.min()
        max[regi] = tmpdata.max()
        std[regi] = np.sqrt(tmpdata.var())
        #pdb.set_trace()
        if sparse == False: # if
            out[regi] = np.outer(tmpdata,tmpdata).sum() / (cnt[regi]**2)
        else:
            out[regi] = np.nan
        ssq[regi] = (tmpdata**2).mean()




    stats = {}
    stats['cnt'] = cnt
    stats['ave'] = ave
    stats['tot'] = tot
    stats['tot_sq'] = tot_sq
    stats['var'] = var
    stats['std'] = std
    stats['out'] = out
    stats['ssq'] = ssq
    stats['min'] = min
    stats['max'] = max





    spat_var = ave**2*(cnt - 1) - tot**2/cnt  + tot_sq/cnt



    stats['spat_var'] = spat_var

    return ave,stats


def sw_dens(tdata,sdata):
    """
    Seawater density from potential temperature and salinity (UKMO calc_dens polynomial).

    Parameters
    ----------
    tdata : array
        Potential temperature (degC).
    sdata : array
        Salinity (PSU).

    Returns
    -------
    array
        In-situ density rho (kg/m3), i.e. about 1025, not sigma (rho - 1000).

    Example
    -------
    >>> rho = sw_dens(temperature, salinity)
    >>> sigma = sw_dens(temperature, salinity) - 1000.
    """

    #outputs rho density, not sigma (density - 1000)
    #function sw_dens,tdata,sdata,unesco=unesco
    #; Consistent with the ukmo routine calc_dens
    #; tdata = potential temperature i.e. stash 101
    #; sdata = salinity, not stash 102 (stash 102*1000 + 35)

 
    TO=13.4992332
    SO=-0.0022500
    SIGO=24.573651
    #    C=[-.2017283E-03,0.7710054E+00,-.4918879E-05,-.2008622E-02,$
    #      0.4495550E+00,0.3656148E-07,0.4729278E-02,0.3770145E-04,$
    #      0.6552727E+01]
    C=[-.2017283E-03,0.7710054E+00,-.4918879E-05,-.2008622E-02,0.4495550E+00,0.3656148E-07,0.4729278E-02,0.3770145E-04,0.6552727E+01]


#    unesco = 0
#    #  ;
#    #  ;  UNESCO values
#    #  ;
#    if unesco == 1:
#        TO=13.4993292
#        SO=-0.0022500
#        SIGO=24.573975
#        #    C=[-0.2016022E-03,0.7730564E+00,-0.4919295E-05,-0.2022079E-02,$
#        #      0.3168986E+00,0.3610338E-07, 0.3777372E-02, 0.3603786E-04,$
#        #      0.1609520E+01]
#        C=[-0.2016022E-03,0.7730564E+00,-0.4919295E-05,-0.2022079E-02,0.3168986E+00,0.3610338E-07, 0.3777372E-02, 0.3603786E-04,0.1609520E+01]


    TQ=tdata-TO
    #;            SQ=(salt.data(index)-35.0)/1000.-SO
    SQ=(sdata-35.)/1000-SO
    #SQ=sdata-SO

    #if is_cube :
    #dens_out =  ( C[0] + (C[3] + C[6]*SQ)*SQ+(C[2] + C[7]*SQ + C[5]*TQ )*TQ ) * TQ+( C[1] + (C[4] + C[8]*SQ)*SQ ) * SQ * 1000. + SIGO
    #dens_out =  (( C[0] + (C[3] + C[6]*SQ)*SQ+(C[2] + C[7]*SQ + C[5]*TQ )*TQ )* TQ   +  ( C[1] + (C[4] + C[8]*SQ)*SQ )   )     * SQ * 1000. + SIGO

    #dens_out =  ( C[0] + (C[3] + C[6]*SQ.data)*SQ.data+(C[2] + C[7]*SQ.data + C[5]*TQ.data )*TQ.data ) * TQ.data+( C[1] + (C[4] + C[8]*SQ.data)*SQ.data ) * SQ.data * 1000. + SIGO


    part1 = (C[0] + (C[3] + C[6]*SQ)*SQ + (C[2] + C[7]*SQ + C[5]*TQ)*TQ)*TQ
    #if is_cube :
    #
    part2 = ( C[1] + (C[4] + C[8]*SQ)*SQ)*SQ
    #if is_cube :
    sigma_dens_out =  (part1  +  part2)   * 1000. + SIGO
    #dens_out =  ( C[0] + (C[3] + C[6]*SQ.data)*SQ.data+(C[2] + C[7]*SQ.data + C[5]*TQ.data )*TQ.data ) * TQ.data+( C[1] + (C[4] + C[8]*SQ.data)*SQ.data ) * SQ.data * 1000. + SIGO
    #if is_cube :
    #dens_out.units='kg/m^3'



    #
    #    if to_test eq 1 then begin
    #
    #
    #      dens_test.lbfc=639
    #      dens_test.lbuser(3)=0
    #
    #      help,dens_out,dens_test
    #
    #      !p.multi = [0,2,2]
    #      plot,dens_out,dens_test.data
    #      plot,dens_out - dens_test.data
    #
    #      pm0
    #    endif

    return sigma_dens_out + 1000


def pea_TS(T_in,S_in,gdept,e3t_in,tmask = None,calc_TS_comp = False, zcutoff = 400.):
    """
    Potential energy anomaly (PEA, J/m3), integrated from the surface to zcutoff.

    The grid box that straddles zcutoff is partially weighted. Optionally the
    temperature and salinity contributions to PEA are also calculated.

    Parameters
    ----------
    T_in, S_in : 4D array
        Temperature and salinity (nt, nz, ny, nx). Pass masked arrays, or
        provide tmask.
    gdept : 4D masked array
        Grid box depths (used to set index array sizes).
    e3t_in : 4D array
        Grid box thickness.
    tmask : bool array, optional
        True for ocean points. Required if T_in and S_in are not masked arrays.
    calc_TS_comp : bool
        If True, also return the temperature and salinity components of PEA.
    zcutoff : float
        Depth (m) to integrate to.

    Returns
    -------
    pea : np.ma.MaskedArray
        (nt, ny, nx) PEA.
    pea_T, pea_S : np.ma.MaskedArray
        Temperature and salinity contributions (only if calc_TS_comp is True).

    Example
    -------
    >>> pea = pea_TS(T_4d, S_4d, gdept_4d, e3t_4d)
    >>> pea, pea_T, pea_S = pea_TS(T_4d, S_4d, gdept_4d, e3t_4d, calc_TS_comp=True)
    """
    #from call_eos import calc_sigma0, calc_sigmai#, calc_albet

    # Create potential energy anomaly.


    nt,nz = T_in.shape[:2]
    # if t and s are not masked arrays turn them into them
    if np.ma.isMA(T_in):
        T = T_in.copy()
        S = S_in.copy()
            
        if tmask is None:
            tmask = T_in.mask==False

    else:

        if tmask is None:
            print('Must pass tmask if T and S are not masked arrays')
            pdb.set_trace()
        else:
            T = np.ma.array(T_in,mask = tmask==False)
            S = np.ma.array(S_in,mask = tmask==False)

    #create masked array of dz mat (e3t)
    e3t = np.ma.array(e3t_in,mask = tmask==False)
    #make index arrays
    ind_0_mat = gdept.data.astype('int').copy() * 0
    ind_1_mat = gdept.data.astype('int').copy() * 0
    ind_2_mat = gdept.data.astype('int').copy() * 0
    ind_3_mat = gdept.data.astype('int').copy() * 0

    for i in range(ind_0_mat.shape[0]):ind_0_mat[i,:,:,:] = i
    for i in range(ind_1_mat.shape[1]):ind_1_mat[:,i,:,:] = i
    for i in range(ind_2_mat.shape[2]):ind_2_mat[:,:,i,:] = i
    for i in range(ind_3_mat.shape[3]):ind_3_mat[:,:,:,i] = i

    #make a weighting array, being the proportion of the grid box begin above a threshold depth (400m)
    ##################################################################################################

    #curr_gdept = gdept.copy()
    curr_gdept = e3t.cumsum(axis = 1)


    # find depths less than the threshold (int index)
    gb_zcut_int = (curr_gdept < zcutoff) + 0             
    # index of box deeper (not shallower!) than threshold depth
    gb_zcut_ind = gb_zcut_int.sum(axis = 1)[0,:,:]  
    # make sure not greater than depth of water
    gb_zcut_ind = np.minimum(gb_zcut_ind,nz-1)        
    # initialise a weighting matrix
    weight_mat = gb_zcut_int.copy() + 0.          

    # find depth above and below threshold
    #   grid boxes shallower than the threshold
    gdept_sh_zcut = curr_gdept[ind_0_mat[:,0,:,:],gb_zcut_ind-1,ind_2_mat[:,0,:,:],ind_3_mat[:,0,:,:]]

    #   grid boxes deeper than the threshold
    gdept_de_zcut = curr_gdept[ind_0_mat[:,0,:,:],np.minimum(gb_zcut_ind,nz)-0,ind_2_mat[:,0,:,:],ind_3_mat[:,0,:,:]]


    # Find the proportion of the grid box that straddles the threhold,that is above the theshold
    prop_ab_zcut = (zcutoff- gdept_sh_zcut) / (gdept_de_zcut - gdept_sh_zcut)
    
    # when the water column is shallowe than the threshold, 
    #   the index of the grid box above and below don't make sense, 
    #   therefore the proportion, and so the weighting >1.
    # Catch this, by setting the weighting of this grid box to zero.
    prop_ab_zcut[gdept_de_zcut<zcutoff] = 1

    # add this proportion to the weighing array
    weight_mat[ind_0_mat[:,0,:,:],gb_zcut_ind,ind_2_mat[:,0,:,:],ind_3_mat[:,0,:,:]] = prop_ab_zcut

    if weight_mat.max() > 1:
        print('')
        print('Error in pea_TS.')
        print('Logic to produce weighting of grid box> depth threshold has failed.')
        print('')
        pdb.set_trace()

    T_mn_zcut = (T*e3t*weight_mat).sum(axis = 1)/(e3t*weight_mat).sum(axis = 1)
    S_mn_zcut = (S*e3t*weight_mat).sum(axis = 1)/(e3t*weight_mat).sum(axis = 1)

    #3d density field
    #rho = calc_sigma0(T,S)
    #from NEMO_nc_slevel_viewer_lib import sw_dens
    rho = sw_dens(T,S) 


    #Density field from depth average T and S
    #rho_mn_lay_zcut = calc_sigma0(T_mn_zcut,S_mn_zcut)
    rho_mn_lay_zcut = sw_dens(T_mn_zcut,S_mn_zcut)
    rho_mn_zcut = rho.copy()
    for zi in range(rho.shape[1]): rho_mn_zcut[:,zi,:,:] = rho_mn_lay_zcut
    drho_zcut = (rho - rho_mn_zcut)



    #3d density field with depth average salinity
    if calc_TS_comp:
        S_mn_zcut_mat = np.tile(S_mn_zcut,(nz,1,1,1)).transpose((1,0,2,3))
        S_mn_zcut_mat.mask = tmask==False
        #rho_mn_zcut_T = calc_sigma0(T,S_mn_zcut_mat)
        rho_mn_zcut_T = sw_dens(T,S_mn_zcut_mat)
        drho_zcut_T = (rho - rho_mn_zcut_T)

    #potential energy anomaly - depth integrated to depth threshold (400m)
    # mistake pea =  9.81*(drho_zcut*gdept*e3t*weight_mat).sum(axis = 1)/(gdept*weight_mat).sum(axis = 1)
    pea =  9.81*(drho_zcut*curr_gdept*e3t*weight_mat).sum(axis = 1)/(e3t*weight_mat).sum(axis = 1)


    if calc_TS_comp:
        pea_T  =         9.81*(drho_zcut_T*curr_gdept*e3t*weight_mat).sum(axis = 1)/(e3t*weight_mat).sum(axis = 1)
        pea_S = pea*(1-pea_T/pea)

        # if PEA == 0, PEA_S becomes masked.
        # catch this, rather than calculate peas from scratch (which is slow)
        pea_S[pea==0] = -pea_T[pea==0]

        # Check that we have not missed any changes in mask size
        if pea.mask.sum()!=pea_S.mask.sum():
            print('peas different size')
            pdb.set_trace()
        
    if calc_TS_comp:
        return pea,pea_T,pea_S
    else:
        return pea


def vector_div(tmpU, tmpV, tmpdx, tmpdy):
    """
    Horizontal divergence of a 2D vector field, using np.gradient.

    Parameters
    ----------
    tmpU, tmpV : 2D arrays
        Vector components (gradients are taken along axis 0 for U and axis 1 for V).
    tmpdx, tmpdy : float or 2D array
        Grid spacing along axis 0 and axis 1 respectively.

    Returns
    -------
    array
        d(U)/d(axis 0) + d(V)/d(axis 1).

    Example
    -------
    >>> div = vector_div(U, V, dx, dy)
    """
    div_out = (np.gradient(tmpU, axis=0)/tmpdx) + (np.gradient(tmpV, axis=1)/tmpdy)

    return div_out


def vector_curl(tmpU, tmpV, tmpdx, tmpdy):
    """
    Curl (vertical component) of a 2D vector field, using np.gradient.

    Parameters
    ----------
    tmpU, tmpV : 2D arrays
        Vector components.
    tmpdx, tmpdy : float or 2D array
        Grid spacing along axis 0 and axis 1 respectively.

    Returns
    -------
    array
        d(V)/d(axis 0) - d(U)/d(axis 1).

    Example
    -------
    >>> curl = vector_curl(U, V, dx, dy)
    """
    curl_out = (np.gradient(tmpV, axis=0)/tmpdx) - (np.gradient(tmpU, axis=1)/tmpdy)

    return curl_out


def pycnocline_params(rho_4d,gdept_3d,e3t_3d):




    '''
    N2,Pync_Z,Pync_Th,N2_max,N2_maxZ = pycnocline_params(data_inst[tmp_datstr][np.newaxis],grid_dict[tmp_datstr]['gdept'],grid_dict[tmp_datstr]['e3t'])

    Density has dimensions (time, depth, y, x). Map grids have dimensions
    (depth, y, x); time-profile grids include a leading time dimension.
    Thickness is the N2-weighted standard deviation about the pycnocline depth.
    Rejected profiles are masked in the returned pycnocline parameters.

    should density be in 25kg/m3 or 1025kg/m3... should z be positive, N2 be negative?

    

    gdept_mat_ts = np.tile(gdept_mat[np.newaxis,:,np.newaxis,np.newaxis].T,(1,1,1,nt_ts)).T
    dz_mat_ts = np.tile(dz_mat[np.newaxis,:,np.newaxis,np.newaxis].T,(1,1,1,nt_ts)).T




    '''

    minus_z_3d = gdept_3d
    #pdb.set_trace()
    # vertical density gradient
    drhodz = np.gradient(rho_4d, axis = 1)/(-e3t_3d)
    if np.abs(drhodz).sum()!=np.abs(drhodz.sum()): pdb.set_trace


    N2 = drhodz*(-9.81/rho_4d[:,:,:,:])
    N2_dz_sum = (N2*e3t_3d).sum(axis = 1)
    '''
    drho =  rho_4d[:,2:,:,:] -  rho_4d[:,:-2,:,:]
    dz = gdept_3d[2:,:,:] - gdept_3d[:-2,:,:]

    drho_dz = drho/dz
    
    # N, Brunt-Vaisala frequency
    # N**2
    N2 = rho_4d.copy()*0*np.ma.masked
    N2[:,1:-1,:,:]  = drho_dz*(-9.81/rho_4d[:,1:-1,:,:])
    N2[:,0,:,:]= N2[:,1,:,:]
    '''

    # https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2018JC014307
    # Equation 14

    
    # Pycnocline Depth:
    #Pync_Z = ((N2*gdept_3d)*e3t_3d).sum(axis = 1)/N2_dz_sum
    Pync_Z = -((N2*(-minus_z_3d))*e3t_3d).sum(axis = 1)/N2_dz_sum
                    
    # Pycnocline thickness:
    #Pync_Th  = np.sqrt(((N2*(gdept_3d-Pync_Z)**2)*e3t_3d).sum(axis = 1)/N2_dz_sum)
    
    
    #Pync_Th  = np.sqrt(((N2*((-minus_z_3d)-Pync_Z)**2)*e3t_3d).sum(axis = 1)/N2_dz_sum)
    Pync_Th  = np.sqrt(((N2*((minus_z_3d.T)-Pync_Z.T).T**2)*e3t_3d).sum(axis = 1)/N2_dz_sum)
    
    

    # Depth of max Nz
    # find array size
    n_t,n_z, n_j, n_i = rho_4d.shape

    # Make dummy index array
    n_i_mat, n_j_mat = np.meshgrid(range(n_i), range(n_j))


    # find index of maximum N2 depth
    N2_max_arg = N2.argmax(axis = 1)
    N2_max = N2.max(axis = 1)
    #pdb.set_trace()
    # use gdept to calcuate these as a depth
    if gdept_3d.ndim == 3:
        N2_maxZ = gdept_3d[N2_max_arg,n_j_mat,n_i_mat]
    elif gdept_3d.ndim == 4:
        time_ind = np.arange(n_t)[:,np.newaxis,np.newaxis] if gdept_3d.shape[0] > 1 else 0
        N2_maxZ = gdept_3d[time_ind,N2_max_arg,n_j_mat,n_i_mat]
    else:
        raise ValueError('pycnocline_params requires a 3D or 4D depth grid')
    N2_maxZ = np.ma.asarray(N2_maxZ)

    # 2026/09/13 Sometimes pynocline thickness and depth blow up >|1e5|, ~|1e19|.
    # this is because N2_dz_sum is near zero. 
    # because the density gradent (with depth) integrates to near zero.
    # i.e. the density isn't alway increasing with depth.
    #    a simple catch is to mask output to when this is small. 
    #    it can be |1e-6| and ok (4.337568118184319e-06), 
    #    and much much smaller when bad (1.7268884212147048e-19)
    #    so setting to 1e-9... but may need tuning.
    no_rho_grad_ind = np.abs(N2_dz_sum)<1e-9
    neg_Pync_Z_ind = Pync_Z<0 # reject any negative pynocline depths 
    abs_Pync_Z_ind = np.abs(Pync_Z)>250 # reject any pynocline depths greater then 250
    abs_Pync_Th_ind = np.abs(Pync_Th)>400 # reject any pynocline thickness greater then 400

    rej_prof_ind = no_rho_grad_ind|neg_Pync_Z_ind|abs_Pync_Z_ind|abs_Pync_Th_ind
    rej_prof_ind = no_rho_grad_ind.filled(True)|neg_Pync_Z_ind.filled(True)|abs_Pync_Z_ind.filled(True)|abs_Pync_Th_ind.filled(True)

    if rej_prof_ind.any():
        Pync_Z[rej_prof_ind] = np.nan
        Pync_Z[rej_prof_ind] = np.ma.masked
        Pync_Th[rej_prof_ind] = np.nan
        Pync_Th[rej_prof_ind] = np.ma.masked
        N2_max[rej_prof_ind] = np.nan
        N2_max[rej_prof_ind] = np.ma.masked
        N2_maxZ[rej_prof_ind] = np.nan
        N2_maxZ[rej_prof_ind] = np.ma.masked

        no_rho_grad_4d = np.broadcast_to(no_rho_grad_ind.filled(True)[:,np.newaxis,:,:],N2.shape)
        N2[no_rho_grad_4d] = np.nan
        N2[no_rho_grad_4d] = np.ma.masked
    
    #if (Pync_Th<0).any():
    #    pdb.set_trace()
    #pdb.set_trace()
    return N2,Pync_Z,Pync_Th,N2_max,N2_maxZ


def stream_from_vocetr_eff(v_tr):
    """
    Stream function from meridional volume transport (vocetr_eff), by reverse cumulative sum.

    Parameters
    ----------
    v_tr : 2D or 3D array
        Transport (2D or 3D). The reverse cumulative sum runs along the last
        axis (axis 1 for 2D, axis 2 for 3D), starting from its end.

    Returns
    -------
    array
        Stream function, same shape as v_tr.

    Example
    -------
    >>> psi = stream_from_vocetr_eff(vocetr_eff)
    """
    ndim_v_tr = len(v_tr.shape)
    if ndim_v_tr == 2:
        psi = (v_tr[:,::-1].cumsum(axis = 1)[:,::-1])
    elif ndim_v_tr == 3:
        psi = (v_tr[:,:,::-1].cumsum(axis = 2)[:,:,::-1])
    return psi


def EOS_convert_EOS80_2_TEOS10_T(data_in_T, data_in_S, dep, lon, lat, tmp_datstr = None, verbose = True):
    """
    Convert potential temperature (EOS80) to conservative temperature (TEOS10), using gsw.

    Parameters
    ----------
    data_in_T : array
        Potential temperature (degC).
    data_in_S : array
        Salinity passed to gsw.CT_from_pt (absolute salinity expected).
    dep, lon, lat : array
        Depth, longitude, latitude (accepted for a consistent interface; not used).
    tmp_datstr : str, optional
        Dataset name, used in the progress message.
    verbose : bool
        Print progress and the mean % difference.

    Returns
    -------
    array
        Conservative temperature.

    Example
    -------
    >>> T_ct = EOS_convert_EOS80_2_TEOS10_T(T_pt, S, dep, lon, lat, 'Dataset 1')
    """
    if verbose:
        if tmp_datstr is not None: print('Converting EOS80 temperature to TEOS10 for %s'%tmp_datstr,datetime.now())
    import gsw as gsw

    T_conv = gsw.CT_from_pt(data_in_S, data_in_T)
    if verbose:print('        mean %% diff = %.5f%%'%(100*(T_conv.mean()-data_in_T.mean())/(0.5*T_conv.mean()+data_in_T.mean())))
    return  T_conv


def EOS_convert_TEOS10_2_EOS80_T(data_in_T, data_in_S, dep, lon, lat, tmp_datstr = None, verbose = True):
    """
    Convert conservative temperature (TEOS10) to potential temperature (EOS80), using gsw.

    Parameters
    ----------
    data_in_T : array
        Conservative temperature (degC).
    data_in_S : array
        Salinity passed to gsw.pt_from_CT (absolute salinity expected).
    dep, lon, lat : array
        Depth, longitude, latitude (accepted for a consistent interface; not used).
    tmp_datstr : str, optional
        Dataset name, used in the progress message.
    verbose : bool
        Print progress and the mean % difference.

    Returns
    -------
    array
        Potential temperature.

    Example
    -------
    >>> T_pt = EOS_convert_TEOS10_2_EOS80_T(T_ct, S_abs, dep, lon, lat, 'Dataset 1')
    """
    if verbose:
        if tmp_datstr is not None: print('Converting TEOS10 temperature to EOS80 for %s'%tmp_datstr,datetime.now())

    import gsw as gsw

    T_conv = gsw.pt_from_CT(data_in_S, data_in_T)
    if verbose:print('        mean %% diff = %.5f%%'%(100*(T_conv.mean()-data_in_T.mean())/(0.5*T_conv.mean()+data_in_T.mean())))

    return  T_conv


def EOS_convert_EOS80_2_TEOS10_S(data_in, dep, lon, lat, tmp_datstr = None, verbose = True):
    """
    Convert practical salinity (EOS80) to absolute salinity (TEOS10), using gsw.

    Parameters
    ----------
    data_in : array
        Practical salinity.
    dep : array
        Depth (m, positive down), used to calculate pressure.
    lon, lat : array
        Longitude and latitude.
    tmp_datstr : str, optional
        Dataset name, used in the progress message.
    verbose : bool
        Print progress and the mean % difference.

    Returns
    -------
    array
        Absolute salinity.

    Example
    -------
    >>> S_abs = EOS_convert_EOS80_2_TEOS10_S(S_prac, dep, lon, lat, 'Dataset 1')
    """
    if verbose:
        if tmp_datstr is not None: print('Converting EOS80 salinity to TEOS10 for %s'%tmp_datstr,datetime.now())
    import gsw as gsw

    pres = gsw.p_from_z(-dep, lat)

    S_conv = gsw.SA_from_SP(data_in.copy(), pres, lon, lat)
    if verbose:print('        mean %% diff = %.5f%%'%(100*(S_conv.mean()-data_in.mean())/(0.5*S_conv.mean()+data_in.mean())))

    return  S_conv


def EOS_convert_TEOS10_2_EOS80_S(data_in, dep, lon, lat, tmp_datstr = None, verbose = True):
    """
    Convert absolute salinity (TEOS10) to practical salinity (EOS80), using gsw.

    Parameters
    ----------
    data_in : array
        Absolute salinity.
    dep : array
        Depth (m, positive down), used to calculate pressure.
    lon, lat : array
        Longitude and latitude.
    tmp_datstr : str, optional
        Dataset name, used in the progress message.
    verbose : bool
        Print progress and the mean % difference.

    Returns
    -------
    array
        Practical salinity.

    Example
    -------
    >>> S_prac = EOS_convert_TEOS10_2_EOS80_S(S_abs, dep, lon, lat, 'Dataset 1')
    """
    if verbose:
        if tmp_datstr is not None: print('Converting TEOS10 salinity to EOS80 for %s'%tmp_datstr,datetime.now())
    import gsw as gsw

    pres = gsw.p_from_z(-dep, lat)

    S_conv = gsw.SP_from_SA(data_in.copy(), pres, lon, lat)
    if verbose:print('        mean %% diff = %.5f%%'%(100*(S_conv.mean()-data_in.mean())/(0.5*S_conv.mean()+data_in.mean())))

    return  S_conv



__all__ = ['field_gradient_2d', 'interp1dmat_wgt', 'interp1dmat_create_weight', 'ismask', 'nearbed_int_index_val', 'nearbed_int_use_index_val', 'nearbed_int_index_func', 'nearbed_index_func', 'weighted_depth_mean_masked_var', 'interp_UV_vel_to_Tgrid', 'mask_stats', 'sw_dens', 'pea_TS', 'vector_div', 'vector_curl', 'pycnocline_params', 'stream_from_vocetr_eff', 'EOS_convert_EOS80_2_TEOS10_T', 'EOS_convert_TEOS10_2_EOS80_T', 'EOS_convert_EOS80_2_TEOS10_S', 'EOS_convert_TEOS10_2_EOS80_S']
