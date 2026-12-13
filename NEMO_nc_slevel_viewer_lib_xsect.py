import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from NEMO_nc_slevel_viewer_lib_grid_coordinates import ind_from_lon_lat, lon_lat_to_str
from NEMO_nc_slevel_viewer_lib_plotting_ui import set_perc_clim_pcolor_in_region


def predicted_median_grid_spacing_by_dataset(dataset_lst, lon_d, lat_d):
    """Estimate each dataset's median diagonal grid spacing in degrees."""
    spacing_by_dataset = {}
    for dataset_name in dataset_lst:
        grid_index = int(dataset_name[8:])
        spacing_by_dataset[dataset_name] = np.median(
            np.sqrt(
                (lon_d[grid_index][1:, :-1] - lon_d[grid_index][1:, 1:]) ** 2
                + (lat_d[grid_index][:-1, 1:] - lat_d[grid_index][1:, 1:]) ** 2
            )
        )
    return spacing_by_dataset


def build_xsect_master_path(xsect_locations, minimum_grid_spacing):
    """Sample clicked lon/lat segments and calculate their cumulative distances."""
    xsect_lon_pnt_lst = [location[0] for location in xsect_locations]
    xsect_lat_pnt_lst = [location[1] for location in xsect_locations]
    xsect_lon_pnt_mat = np.array(xsect_lon_pnt_lst)
    xsect_lat_pnt_mat = np.array(xsect_lat_pnt_lst)
    xsect_jjii_npnt = len(xsect_lon_pnt_lst)

    xsect_psmast_lon_lst = []
    xsect_psmast_lat_lst = []
    xsect_psmast_len_path_lst = []
    xs_n_step = 100
    for point_index in range(xsect_jjii_npnt - 1):
        segment_length = np.sqrt(
            (xsect_locations[point_index][0] - xsect_locations[point_index + 1][0]) ** 2
            + (xsect_locations[point_index][1] - xsect_locations[point_index + 1][1]) ** 2
        )
        xs_n_step = int(np.ceil(2 * (segment_length / minimum_grid_spacing)))
        xsect_psmast_lon_lst.append(
            np.linspace(
                xsect_locations[point_index][0],
                xsect_locations[point_index + 1][0],
                xs_n_step,
            )
        )
        xsect_psmast_lat_lst.append(
            np.linspace(
                xsect_locations[point_index][1],
                xsect_locations[point_index + 1][1],
                xs_n_step,
            )
        )
        xsect_psmast_len_path_lst.append(segment_length)

    xsect_psmast_lon_mat = np.concatenate(xsect_psmast_lon_lst)
    xsect_psmast_lat_mat = np.concatenate(xsect_psmast_lat_lst)
    xsect_psmast_dlonlat_mat = np.sqrt(
        (xsect_psmast_lon_mat[1:] - xsect_psmast_lon_mat[:-1]) ** 2
        + (xsect_psmast_lat_mat[1:] - xsect_psmast_lat_mat[:-1]) ** 2
    )
    xsect_psmast_dist_mat = np.append(0, xsect_psmast_dlonlat_mat).cumsum()
    xsect_dist_pnt_mat = np.append(0, np.cumsum(xsect_psmast_len_path_lst))

    return {
        "xsect_lon_pnt_lst": xsect_lon_pnt_lst,
        "xsect_lat_pnt_lst": xsect_lat_pnt_lst,
        "xsect_lon_pnt_mat": xsect_lon_pnt_mat,
        "xsect_lat_pnt_mat": xsect_lat_pnt_mat,
        "xsect_jjii_npnt": xsect_jjii_npnt,
        "xsect_psmast_lon_mat": xsect_psmast_lon_mat,
        "xsect_psmast_lat_mat": xsect_psmast_lat_mat,
        "xsect_psmast_len_path_lst": xsect_psmast_len_path_lst,
        "xsect_psmast_dlonlat_mat": xsect_psmast_dlonlat_mat,
        "xsect_psmast_dist_mat": xsect_psmast_dist_mat,
        "xsect_dist_pnt_mat": xsect_dist_pnt_mat,
        "xs_n_step": xs_n_step,
    }


def build_xsect_grid_indices(dataset_lst, configd, xypos_dict, lon_d, lat_d,
                            thd, rot_dict, path_lon, path_lat, path_dist):
    """Map a master transect to each dataset's grid, retaining invalid samples."""
    indices_by_dataset = {}
    for dataset_name in dataset_lst:
        grid_index = int(dataset_name[8:])
        jj, ii, valid = ind_from_lon_lat(
            dataset_name, configd, xypos_dict, lon_d, lat_d, thd, rot_dict,
            path_lon, path_lat, XYPOS_ind_extended_NN=True, verbose=True,
        )
        indices_by_dataset[dataset_name] = {
            "jj": jj,
            "ii": ii,
            "valid": valid,
            "lon": lon_d[grid_index][jj, ii],
            "lat": lat_d[grid_index][jj, ii],
            "dist": path_dist,
            "lon_target": path_lon,
            "lat_target": path_lat,
        }
    return indices_by_dataset


def extract_xsect_data(dataset_lst, variable_dimension, data_inst, grid_dict,
                       jj_by_dataset, ii_by_dataset, valid_by_dataset,
                       distance_by_dataset, mld_data=None):
    """Return distance, depth, field and optional MLD dictionaries for plotting.

    Dimensions 4 and 3 denote fields with and without depth, respectively.
    Sampling and dimension-specific masking follow the existing viewer behaviour.
    """
    if variable_dimension not in (3, 4):
        raise ValueError("Xsect requires a variable with dimension 3 or 4")

    x_by_dataset, z_by_dataset, data_by_dataset, mld_by_dataset = {}, {}, {}, {}
    for dataset_name in dataset_lst:
        jj = jj_by_dataset[dataset_name]
        ii = ii_by_dataset[dataset_name]
        if variable_dimension == 4:
            data_by_dataset[dataset_name] = data_inst[dataset_name][:, [jj], [ii]][:, 0, :]
            z_by_dataset[dataset_name] = np.array(
                grid_dict[dataset_name]["gdept"]
            )[:, [jj], [ii]][:, 0, :]
            if mld_data is not None:
                mld_by_dataset[dataset_name] = mld_data[dataset_name][[jj], [ii]][0, :]
        else:
            sampled_data = data_inst[dataset_name][[jj], [ii]][0, :]
            data_by_dataset[dataset_name] = np.ma.array(
                sampled_data,
                mask=(sampled_data.mask | valid_by_dataset[dataset_name]) == False,
            )
        x_by_dataset[dataset_name] = distance_by_dataset[dataset_name]
    return x_by_dataset, z_by_dataset, data_by_dataset, mld_by_dataset


def create_xsect_figure(Dataset_lst, configd, variable_dimension, nice_varname,
                       dataset_lab_d, xsect_secdataset_proc, tmp_xsect_x,
                       tmp_xsect_z, tmp_xsect_dat, tmp_xsect_mld_dat, do_MLD,
                       lon_d, lat_d, data_inst, xsect_lon_pnt_mat,
                       xsect_lat_pnt_mat, xsect_dist_pnt_mat,
                       xsect_psmast_lon_mat, xsect_psmast_lat_mat):
    """Create the section plots and locator map without showing or closing the window."""
    if (len(Dataset_lst) == 2) & (variable_dimension == 4):
        if ((configd[1] == configd[2]) | (
            (configd[1].upper() in ['AMM15', 'C09P2', 'CO9P2'])
            & (configd[2].upper() in ['AMM15', 'C09P2', 'CO9P2'])
        )):
            figxs = plt.figure()
            figxs.set_figheight(10 * 1.2)
            figxs.set_figwidth(8 * 1.5)
            figxs.suptitle('Cross-section: %s' % nice_varname, fontsize=20)
            plt.subplots_adjust(top=0.90, bottom=0.05, left=0.05, right=1, hspace=0.25, wspace=0.6)
            axxs = [plt.subplot(311), plt.subplot(312), plt.subplot(313)]
            paxxs = []
            for xi, tmp_datstr in enumerate(Dataset_lst):
                paxxs.append(axxs[xi].pcolormesh(tmp_xsect_x[tmp_datstr], tmp_xsect_z[tmp_datstr], tmp_xsect_dat[tmp_datstr]))
            paxxs.append(axxs[2].pcolormesh(
                tmp_xsect_x[xsect_secdataset_proc], tmp_xsect_z[xsect_secdataset_proc],
                tmp_xsect_dat[Dataset_lst[1]] - tmp_xsect_dat[Dataset_lst[0]],
                cmap=matplotlib.cm.seismic,
            ))
            for tmpax in axxs:
                tmpax.invert_yaxis()
            for xi, tmp_datstr in enumerate(Dataset_lst):
                axxs[xi].set_title(dataset_lab_d[tmp_datstr])
            axxs[2].set_title('%s - %s' % (dataset_lab_d[Dataset_lst[1]], dataset_lab_d[Dataset_lst[0]]))
            xs_ylim = np.array(axxs[0].get_ylim())
            xs_ylim[0] = tmp_xsect_z[xsect_secdataset_proc][
                ~(tmp_xsect_x[xsect_secdataset_proc] * tmp_xsect_z[xsect_secdataset_proc] * tmp_xsect_dat[xsect_secdataset_proc]).mask
            ].max()
            for xi, tmp_datstr in enumerate(Dataset_lst):
                axxs[xi].set_ylim(xs_ylim)
            axxs[2].set_ylim(xs_ylim)
            if do_MLD:
                for xi, tmp_datstr in enumerate(Dataset_lst):
                    axxs[xi].plot(tmp_xsect_x[tmp_datstr], tmp_xsect_mld_dat[tmp_datstr], 'k', lw=0.5)
            for axi, tmp_datstr in enumerate(Dataset_lst):
                for xspntlon, xspntlat, xspntd in zip(xsect_lon_pnt_mat, xsect_lat_pnt_mat, xsect_dist_pnt_mat):
                    axxs[axi].axvline(xspntd, color='k', alpha=0.5, ls='--')
                    axxs[axi].text(xspntd, xs_ylim[0] - np.ptp(xs_ylim) * 0.9,
                                   lon_lat_to_str(xspntlon, xspntlat)[0], rotation=270, ha='left', va='top')
                plt.colorbar(paxxs[axi], ax=axxs[axi])
            plt.colorbar(paxxs[2], ax=axxs[2])
            for xi, tmp_datstr in enumerate(Dataset_lst):
                set_perc_clim_pcolor_in_region(5, 95, ax=axxs[axi])
            set_perc_clim_pcolor_in_region(5, 95, ax=axxs[2], sym=True)
        else:
            figxs = plt.figure()
            figxs.set_figheight(8)
            figxs.set_figwidth(8 * 1.5)
            figxs.suptitle('Cross-section: %s' % nice_varname, fontsize=20)
            plt.subplots_adjust(top=0.92, bottom=0.05, left=0.05, right=1, hspace=0.25, wspace=0.6)
            axxs = [plt.subplot(211), plt.subplot(212)]
            paxxs = []
            for xi, tmp_datstr in enumerate(Dataset_lst):
                paxxs.append(axxs[xi].pcolormesh(tmp_xsect_x[tmp_datstr], tmp_xsect_z[tmp_datstr], tmp_xsect_dat[tmp_datstr]))
            for tmpax in axxs:
                tmpax.invert_yaxis()
            for xi, tmp_datstr in enumerate(Dataset_lst):
                axxs[xi].set_title(dataset_lab_d[tmp_datstr])
            xs_ylim = np.array(axxs[0].get_ylim())
            tmp_xsect_zmat = tmp_xsect_z[tmp_datstr][
                ~(tmp_xsect_x[tmp_datstr] * tmp_xsect_z[tmp_datstr] * tmp_xsect_dat[tmp_datstr]).mask
            ]
            if tmp_xsect_zmat.size > 0:
                xs_ylim[0] = tmp_xsect_zmat.max()
            for xi, tmp_datstr in enumerate(Dataset_lst):
                axxs[xi].set_ylim(xs_ylim)
            if do_MLD:
                for xi, tmp_datstr in enumerate(Dataset_lst):
                    axxs[xi].plot(tmp_xsect_x[tmp_datstr], tmp_xsect_mld_dat[tmp_datstr], 'k', lw=0.5)
            for axi, tmp_datstr in enumerate(Dataset_lst):
                for xspntlon, xspntlat, xspntd in zip(xsect_lon_pnt_mat, xsect_lat_pnt_mat, xsect_dist_pnt_mat):
                    axxs[axi].axvline(xspntd, color='k', alpha=0.5, ls='--')
                    axxs[axi].text(xspntd, xs_ylim[0] - np.ptp(xs_ylim) * 0.9,
                                   lon_lat_to_str(xspntlon, xspntlat)[0], rotation=270, ha='left', va='top')
                plt.colorbar(paxxs[axi], ax=axxs[axi])
            for xi, tmp_datstr in enumerate(Dataset_lst):
                set_perc_clim_pcolor_in_region(5, 95, ax=axxs[axi])
        xmapax = figxs.add_axes([0.075, 0.025, 0.175, 0.2], frameon=False)
    else:
        figxs = plt.figure()
        figxs.set_figheight(4 * 1.2)
        figxs.set_figwidth(8 * 1.5)
        figxs.suptitle('Cross-section: %s' % nice_varname, fontsize=20)
        plt.subplots_adjust(top=0.89, bottom=0.1, left=0.05, right=0.975, hspace=0.2, wspace=0.6)
        axxs = [plt.subplot(111)]
        paxxs = []
        if variable_dimension == 4:
            paxxs.append(axxs[0].pcolormesh(
                tmp_xsect_x[xsect_secdataset_proc], tmp_xsect_z[xsect_secdataset_proc],
                tmp_xsect_dat[xsect_secdataset_proc],
            ))
            axxs[0].invert_yaxis()
            plt.colorbar(paxxs[0], ax=axxs[0])
            set_perc_clim_pcolor_in_region(5, 95, ax=axxs[0])
            if do_MLD:
                plt.plot(tmp_xsect_x[xsect_secdataset_proc], tmp_xsect_mld_dat[xsect_secdataset_proc], 'k', lw=0.5)
        elif variable_dimension == 3:
            axxs[0].axhline(0, color='k', lw=0.5)
            for xi, tmp_datstr in enumerate(Dataset_lst):
                axxs[0].plot(tmp_xsect_x[tmp_datstr], tmp_xsect_dat[tmp_datstr], label=dataset_lab_d[tmp_datstr])
            axxs[0].legend()
        xs_ylim = np.array(axxs[0].get_ylim())
        if variable_dimension == 4:
            xs_ylim[0] = tmp_xsect_z[xsect_secdataset_proc][
                ~(tmp_xsect_x[xsect_secdataset_proc] * tmp_xsect_z[xsect_secdataset_proc] * tmp_xsect_dat[xsect_secdataset_proc]).mask
            ].max()
            axxs[0].set_ylim(xs_ylim)
        for xspntlon, xspntlat, xspntd in zip(xsect_lon_pnt_mat, xsect_lat_pnt_mat, xsect_dist_pnt_mat):
            axxs[0].axvline(xspntd, color='k', alpha=0.5, ls='--')
            if variable_dimension == 4:
                text_y = xs_ylim[0] - np.ptp(xs_ylim) * 0.9
            elif variable_dimension == 3:
                text_y = xs_ylim[0] + np.ptp(xs_ylim) * 0.9
            axxs[0].text(xspntd, text_y, lon_lat_to_str(xspntlon, xspntlat)[0],
                         rotation=270, ha='left', va='top')
        xmapax = figxs.add_axes([0.075, 0.15, 0.175, 0.4], frameon=False)

    xs_pe = [pe.Stroke(linewidth=2, foreground='w'), pe.Normal()]
    for tmp_datstr in Dataset_lst:
        th_d_ind = int(tmp_datstr[8:])
        if variable_dimension == 3:
            map_mask = data_inst[tmp_datstr][1:-1, 1:-1].mask
        elif variable_dimension == 4:
            map_mask = data_inst[tmp_datstr][0][1:-1, 1:-1].mask
        xmapax.contour(lon_d[th_d_ind][1:-1, 1:-1], lat_d[th_d_ind][1:-1, 1:-1],
                       map_mask, linewidths=0.5, colors='k', path_effect=xs_pe)
    xmapax.plot(xsect_psmast_lon_mat, xsect_psmast_lat_mat, 'r-', alpha=0.5, lw=0.5)
    xmapax.plot(xsect_lon_pnt_mat, xsect_lat_pnt_mat, 'k+', alpha=0.5, lw=0.5)
    xmapax.plot(xsect_lon_pnt_mat[0], xsect_lat_pnt_mat[0], 'kx', alpha=0.5, lw=0.5)
    xmapax.axis('equal')
    xmapax.set_xticks([])
    xmapax.set_yticks([])
    return figxs


def deduplicate_xsect_index_samples(raw_indices_by_dataset, dataset_lst, sample_count):
    """Keep the first sample in each consecutive run of identical grid cells."""
    index_fields = ("ii", "jj", "valid", "lon_target", "lat_target", "lon", "lat", "dist")
    cleaned_by_dataset = {}

    for dataset_name in dataset_lst:
        raw_indices = raw_indices_by_dataset[dataset_name]
        cleaned_indices = {
            field: [raw_indices[field][0]]
            for field in index_fields
        }

        for sample_index in range(1, sample_count):
            same_i = raw_indices["ii"][sample_index] == raw_indices["ii"][sample_index - 1]
            same_j = raw_indices["jj"][sample_index] == raw_indices["jj"][sample_index - 1]
            if not (same_i and same_j):
                for field in index_fields:
                    cleaned_indices[field].append(raw_indices[field][sample_index])

        cleaned_by_dataset[dataset_name] = {
            field: np.ma.array(values)
            for field, values in cleaned_indices.items()
        }

    return cleaned_by_dataset
