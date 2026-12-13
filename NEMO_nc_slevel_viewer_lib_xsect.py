import numpy as np

from NEMO_nc_slevel_viewer_lib_grid_coordinates import ind_from_lon_lat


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
