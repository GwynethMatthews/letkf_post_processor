import matplotlib.pyplot as plt
import xarray as xr
import numpy as np
import pandas as pd
import json
from datetime import datetime, timedelta
import random
from scipy.ndimage import uniform_filter
import time
import scipy.linalg as sl

# ----------------------------------------------------------------------------------------------------------------------
# Create and open path files


def create_file(path_to_project=None, system_name=None):
    system_variables_dict = {}
    system_variables_dict['data_path'] = path_to_project + 'Data/'
    system_variables_dict['scripts_path'] = path_to_project + 'Scripts/'
    system_variables_dict['system_name'] = system_name

    with open(path_to_project + 'Scripts/system_variables.json', 'a') as f:
        json.dump(system_variables_dict, f)


def open_file():
    with open('./system_variables.json') as f:
        system_variables = json.load(f)
    return system_variables

# ----------------------------------------------------------------------------------------------------------------------
# Create netcdf file and river files


def create_netcdf_file(data, name, path):
    data_path = open_file()['data_path'] + 'static_data/'
    rivers = xr.open_dataset(data_path + 'river_ids.nc')

    mask_df = rivers.copy(deep=True, data={'river_id': data})
    mask_df = mask_df.rename(name_dict={'river_id': name})
    mask_df.to_netcdf(data_path + path + f'{name}.nc')


def create_river_mask(river_id=None, river_name=None):
    """
    :param river_id:
    :return:
    """
    data_path = open_file()['data_path'] + 'static_data/'
    rivers = xr.open_dataset(data_path + 'river_ids.nc')

    mask = np.zeros((950, 1000))
    mask[rivers.river_id == river_id] = 1
    a = np.load('../Data/static_data/ls_mask.npy')
    mask[a == 1] = np.nan

    mask_df = rivers.copy(deep=True, data={'river_id': mask})
    mask_df = mask_df.rename(name_dict={'river_id': 'mask'})
    mask_df.assign_attrs({'river_name': river_name})

    mask_df.to_netcdf(data_path + f'mask_{river_id}.nc')


# ----------------------------------------------------------------------------------------------------------------------
def open_daily_wb():
    data_path = open_file()['data_path'] + '/wb_data/WB*.nc'
    wb = xr.open_mfdataset(data_path, concat_dim='time', combine='nested')
    return wb

def outlets_mask():
    data_path = open_file()['data_path'] + 'static_data/'
    outlets = xr.open_dataset(f'{data_path}outlets_IDs.nc').outlets.values
    outlets[np.isnan(outlets)] = 3.9E39

    return np.array(outlets[outlets < 3.9E36], dtype=int), outlets < 3.9E36

# ----------------------------------------------------------------------------------------------------------------------
# Selecting observations
def select_station_values(data, stations):
    avail_obs = np.isin(stations, np.array(data.columns, dtype=int))
    obs = data[data.columns[np.isin(np.array(data.columns, dtype=int), stations)]]
    avail_obs[np.isnan(obs.values).flatten()] = False
    return obs[obs.columns[np.isfinite(obs.values).flatten()]], avail_obs


def select_date_values(data, start_date, end_date):
    if end_date is None:
        obs = pd.DataFrame(data.loc[datetime.strptime(start_date, "%Y%m%d%H").strftime("%Y-%m-%d")]).T
        return obs
    else:
        return data.loc[np.logical_and(data.index >= datetime.strptime(start_date, "%Y%m%d%H"),
                                       data.index <= datetime.strptime(end_date, "%Y%m%d%H"))]
# ----------------------------------------------------------------------------------------------------------------------
# Extract river grid cells


def apply_mask(data, mask):
    if data.shape[-2:] == mask.shape:
        return data[..., mask == 1]
    elif data.shape[-1] == len(mask.flatten()):
        return data[..., mask.flatten() == 1]


def extract_river_grid_data(data, river_id):
    data_path = open_file()['data_path'] + 'static_data/'
    mask = xr.open_dataset(f'{data_path}mask_{river_id}.nc').mask.values
    return apply_mask(data, mask)


def add_external_grids(data, river_id):
    data_path = open_file()['data_path'] + 'static_data/'
    mask = xr.open_dataset(f'{data_path}mask_{river_id}.nc')
    new_data = mask.copy(deep=True).rename({'mask': 'data'})
    new_data.data.values[new_data.data.values == 1] = data.flatten()
    #new_data.data.values[new_data.data.values == 0] = 3.9E20
    new_data.data.values[new_data.data.values == np.nan] = np.nan
    return new_data.data.values


# ----------------------------------------------------------------------------------------------------------------------
# observation operator
def observation_mask(river_id):
    data_path = open_file()['data_path'] + 'static_data/'
    outlets = xr.open_dataset(f'{data_path}outlets_IDs.nc').outlets.values
    if river_id is not None:
        outlets = extract_river_grid_data(outlets, river_id)
    outlets[np.isnan(outlets)] = 3.9E39

    return np.array(outlets[outlets < 3.9E36], dtype=int), outlets < 3.9E36


def observation_operator(data, river_id):
    stations, mask = observation_mask(river_id)
    new_data = apply_mask(data, mask)
    argsort_station = np.argsort(stations)
    new_data = new_data[..., argsort_station]
    return new_data, stations[argsort_station]


# ----------------------------------------------------------------------------------------------------------------------
# ensemble functions

def ensemble_mean(data):
    """
    Calculates the ensemble mean of a forecast (or any array).
    :param data: ensemble of data used to calculate the ensemble mean (N x n)
    :return: ensemble mean
    """
    return np.nanmean(data, 0, dtype=np.float64)

# ----------------------------------------------------------------------------------------------------------------------


def perturbation_matrix(data=None, ens_mean=None):
    """
    Calculates the perturbation matrix.
    :param data: full ensemble data (all members) (must be a flat variable vector, (Mxn))
    :param ens_mean: ensemble mean
    :return: perturbation matrix (an array of matrices if all_times == True)
    """
    if ens_mean is None:
        ens_mean = ensemble_mean(data)
    pert = np.mat(data[:] - ens_mean, dtype=np.float64)
    if pert.shape[0] == len(ens_mean):
        return np.mat(data[:] - ens_mean, dtype=np.float64)#/float(np.sqrt(50.))
    else:
        return np.mat(data[:] - ens_mean, dtype=np.float64).T#/float(np.sqrt(50.))


# ----------------------------------------------------------------------------------------------------------------------
#
def R(obs=None):
    """
    Creates the observation error covariance matrix. Refsgaard, J.C., van der Keur, P., Nilsson, B., Mueller-Wohlfeil,
    D.I., Brown, J., 2006. Uncertainties in river basin data at various support scales - Example from Odense Pilot
    River Basin. Hydrology Earth System Sciences Discussions, 3(4): 1943-1985.
    Check out https://cdnsciencepub.com/doi/10.1139/l88-109
    :param observations: the available observations
    :return: the diagonal of the error covariance matrix
    """
    obs[obs < 0.1] = 0.1
    R_std = 10 / obs  # NOTE: this is already inverted!
    return np.array(R_std, dtype=np.float64)


def gc_function(dist, localisation_dist):
    """
    Gaspari and Cohn function - Equation 4.10 from Gaspari, G. and Cohn, S.E., 1999. Construction of correlation
    functions in two and three dimensions. Quarterly Journal of the Royal Meteorological Society, 125(554), pp.723-757.
    """
    rhos = np.full(len(dist), fill_value=0.)
    ratio = np.abs(dist / float(localisation_dist))
    rhos[np.isnan(ratio)] = 0
    rhos[ratio >= 2] = 0
    rhos_mask = ratio <= 1
    rhos[rhos_mask] = 1 - \
                      (1./4)*(ratio[rhos_mask]**5) +\
                      (1./2)*(ratio[rhos_mask]**4) + \
                      (5./8)*(ratio[rhos_mask]**3) - \
                      (5./3)*(ratio[rhos_mask]**2)

    rhos_mask = np.logical_and(ratio > 1, ratio < 2)
    rhos[rhos_mask] = 4 + \
                      (1./12)*(ratio[rhos_mask]**5) - \
                      (1./2)*(ratio[rhos_mask]**4) + \
                      (5./8)*(ratio[rhos_mask]**3) +\
                      (5./3)*(ratio[rhos_mask]**2) - \
                      5*ratio[rhos_mask] - \
                      (2./3)*(1./ratio[rhos_mask])
    return rhos


def column_vector(data):
    """
    Makes sure a column vector is a column by transposing row vectors.
    :param data: vector
    :return: column vector
    """
    data_mat = np.mat(data, dtype=np.float64)

    if data_mat.shape[1] > 1:
        data_mat = data_mat.T
        if data_mat.shape[1] > 1:
            raise Exception('Not a vector.')
    return data_mat


def apply_localisation(part=None, stations=None, weights=None, avail_obs=None, innovation_vector=None, pert_matrix=None, R_std=None):
    if weights is None:
        return column_vector(innovation_vector), np.mat(pert_matrix), R_std, None
    else:
        part_weights = weights[part].loc[weights.index[np.isin(weights.index, stations)]]
        if part_weights is None:
            return [], [], part_weights
        else:
            part_weights = part_weights[avail_obs]
            #print('part weights', part_weights)
            loc_weight = np.array(part_weights > 0)

            innovation_vector_l = column_vector(np.sqrt(part_weights[loc_weight]) * np.array(innovation_vector[loc_weight]
                                                                                           ).flatten())
            YfT_l = np.mat(np.matmul(np.diag(np.sqrt(part_weights[loc_weight])), pert_matrix[loc_weight,:]),
                           dtype=np.float64)
            if R_std is not None:
                R_l = np.sqrt(part_weights[loc_weight]) * R_std[loc_weight]
                return innovation_vector_l, YfT_l, R_l, part_weights

            else:

                return innovation_vector_l, YfT_l, part_weights


def define_transform_matrix(N=None, c=None, model_pert_matrix=None):
    test_invTT = (((float(N) - 1.) / float(c)) * np.identity(N) + np.matmul(model_pert_matrix.T, model_pert_matrix))
    return test_invTT


def EVD(invTT=None):
    Gamma, U = sl.eigh(invTT)
    U = np.mat(U, dtype=np.float64)
    G = np.array(1. / Gamma, dtype=np.float64)
    return G, U


def update_mean(b_bar_element=None, B_row=None, model_pert_matrix=None, innovation_vector=None, U=None, G=None, damping=None):
    w1 = np.mat(np.matmul(model_pert_matrix.T, innovation_vector), dtype=np.float64)
    w2 = np.mat(np.matmul(U.T, w1), dtype=np.float64)
    G_mat = np.mat(np.diag(G), dtype=np.float64)
    w3 = np.mat(np.matmul(G_mat, w2), dtype=np.float64)
    w4 = np.mat(np.matmul(U, w3), dtype=np.float64)
    Kd_b = np.mat(np.matmul(B_row, w4), dtype=np.float64)
    if damping is not None:
        Kd_b = Kd_b * damping
    new_b_bar_element = np.array(b_bar_element + Kd_b, dtype=np.float64)
    return new_b_bar_element, float(Kd_b)


def update_mean_print(b_bar_element=None, B_row=None, model_pert_matrix=None, innovation_vector=None, U=None, G=None):
    w1 = np.mat(np.matmul(model_pert_matrix.T, innovation_vector), dtype=np.float64)
    w2 = np.mat(np.matmul(U.T, w1), dtype=np.float64)
    G_mat = np.mat(np.diag(G), dtype=np.float64)
    w3 = np.mat(np.matmul(G_mat, w2), dtype=np.float64)
    w4 = np.mat(np.matmul(U, w3), dtype=np.float64)
    Kd_b = np.mat(np.matmul(B_row, w4), dtype=np.float64)
    new_b_bar_element = np.array(b_bar_element + Kd_b, dtype=np.float64)
    return new_b_bar_element, float(Kd_b)


def update_perturbation_matrix(B_row=None, U=None, G=None):
    W1 = np.mat(np.matmul(np.diagflat(np.sqrt(G)), U.T), dtype=np.float64)
    W2 = np.mat(np.matmul(U, W1), dtype=np.float64)
    new_B = np.matmul(B_row, W2)
    return new_B


def update_perturbation_matrix_print(B_row=None, U=None, G=None):
    W1 = np.mat(np.matmul(np.diagflat(np.sqrt(G)), U.T), dtype=np.float64)
    W2 = np.mat(np.matmul(U, W1), dtype=np.float64)
    new_B = np.matmul(B_row, W2)
    return new_B


def create_station_grid_box_lookup_table(river_id):
    data_path = open_file()['data_path'] + 'static_data/'
    outlets = xr.open_dataset(f'{data_path}outlets_IDs.nc').outlets.values
    outlets = extract_river_grid_data(outlets, river_id)
    stations = np.array(outlets[outlets < 3.9E36], dtype=int)

    station_locs = {}
    for stn in stations:
        station_locs[stn] = np.where(outlets == stn)[0]

    station_locs_df = pd.DataFrame.from_dict(station_locs)
    station_locs_df.to_csv(data_path + f'station_locations_{river_id}.csv')


if __name__ == '__main__':
    create_station_grid_box_lookup_table(4132)