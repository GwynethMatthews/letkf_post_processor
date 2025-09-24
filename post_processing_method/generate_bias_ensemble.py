__author__ = 'Gwyn'

# ----------------------------------------------------------------------------------------------------------------------
# Name:        generate_bias_ensemble.py
# Purpose:     Functions for generating the initial ensemble of bias vectors. This script contains the following
#              functions:
#              initialise_bias_ensemble()
#              gen_bias_mon_avg()
#              match_bias_fcst_var()
#
# Author:      Gwyneth Matthews an823455
#
# Created:     13/05/2021
# ----------------------------------------------------------------------------------------------------------------------
# Import modules
import numpy as np
import os
import helper_functions as hf
import observation_manipulation as observations
import water_balance_manipulation as wb
import forecast_manipulation as forecast
from datetime import datetime, timedelta
import pandas as pd

# ----------------------------------------------------------------------------------------------------------------------

def select_station_values(data, stations):
    avail_obs = np.isin(stations, np.array(data.columns, dtype=int))
    obs = data[data.columns[np.isin(np.array(data.columns, dtype=int), stations)]]
    return obs[obs.columns[np.isfinite(obs.values).flatten()]]


def find_wb_bias_at_stns(obs=None, sim=None):
    """
    Calculates the bias at stations between the given obs and the water balance.
    :param obs:
    :param wb:
    :return:
    """
    return (obs - sim)/sim


def calculate_average_wb_bias(calib_date=None, stations=None, not_inc_stations_list=None):
    """
    Calculates the average bias at stations over 10 timesteps.
    :param fcst_date:
    :param j:
    :param stations:
    :return:
    """
    calib_date_dt = datetime.strptime(calib_date, "%Y%m%d%H")
    start_date_dt = calib_date_dt - timedelta(days=10)
    start_date = start_date_dt.strftime("%Y%m%d%H")

    # select sim
    sim = hf.open_daily_wb()
    outlets, mask = hf.outlets_mask()
    stn_wb = pd.DataFrame(wb.dis.values[:, mask], columns=outlets, index=pd.to_datetime(wb.time.values)).T
    stn_wb = stn_wb.sort_index().T

    sim = hf.select_date_values(stn_wb, start_date, calib_date)

    # select obs
    obs = observations.open_full_obs_data()
    if not_inc_stations_list is not None:
        not_inc_stations_list = np.array(not_inc_stations_list, dtype=int)
        obs[obs.columns[np.isin(obs.columns, not_inc_stations_list)]] = np.nan
    obs = hf.select_date_values(obs, start_date, calib_date)

    bias = find_wb_bias_at_stns(obs, sim)
    bias_mean = bias.mean(axis=0)

    return bias_mean.dropna(), np.array(bias_mean.dropna().index)


def create_grid_of_biases(calib_date=None, stations=None, fcst_date=None, not_inc_stations_list=None):
    """

    :param calib_date: date of first calibration timestep. string
    :param stations: list of stations to use. should be all of them
    :return: proportional bias at all grid boxes
    """
    data_path = hf.open_file()['data_path'] + 'static_data/'
    stn_data = pd.read_csv(data_path + 'station_location_conversion_table.csv', usecols=['ObsID', 'ArrayX', 'ArrayY'])
    stns = stn_data['ObsID'].values
    locx = stn_data['ArrayX'].values
    locy = stn_data['ArrayY'].values

    bias, bias_stns = calculate_average_wb_bias(calib_date=calib_date, stations=stations, not_inc_stations_list=not_inc_stations_list)

    locx = locx[np.isin(stns, bias_stns)]
    locy = locy[np.isin(stns, bias_stns)]
    locx = locx[np.logical_and(bias < 1.0, bias > -1.0)]
    locy = locy[np.logical_and(bias < 1.0, bias > -1.0)]
    bias = bias[np.logical_and(bias < 1.0, bias > -1.0)]
    grid_of_biases_dist = np.zeros((950, 1000))
    data_path = hf.open_file()['data_path'] + f'init_bias/{fcst_date}/'

    uni_index = []
    for i in range(450, 590): # 950):
        for j in range(265, 400): #1000):
            distances = (locx - j)**2 + (locy - i)**2

            distances[distances == 0] = 0.5**2 + 0.5**2
            arg_sort = np.argsort(distances)[:100]
            uni_index.extend(arg_sort)
            max_dist = np.sort(distances)[100]
            masks_dist = distances < max_dist
            distances = np.sqrt(distances)**(1./2)

            numerator = np.sum(bias[masks_dist] / distances[masks_dist])
            denominator = np.sum(1. / distances[masks_dist])
            grid_of_biases_dist[i, j] = numerator / denominator

    return np.array(grid_of_biases_dist)


def create_initial_bias_mean(calib_date=None, stations=None, fcst_date=None, not_inc_stations_list=None):
    ##print(' creating grided proportional biases')
    biases = create_grid_of_biases(calib_date=calib_date, stations=stations, fcst_date=fcst_date,
                                   not_inc_stations_list=not_inc_stations_list)


    calib_wb = wb.open_single_wb_file(date=calib_date)

    bias_mean = biases.flat * calib_wb.dis.values.flatten()

    return bias_mean


def calculate_bias_perturbations(calib_date=None, start_lead_time=None):
    calib_fcst_1_date_dt = datetime.strptime(calib_date, "%Y%m%d%H") - timedelta(hours=24*(start_lead_time))
    calib_date_dt = datetime.strptime(calib_date, "%Y%m%d%H")
    calib_wb = wb.open_single_wb_file(date=calib_date).dis.values

    fcst = forecast.open_forecast(date=calib_fcst_1_date_dt.strftime("%Y%m%d%H"))[start_lead_time + 1, :, :, :]

    ens_mean = hf.ensemble_mean(fcst)

    # fraction of the forecast that is meteorological error
    prop = np.abs(calib_wb.flatten() - ens_mean.flatten())/ens_mean.flatten()
    # set maximum meteorological error to be 1 (anything bigger is likely to mess up the results)
    prop[np.logical_and(prop > 1, prop < -1)] = 1

    # (obs - wb) + (mean - wb)
    dif = fcst.reshape(51, 950000) - calib_wb.flatten()

    pert = fcst.reshape(51, 950000) - ens_mean.flatten()
    pert = pert * prop * 10

    # standard deviation of the meteorological errors
    var_dif = np.sqrt(np.sum(pert[:] * pert[:], axis=0) / (50))

    # set lower limit to avoid precision errors
    var_dif[var_dif < 1E-8] = 1E-8
    # 10% of the "total" bias (meteorological + hydrological errors)
    mean_bias_10 = (np.abs(calib_wb.flatten()) * 0.1)
    # set lower limit to avoid precision errors
    mean_bias_10[mean_bias_10 < 1E-8] = 1E-8

    # match the spread of the meteorological errors to 10% of the bias
    factor = mean_bias_10 / var_dif
    factor[factor < 1] = 1
    pert = pert * factor

    return pert#, mean_bias #dif


def create_bias_ensemble(fcst_date=None, start_lead_time=None, j=None, not_inc_stations_list=None):

    data_path = hf.open_file()['data_path']
    path = f'{data_path}/init_bias/{fcst_date}'

    if not os.path.isdir(path):
        os.mkdir(path)
    stations, mask = hf.outlets_mask()

    fcst_date_dt = datetime.strptime(fcst_date, "%Y%m%d%H")
    calib_date_dt = fcst_date_dt - timedelta(hours=24)
    calib_date = calib_date_dt.strftime("%Y%m%d%H")

    bias_mean = create_initial_bias_mean(calib_date=calib_date, stations=stations, fcst_date=fcst_date,
                                         not_inc_stations_list=not_inc_stations_list)
    bias_mean[np.ma.getmask(bias_mean)] = np.nan

    dif_pert = calculate_bias_perturbations(calib_date=calib_date, start_lead_time=start_lead_time)

    ensemble = dif_pert + bias_mean

    if not_inc_stations_list is None:
        np.save(path + f'/init_bias_wb_method_{fcst_date}', np.ma.getdata(ensemble))
    else:
        np.save(path + f'/init_bias_wb_method_{fcst_date}_{not_inc_stations_list[0]}', np.ma.getdata(ensemble))
    return ensemble


if __name__ == '__main__':

    create_bias_ensemble(fcst_date='2021070700', start_lead_time=1, j=2)

