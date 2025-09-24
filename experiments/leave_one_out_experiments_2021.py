# ----------------------------------------------------------------------------------------------------------------------
# Name:        leave_one_out_experiments_2021.py
# Purpose:     Script for running the single station experiments where only observations from a single station are available at all timesteps.
# Author:      Gwyneth Matthews (University of Reading and European Centre for Medium-range Weather Forecasts)
# ----------------------------------------------------------------------------------------------------------------------
# Import modules
from datetime import datetime, timedelta
import numpy as np
import setup_functions as sf
import generate_bias_ensemble as genbi
import observation_manipulation as observations
import forecast_class as fc
import pickle
import helper_functions as hf
import argparse

# ----------------------------------------------------------------------------------------------------------------------


def system_setup(fcst_date, start_lead_time, j, stations, river_id):
    """
    This function should be called once at the beginning of the process of correcting a forecast.
    :return:
    """
    print('Setting up system')
    stations, all_stations = sf.check_stations(stations, river_id)
    error_ensemble = genbi.initialise_error_ensemble(fcst_date, start_lead_time, j, river_id, None)
    full_obs = observations.open_full_obs_data()
    dists, parts = sf.extract_river_weights(river_id)
    return stations, all_stations, error_ensemble, full_obs, dists, parts


def leave_one_out_experiment(fcst_date='2021070700',
                start_lt=0,
                j=15,
                stations=None,
                river_id=4132,
                local=None):

    data_path = hf.open_file()['data_path'] + 'experiments/'

    stations, all_stations, error_ensemble, full_obs, dists, parts = system_setup(fcst_date=fcst_date,
                                                                            start_lead_time=start_lt, j=j,
                                                                            stations=stations, river_id=river_id)
    
    for stn in station_list:
        all_stations_copy = list(np.copy(all_stations))
        all_stations_copy.remove(int(stn))

        stations, all_stations_temp = sf.check_stations(all_stations_copy, river_id)
        error_ensemble = genbi.initialise_error_ensemble(fcst_date, start_lt, j, river_id, [stn])

        single_forecast = fc.Forecast(error_ensemble, full_obs, dists, parts, forecast_date, river_id, stations, local* 1.0E3)
        me_spread_parameters = single_forecast.traverse_forecast()

        results = {}
        results['error_post'] = single_forecast.bias_keep_post
        results['error_pre'] = single_forecast.bias_keep_pre
        results['error_preinf'] = single_forecast.bias_keep_preinf
        results['kd_keep'] = single_forecast.kd_keep
        results['spread_parameters'] = single_forecast.spread_parameters
        results['d_keep'] = single_forecast.d_keep
        results['river_id'] = river_id
        results['observations'] = single_forecast.observations
        with open(data_path + f'leave_one_out_localisation_{int(local)}km_{stn}_{forecast_date}.pickle', 'wb') as f:
            pickle.dump(results, f)


if __name__ == '__main__':
    PROG = 'leave_out_experiments'
    parser = argparse.ArgumentParser(description='leave_out_experiments', prog=PROG)
    parser.add_argument('--local', dest='local', metavar='local', required=True, help='local')
    parser.add_argument('--forecast_date', dest='forecast_date', metavar='forecast_date', required=True, help='forecast_date')
    cmdline = parser.parse_args()
    local = int(cmdline.local)
    forecast_date = str(cmdline.date)
    station_list = np.genfromtxt('./station_list.txt')

    leave_one_out_experiment(fcst_date=forecast_date, station_list=station_list, local=local)
