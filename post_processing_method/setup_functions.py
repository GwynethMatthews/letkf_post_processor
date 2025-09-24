# ----------------------------------------------------------------------------------------------------------------------
# Name:        setup_functions.py
# Purpose:     Script for setting up the system for all experiments.
# Author:      Gwyneth Matthews (University of Reading and European Centre for Medium-range Weather Forecasts)
# ----------------------------------------------------------------------------------------------------------------------
# Import modules
import numpy as np
import pandas as pd
import xarray as xr
import pickle
import helper_functions as hf
# ----------------------------------------------------------------------------------------------------------------------


def extract_river_stations(river_id=None):
    data_path = hf.open_file()['data_path'] + 'static_data/'
    outlets = xr.open_dataset(f'{data_path}outlets_IDs.nc')
    stations = hf.extract_river_grid_data(outlets.outlets.values, river_id)
    stations = stations[np.isfinite(stations)]
    stations = stations[stations < 3.9E36]
    return np.array(stations, dtype=int)


def check_stations(stations, river_id):
    """
    Makes a list of stations in the region to use.
    :param stations: Requested stations
    :param region_number: region of interest.
    :return: the requested stations that are in the region, all stations in the region
    """

    all_stations = extract_river_stations(river_id=river_id)
    if stations is None:
        return np.sort(all_stations), np.sort(all_stations)
    else:
        stations = np.array(stations)
        avail_stations = np.isin(stations, all_stations)
        avail_stations = np.array(avail_stations, dtype=bool)

        if len(stations[avail_stations]) > 0:
            return np.sort(stations[avail_stations]), np.sort(all_stations)
        else:
            raise Exception('These stations are not in the region.')


def extract_river_parts(river_id):
    data_path = hf.open_file()['data_path'] + 'static_data/'
    parts = xr.open_dataset(f'{data_path}parts_IDs.nc')
    parts = hf.extract_river_grid_data(parts.parts.values, river_id)
    return parts


def extract_river_weights(river_id):
    parts = extract_river_parts(river_id)
    data_path = hf.open_file()['data_path'] + 'static_data/'
    with open(f'{data_path}dist_dict_{river_id}.pkl') as f:
        dist = pickle.load(f)
    part_dist = pd.DataFrame.from_dict({int(i): dict(sorted(dist[int(i)].items())) for i in parts.flatten()})

    return part_dist, parts



