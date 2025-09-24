import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import helper_functions as hf


def open_full_obs_data():
    data_path = hf.open_file()['data_path'] + 'obs_data/'
    obs_data = pd.read_csv(data_path + 'Qobs.csv', index_col='Timestamp')
    obs_data.index = pd.to_datetime(obs_data.index)
    obs_data.columns = np.array(obs_data.columns, dtype=int)
    return obs_data


def extract_station_obs(obs_data, stations):
    return obs_data[obs_data.columns[np.isin(np.array(obs_data.columns, dtype=int), np.array(stations, dtype=int))]]


def extract_timestep(obs_data, timestamp):
    """

    :param obs_data:
    :param timestamp: string %Y%m%d%H format
    :return:
    """
    return obs_data.loc[datetime.strptime(timestamp, "%Y%m%d%H")]
