import xarray as xr
import helper_functions as hf
import numpy as np


def open_forecast(date):
    data_path = hf.open_file()['data_path'] + 'fcst_data/'
    fcst = xr.open_dataset(f"{data_path}/EUE{date}_dis_daily.nc")
    return fcst.dis.values
