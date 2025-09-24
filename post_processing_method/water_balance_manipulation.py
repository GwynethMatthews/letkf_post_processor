import xarray as xr
import pandas as pd
import numpy as np
import helper_functions as hf


def open_single_wb_file(date):
    data_path = hf.open_file()['data_path'] + 'wb/'
    return xr.open_dataset(data_path + f"WB{date}_dis_daily.nc")

def open_all_wb_files():
    data_path = hf.open_file()['data_path'] + 'wb/'
    return xr.open_mfdataset(data_path + 'WB*_dis_daily.nc')

def extract_station_values_wb():
    wb = open_all_wb_files_scratch()
    outlets, mask = hf.outlets_mask()
    stn_wb = pd.DataFrame(wb.dis.values[:, mask], columns=outlets, index=pd.to_datetime(wb.time.values)).T
    stn_wb = stn_wb.sort_index().T
    return stn_wb



