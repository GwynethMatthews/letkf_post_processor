# ----------------------------------------------------------------------------------------------------------------------
# Name:        offline_localisation.py
# Purpose:     Class for calculating the along river network distance from the ldd and channel length files, and
#              creating the distance look up file for a given catchment.
# Author:      Gwyneth Matthews (University of Reading and European Centre for Medium-range Weather Forecasts)
# Created:     26/01/2024
# ----------------------------------------------------------------------------------------------------------------------
# Import modules
import xarray as xr
import numpy as np
import pickle
import os
import helper_functions as hf
import argparse


class DistanceLookup:
    def __init__(self, static_data_path):
        self.static_data_path = static_data_path
        parts = xr.open_dataset(static_data_path + '/parts_IDs.nc').parts.values.flatten()
        self.land_mask = np.isnan(parts)
        self.parts = np.ma.array(data=parts, mask=np.isnan(parts))
        ldd = xr.open_dataset(static_data_path + '/ldd.nc').ldd.values.flatten()
        ldd[self.land_mask] = 0
        self.ldd = ldd
        self.chanlength = xr.open_dataset(static_data_path +'chanlength.nc').chanlength.values.flatten()
        self.y_dim = 950
        self.x_dim = 1000
        self.changes = np.array([0, self.x_dim - 1, self.x_dim, self.x_dim + 1,
                                 -1, 0, 1,
                                 -self.x_dim - 1, -self.x_dim, -self.x_dim + 1])

        self.inflows = np.zeros(self.y_dim * self.x_dim)
        self.junctions = None
        self.sources = None
        self.river_channels = np.full(self.y_dim * self.x_dim, fill_value=np.nan)

    def number_of_inflows(self):
        """
        Finds the number of inflows for each grid box.
        """
        # count the number of in-flows for each gridbox
        for i in range(1, 10):
            print(i)
            # for parts (i.e. gridboxes) where the ldd == i (i.e for all gridboxes that flow in the i-th direction in the
            # ldd) go to the grid box which it flows into and add 1 inflow.
            # junction parts are the indices of the gridboxes which get an inflow from the i-th direction
            junction_parts = np.array(self.parts[self.ldd == int(i)], dtype=int) + int(self.changes[int(i)])
            print(junction_parts)
            self.inflows[junction_parts] += 1

    def find_junctions(self):
        """
        Creates a mask of the locations of junctions (gridboxes of more than one inflow).
        """
        self.junctions = np.array(self.inflows > 1)

    def find_sources(self):
        """
        Creates a mask of the locations of sources (gridboxes with no inflow).
        """
        self.sources = np.array(self.inflows == 0)

    def define_river_channels(self):
        self.number_of_inflows()
        self.find_sources()
        source_parts = self.parts[self.sources][np.isfinite(self.parts[self.sources])]
        source_paths = {}
        end_point = []
        for i in source_parts:
            print('Finding path of source part ', i)
            current_point = i
            path = [i]

            while ~np.isin(self.ldd[int(current_point)], [5, 0]):
                current_point = current_point + self.changes[int(self.ldd[int(current_point)])]
                path.extend([int(current_point)])

            end_point.extend([path[-1]])
            source_paths[i] = np.array(path)

        end_point = np.array(end_point)
        unique_endpoints = np.unique(end_point)

        id = 0
        for j in unique_endpoints:
            sources_in_channel = source_parts[end_point == j]

            points_in_channel = []
            for p in sources_in_channel:
                points_in_channel.extend(source_paths[p])

            unique_points_in_channel = np.unique(np.array(points_in_channel).flatten())
            self.river_channels[np.array(unique_points_in_channel, dtype=int)] = id
            print(f'River id {id} has {len(sources_in_channel)} sources and {len(unique_points_in_channel)} gridboxes')
            id += 1

    def create_catchment_file(self):
        self.define_river_channels()

        template = xr.open_dataset(self.static_data_path + 'template.nc')

        river_df = template.copy(deep=True, data={'template': self.river_channels.reshape(self.y_dim, self.x_dim)})
        river_df = river_df.rename(name_dict={'template': 'river_id'})
        river_df.to_netcdf(f'{self.static_data_path}/river_ids.nc')

    def create_river_mask(self, river_id=None, river_name=None):
        """
        :param river_id: id of river from 'river_ids.nc'
        :param river_name: name of river for the given id
        """
        rivers = xr.open_dataset(self.static_data_path + 'river_ids.nc')

        mask = np.zeros((950, 1000))
        mask[rivers.river_id == river_id] = 1

        mask[self.land_mask == 1] = np.nan

        mask_df = rivers.copy(deep=True, data={'river_id': mask})
        mask_df = mask_df.rename(name_dict={'river_id': 'mask'})
        mask_df.assign_attrs({'river_name': river_name})

        mask_df.to_netcdf(self.static_data_path + f'mask_{river_id}.nc')

    def create_localisation_file(self, river_id):
        self.find_junctions()
        stations, mask = hf.observation_mask(river_id)
        station_parts = hf.apply_mask(hf.extract_river_grid_data(self.parts, river_id), mask)

        river_parts = hf.extract_river_grid_data(self.parts.data, river_id)

        distances = {}
        for j in river_parts:
            distances[j] = {}
        # create station paths
        station_paths = {}
        station_steps = {}
        for i in station_parts:
            print('station paths:', i)
            current_point = i
            path = [i]
            steps = [self.chanlength[int(i)]]
            while ~np.isin(self.ldd[int(current_point)], [0, 5]):
                current_point = current_point + self.changes[int(self.ldd[int(current_point)])]
                path.extend([int(current_point)])
                steps.extend([self.chanlength[int(current_point)]])
            station_paths[i] = np.array(path)
            station_steps[i] = steps

        for j in river_parts:
            print('point paths:', j)
            current_point = j
            path = [j]
            steps = [self.chanlength[int(j)]]
            while ~np.isin(self.ldd[int(current_point)], [0, 5]):
                current_point = current_point + self.changes[int(self.ldd[int(current_point)])]
                path.extend([int(current_point)])
                steps.extend([self.chanlength[int(current_point)]])

            path = np.array(path)
            for i in range(len(stations)):
                stn_path = station_paths[int(station_parts[i])]
                stn_steps = station_steps[int(station_parts[i])]
                # station is at the point
                if int(stn_path[0]) == int(path[0]):
                    distance = 0.0
                else:
                    first_location_in_common = int(path[np.isin(path, stn_path)][0])
                    if self.junctions[first_location_in_common]:
                        loc_point = int(np.where(path == first_location_in_common)[0])
                        stn_point = int(np.where(stn_path == first_location_in_common)[0])

                        distance = stn_steps[0] / 2.
                        distance += np.sum(stn_steps[1:stn_point])
                        distance += stn_steps[stn_point] / 2.

                        distance += steps[0] / 2.
                        distance += np.sum(steps[1:loc_point])
                        distance += steps[loc_point] / 2.

                    else:
                        loc_point = int(np.where(path == first_location_in_common)[0])
                        stn_point = int(np.where(stn_path == first_location_in_common)[0])

                        if stn_point > loc_point:
                            distance = stn_steps[0] / 2.
                            distance += np.sum(stn_steps[1:stn_point])
                            distance += stn_steps[stn_point] / 2.
                        else:
                            distance = steps[0] / 2.
                            distance += np.sum(steps[1:loc_point])
                            distance += steps[loc_point] / 2.

                distances[j][stations[i]] = distance

        with open(self.static_data_path + f'dist_dict_{river_id}.pkl', 'wb') as f:
            pickle.dump(distances, f)


if __name__ == '__main__':
    PROG = 'offline_localisation'
    parser = argparse.ArgumentParser(description='offline_localisation', prog=PROG)
    parser.add_argument('--path', dest='path', metavar='path', required=True, help='path')
    cmdline = parser.parse_args()

    path = cmdline.path
    distance_obj = DistanceLookup(static_data_path=path)
    distance_obj.create_catchment_file()

    river_id = 4132 # select river id of interest from the file 'river_ids.nc'
    river_name = 'Rhine'
    distance_obj.create_localisation_file(river_id=river_id)

