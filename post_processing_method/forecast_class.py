# ----------------------------------------------------------------------------------------------------------------------
# Name:        forecast_class.py
# Purpose:     Class for traversing a forecast updating an ensemble of error vectors using an LETKF and covariance
#              inflation.
# Author:      Gwyneth Matthews (University of Reading and European Centre for Medium-range Weather Forecasts)
# ----------------------------------------------------------------------------------------------------------------------
# Import modules
import forecast_manipulation as forecast
import helper_functions as hf
from datetime import datetime, timedelta
import numpy as np
import random


class Forecast:
    def __init__(self, error_ensemble, obs, dists, parts, forecast_date, river_id, stations, localisation):
        self.river_id = river_id

        # dates
        self.forecast_date = forecast_date
        self.forecast_date_dt = datetime.strptime(forecast_date, "%Y%m%d%H")
        self.analysis_date_dt = datetime.strptime(forecast_date, "%Y%m%d%H")
        self.k_step = None

        # covariance inflation
        self.spread_parameter = 0
        self.spread_parameter_past = []
        self.spread_parameters = []

        # localisation
        self.dist = dists
        self.localisation_distance = localisation
        self.weights = None
        self.parts = parts

        # initial error ensemble passed to class
        self.error_ensemble = error_ensemble
        self.error_ensemble_init = error_ensemble
        self.error_keep_pre = []
        self.error_keep_preinf = []
        self.error_keep_post = []
        self.preB = np.mat(hf.perturbation_matrix(self.error_ensemble, hf.ensemble_mean(self.error_ensemble)),
                           dtype=np.float64)  # None
        self.prebbar = hf.ensemble_mean(self.error_ensemble)

        # observations
        self.observations = obs
        self.stations = stations
        self.obs_ts = None
        self.avail_obs_ts = None
        self.R_ts = None

        # forecast variables
        self.forecast = None
        self.N = None
        self.max_lt = None

        # LETKF intermediate variables
        self.kd = []
        self.Hw_bar = None
        self.HW = np.matrix([])
        self.kd_keep = []
        self.d_keep = []
        self.dtilde_keep = []
        self.dl_keep = []
        self.Hz = None
        self.Hz_bar = None
        self.HZ = None
        self.Hb = None
        self.Hb_bar = None
        self.HB = None

    def forecast_setup(self):
        """
        Opens the river discharge forecast of interest, and sets the ensemble size and maximum lead-time.
        """
        fcst = forecast.open_forecast(self.forecast_date)
        fcst = hf.extract_river_grid_data(fcst[:], self.river_id)

        self.forecast = fcst
        self.max_lt = fcst.shape[0]
        self.N = fcst.shape[1]

    def localisation_setup(self):
        """
        Calculates the localisation weights from the predefined distance look-up table.
        """
        self.weights = self.dist.apply(hf.gc_function, args=(self.localisation_distance,))

    def propagate_forecast(self, k_step):
        """
        Propagation step of the LETKF using a predefined forecast ensemble. Error ensemble undergoes covariance
        inflation and the model-observation ensembles are defined.
        """
        # change date
        self.k_step = k_step
        day = k_step
        analysis_time = self.forecast_date_dt + timedelta(hours=24 * (day + 1))
        self.analysis_date_dt = analysis_time

        ################################################################################################################
        # Covariance inflation: based on the method defined in the corresponding paper.
        b_bar1 = np.array(hf.ensemble_mean(self.error_ensemble), dtype=np.float64)
        B = np.mat(hf.perturbation_matrix(self.error_ensemble, b_bar1), dtype=np.float64)
        if self.k_step > 0:
            # Define inflation factor using forcast perturbation matrices
            z2 = self.forecast[self.k_step]
            z_bar2 = np.array(hf.ensemble_mean(z2), dtype=np.float64)
            Z2 = np.mat(hf.perturbation_matrix(z2, z_bar2), dtype=np.float64)
            sigma2 = np.sum(np.array(Z2.T) * np.array(Z2.T), axis=0)/(self.N-1.)

            z1 = self.forecast[self.k_step - 1]
            z_bar1 = np.array(hf.ensemble_mean(z1), dtype=np.float64)
            Z1 = np.mat(hf.perturbation_matrix(z1, z_bar1), dtype=np.float64)
            sigma1 = np.sum(np.array(Z1.T) * np.array(Z1.T), axis=0)/(self.N-1.)

            spread_parameter_temp = np.sqrt(np.abs(sigma2.sum() - sigma1.sum()) / sigma1.sum())

            self.spread_parameter_past.extend([spread_parameter_temp])

            self.spread_parameter = np.mean(self.spread_parameter_past[self.k_step - 2:self.k_step +1])
            if self.spread_parameter > 1:
                self.spread_parameter = 1
            self.spread_parameters.extend([self.spread_parameter])

            # merge perturbation matrices
            inf_B_tmp = hf.relax_pert(B, Z2, self.spread_parameter)
            inf_B = inf_B_tmp.T
            self.error_ensemble = b_bar1 + inf_B

        self.error_keep_pre.extend([self.error_ensemble])

        ####################################################################
        # Create model-observation ensemble
        Hz, return_stations = hf.observation_operator(self.forecast[self.k_step], self.river_id)
        unused_stations = np.isin(return_stations, self.stations)

        Hz = np.array(Hz[:, unused_stations], dtype=np.float64)
        Hz_bar = np.array(hf.ensemble_mean(Hz), dtype=np.float64)
        HZ = np.mat(hf.perturbation_matrix(Hz, Hz_bar), dtype=np.float64)
        self.Hz = Hz
        self.Hz_bar = Hz_bar
        self.HZ = HZ

        Hb, return_stations = hf.observation_operator(self.error_ensemble, self.river_id)
        Hb = np.array(Hb[:, unused_stations], dtype=np.float64)
        self.Hb_bar = np.array(hf.ensemble_mean(Hb), dtype=np.float64)
        self.HB = np.mat(hf.perturbation_matrix(Hb, self.Hb_bar), dtype=np.float64)

    def prepare_observations(self):
        obs = hf.select_date_values(self.observations, self.analysis_date_dt.strftime("%Y%m%d%H"), None)
        obs, avail_obs = hf.select_station_values(obs, self.stations)
        obs[obs < 0.1] = 0.1

        R_std = hf.R(obs.values)

        self.obs_ts = obs
        self.avail_obs_ts = avail_obs
        self.R_ts = R_std.flatten()

    def update_error_ensemble(self):
        self.Hw_bar = self.Hz_bar[self.avail_obs_ts] + self.Hb_bar[self.avail_obs_ts]
        self.HW = self.HZ[self.avail_obs_ts, :] + self.HB[self.avail_obs_ts, :]

        d = np.array(self.obs_ts.values.flatten() - self.Hw_bar, dtype=np.float64)

        self.d_keep.extend([d])
        S = np.matmul(np.diag(self.R_ts), self.HW)
        d_tilde = np.array(self.R_ts * d, dtype=np.float64)
        self.dtilde_keep.extend([d_tilde])

        # update each grid box
        b_bar = hf.ensemble_mean(self.error_ensemble)
        B = hf.perturbation_matrix(self.error_ensemble, b_bar)

        # update error ensemble
        new_b_bar = np.copy(b_bar)
        new_B = np.copy(B)

        d_l_keep = []
        self.kd = []

        for i in range(len(self.parts)):
            d_l, S_l, R_l, part_weights = hf.apply_localisation(self.parts[i], self.stations, self.weights,
                                                                             self.avail_obs_ts, d_tilde, S,
                                                                             1./self.R_ts)
            d_l_keep.extend(d_l)

            if len(np.array(d_l).flatten()) == 0:
                new_B[i, :] = self.preB[i, :]
                new_b_bar[i] = self.prebbar[i]
                self.kd.extend([0])
                continue

            invTT = hf.define_transform_matrix(N=self.N, c=1., model_pert_matrix=S_l)
            G, U = hf.EVD(invTT=invTT)

            new_b_bar[i], kd = hf.update_mean(b_bar_element=b_bar[i], B_row=B[i, :], model_pert_matrix=S_l,
                                                 innovation_vector=d_l, U=U, G=G, damping=None)

            B_temp = hf.update_perturbation_matrix(B_row=B[i, :], U=U, G=G)
            new_B[i, :] = B_temp

            self.kd.extend([kd])

        ###################################################################################
        ## Ensure error ensemble results in positive discharge
        w_ens = new_b_bar + new_B.T + self.forecast[self.k_step]
        sigma2 = np.sum(np.array(new_B.T) * np.array(new_B.T), axis=0)
        sigma2 = np.sqrt(sigma2 / (self.N - 1.))

        for grid in range(len(self.forecast[self.k_step][-1])):
            w_ens_negative = w_ens[:,grid] < 0
            if w_ens_negative.sum() > 0:
                for mem in range(self.N):
                    if w_ens_negative[mem] == 1:
                        w_ens[mem, grid] = 0 + np.abs(random.gauss(0, sigma2[grid]/10.)) + 1E-8

        pos_b = w_ens - self.forecast[self.k_step]
        pos_b_mean = hf.ensemble_mean(pos_b)
        pos_b_B = hf.perturbation_matrix(pos_b, pos_b_mean)

        ###################################################################################

        self.error_ensemble = np.array(pos_b_mean + pos_b_B.T)

        self.error_keep_post.extend([self.error_ensemble])
        self.dl_keep.extend([d_l_keep])
        self.kd_keep.extend([self.kd])

    def traverse_forecast(self):
        self.forecast_setup()
        self.localisation_setup()

        for i in range(self.max_lt):
            print('k:', i)
            self.propagate_forecast(k_step=i)
            self.prepare_observations()
            self.update_error_ensemble()


