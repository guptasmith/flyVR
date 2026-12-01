# -*- coding: utf-8 -*-

import numpy as np
import scipy
from scipy.special import iv, gammaln, psi  # modified bessel, log_gamma, digamma function
from sklearn.cluster import KMeans
from sklearn.utils import check_random_state
from scipy.optimize import minimize
from scipy.stats import vonmises, jf_skew_t
from types import MappingProxyType
from functools import partial
from pprint import pprint
import itertools
import pandas as pd
from plotly.subplots import make_subplots
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
from math import pi

class HMM_Config_Processor:

    def __init__(self, config={}):
        self._process(config)

    def _process(self, config):
        self.config = config
        self.feature_groups = config.get("feature_groups", [])
        self.feature_ids = [fg['feature_ids'] for fg in self.feature_groups]
        self.density_names = [fg['density'] for fg in self.feature_groups]
        self.manual_init_values = config.get("manual_init_values", {})
        self.init_method = config.get("init_method", {})
        self.auto_regressive = config.get("auto_regressive", None)
        self.params_to_update = config.get("update_params", "all")
        self.tied_params_names = config.get("tied_params", None)
        self.special = config.get("special", None)

        self.nf_groups = len(self.feature_groups)
        self._verify_config()

        self.density_name_to_param_map = self._get_density_name_to_param_map()
        self.all_params_names = self._get_all_params_names()
        self.fixed_params_names = self._get_fixed_params_names()
        self.manual_init_params_names = self._get_manual_init_params_names()
        self.auto_init_params = self._get_auto_init_params_names()
        self.init_params_strings = self._get_init_params_strings()
        self.update_params_strings = self._get_update_params_strings()
        self.tied_params_strings = self._get_tied_params_strings()
        self.special = self._get_special()

    def _verify_config(self):
        assert len(self.feature_groups) == len(self.density_names), "Mismatch: feature_groups and densities"

    def _get_density_name_to_param_map(self):
        return {
            -1: ["transmat", "startprob"],
            "skewt": ["a", "b", "loc", "scale"],
            "gaussian": ["means", "covars"],
            "multivariate_gaussian": ["means", "covars"],
            "circular_gaussian": ["mu", "k"]
        }

    def density_name_to_class_map(self):
        return {
            "skewt": Skewts,
            "gaussian": Gaussians,
            "multivariate_gaussian": Multivariate_Gaussians,
            "circular_gaussian": CircularGaussians
        }

    def _get_all_params_names(self):
        d2p = self.density_name_to_param_map
        all_params = {-1: d2p[-1]}
        for i, group in enumerate(self.feature_groups):
            density = self.density_names[i]
            all_params[i] = d2p.get(density, [])
        return all_params

    def _get_fixed_params_names(self):
        fixed = {}
        for k, params in self.all_params_names.items():
            to_update = self.params_to_update.get(k, "all")
            if to_update in [None, "all"]:
                fixed[k] = []
            else:
                fixed[k] = list(set(params) - set(to_update))
        return fixed

    def _get_manual_init_params_names(self):
        manual = {}
        for k in self.manual_init_values.keys():
            pv_dict = self.manual_init_values.get(k, {})
            manual[k] = [k for k, v in pv_dict.items() if v is not None]
        return manual

    def _get_auto_init_params_names(self):
        auto_init = {}
        for k, params in self.all_params_names.items():
            manual_init = self.manual_init_params_names.get(k, [])
            auto_init[k] = list(set(params) - set(manual_init))
        return auto_init

    def _get_init_params_strings(self):
        str_dict = {}
        for key, s_list in self.auto_init_params.items() :
            str_dict[key] = ''.join([s[0] for s in s_list])
        return str_dict

    def _get_update_params_strings(self):
        str_dict = {}
        for key, s_list in self.params_to_update.items() :
            str_dict[key] = ''.join([s[0] for s in s_list])
        return str_dict

    def _get_tied_params_strings(self):
        str_dict = {}
        for key in self.tied_params_names.keys() :
            s_list = self.tied_params_names.get(key, []) or []
            str_dict[key] = ''.join([s[0] for s in s_list])
        return str_dict

    def _get_special(self):
        for key in self.special.keys():
            if self.special[key] is None:
                self.special[key] = 0
        return self.special

    def get_group_structure(self):
        return self.feature_groups

    def get_all_params(self):
        return self.all_params

    def get_fixed_params(self):
        return self.fixed_params

    def get_init_methods(self):
        return self.init_method

    def get_tied_params(self):
        return self.tied_params

    def get_auto_regressive_flags(self):
        return self.auto_regressive

class CGStHMM(HMM_Config_Processor) :

    def __init__(self, n_components, config, n_iter=10, tol=1e-5, random_state=None) :

        self.n_components = n_components
        super().__init__(config)
        self.n_iter = n_iter
        self.tol = tol
        self.log_likelihood = []
        self.current_log_likelihood = -1e5
        self.previous_log_likelihood = -1e5
        self.min_covar = 1e-3
        self.random_state = random_state
        self.converged = False

    def setup_distributions(self) :
        """
        Initialise the distribution class corresponding to feature_group's specified density
        """
        self.Distributions = self.nf_groups * [None]
        d2c = self.density_name_to_class_map()

        for fg_idx in range(self.nf_groups) :
            density_name = self.density_names[fg_idx]
            Distbr = d2c[density_name](self.n_components)
            self.Distributions[fg_idx] = Distbr

    def init_params(self, X) :
        """
        Initialise all the parameters of the model
        """
        # Set Random State
        self.random_state = check_random_state(self.random_state)
        # Setup Distributions
        self.setup_distributions()
        # On-Demand Manual Initialisation of parameters
        self._set_manual_init()
        # Start Probability and Transition Matrix
        self._init_sp_trnsmt()

        # Initialise the parameters corresponding to each feature_group's distribution
        for fg_idx in range(self.nf_groups) :
            X_fg = X[:, self.feature_ids[fg_idx]]
            X_fg = np.squeeze(X_fg) ### equivalent to if X_fg.shape[1] == 1 : X_fg = X_fg.ravel()
            self.Distributions[fg_idx].init_params(X = X_fg,
                                                   init = self.init_params_strings[fg_idx],
                                                   method = self.init_method[fg_idx],
                                                   tied = self.tied_params_strings[fg_idx],
                                                   random_state = self.random_state,
                                                   special = self.special[fg_idx]
            )

    def _set_manual_init(self) :
        """
        Set manual initialisation of parameters provided by user
        """
        for param_name in self.manual_init_params_names.get(-1, []) :
            value = self.manual_init_values[-1][param_name]
            setattr(self, param_name, np.array(value))

        for fg_idx in range(self.nf_groups) :
            for param_name in self.manual_init_params_names.get(fg_idx, []) :
                value = self.manual_init_values[fg_idx][param_name]
                setattr(self.Distributions[fg_idx], param_name, np.array(value))

    def _init_sp_trnsmt(self, X = None) :
        """
        Initialise Start Probability and Transition Matrix
        """
        sp_method = self.init_method[-1]["startprob"]
        trnsmt_method = self.init_method[-1]["transmat"]
        init = self.init_params_strings[-1]
        one_by_nc = 1 / self.n_components

        if "s" in init :
            if sp_method == "random":
                self.startprob = self.random_state.dirichlet(np.full(self.n_components, one_by_nc))
            elif sp_method == "v_fwd_based":  ### special method corresponding to a specific context
                ...
        if "t" in init :
            if trnsmt_method == "random":
                self.transmat = self.random_state.dirichlet(np.full(self.n_components, one_by_nc), size=self.n_components)
            elif trnsmt_method == "v_fwd_based":
                ...

    def params(self, fg_idx = None) :
        """
        Get values of all parameters of the model correspoinding
        to all or specified feature_groups in a dictionary format
        """

        if fg_idx is not None:
            return MappingProxyType(self.Distributions[fg_idx].params)
        else :
            params = {-1: {"startprob": self.startprob, "transmat": self.transmat}}
            for fg_idx in range(self.nf_groups) :
                    params[fg_idx] = self.Distributions[fg_idx].params()
            return MappingProxyType(params)

    def process_data(self, X, lengths) :
        """
        identify concat X into separate sequences
        """
        if lengths is None :
            lengths = [X.shape[0]]
        self.n_samples, self.n_features = X.shape
        self.lengths, self.n_sequences = np.array(lengths), len(lengths)
        self.start_indices = np.concatenate(([0], np.cumsum(lengths[:-1])))
        self.end_indices = self.start_indices + self.lengths - 1
        self.indices = np.column_stack((self.start_indices, self.end_indices)).astype(np.int32)  ## stacks 1d array parrallel to each other vertically

    def fit(self, X, lengths=None):
        """
        Fit the model to the data
        """
        self.process_data(X, lengths)
        self.init_params(X)
        print("Starting EM fitting")

        for iter in range(self.n_iter):

            print(f"\n============= EM iteration {iter+1} =============\n")
            self.E_step(X)
            self.check_convergence()
            self.M_step(X)
            if self.converged:
                print("\n EM Converged!")
                break

        if not self.converged:
            print("\nMaximum EM iterations reached without convergence.")

    def E_step(self, X) :
        """
        E-Step will now begin.
        """
        self.calculate_current_statistics(X)

    def M_step(self, X) :
        """
        M-Step will now begin.
        """
        self.update_params(X)

    def calculate_current_statistics(self, X) :
        """
        Given current parameters, calculate f, alpha, beta, gamma, xsi, log_likelihood, where

        f[i][h] = p( X_i | H_i = h ) = N( X_i | mu[h], sigma[h] ) density
        alpha[i][h] = p( X_0:i , H_i = h )
        beta[i][h] = p( X_i+1:n-1 | H_i = h )
        gamma[i][h] = p( H_i = h | X )
        xsi[i][h][h_] = p( H_i = h , H_i+1 = h_ | X)
        log_likelihood = log( p( X ) )

        All calculations are done in log scale to prevent overflow/underflow
        """

        n = self.n_samples
        nc = self.n_components
        nseq = self.n_sequences

        # initialise containers
        log_f = np.zeros((n, nc))
        log_alpha = np.zeros((n, nc))
        log_beta = np.zeros((n, nc))
        log_gamma = np.zeros((n, nc))
        log_xsi = np.zeros((n-nseq, nc, nc))

        log_sp = np.log(self.startprob + 1e-12)
        log_A = np.log(self.transmat + 1e-12)

        self.calculate_log_emmision_probabilities(X, log_f)

        self.forward_backward(log_alpha, log_beta, log_f, log_A, log_sp, self.indices)

        self.record_log_likelihood(log_alpha)

        self.calculate_gamma_xsi(log_alpha, log_beta, log_f, log_A)

        # self.log_f = log_f
        # self.log_sp = log_sp
        # self.log_A = log_A
        # self.lalpha = log_alpha
        # self.lbeta = log_beta

    def calculate_log_emmision_probabilities(self, X, log_f) :

        for fg_idx in range(self.nf_groups) :
            X_fg = np.squeeze(X[:, self.feature_ids[fg_idx]])  # features in the group
            log_f += self.Distributions[fg_idx].log_density_matrix(X_fg) #f_ih for the group

    def forward_backward(self, log_alpha, log_beta, log_f, log_A, log_sp, indices) :

        forward_backward(log_alpha, log_beta, log_f, log_A, log_sp, indices)

    def record_log_likelihood(self, log_alpha) :

        ## sequencewise log likelihood, log(P(Xm))
        self.current_log_likelihood_seq = LSE_rowwise(log_alpha[self.end_indices, :])  ## fancy indexing yayy!

        ## total log likelihood
        LL = np.sum(self.current_log_likelihood_seq)
        self.log_likelihood.append(LL)
        self.previous_log_likelihood = self.current_log_likelihood
        self.current_log_likelihood = LL

    def calculate_gamma_xsi(self, log_alpha, log_beta, log_f, log_A) :

        n = log_alpha.shape[0]

        ## sequencewise likelihood repeated according to sequence lengths
        log_P_Xm_ = np.repeat(self.current_log_likelihood_seq, self.lengths)

        ## calculate gamma
        self.gamma = np.exp(log_alpha + log_beta - log_P_Xm_[:, None])

        ## calculate xsi
        self.xsi = log_alpha[:-1, :, None] + (log_f + log_beta)[1:, None, :] + log_A[None, :, :] - log_P_Xm_[:-1, None, None]
        self.xsi = np.exp(np.delete(self.xsi, self.end_indices[:-1], axis=0))

    def check_convergence(self) :

        print(f"Likelihood = {self.current_log_likelihood:.2f}")
        self.converged = abs(self.current_log_likelihood - self.previous_log_likelihood) < self.tol
        ## Logging

    def update_params(self, X) :
        """
        Update parameters of the model, namely start_prob, trans_mat, and others
        1.  sp_h = gamma_0h
        2.  A_hh' = sum_i( xsi_i(h1, h2) ) / sum_h2( sum_i( xsi_i(h1, h2) ) )
        3-  others
        """

        #1
        if "s" in self.update_params_strings[-1] :
            self.startprob = np.mean(self.gamma[self.start_indices, :], axis=0)

        #2
        if "t" in self.update_params_strings[-1] :
            sum_xsi = np.sum(self.xsi, axis=0)
            sum_sum_xsi = np.sum(sum_xsi, axis=1)
            self.transmat = sum_xsi / sum_sum_xsi[:, None]

        #3, #4 ...
        for fg_idx in range(self.nf_groups) :
            X_fg = np.squeeze(X[:, self.feature_ids[fg_idx]])
            self.Distributions[fg_idx].update_params(X = X_fg,
                                                     gamma = self.gamma,
                                                     params = self.update_params_strings[fg_idx],
                                                     tied = self.tied_params_strings[fg_idx],
                                                     special = self.special[fg_idx]
            )

    def predict(self, X, lengths=None):
        """
        Predict hidden sequence using viterbi algorithm
            Input only a single sequence or a concatenated sequences with lengths
            Output a single hidden sequence or a concat of hidden sequences
        """

        log_f = np.zeros((X.shape[0], self.n_components))
        self.calculate_log_emmision_probabilities(X, log_f)
        log_sp = np.log(self.startprob + 1e-12)
        log_A  = np.log(self.transmat + 1e-12)

        if lengths is None:
            return predict(log_f, log_sp, log_A)
        else:
            start_indices = np.concatenate(([0], np.cumsum(lengths[:-1])))
            end_indices   = start_indices + lengths - 1
            indices       = np.column_stack((start_indices, end_indices))
            return predict_multi(log_f, log_sp, log_A, indices)

    #################### LUXURY FUNCTIONS #######################

    def plot_distbr(self, fg_list=None):
        """
        Plot all or specified feature-group's distributions of the model,
        embedding the fitted params in the second line of each subplot title.
        """
        # 1) normalize fg_list
        if fg_list is None:
            fg_list = list(range(self.nf_groups))
        elif isinstance(fg_list, int):
            fg_list = [fg_list]
        elif not isinstance(fg_list, list):
            raise TypeError("fg_list must be an int or list of ints")

        n_rows = len(fg_list)
        n_cols = self.n_components

        # 2) build specs matrix
        specs = []
        for fg in fg_list:
            is_circ = (self.density_names[fg] == "circular_gaussian")
            specs.append([
                {"type":"polar"} if is_circ else {"type":"xy"}
                for _ in range(n_cols)
            ])

        # 3) build the two-line titles with HTML <br>
        titles = []
        for fg in fg_list:
            dist = self.Distributions[fg]
            if self.density_names[fg] == "circular_gaussian":
                for h in range(n_cols):
                    mu, k = dist.mu[h], dist.k[h]
                    titles.append(
                        f"Feature {fg}, State {h}<br>={mu:.2f}, ?={k:.2f}"
                    )
            else:  # skew-t
                for h in range(n_cols):
                    a, b, loc, scale = (
                        dist.a[h], dist.b[h], dist.loc[h], dist.scale[h]
                    )
                    titles.append(
                        f"Feature {fg}, State {h}<br>"
                        f"a={a:.2f}, b={b:.2f}<br>"
                        f"loc={loc:.2f}, scale={scale:.2f}"
                    )

        # 4) make the subplot grid, leave extra vertical space
        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            specs=specs,
            subplot_titles=titles,
            horizontal_spacing=0.03,
            vertical_spacing=0.19,   # give room for two lines
            row_heights=[1]*n_rows
        )

        # 5) bump up & resize each subtitle
        for ann in fig.layout.annotations:
            ann.font.size = 13.5
            ann.y += 0.03   # shift up a little more

        # 6) plot each trace
        for row_idx, fg in enumerate(fg_list, start=1):
            traces = self.Distributions[fg].plot_distbr(trace_only=True)
            if len(traces) != n_cols:
                raise ValueError(f"Expected {n_cols} traces for FG {fg}, got {len(traces)}")
            for col_idx, trace in enumerate(traces, start=1):
                fig.add_trace(trace, row=row_idx, col=col_idx)

        # 7) final layout tweaks
        fig.update_layout(
            width=300 * n_cols,
            height=300 * n_rows + 80,  # extra for title + subtitles
            showlegend=False,
            title={
                'text': "Features Distributions",
                'y': 0.96,          # 15% above the top of the subplots
                'x': 0.5,           # centered horizontally
                'xanchor': 'center',
                'yanchor': 'top'
            },
            margin=dict(t=130, b=60)  # increase top margin to make room
            )

        # set polar layout
        polar_settings = dict(
            angularaxis=dict(
                rotation=90,               # 0 at top
                direction='clockwise',
                tickmode='array',
                tickvals=[-135, -90, -45, 0, 45, 90, 135, 180],
                ticktext=['-135','-90','-45','0','45','90','135','180']
            ),
            radialaxis=dict(showticklabels=True)
        )

        # find every polar subplot in the layout and apply
        for key, val in fig.to_dict()['layout'].items():
            if key.startswith("polar"):
                fig.layout[key].update(polar_settings)

        # 7) enforce a common radial scale across all polar subplots
        # find global max radius across *all* polar traces

        max_r = 0
        for trace in fig.data:
            if isinstance(trace, go.Barpolar):
                # trace.r is an array of radii
                max_r = max(max_r, max(trace.r))

        # 2) Find every polar subplot in the layout and force its scale to [0, max_r]
        for key in list(fig.layout):
            # keys are like "polar", "polar2", "polar3", ...
            if key.startswith("polar"):
                ra = fig.layout[key].radialaxis
                ra.autorange = False
                ra.range = [0, max_r]

        # 8) Show!
        fig.show()

    def plot_transmat(self, transmat=None):
        """
        Visualise a transition matrix (self.transmat if not provided).
        """
        # use the provided matrix or fall back to the instance's
        if transmat is None:
            transmat = self.transmat

        n_states = transmat.shape[0]
        labels = [f"State {i+1}" for i in range(n_states)]

        plt.figure(figsize=(4, 3))
        ax = sns.heatmap(
            transmat,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            cbar=True,
            xticklabels=labels,
            yticklabels=labels
        )
        # put x-axis labels on top
        ax.xaxis.set_ticks_position('top')
        # rotate for readability
        plt.xticks(rotation=45, ha='left')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

class CircularGaussians:
    """A collection of von Mises distributions for circular data in degrees

    Parameters:
        nc (int): Number of component distributions
        mu (array-like, optional): Initial mean directions in [-180, 180] degrees
        k (array-like, optional): Initial concentration parameters (k >= 0)

    Side-Note:
        arctan2(y,x) gives angle with +ve x axis measured anticlockwise
        arctan2(x,y) gives angle with +ve y axis measured clockwise

    """

    def __init__(self, nc, mu=None, k=None):
        """Initialize with number of components and optional parameters"""
        self.nc = nc
        self._mu = None
        self._k = None
        self.Log_360 = np.log(360)
        self.X = None

        if mu is not None and k is not None:
            self.mu, self.k = mu, k

    @property
    def mu(self):
        """Get means (degrees in [-180, 180])"""
        return self._mu

    @mu.setter
    def mu(self, value):
        """Set mean directions with validation"""
        if np.any((value <= -180) | (value > 180)):
            raise ValueError("All mu must be between -180 and 180")
        self._mu = np.ravel(np.array(value)).copy()

    @property
    def k(self):
        """Get (k >= 0)"""
        return self._k

    @k.setter
    def k(self, value):
        """Set k with validation"""
        if np.any(value < 0):
            raise ValueError("All k must be non-negative")
        self._k = np.ravel(np.array(value)).copy()

    def params(self):
        """ Return all params of all nc distributions"""
        return MappingProxyType({'mu': self.mu, 'k': self.k})

    def process_data(self, X):
        """
        Preprocess angular data by converting to radians and computing trig features
        """
        if X is not None and self.X is None:
            self.X = X
            self.X_rad = np.deg2rad(X)
            self.X_sc = np.stack([np.sin(self.X_rad), np.cos(self.X_rad)], axis=0)

    def init_params(self, X=None, init = "mk", method="random", tied = "", random_state=None, special=0):
        """Initialize parameters using specified method

        Args:
            X: Input data (degrees)
            method: "random" or "kmeans" or "odor_clustering"
            random_state: Random seed for reproducibility
        """
        self.process_data(X)

        if 'm' in init:

            if "m" in tied:
                random_mu = random_state.uniform(-180 + 1e-8, 180)  # Single random float in [0.5, 5.0)
                self.mu = np.full(self.nc, random_mu)

            elif method["mu"] == "random":
                self.mu = random_state.uniform(-180 + 1e-8, 180, size=self.nc)

            elif method["mu"] == "kmeans":
                # Use K-means clustering to initialize mu
                kmeans = KMeans(
                    n_clusters=self.nc,
                    random_state=random_state,
                    n_init=10
                ).fit(self.X_sc.T)  # 2d points for kmeans (angles cant be linearly clustered)

                # Convert K-means centers to angles (radians) and then to degrees
                centers_rad = np.arctan2(
                    kmeans.cluster_centers_[:, 0],
                    kmeans.cluster_centers_[:, 1]
                )
                self.mu = np.rad2deg(centers_rad)
            else:
                raise ValueError(
                    f"Invalid initialization method for mu: '{method['mu']}'. "
                    "Supported methods are: 'random', 'kmeans', 'odor_clustering"
                )

        if 'k' in init:

            if "k" in tied:
                random_k = random_state.uniform(0.5, 5.0)  # Single random float in [0.5, 5.0)
                self.k = np.full(self.nc, random_k)

            elif method["k"] == "random":
                self.k = random_state.uniform(0.5, 5.0, size=self.nc)

            elif method["k"] == "kmeans":
                # Estimate k based on cluster dispersion from K-means
                self.k = np.zeros(self.nc)
                for cluster_idx in range(self.nc):
                    # Get points belonging to the current cluster
                    cluster_points = self.X_rad[kmeans.labels_ == cluster_idx]

                    if len(cluster_points) > 1:
                        R = np.sqrt(
                            np.mean(np.cos(cluster_points))**2 +
                            np.mean(np.sin(cluster_points))**2
                        )
                        # Convert R to concentration parameter k
                        self.k[cluster_idx] = R * (2 - R**2) / (1 - R**2 + 1e-8)
                    else:
                        # Default value if cluster has 1 point
                        self.k[cluster_idx] = 1.0

            elif method["k"] == "1":
                self.k = np.ones(self.nc)
            else:
                raise ValueError(
                    f"Invalid initialization method for mu: '{method['mu']}'. "
                    "Supported methods are: 'random', 'kmeans', 'odor_clustering"
                )
            if special :
                self.k[2] = 0  ## to make one distribution always uniform

    def log_pdf(self, X, mu, k):
        """Compute log pdf array for given (mu, k) for array X
        """
        return k * np.cos(np.deg2rad(X - mu)) - np.log(iv(0, k)) - self.Log_360

    def pdf(self, X, mu, k):
        """Compute pdf array for given (mu, k) for array X
        """
        return np.exp(k * np.cos(np.deg2rad(X - mu))) / (iv(0, k) * 360)

    def log_density_matrix(self, X):
        """
        Returns:
            Matrix f_ih (n_samples x n_components)
        """
        return self.log_pdf(X[:, None], self.mu, self.k)

    def update_params(self, X, gamma, params="mk", tied = "", iterate=True, maxiters=100, special = 0):
        """Update parameters in M-step of EM algorithm

        Input:
            X: Input array (degrees)
            gamma : gamma_ih matrix
            iterate: Whether to refine k estimates
            maxiters: Max iterations for k refinement
            special : some custom case to code yourself (in my case fix k[2] == 0)
        """

        print("\n--- Circular-Gaussian updates ---")

        self.process_data(X)

        if not params:
            return

        if tied == "mk" or tied == "all" :
            raise ValueError(
                " What even is HMM if all states have exactly same distribution?! :o "
                " Discard this feature, go away!"
                " Fit a single distribution to it separately if u want, This package is not for that :)"
            )

        sum_gamma_sc = self.X_sc @ gamma
        A, B = sum_gamma_sc[1, :], sum_gamma_sc[0, :]
        C = np.sqrt(A**2 + B**2)

        #1. mu
        if "m" in params :
            if "m" not in tied:
                self.mu = np.rad2deg(np.arctan2(B, A))  # Standard
                print("  mu =", np.array2string(self.mu, precision=2, separator=', '))
            elif "k" in tied:
                raise NotImplementedError(
                    "tied 'mu' parameter estimation is not implemented. "
                    "The implicit equations becomes very hard to solve, gotta use scipy minimise if u really need it :) "
                )

        #2. k
        if "k" in params :
            if "k" not in tied:
                D = np.sum(gamma, axis=0)
                R = C / D
            else:
                R = np.mean(C) # single value R = C1+C2+... / nc

            self.k = R * (2 - R**2) / (1 - R**2 + 1e-8)   # Standard
            if iterate:
                self.k = self._solve_k(self.k, R, maxiters)

            if "k" in tied:
                self.k = np.full(self.nc, self.k)  # Broadcast (as k is calculated as single value if tied)

            if special :
                self.k[2] = 0  ## to make one distribution always uniform

            print("  ? =", np.array2string(self.k, precision=2, separator=', '))

    def _solve_k(self, k, R, maxiters):
        """Numerically solve for k given mean, given R
        """
        for _ in range(maxiters):
            I0, I1 = iv(0, k), iv(1, k)
            Ak = I1 / (I0 + 1e-8)
            delk = (Ak - R) / (1 - Ak**2 - Ak/k + 1e-8)
            if np.linalg.norm(delk) < 1e-4:
                print("  ? successfully Converged")
                break
            k = k - delk
        else:
            print(f"  ? not Converged after {maxiters} iterations")
        return k

    def gradient_log_pdf(self, X, mu, k):
        pass

    def gradient_log_density_matrix(self, X):
        pass

    ################## PLOTTING FUNCTIONS ##################
    def polar_plot(self, angles):
        """
        General Function -
        Make emperical polar plot distribution of given angles data in 1d array
        Input - Angles in degrees
        Note: Fixed 36 bins with size 10 each
        """
        bin_edges = 5*np.arange(-185/5, 195/5, 2)  # [-185, 175]U[-175, 165]U...U[175, 185]
        bin_centres = np.arange(-170, 190, 10)     # [-170, -160, ... , 180]

        # calculate frequency distribution in the radial bins
        counts, _ = np.histogram(angles, bin_edges)
        counts[-1] += counts[0]           ## 180 is counted, -180 is ommited
        counts = np.delete(counts, 0)

        # plot
        self._plot_bar_polar(counts, bin_centres)

    def plot_distbr(self, components = None, trace_only = False):
        """ Plot all or specified_components of the distributions of the class
            component : None or int
            trace_only : bool
        """
        if components is None:
            components = list(range(self.nc))
        elif isinstance(components, int):
            components = [components]
        elif not isinstance(components, list):
            raise TypeError("components must be an int or list of ints")

        trace_list = []
        for h in components:
            mu = self.mu[h]
            k = self.k[h]
            if trace_only:
                trace_list.append(self.plot_circular_gaussian_pdf(mu, k, bins=36, trace_only = trace_only))
            else:
                self.plot_circular_gaussian_pdf(mu, k, bins=36, trace_only = trace_only)
        if trace_list:
            return trace_list

    def plot_circular_gaussian_pdf(self, mu, k, bins=36, trace_only = False):
        """
        Given (mu,k) (singlular values), plot circular gaussian pdf (not really, its accumulated pdf now)
        """
        bin_centres = np.delete(np.linspace(-180, 180, bins+1), 0) # [-170, -160,...,180]
        width = bin_centres[1] - bin_centres[0] #10
        bin_edges = bin_centres - 0.5*width   # [-175, -165]U...U[165, 175]

        bin_edges = np.concatenate([bin_edges, np.array([-175])])  # Wrap in a list
        cdf_vals      = vonmises.cdf(np.deg2rad(bin_edges), k, loc=np.deg2rad(mu))
        p_mass        = cdf_vals[1:] - cdf_vals[:-1]              # length = bins
        p_mass[-1] = 1 + p_mass[-1]                # Wrap in a list
        # --- 3) Convert mass  radial length so area = mass ---
        #    area_of_wedge is  * r_i^2 * ?  ?  r_i = sqrt(2 * mass / ?)
        r_vals        = np.sqrt(2 * p_mass / np.deg2rad(width))

        counts = r_vals

        if not trace_only:
            self._plot_bar_polar(counts, bin_centres, mu, k)
        else:
            return self._bar_polar_trace(counts, bin_centres, mu, k)

    def _bar_polar_trace(self, counts, bin_centres, mu=None, k=None):
        """
        Make a bar polar plot trace, given counts, bin_centres
        """
        trace = go.Barpolar(
            r      = counts,
            theta  = bin_centres,
            # width=[bin_centres[1]-bin_centres[0]] * len(bin_centres),
            marker = dict(
                color = counts,        # color by mass
                colorscale= 'Turbo',
                line= dict(color='black', width=1)
            ),
            opacity=0.6,
            meta=dict(
                mu=float(mu),
                k=float(k),
            )
        )
        return trace

    def _plot_bar_polar(self, counts, bin_centres, mu = None, k = None):
        """
        Make a bar polar plot, given counts, bin_centres
        """
        # Define the polar plot
        barpolar = self._bar_polar_trace(counts, bin_centres, mu, k)
        # Title, Rotate 0 to top, make ticks from -180 to 135
        fig = go.Figure(barpolar)
        fig.update_layout(
            # title=(
            #     f"Von Mises Polar Histogram (Trial {trial_number})<br>"
            #     f"={mu}, ?={k}"
            # ),
            polar=dict(
                angularaxis=dict(
                    rotation=90,              # 0 at top
                    direction='clockwise',
                    tickmode='array',
                    tickvals=[-135, -90, -45, 0, 45, 90, 135, 180],
                    ticktext=['-135','-90','-45','0','45','90','135','180']
                ),
                radialaxis=dict(showticklabels=True)
            ),
            showlegend=False
        )
        fig.show()

class Skewts:
    """A collection of Skewt distributions

    Parameters:
        nc (int): Number of component distributions
        a (array-like, optional): [a_h1, a_h2, ...]
        b (array-like, optional): [b_h1, b_h2, ...]
        loc (array-like, optional): [loc_h1, loc_h2, ...]
        scale (array-like, optional): [scale_h1, scale_h2, ...]

    """

    def __init__(self, nc, a=None, b=None, loc=None, scale=None):
        """Initialize with number of components and optional parameters"""
        self.nc = nc
        self._a = None
        self._b = None
        self.X = None

        if a is not None and b is not None:
            self.a, self.b = a, b
        if loc is not None:
            self.loc = np.array(loc)
        if scale is not None:
            self.scale = np.array(scale)
        self.converters_ = {}

    @property
    def a(self):
        return self._a

    @a.setter
    def a(self, value):
        val = np.ravel(np.array(value)).copy()
        if np.any((val<0)):
            raise ValueError("All a's must be +ve")
        if val.shape[0] != self.nc:
            raise ValueError("Number of a's must be equal to number of components")
        self._a = val

    @property
    def b(self):
        return self._b

    @b.setter
    def b(self, value):
        val = np.ravel(np.array(value)).copy()
        if np.any((val<0)):
            raise ValueError("All b's must be +ve")
        if val.shape[0] != self.nc:
            raise ValueError("Number of b's must be equal to number of components")
        self._b = val

    def params(self):
        """ Return all params of all nc distributions"""
        return MappingProxyType({'a': self.a, 'b': self.b, 'loc': self.loc, 'scale': self.scale})

    def init_params(self, X=None, method="random", init = "abls", tied="", random_state=None, a_max=10, b_max=10, special=0):
        """Initialize parameters using specified method

        Args:
            X: Input data (degrees)
            method: "random" or "powerlaw" or "odor_clustering"
            random_state: Random seed for reproducibility
        """
        print("before ", a_max, b_max)
        if isinstance(special, dict) and {'a', 'b'} <= special.keys(): # if special bounds are provided
            a_max = special['a'].get('max', a_max)
            b_max = special['b'].get('max', a_max)
        print("after ", a_max, b_max)

        if 'a' in init and 'a' not in tied:
            if method['a'] == "random":
                self.a = random_state.uniform(0, a_max, size=self.nc)
            elif method['a'] == "powerlaw":
                ...
            elif method['a'] == "v_fwd_based": ### special initialisation specific to my project
                ...

        if 'b' in init and 'b' not in tied:
            if method['b'] == "random":
                self.b = random_state.uniform(0, b_max, size=self.nc)
            if method['b'] == "powerlaw":
                ...
            if method['b'] == "v_fwd_based":
                ...

        if 'a' in init and 'a' in tied:
            if method['a'] == "random":
                self.a = np.full(self.nc, random_state.uniform(0, a_max))
            elif method['a'] == "powerlaw":
                ...
            elif method['a'] == "v_fwd_based": ### special initialisation specific to my project
                ...

        if 'b' in init and 'b' in tied:
            if method['b'] == "random":
                self.b = np.full(self.nc, random_state.uniform(0, b_max))
            if method['b'] == "powerlaw":
                ...
            if method['b'] == "v_fwd_based":
                ...

        if 'l' in init:
            self.loc = np.zeros(self.nc)
        if 's' in init:
            self.scale = np.ones(self.nc)

    def peak(self):
        return (self.a - self.b) * np.sqrt((self.a + self.b) / ((2*self.a + 1)*(2*self.b + 1)))

    def log_pdf(self, X, a, b, loc, scale):
        """ Vectorized NumPy version of log Skew-t densities given (a, b, loc, scale) for array X
        """
        x = (X - loc) / scale
        term0 = x / np.sqrt(a + b + x * x)

        term1 = (a + 0.5) * np.log1p(term0)    # log1p(term0) = log(1 + term0) (more stable)
        term2 = (b + 0.5) * np.log1p(-term0)   # log1p(-term0) = log(1 - term0) (more stable)
        term3 = -(a + b - 1) * np.log(2)
        term4 = -0.5 * np.log(a + b)
        term5 = -(gammaln(a) + gammaln(b) - gammaln(a + b))
        term6 = - np.log(scale)                # dont forget to scale pdf

        return term1 + term2 + term3 + term4 + term5 + term6

    def pdf(self, X, a, b, loc, scale):
        return np.exp(self.log_pdf(X, a, b, loc, scale))

    def log_density_matrix(self, X):
        """ Compute densities all distributions [Matrix f_ih (n_samples x n_components)]
        """
        return self.log_pdf(X[:, None], self.a, self.b, self.loc, self.scale)

    def gradient_log_pdf(X, a, b, loc, scale, params="labs"):
        """
        Compute requested gradients of log Skew-t densities in vectorized NumPy.

        Parameters
        ----------
        X : array_like of shape (n,)
            Input data.
        a, b, loc, scale : float
            Skew-t distribution parameters.
        params : str
            Subset of 'l' (loc), 'a', 'b', 's' (scale) in desired order.

        Returns
        -------
        grads : ndarray of shape (n, len(params))
            Requested gradients in the order of `params`.
        """
        if not params:
            return np.empty((len(X), 0), dtype=np.float64)

        x = (X - loc) / scale
        y = a + b + x * x
        z = np.sqrt(y)

        # Common terms
        grads_list = []

        if 'a' in params or 'b' in params :
            term0 = x / z
            term1 = -((a + 0.5) * term0) / ((1 + term0) * y * 2)
            term2 = ((b + 0.5) * term0) / ((1 - term0) * y * 2)
            common_term = term1 + term2 - np.log(2) - 0.5 / (a + b) + psi(a + b)

        if 'l' in params or 's' in params :
            grad_x = ((a - b) * z - (a + b + 1) * x) / y
            grad_loc = -grad_x / scale

        for p in params:
            if p == 'a':
                grad = np.log1p(term0) + common_term - psi(a)
            elif p == 'b':
                grad = np.log1p(-term0) + common_term - psi(b)
            elif p == 'l':
                grad = grad_loc
            elif p == 's':
                grad = x * grad_loc - 1 / scale
            else:
                raise ValueError(f"Invalid param: {p}")
            grads_list.append(grad)

        return np.stack(grads_list, axis=1)

    def batched_grad_log_pdf(self, X, a, b, loc, scale, params="abls"):
        """
        Effeciently computes both log-pdf and its gradients of skew-t distribution

        Parameters
        ----------
        X : ndarray of shape (n,)
            Input data.
        a, b, loc, scale : float
            Skew-t distribution parameters
        params : str
            Subset of 'a', 'b', 'l'(loc), 's'(scale) in desired order

        Returns
        -------
        logpdf : ndarray of shape (n,)
            Log-pdf values.
        grads : ndarray of shape (n, len(params))
            Gradient values with columns in the order of `params`.
        """
        if not params:
            params = ""

        x = (X - loc) / scale
        x2 = x * x
        y = a + b + x2
        z = np.sqrt(y)
        term0 = x / z

        # -------- log-pdf terms (reuse wherever possible) --------
        term1 = (a + 0.5) * np.log1p(term0)
        term2 = (b + 0.5) * np.log1p(-term0)
        term3 = -(a + b - 1) * np.log(2)
        term4 = -0.5 * np.log(a + b)
        term5 = -(gammaln(a) + gammaln(b) - gammaln(a + b))
        term6 = -np.log(scale)

        log_pdf_vals = term1 + term2 + term3 + term4 + term5 + term6

        # -------- gradient terms --------
        grads_list = []

        if 'a' in params or 'b' in params:
            dterm1 = -((a + 0.5) * term0) / ((1 + term0) * y * 2)
            dterm2 = ((b + 0.5) * term0) / ((1 - term0) * y * 2)
            common_term = dterm1 + dterm2 - np.log(2) - 0.5 / (a + b) + psi(a + b)

        if 'l' in params or 's' in params:
            grad_x = ((a - b) * z - (a + b + 1) * x) / y
            grad_loc = -grad_x / scale

        for p in params:
            if p == 'a':
                grad = np.log1p(term0) + common_term - psi(a)
            elif p == 'b':
                grad = np.log1p(-term0) + common_term - psi(b)
            elif p == 'l':
                grad = grad_loc
            elif p == 's':
                grad = x * grad_loc - 1 / scale
            else:
                raise ValueError(f"Invalid param: {p}")
            grads_list.append(grad)

        grads = np.stack(grads_list, axis=1) if grads_list else np.empty((len(X), 0), dtype=np.float64)

        return log_pdf_vals, grads

    def gradient_log_density_matrix(self, X):
        return self.gradient_log_pdf(X[:, None], self.a, self.b, self.loc, self.scale)

    def batched_grad_log_density_matrix(self, X, a, b, loc, scale, params="abls"):
        """
        Given prameter arrays a (nc, )  b (nc, ) loc (nc, ) scale (nc, ) and X (n, )
        Return log-pdf and its gradiennt wrt a, b, loc, scale at the given points X for each state h
        """
        log_pdf_matrix, grads = self.batched_grad_log_pdf(X[:, None], a, b, loc, scale, params) # grads (i, 'abls', h)
        grads = grads.swapaxes(1, 2) # now grads.shape == (n, nc, len(params))                  # grads (i , h, 'abls')
        return log_pdf_matrix, grads

    def update_params(self, X, gamma, params="abls", tied ="", a_max=10, b_max=10, special = 0):
        """Update parameters in M-step of EM algorithm

        Input:
            X: (ns,) Input array
            gamma : gamma_ih matrix
            params : which parameters to update
            special : custom case to code yourself
        """
        print("\n--- Skew-t updates ---")

        if isinstance(special, dict) and {'a', 'b'} <= special.keys(): # if special bounds are provided
            a_max = special['a'].get('max', a_max)
            b_max = special['b'].get('max', a_max)

        self.gamma = gamma
        if not tied:    ### Statewise Objective Optimisation

            # iterating over every state's part function in the likelihood and maximizing them individually since they are variable separable
            for h in range(self.nc) :
                # freeze the non-varying arguments and also initialse varying arguments and their bounds
                obj_fun_h, converter_h, x0, bounds = self._prepare_objective_h(
                    params, h, X, a_max, b_max, special
                )
                #### Mininize OBJECTIVE #####
                res = minimize(
                    obj_fun_h,
                    x0,
                    bounds = bounds,
                    jac=True,
                    method = "L-BFGS-B"
                )

                print(f" State {h}: minimize success={res.success}, obj = {res.fun:.6g}")

                # Update parameters
                xopt = res.x
                new_vals  = converter_h(xopt)

                # write them back to your model
                # note: even the "frozen" params will have been copied through the converter
                self.a[h]     = new_vals['a']
                self.b[h]     = new_vals['b']
                self.loc[h]   = new_vals['loc']
                self.scale[h] = new_vals['scale']

        else :  ### Overall Summed Objective Optimisation
                # Note : If a param is tied , then its gradients across at states are all summed

            # Build objective function for scipy based on tied and varying params (also their bounds and x0) (also the converter)
            obj_fun, converter, x0, bounds = self._prepare_summed_objective(
                params, tied, X, a_max, b_max, special
            )

            res = minimize(
                obj_fun,
                x0,
                jac=True,
                bounds=bounds,
                method="L-BFGS-B",
            )

            print(f"Success={res.success}\nfun = {res.fun:.6g}")

            # Update parameters
            xopt = res.x
            new_vals  = converter(xopt)

            # write them back to your model
            # note: even the "frozen" params will have been copied through the converter
            self.a     = new_vals['a']
            self.b     = new_vals['b']
            self.loc   = new_vals['loc']
            self.scale = new_vals['scale']

            self._print_new_parameters(new_vals, tied=True)

    def objective_function_h(self, a, b, loc, scale, X, h, params = "abls") :

        """
        State h's Objective funtion (and its gradient wrt params evaluated at h's params)
        This is the fucniton that is to be optimised in M-step
        obj = - sum_i (gamma_ih * log(f_ih)) , gradients = [grad__obj_ah, grad__obj_bh, grad__obj_loch, grad__obj_scaleh]

        Input -
        a,b,l,s are all floats
        h : state idx
        X : (ns,) input array
        params : which parameters need gradient
        Return -
        obj: (negative) objective function to minimise in M-step
        grad: ndarray( ,'abls') gradient of objective function wrt params
        """
        log_prob , grad_log_prob = self.batched_grad_log_pdf(X, a, b, loc, scale, params = params)
        return - (self.gamma[:, h] @ log_prob) , - (self.gamma[:, h] @ grad_log_prob)

    def summed_likelihood_function(self, a, b, loc, scale, X, params = "abls") :
        """
        Summed -ve Likelihood funtion (and its gradient wrt all demanded params (across all states = max size)) (negative because we are minimising loss = -likelihood)

        obj = - sum_h (sum_i (gamma_ih * log(f_ih)) ,
        gradients = [grad__objh1_a(h1), grad__obj_b(h1), grad__objh1_loc(h1), grad__objh1_scale(h1),
        """
        logf_ih, grad_ihp = self.batched_grad_log_density_matrix(X, a, b, loc, scale, params)  ### (i,h) , (i,h,'abls')
        return - np.sum(self.gamma * logf_ih), - np.sum(self.gamma[:,:,None] * grad_ihp, axis=0)

    ### Helper Funtions
    def _prepare_objective_h(self, params, h, X, a_max, b_max, special):
        """
        Prepares fixed and variable args for objective function
        and also initialises varying arguments and defines bounds
        """
        param_map = {
            'a': (self.a[h], (1e-5, a_max), 'a'),
            'b': (self.b[h], (1e-5, b_max), 'b'),
            'l': (self.loc[h], (-20, 20), 'loc'),
            's': (self.scale[h], (1e-5, 10), 'scale'),
        }

        x0, bounds = [], []
        for key in 'abls':
            if key in params:
                val, bound, _ = param_map[key]
                x0.append(val)
                bounds.append(bound)

        def converter_h(x):
            args = {}
            i = 0
            for key in 'abls':
                _, _, name = param_map[key]
                if key in params:
                    args[name] = x[i]
                    i += 1
                else:
                    # Use current parameter value for frozen params
                    args[name] = getattr(self, name)[h]
            return args

        def obj_fun_h(x):
            args = converter_h(x)
            # Ensure all required arguments are passed
            required_args = {
                'a': args['a'],
                'b': args['b'],
                'loc': args['loc'],
                'scale': args['scale'],
                'X': X,
                'h': h,
                'params': params
            }
            loss, grad = self.objective_function_h(**required_args)
            # include L2 priors for a, b in the objective function if given in special
            if isinstance(special, dict) and 'a' in params and 'b' in params:
                a_prior, a_strength = special['a']['prior'], special['a']['strength']
                b_prior, b_strength = special['b']['prior'], special['b']['strength']
                da, db = args['a'] - a_prior, args['b'] - b_prior
                loss += a_strength*da**2 + b_strength*db**2
                grad[0] += 2*a_strength*da
                grad[1] += 2*b_strength*db

            return loss, grad

        return obj_fun_h, converter_h, x0, bounds

    def _prepare_summed_objective(self, params, tied, X, a_max, b_max, special):
        """
        Use when you can't split the likelihood into a variable separable fashion, and need to optimise all of it together
        Returns:
          - obj_fun:  A function that takes flattened x input and returns objective value
                      and gradient(summed or unsummed) values according to tied and params
          obj_fun(x_flat)  (loss, grad_flat),
          x0      : list of initial values,
          bounds  : list of (low,high) tuples
          """
        # 1) build the case_id
        case_id = self._get_case_id(params, tied)

        # 2) get the converter factory for that case_id
        converter = self._converter_for_case(case_id)

        # 3) build x0 and bounds (unchanged)
        nc = self.nc
        key_to_attr = {'a':'a','b':'b','l':'loc','s':'scale'}
        bounds_map  = {
          'a': (1e-5, a_max), 'b': (1e-5, b_max),
          'l': (-np.inf, np.inf), 's': (1e-5, np.inf),
        }

        x0, bounds = [], []
        for key in 'abls':
            if key in params:
                attr = getattr(self, key_to_attr[key])
                if key in tied:
                    x0.append(attr[0])
                    bounds.append(bounds_map[key])
                else:
                    x0.extend(attr.tolist())
                    bounds.extend([bounds_map[key]]*nc)

        # 4) wrap into the SciPy objective
        def obj_fun(x_flat):
            # turn flat x into full dict
            args = converter(x_flat) #convert x_flat to {a:[a1,a2,..],b:{b1,b2,.}}
            loss, grads = self.summed_likelihood_function(
                **args, X=X, params=params
            )
            # include L2 priors for a, b in the objective function if given in special
            self.incorporate_priors(args, loss, grads, special, case_id)

            grad_flat = self._flatten_gradient(grads, case_id)
            return loss, grad_flat

        return obj_fun, converter, x0, bounds

    def _get_case_id(self, params, tied):
        """
        To keep record of which params are fixed and if not fixed, then which are tied and which are not tied
        Returns a 4-digit string over {0,1,2} for (a, b, loc, scale):
          0 = not in params,
          1 = in params & not tied,
          2 = in params & tied.
        """
        keys = ['a','b','l','s']   # l stands for loc, s for scale
        params_set = set(params or ())
        tied_set = set(tied  or ())

        code = []
        for k in keys:
            if k not in params_set:
                code.append('0')
            elif k in tied_set:
                code.append('2')
            else:
                code.append('1')
        return ''.join(code)

    def _converter_for_case(self, case_id):
        """
        Returns a function that maps x_flat -> {'a':array, 'b':array, ...}
        according to the 4-digit code in case_id.
        """
        digits = list(case_id)
        nc = self.nc

        def converter(x_flat):
            args = {}
            idx = 0
            for key, dig in zip(('a','b','loc','scale'), digits):
                if dig == '0':               # fixed param (constant)
                    args[key] = getattr(self, key).copy()
                elif dig == '1':             # state-dependent param (independent variables for each state)
                    args[key] = np.array(x_flat[idx:idx+nc])
                    idx += nc
                else:                        # dig == '2', tied param (same variable for each state)
                    args[key] = np.full(nc, x_flat[idx])
                    idx += 1
            return args

        return converter

    def _flatten_gradient(self, grads, case_id):
        # Flatten Gradient
        grad_list = []
        i = 0
        for dig in case_id:
            if dig == '0': # constant param, no gradient exist
                continue
            elif dig == '1': # state-dependent param (independent gradient for each state)
                grad_list += grads[:, i].tolist() # flatten all the gradients to a list and append all into grad_list
                i+=1
            else:  # dig == '2', tied param (sum gradients for each state)
                grad_list.append(np.sum(grads[:, i])) # append the sum of gradients across all states into grad_list
                i+=1
        return grad_list

    def incorporate_priors(self, args, loss, grads, special, case_id):
        # a, b must be in params
        if isinstance(special, dict) and case_id[0]!=0 and case_id[1]!=0:

            # if only a single number is provided for prior, we will assume same prior for every state i.e. for (h=1,2..nc) priors = (p,p,p...)
            broadcast = lambda x: np.full(self.nc, x) if np.isscalar(x) else np.asarray(x)

            for p, i, case in zip(['a', 'b'], [0, 1], case_id[:2]):
                if p not in special: continue

                tied_factor = self.nc if case == '2' else 1
                prior, coeff = broadcast(special[p]['prior']), broadcast(special[p]['strength'])**2 / 2
                if np.linalg.norm(coeff) < 1e-5 :
                    continue
                diff = args[p] - prior

                loss += np.sum(coeff * diff**2 - 0.5 * np.log(coeff/np.pi)) / tied_factor
                grads[:, i] += (2 * coeff * diff) / tied_factor

        return

    # def _get_converter_for_case(self, params, tied):
    #     """Returns x_to_args_converter_for_given_case (digits array)"""
    #     self._build_casewise_x_to_args_converter()
    #     case_id = _get_case_id(params, tied)
    #     return self.converters_[case_id]

    # def _build_casewise_x_to_args_converter(self) :
    #     """
    #     Build a dictionary that saves x_to_arg converters
    #     corresponding to all cases
    #     """
    #     if self.converters_ :
    #         return
    #     self.converters_ = {}
    #     for digits in itertools.product('012', repeat=4):
    #         case_ = ''.join(digits)
    #         self.converters_[case_] = self._build_converter_for_case(digits)
    #     return self.converters_

      # Learning ---
      # Making a dictionary of functions is no good idea. It is same as
      # calling the function with key as another argument in it every fucking time.
      # There is no process/graph/cache kind of thing saved for that function, loda.
      # The only real win from the "dict of funcs" approach is that you do the prooper hard-coding i.e. 81-way branching once,
      # up front, instead of re-evaluating your if/elif/else tree each call.

    # def _build_casewise_flatten_gradient(self) :
    #     """
    #     Build a dictionary that saves x_to_arg converters
    #     corresponding to all cases
    #     """
    #     if self._flatten_gradient :
    #         return
    #     self._flatten_gradient = {}
    #     for digits in itertools.product('012', repeat=4):
    #         case_ = ''.join(digits)
    #         self._flatten_gradient[case_] = self._build_flatten_gradient_for_case(digits)
    #     return self._flatten_gradient

    # def _build_flatten_gradient_for_case(self, digits):
    #     """Returns x_to_args_converter_for_given_case (digits array)"""
    #     def _flatten_gradient(grads) :
    #         grad_list = []
    #         for i, dig in enumerate(digits):
    #             if dig == '0': # no gradient need
    #                 continue
    #             elif dig == '1': # general
    #                 grad_list += grads[:, i].tolist()
    #             else:  # dig == '2' sum gradients
    #                 grad_list += np.sum(grads[:, i]).tolist()
    #         return grad_list
    #     return _flatten_gradient_

    ################## PLOTTING FUNCTIONS ##################

    def plot_skewt_pdf(self, a, b, loc, scale):

        x = np.linspace(-15, 15, 1000)
        pdf_vals = self.pdf(x, a, b, loc, scale)
        trace = self._scatter_trace(x_vals, pdf_vals, 0)
        self._plot_scatter(trace)

    def plot_distbr(self, components = None, trace_only = False, n_points = 1000):
        """ Plot all/specified the distributions of the class
            component : None or int
        """
        if components is None:
            components = list(range(self.nc))
        elif isinstance(components, int):
            components = [components]
        elif not isinstance(components, list):
            raise TypeError("components must be an int or list of ints")

        trace_list = []
        x = np.linspace(-15, 15, n_points)
        pdf_vals = self.pdf(x[:, None], self.a, self.b, self.loc, self.scale)

        for h in components:
            trace_list.append(self._scatter_trace(x, pdf_vals[:, h], h, self.a[h], self.b[h], self.loc[h], self.scale[h]))

        if trace_only :
          return trace_list
        else :
          for trace in trace_list:
            _plot_scatter(trace)

    def _scatter_trace(self, x_vals, pdf_vals, h, a=None, b=None, loc=None, scale=None):
        """
        return trace of the pdf, and stash the parameters in `meta`
        """
        return go.Scatter(
            x=x_vals,
            y=pdf_vals,
            mode='lines',
            name=f"State {h}",
            line=dict(width=2),
            meta=dict(a=a, b=b, loc=loc, scale=scale)
        )

    def _plot_scatter(self, scatter_trace):
        """
        Plot the scatter of skew-t PDF and annotate the (a,b,loc,scale) below.
        """
        # 1. Build the figure
        fig = go.Figure(scatter_trace)

        # 2. Tidy up the layout
        fig.update_layout(
            title="Skew-t Probability Density Function",
            xaxis=dict(title="x", zeroline=False),
            yaxis=dict(title="Density", zeroline=False),
            template="plotly_white",
            margin=dict(l=40, r=40, t=60, b=80)  # leave extra bottom margin
        )

        # 3. pull our params out of the trace.meta
        params = scatter_trace.meta
        a, b, loc, scale = params['a'], params['b'], params['loc'], params['scale']

        # 4. add a single annotation under the x-axis (paper coords)
        fig.add_annotation(
            xref='paper', yref='paper',
            x=0.5, y=-0.2,              # 0.5=middle, y=-0.2 a bit below the axis
            text=(
                f"a={a:.2f}, b={b:.2f}, "
                f"loc={loc:.2f}, scale={scale:.2f}"
            ),
            showarrow=False,
            font=dict(size=12),
        )

        # 5. Show it
        fig.show()

    def _print_new_parameters(self, new_vals, tied=False):
        """
        Pretty-print new_vals dict of arrays for a, b, loc, scale,
        rounding to 2 decimal places.
        """
        header = "   new parameters"
        # if tied:
        #     header += " (tied)"
        print(header + ":")
        for param in ('a','b','loc','scale'):
            arr = new_vals[param]
            # floatmode='fixed' + precision=2 ensures exactly 2 decimals
            s = np.array2string(arr,
                                precision=2,
                                separator=', ',
                                floatmode='fixed')
            print(f"    {param:<5}= {s}")


class Gaussians():
    def __init__():
        pass

class Multivariate_Gaussians():
    def __init__():
        pass
