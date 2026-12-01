import numpy as np
from hmmlearn import hmm

# Number of hidden states
n_components = 3

# GaussianHMM model with 2 observables (Vx, Vy)
model = hmm.GaussianHMM(n_components=n_components, covariance_type="full", n_iter=100, init_params="mcs")

# Initial means: [Vx_mean, Vy_mean]
# Fixing the Vx means as [0, 0, 0] and Vy means as [m, -m, 0] where m is to be inferred.
# Use m as a parameter to estimate Vy's mean component
model.means_ = np.array([
    [0.0,  1.0],   # [Vx, Vy] for state 1 (attractive), initialize Vy's mean as +1.0 (initial guess for m)
    [0.0, -1.0],   # [Vx, Vy] for state 2 (aversive), initialize Vy's mean as -1.0 (initial guess for -m)
    [0.0,  0.0],   # [Vx, Vy] for state 3 (neutral)
])

# Initialize covariance matrices (can be modified based on data characteristics)
model.covars_ = np.tile(np.identity(2), (n_components, 1, 1))

# Fix the mean of Vx and only allow Vy's means to be updated for inference of m
# "m" in init_params controls which parameters are inferred. "mcs" infers means, covariances, and transitions.
model.init_params = 'cs'  # Disable mean updates
model.params = 'cs'       # Disable mean updates during fitting, only update covariances and transition matrix

# Fit the model with the data
# Assume X is your observed data for (Vx, Vy)
X = np.column_stack([[2, 2.5, 3, 5,4]*100, [-2, 2.5, -3, 5,4]*100])  # Shape: (n_samples, 2)
model.fit(X)

# Inferred means (m for Vy will be inferred)
print("Inferred means:", model.means_)
