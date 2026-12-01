import os
import glob
from helper_functions import *
from helper_classes import *
########################### Default Config #####################################

# Specify your features and their emmissions
feature_groups = [
    {"feature_ids": [0], "density": "skewt"},
    {"feature_ids": [1], "density": "circular_gaussian"}
]

# Specify the parameters that the model is allowed to update over iterations
update_params = {
      -1 : ["transmat", "startprob"],
      0 : ["a", "b", "loc", "scale"],
      1 : ["mu", "k"]
}

# Specify the parameters that you want to initialise by yourself (if value = None, then it will be automatically initialised by the model)
manually_initialise = {
      -1 : {"transmat" : None, "startprob" : None},
      0 : {"a": [2, 0.6, 1], "b" : [0.6, 2, 1], "loc" : None, "scale" : None},
      1 : {"mu" : [0, 180, -90], "k" : [3, 3, 0]}
}

# Specify the methods using which the model would initialise the paramters
init_method = {
      -1 : {"transmat" : "random", "startprob" : "random"},
      0 : {"a" : "random", "b" : "random", "loc" : "0", "scale" : "1"},
      1 : {"mu" : "kmeans", "k" : "1"},
}

# Specify the parameters that are independent of the state (same across all hidden states)
tied_params = {
      -1 : ["transmat", "startprob"], ## always tied
      0 : ['scale'],
      1 : None
}

# Specify the feature groups that are kept autoregressive (note that autoregreesive circular features won't follow the circualar density)
""" Note - this feature is partially implemented"""
auto_regressive = {
      "auto_regressive" : [False, False],
      "auto_regressive_weights" : None
}

#   Special constraints per feature groups that need to be specifically implemented for whatever your usecase is...
#   Implemented the following special functionalities so far -
###      1. Assign special[1] = 1 to fix k[2]=0 (i.e. fix one of the circular distribution as uniform) (fg=1)
###      2. Assign special[0] = dict that contains: upper_bound, L2 priors & wts for skewt inference (fg=10)
special = {
    -1: None,
    0: {
        'a': {'prior': 2, 'strength': 0, 'max': 20},  # prior is the mean mu and strength is 1/sigma
        'b': {'prior': 2, 'strength': 0, 'max': 20}   # prior is the mean mu and strength is 1/sigma
    },
    1: 1
}

### Finally construct conifg dictionary
config = {
      "feature_groups" : feature_groups,
      "update_params" : update_params,
      "tied_params" : tied_params,
      "manual_init_values" : manually_initialise,
      "init_method" : init_method,
      "auto_regressive" : auto_regressive,
      "special" : special
}

base_path = "../../behavioral_data"

list_of_all_trials_path = []

for fly in os.listdir(base_path):
    fly_path = os.path.join(base_path, fly)

    if os.path.isdir(fly_path):
        for trial in range(1, 6):   # trial1 to trial6
            trial_file = os.path.join(fly_path, f"trial{trial}.csv")
            if os.path.exists(trial_file):
                list_of_all_trials_path.append(trial_file)

print(list_of_all_trials_path)

X, lengths = process_data(list_of_all_trials_path)
train_and_plot(X, lengths, config)
