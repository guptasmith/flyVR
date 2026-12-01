import glob
import os
import re
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from math import ceil
import pandas as pd

recordingData = pd.read_excel('../Data/Data_recordings.xlsx', \
                              sheet_name='Recordings')
flyList = ['fly' + str(i) for i in range(258, 270)]
odor_regex = re.compile('([a-zA-Z]+)(.*)')
trialNum = 4
acv_dist = []
mo_dist = []
for flyNum in flyList:
    flyDir = '../Data/' + flyNum
    os.chdir(flyDir)
    trialInd = 1
    trial_list = glob.glob("*.csv")
    trial_list.sort(key=lambda f: int(re.sub('\\D', '', f)))
    trial_list = [item for item in trial_list if '_bg' not in item]
    
    for trialFile in trial_list:
        trialStr = trialFile[:-4]
        trialData = np.genfromtxt(trialFile, delimiter=',', skip_header=1)
        x = trialData[:, 3]
        y = trialData[:, 4]
        y_dif = np.diff(y)
        x_dif = np.diff(x)        
        ind_jump_y = np.nonzero(abs(y_dif) > 80)[0]
        ind_jump_x = np.nonzero(abs(x_dif) > 80)[0]
        for ind in ind_jump_x:
            if x_dif[ind] < 0:
                x[ind+1:] += 500
            else:
                x[ind+1:] -= 500
        for ind in ind_jump_y:
            if y_dif[ind] < 0:
                y[ind+1:] += 500
            else:
                y[ind+1:] -= 500

        x -= 250
        y -= 250

        x_max = max(x, key=abs)
        y_max = max(y, key=abs)
                
        currRow = recordingData[(recordingData['Individual ID']==flyNum) & (recordingData['Trial Number']==trialStr)]
        odor = currRow.iloc[0]['Odor']
        odor = odor.replace('_','\n')

        if 'ACV' in odor:
            acv_dist.append(x[-1])
        else:
            mo_dist.append(x[-1])            

        trialInd += 1

    os.chdir('../')

data = np.array([mo_dist, acv_dist])
fig, axs = plt.subplots(1,1)
axs.violinplot(np.transpose(data), showmeans=True)
axs.set_xticks([1,2], labels=['MO', 'ACV'])
axs.set_ylabel('Vertical Displacement')
axs.set_xlabel('odors')
plt.savefig('preference.png')
plt.show()
