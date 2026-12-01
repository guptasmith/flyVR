import numpy as np
from numpy import genfromtxt
import numpy
import os, glob

path = 'c:/Users/Comp_Neuro_Lab_14/Desktop/smith/flyVR/matrixStatic/Data/fly13/'
os.chdir(path)
dir_list = glob.glob('*.{}'.format('csv'))

for fileName in dir_list:

    data = genfromtxt(fileName, delimiter=',', skip_header=1)
    currTime = data[:,0]
    fl1 = data[:,8]
    fl2 = data[:,9]
    pattern='ruta'
    
    if pattern=='board':
        time_background = 0
        time_odor = 0    

        for index in range(data.shape[0]-1):
            time_lapsed = currTime[index+1] - currTime[index]
            if fl2[index]==0:
                time_background = time_background + time_lapsed
            else:
                time_odor = time_odor + time_lapsed

        preference_index = (time_odor - time_background) / (time_odor + time_background)
        print('File: ', fileName, 'Preference Index: ', preference_index)
    elif pattern == 'rotation':
        u, c = np.unique(fl1, return_counts=True)
        activity = (c[1] + c[2]) / (c[0] + c[1] + c[2])
        preference_index = (c[1] - c[2]) / (c[1] + c[2])
        print('File: ', fileName, 'Activity', activity, 'Preference Index: ', preference_index)

    elif pattern=='ruta':
        numpy.where
