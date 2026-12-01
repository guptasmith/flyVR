#!/usr/bin/env python3
import os
import numpy as np
from fluidfoam import *

case = 'straightPulse'
foamPath = '/home/smith/run/flowBoxScalarPimple'
simulationDuration = 600    # in seconds
samplingFrequency = 10       # in Hz

timeSamples = simulationDuration * samplingFrequency
samplePeriod = 1/samplingFrequency
x, y, z = readmesh(foamPath)
if case=='straightPulse':
    # scaling down to 10cmx10cm
    x, y, z = x/10, y/10, z/10
    xStart = min(x)
    xEnd = max(x)
    pulseDuration = 10    # in seconds
    pulseGap = 40      # in seconds
    speed = 0.1    # pulse speed in m/s
    conc = 0.1     # fraction of odorant [0-1]

u_all = np.zeros([timeSamples, 3, np.size(x)])
t_all = np.zeros([timeSamples, np.size(x)])
    
pulseStart = np.array([])
pulseEnd = np.array([])
for timeInd in range(0,timeSamples+1):
    currTime = samplePeriod * round(timeInd)
    currTimeStr = str(currTime)
    currTimeStr = currTimeStr.replace('.0', '')
    timeDir = foamPath + '/' + currTimeStr
    if case=='OpenFoam':
        u_all[timeInd-1,:,:] = readfield(timeDir + '/U')
        t_all[timeInd-1,:] = readfield(timeDir + '/T')
    elif case=='straightPulse':
        # travelTime = min(pulseDuration, currTime%pulseGap)
        # travelTime = currTime

        if np.size(pulseStart)!=0:
            pulseStart = pulseStart + samplePeriod*speed
            pulseEnd = pulseEnd + samplePeriod*speed            

            if pulseEnd[-1] >= xEnd:
                np.delete(pulseStart, -1)
                np.delete(pulseEnd, -1)

        if currTime%pulseGap==0:
            pulseStart = np.append(pulseStart, xStart)
            pulseEnd = np.append(pulseEnd, xStart-pulseDuration*speed)

        # pulseStart = max(xStart, xStart+(travelTime-pulseDuration)*speed)
        # pulseEnd = min(xEnd, xStart+travelTime*speed)
        for cellInd in range(0, np.size(x)):
            is_x_in = np.logical_and(pulseEnd <= x[cellInd], x[cellInd] <= pulseStart)
            is_x_in = is_x_in.any()
            is_y_in = abs(y[cellInd]) <= 0.005
            if is_x_in and is_y_in:
                # u_all[timeInd-1, 0, cellInd] = (1.1 - 200*abs(y[cellInd])) * speed
                # t_all[timeInd-1, cellInd] = (1.1 - 200*abs(y[cellInd])) * conc
                u_all[timeInd-1, 0, cellInd] = speed
                t_all[timeInd-1, cellInd] = conc
                # print(u_all[timeInd-1, 0, cellInd], t_all[timeInd-1, cellInd])

u_all_mat = np.zeros([timeSamples, 3, 100, 110])
t_all_mat = np.zeros([timeSamples, 100, 110])

for i in range(np.size(x)):
    xind = round(49.5 - y[i]*1000)
    yind = round(x[i]*1000 + 59.5)
    u_all_mat[:, :, xind, yind] = u_all[:, :, i]
    t_all_mat[:, xind, yind] = t_all[:, i]
u_all_mat_norm = np.linalg.norm(u_all_mat[:, 0:2, :, :],axis=1)    

case = os.path.join('Data', 'flow', case)
np.savez(case, x=x, y=y, z=z, u_all=u_all, t_all=t_all, u_all_mat=u_all_mat, \
         t_all_mat=t_all_mat, u_all_mat_norm=u_all_mat_norm)
