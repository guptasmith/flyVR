import numpy as np
from math import log, cos, sin, pi, floor, ceil, sqrt
from matrixClasses import *

# load flow and mesh data
def load_data(params):
    flowData = flowDataClass([1+params.maxEdge,],[1+params.maxEdge,], \
                             [1+params.maxEdge,1+params.maxEdge], \
                             [1+params.maxEdge,1+params.maxEdge])
    flowData.x = np.arange(0, 1+params.maxEdge, 1)
    flowData.y = np.arange(0, 1+params.maxEdge, 1)
    flowData.t_all = np.zeros([flowData.x.size, flowData.y.size])
    flowData.u_all = np.zeros([flowData.x.size, flowData.y.size, 2])
    for i in flowData.x:
        for j in flowData.y:
            originVecXcomp = i-np.median(flowData.x)
            originVecYcomp = j-np.median(flowData.y)
            originVec = np.array([originVecXcomp, originVecYcomp])
            originVecNorm = np.linalg.norm(originVec)
            if params.flowPattern == 'radial':
                flowData.t_all[i,j] = 1 - originVecNorm / 30
            elif params.flowPattern == 'radial_withVelocity':
                flowData.t_all[i,j] = 1 - originVecNorm / 50
                flowData.u_all[i,j,1] = (1 - originVecNorm / 50) * \
                                         originVecXcomp / originVecNorm
                flowData.u_all[i,j,2] = (1 - originVecNorm / 50) * \
                                         originVecYcomp / originVecNorm
            elif params.flowPattern == 'checkerboard':
                flowData.t_all[i,j] = (floor((i)/20) + ceil((j+1)/20)) % 2
            elif params.flowPattern == 'bands':
                flowData.t_all[i,j] = floor(j/10) % 2
                flowData.u_all[i,j,0] = 0
                flowData.u_all[i,j,1] = 0
            elif params.flowPattern == 'gradient':
                flowData.t_all[i,j] = i/100
            # elif params.flowPattern == 'plane':
                # flowData.t_all[i,j] = (i**2/50)/100
                # flowData.t_all[i,j] = ((i)**2/2000*9 + 5) / 50
                # flowData.t_all[i,j] = ((i)**2/2000*9 + 5) / 50                
    return flowData

def get_cellFlow(params, flowData, fictrac, matrix):

    timeInd = round(matrix.time*params.samplingFrequency) - 1

    x_int_old, y_int_old = matrix.x_int , matrix.y_int

    matrix.x_int = (fictrac.posx - fictrac.posx0) * params.ballDia / 2 \
                     + params.xOrigin + np.median(flowData.x) + matrix.resetX
    matrix.y_int = (fictrac.posy - fictrac.posy0) * params.ballDia / 2 \
                     + params.yOrigin + np.median(flowData.y) + matrix.resetY

    oldDist = np.linalg.norm([x_int_old, y_int_old])
    newDist = np.linalg.norm([matrix.x_int, matrix.y_int])
    if newDist <= 2 and oldDist >= 12:
        matrix.x_int = matrix.x_int + x_int_old
        matrix.resetX = matrix.resetX + x_int_old
        matrix.y_int = matrix.y_int + y_int_old
        matrix.resetY = matrix.resetY + y_int_old    

    blockNumber = np.array([floor((matrix.x_int+0.5)/(params.maxEdge+1)), floor((matrix.y_int+0.5)/(params.maxEdge+1))])

    # if blockNumber[0] > matrix.lastBlockNumber[0]:
        # params.xOrigin = params.xOrigin - 25
    # elif blockNumber[0] < matrix.lastBlockNumber[0]:
        # params.xOrigin = params.xOrigin + 25

    if blockNumber[1] > matrix.lastBlockNumber[1]:
        params.yOrigin = params.yOrigin - 100
    elif blockNumber[1] < matrix.lastBlockNumber[1]:
        params.yOrigin = params.yOrigin + 100


    if blockNumber[0] != matrix.lastBlockNumber[0]:
        raise Exception
    if matrix.plotFlag:
        if (blockNumber==matrix.lastBlockNumber).all():
            matrix.blockChanged = False
        else:
            matrix.blockChanged = True
            # matrix.lastBlockNumber = blockNumber

    matrix.x_plot, matrix.y_plot = (matrix.x_int + 0.5) % (params.maxEdge+1) - 0.5, \
                                 (matrix.y_int + 0.5) % (params.maxEdge+1) - 0.5

    # u_fly = fictrac.step_mag * fictrac.frameRate * (params.ballDia / 2 / 1000) \
            # * np.array([cos(fictrac.step_dir), sin(fictrac.step_dir)])
    matrix.t = flowData.t_all[round(matrix.x_plot), round(matrix.y_plot)]
    # u_cell = flowData.u_all[round(matrix.x_plot), round(matrix.y_plot),:]
    # u_rel = u_cell - u_fly
    # matrix.u_mag = np.linalg.norm(u_rel)

    # if matrix.u_mag >= 0.01:
        # matrix.u_angle = np.angle(u_rel[0]+u_rel[1]*1j)

    matrix.u_mag = sqrt( (matrix.x_int - x_int_old)**2 + (matrix.y_int - y_int_old)**2 ) * params.samplingFrequency
    matrix.u_angle = np.angle( (matrix.x_int - x_int_old) + (matrix.y_int - y_int_old)*1j )

    return matrix

def get_flowOutput(params, fictrac, matrix):

    if params.flowPattern == 'gradient':
        # matrix.fl1 = (1 - 0.5*matrix.t)*100
        matrix.fl1 = (1 - 0.5*matrix.t)*100        
        # matrix.fl1 = 100
        matrix.fl2 = matrix.t*50
        # if matrix.u_mag > 0.5:
        #     matrix.fl2 = matrix.t*50
        # else:
        #     matrix.fl2 = 0
        matrix.valveNumOld = matrix.valveNum        
        matrix.valveNum = 1 + round((2*pi - fictrac.heading) / (pi/4)) % 8        
        
    elif params.flowPattern =='velocity':
        # get flow rates
        matrix.fl1 = matrix.u_mag * pi * (params.nozzledia/1000/2)**2 * (1-matrix.t) * \
            (60 * 10**6)
        matrix.fl1 = round(matrix.fl1, 2)
        matrix.fl2 = matrix.u_mag * pi * (params.nozzledia/1000/2)**2 * matrix.t * (60 * 10**6)
        matrix.fl2 = round(matrix.fl2, 2)

        # get valve number
        matrix.theta = (matrix.u_angle - fictrac.heading + pi/2) % (2*pi)
        matrix.valveNumOld = matrix.valveNum
        matrix.valveNum = round(matrix.theta / (pi/4)) % 8


    elif params.flowPattern =='fixed':
        # fixed values
        matrix.fl1 = (1-matrix.t)*50
        matrix.fl2 = (matrix.t)*50

        # get valve number
        matrix.valveNumOld = matrix.valveNum
        # matrix.valveNum = round((fictrac.heading+pi/2) / (pi/4)) % 8
        matrix.valveNum = 1 + round((fictrac.heading) / (pi/4)) % 8
        # matrix.theta = (matrix.u_angle - fictrac.heading + pi/2) % (2*pi)
        # matrix.valveNumOld = matrix.valveNum
        # matrix.valveNum = round(matrix.theta / (pi/4)) % 8

    elif params.flowPattern =='rotation':
        matrix.fl1 = 0
        matrix.fl2 = 0
        matrix.valveNumOld = matrix.valveNum    
        matrix.valveNum = 2
        print(fictrac.deltaVec)
        if fictrac.deltaVec[1] > -0.01:
            if fictrac.deltaVec[2] < -0.01:
                matrix.fl1 = 100
                matrix.fl2 = 0
                matrix.valveNum = 1
                print('ODOR TIME')
            elif fictrac.deltaVec[2] > 0.01:
                matrix.fl1 = 90
                matrix.fl2 = 10
                matrix.valveNum = 3
                print('AIR TIME')
    elif params.flowPattern == 'ruta':
        t_on = 10
        t_off = 40
        t_gap = 20
        time_mod = matrix.time % (t_off+t_gap)
        if  t_on <= time_mod and time_mod <= t_off:
            matrix.fl1 = 0
            matrix.fl2 = 100
        else:
            matrix.fl1 = 100
            matrix.fl2 = 0

        # get valve number
        matrix.valveNumOld = matrix.valveNum
        matrix.valveNum = round((fictrac.heading+pi/2) / (pi/4)) % 8
        
    elif params.flowPattern == 'plane':

        matrix.fl2 = (matrix.x_plot)**2/2000*9 + 5
        # matrix.fl2 = 0
        matrix.fl1 = 50 - matrix.fl2

        # get valve number
        matrix.valveNumOld = matrix.valveNum
        matrix.valveNum = round((fictrac.heading+pi/2) / (pi/4)) % 8

        heading_f = matrix.valveNum in [1,2,3]
        heading_l = matrix.valveNum in [0,4]
        heading_b = matrix.valveNum in [5,6,7]

        u_f = -1.178 <= matrix.u_angle and matrix.u_angle <= 1.178
        u_l = (1.178 < matrix.u_angle and matrix.u_angle <  1.963) or \
              (-1.963 < matrix.u_angle and matrix.u_angle < 1.178)
        u_b = 1.963 <= matrix.u_angle or matrix.u_angle <= -1.963


        if matrix.u_mag >= 1:
            if (heading_f and u_f) or (heading_b and u_f):
                matrix.prefPos = matrix.prefPos + 1
            elif (heading_b and u_b) or (heading_f and u_b):
                matrix.prefNeg = matrix.prefNeg + 1
            else:
                matrix.prefZero = matrix.prefZero + 1
        else:
            matrix.prefZero = matrix.prefZero + 1

        if matrix.prefPos!=0 or matrix.prefNeg!=0:
            matrix.pref = (matrix.prefPos - matrix.prefNeg) / (matrix.prefPos + matrix.prefNeg)
