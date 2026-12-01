import random
import numpy as np
from math import log, cos, sin, pi, floor, ceil, sqrt
from matrixClasses import *

def assign_flow_func(params):

    flowData = flowDataClass([1+params.maxEdge,],[1+params.maxEdge,], \
                             [1+params.maxEdge,1+params.maxEdge], \
                             [1+params.maxEdge,1+params.maxEdge])
    flowData.x = np.arange(0, 1+params.maxEdge, 1)
    flowData.y = np.arange(0, 1+params.maxEdge, 1)
    flowData.t_all = np.zeros([flowData.x.size, flowData.y.size])
    flowData.u_all = np.zeros([flowData.x.size, flowData.y.size, 2])
    params.initial_heading = random.choice(["left", "right"])    

    def radial(params, fictrac, matrix):
        dist = np.linalg.norm([matrix.x_plot - np.median(flowData.x),\
                               matrix.y_plot - np.median(flowData.y)])
        if dist >= (matrix.maxEdge + 1) / sqrt(2*pi):
            matrix.fl1 = 25
            matrix.fl2 = 0
        else:
            matrix.fl1 = 0
            matrix.fl2 = 25

        
        return
        
    def radial_withVelocity(params):
        return

    def checkerboard(params, fictrac, matrix):
        return
    
    def band(params, fictrac, matrix):
        return
    
    def pulses(params, fictrac, matrix):
        return
    
    def rotation(params, fictrac, matrix):
        return
    
    def plane(params, fictrac, matrix):
        return
    
    def gradient(params, fictrac, matrix):
        t = matrix.x_plot / 100
        matrix.fl1 = (1 - 0.5*t)*100
        matrix.fl2 = t*50
        matrix.valveNumOld = matrix.valveNum
        matrix.valveNum = 1 + round((2*pi - fictrac.heading) / (pi/4)) % 8
        return matrix

    def gradientY(params, fictrac, matrix):
        if params.odor_side=='right':
            t = matrix.y_plot / 100
        else:
            t = 1 - matrix.y_plot / 100
        matrix.fl1 = (1 - 0.5*t)*100
        matrix.fl2 = t*50
        matrix.valveNumOld = matrix.valveNum
        matrix.valveNum = 1 + round((pi/2 - fictrac.heading) / (pi/4)) % 8
        return matrix

    def no_odor(params, fictrac, matrix):
        matrix.fl1 = 100
        matrix.fl2 = 0
        matrix.valveNumOld = matrix.valveNum
        matrix.valveNum = 1 + round((2*pi - fictrac.heading) / (pi/4)) % 8
        # matrix.valveNum = 1 + round((pi/2 - fictrac.heading) / (pi/4)) % 8       
        return matrix

    match params.flowPattern:
        case 'radial':
            for i in flowData.x.size:
                for j in flowData.y.size:
                    dist = np.linalg.norm([i - np.median(flowData.x),\
                                           j - np.median(flowData.y)])
                    if dist >= (matrix.maxEdge + 1) / sqrt(2*pi):
                        t_all[i,j] = 0
                    else:
                        t_all[i,j] = 1

                    

            return radial
        case 'radial_withVelocity':
            return radial_withVelocity
        case 'checkerboard':
            return checkerboard
        case 'band':
            return band
        case 'pulses':
            return pulses
        case 'rotation':
            return rotation
        case 'plane':
            return plane
        case 'gradient':
            flowData.t_all = np.fromfunction(lambda i, j: i/100, \
                                         np.shape(flowData.t_all))
            return (gradient, flowData)
        case 'gradientY':
            params.odor_side = random.choice(['left', 'right'])
            if params.odor_side == 'right':
                flowData.t_all = np.fromfunction(lambda i, j: j/100, \
                                                 np.shape(flowData.t_all))
            else:
                flowData.t_all = np.fromfunction(lambda i, j: 1-j/100, \
                                                 np.shape(flowData.t_all))
            return (gradientY, flowData)
        case 'no_odor':
            return (no_odor, flowData)


def update_position_velocity(params, flowData, fictrac, matrix):

    timeInd = round(matrix.time*params.samplingFrequency) - 1

    x_int_old, y_int_old = matrix.x_int , matrix.y_int

    matrix.x_int = (fictrac.posx - fictrac.posx0 + fictrac.resetErrorX) * \
                     params.ballDia / 2 + matrix.xOrigin + np.median(flowData.x)
    matrix.y_int = (fictrac.posy - fictrac.posy0 + fictrac.resetErrorY) * \
                     params.ballDia / 2 + matrix.yOrigin + np.median(flowData.y)

    # matrix.x_int = (fictrac.posx - fictrac.posx0) * params.ballDia / 2 + \
                     # matrix.xOrigin + np.median(flowData.x)
    # matrix.y_int = (fictrac.posy - fictrac.posy0) * params.ballDia / 2 + \
                     # matrix.yOrigin + np.median(flowData.y)
    
    blockNumber = np.array([floor((matrix.x_int+0.5)/(params.maxEdge+1)), floor((matrix.y_int+0.5)/(params.maxEdge+1))])

    if blockNumber[1] > matrix.lastBlockNumber[1]:
        matrix.yOrigin = matrix.yOrigin - 100
    elif blockNumber[1] < matrix.lastBlockNumber[1]:
        matrix.yOrigin = matrix.yOrigin + 100


    if blockNumber[0] != matrix.lastBlockNumber[0] and params.start_trial=='y':
        raise Exception
    else:
        if blockNumber[0] > matrix.lastBlockNumber[0]:
            matrix.xOrigin = matrix.xOrigin - 100
        elif blockNumber[0] < matrix.lastBlockNumber[0]:
            matrix.xOrigin = matrix.xOrigin + 100

    # if blockNumber[0] > matrix.lastBlockNumber[0]:
    #     matrix.xOrigin = matrix.xOrigin - 100
    # elif blockNumber[0] < matrix.lastBlockNumber[0]:
    #     matrix.xOrigin = matrix.xOrigin + 100


    # if blockNumber[1] != matrix.lastBlockNumber[1] and params.start_trial=='y':
    #     raise Exception
    # else:
    #     if blockNumber[1] > matrix.lastBlockNumber[1]:
    #         matrix.yOrigin = matrix.yOrigin - 100
    #     elif blockNumber[1] < matrix.lastBlockNumber[1]:
    #         matrix.yOrigin = matrix.yOrigin + 100

            
    if matrix.plotFlag:
        if (blockNumber==matrix.lastBlockNumber).all():
            matrix.blockChanged = False
        else:
            matrix.blockChanged = True

    matrix.x_plot, matrix.y_plot = (matrix.x_int + 0.5) % (params.maxEdge+1) - 0.5, \
                                 (matrix.y_int + 0.5) % (params.maxEdge+1) - 0.5

    matrix.u_mag = sqrt( (matrix.x_int - x_int_old)**2 + (matrix.y_int - y_int_old)**2 ) * params.samplingFrequency
    matrix.u_mag_max_array[:-1] = matrix.u_mag_max_array[1:]
    matrix.u_mag_max_array[-1] = matrix.u_mag
    matrix.u_mag_max = max(matrix.u_mag_max, np.average(matrix.u_mag_max_array)*params.samplingFrequency)
    matrix.u_angle = np.angle( (matrix.x_int - x_int_old) + (matrix.y_int - y_int_old)*1j )

    return matrix

