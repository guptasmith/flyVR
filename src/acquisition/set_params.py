from matrixClasses import paramsClass
import random

# sets parameters for the matrix
def set_params():
    params = paramsClass
    params.flow_controller1_port = 'COM31'
    params.flow_controller1_address = 'B'
    params.flow_controller2_port = 'COM29'
    params.flow_controller2_address = 'A'
    params.arduino_port = 'COM30'
    params.ballDia = 6.35    # 6.35
    params.nozzleDia = 1.5
    params.mfc1_maxFlow = 100
    params.mfc2_maxFlow = 50
    params.simulationDuration = 120    # in seconds
    params.samplingFrequency = 5   # in Hz    
    params.plottingFrequency = 5      # in Hz
    params.configFile = 'configStream.txt'
    params.xOrigin = 0
    params.yOrigin = 0
    params.flag_dryrun = False
    params.flag_plotOutput = True
    params.flowPattern = 'gradient'
    params.maxEdge = 99        # max edge length of the arena, in mm

    return params
