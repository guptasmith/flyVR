import time, select
from math import floor, log10, pi
from matrixClasses import matrixClass
from fictrac import check_speed

def scheduler_init(matrix):
    matrix.absTime = time.time()
    matrix.time_loop_start = time.time()    

def scheduler_wait(params, fictrac, matrix):
    # control frequency of algorithm
    waitTime = round(1+matrix.time*params.samplingFrequency) / \
               params.samplingFrequency
    while time.time() - matrix.absTime < waitTime:
        ready = select.select([fictrac.sock], [], [], 0)
        if ready[0]:
            new_data = fictrac.sock.recv(1024)

            # check_speed(params, fictrac, toks)

        else:
            pass

    matrix.oldTime = matrix.time
    matrix.time = time.time() - matrix.absTime
    matrix.time_loop_start = time.time()

    roundingNumber = -floor(log10(1/params.plottingFrequency))
    if round(matrix.time - matrix.plotTime - \
             1/params.plottingFrequency, \
             roundingNumber) >= 0:
        matrix.plotTime = matrix.time
        matrix.plotFlag = True
    else:
        matrix.plotFlag = False
