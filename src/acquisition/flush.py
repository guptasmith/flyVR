from matrixClasses import *
from connect import *
from fictrac import *
from flow import *
from write_output import *
from set_params import set_params
from scheduler import *
from plot import *
import time, asyncio

if __name__ == '__main__':

    # set parameters
    params = set_params()

    # initialize variables
    matrix = matrixClass
    mfc = MFCclass
    board = ''

    matrix.fl1 = 100
    matrix.fl2 = 0

    # arduino, MFC connections, and valve
    mfc = connect_mfc(params)
    set_mfc(params, mfc, matrix)    
    board = connect_arduino(params)
    motor_reset(board, matrix)

    while True:
        for valveNum in range(1,9):
            matrix.valveNum = valveNum
            # set_mfc(params, mfc, matrix)
            set_valve_motor(board, matrix)
            matrix.valveNumOld = valveNum
            time.sleep(1)


