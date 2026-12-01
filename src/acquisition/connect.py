import numpy as np
import socket, select, serial, signal, sys, os
from pyfirmata import ArduinoMega, Arduino, util, INPUT
from alicat import FlowController
from matrixClasses import MFCclass
from plot import save_video
import datetime, time
from multiprocessing import Process
from fictrac import *

def connect_arduino(params):
    device_port = params.arduino_port
    board = Arduino(device_port)
    return board

def motor_reset(board, matrix):
    triggerPin = 8
    board.digital[triggerPin].mode = INPUT

    it = util.Iterator(board)
    it.start()

    board.digital[triggerPin].enable_reporting()

    directionPin = 4
    jumpPin1 = 5
    jumpPin2 = 6
    updatePin = 7
    updateState = 0    

    board.digital[directionPin].write(0)
    board.digital[jumpPin1].write(0)
    board.digital[jumpPin2].write(0)
    board.digital[updatePin].write(updateState)
    time.sleep(1)
    
    triggerPinState = False

    while triggerPinState == False:
        digital_val = board.digital[triggerPin].read()
        # digital_val = int(input('Roatate? '))
        if not digital_val:
            triggerPinState = True
        else:
            triggerPinState = False
            updateState = not updateState
            board.digital[updatePin].write(updateState)
            time.sleep(1)
        print(triggerPinState)

    matrix.updateState = updateState


def motor_rotate(board, matrix):

    directionPin = 4
    jumpPin1 = 5
    jumpPin2 = 6
    updatePin = 7

    jump_dict = {1 : "00", 2 : "10", 3 : "01", 4 : "11"}

    currentValve = matrix.valveNumOld
    nextValve = matrix.valveNum

    if nextValve != currentValve:

        updateState = matrix.updateState
        if updateState==0:
            updateState = 1
        else:
            updateState = 0
        matrix.updateState = updateState
        
        jump = nextValve - currentValve
        if abs(jump) > 4:
            jump = -1*np.sign(jump)*(8 - abs(jump))
        if np.sign(jump) >= 0:
            direction = 1
        elif np.sign(jump) < 0:
            direction = 0
        command_string = f"{direction}{jump_dict[abs(jump)]}{updateState}" 
        print(f"V{currentValve} --> V{nextValve}, Jump = {jump}, Direction = {direction}, Update = {updateState}")
        board.digital[directionPin].write(int(command_string[0]))
        board.digital[jumpPin1].write(int(command_string[1]))
        board.digital[jumpPin2].write(int(command_string[2]))
        board.digital[updatePin].write(int(command_string[3]))
        time.sleep(0.01)        

def connect_mfc(params):
    mfc = MFCclass
    # MFC connection
    try:
        mfc.fl1 = FlowController(port=params.flow_controller1_port, \
                                          address=params.flow_controller1_address)
        print('Background MFC: ', mfc.fl1.get())
    except:
        mfc.fl1 = None
        print('Background MFC not found!')

    try:
        mfc.fl2 = FlowController(port=params.flow_controller2_port, \
                                          address=params.flow_controller2_address)
        time.sleep(1)        
        print('Odor MFC: ', mfc.fl2.get())
    except:
        mfc.fl2 = None        
        print('Odor MFC not found!')

    return mfc

def set_mfc(params, mfc, matrix):
    # MFC control
    if mfc.fl1 is not None:
        mfc.fl1.set_flow_rate(min(matrix.fl1,params.mfc1_maxFlow))
    if mfc.fl2 is not None:
        mfc.fl2.set_flow_rate(min(matrix.fl2,params.mfc2_maxFlow))

def set_valve(board, matrix):
    if matrix.valveNum != matrix.valveNumOld:
        write_state(board, matrix.valveNum, 1)
        write_state(board, matrix.valveNumOld, 0)

def set_valve_multi(board, matrix):
    write_state(board, matrix.valveNum, 1)
    write_state(board, matrix.valveNum - 1, 1)
    write_state(board, matrix.valveNum + 1, 1)

def set_valve_motor(board, matrix):
    motor_rotate(board, matrix)
        
def disconnect_trial(params, matrix, fictrac, board, mfc, fDataFile):
    try:
       fictrac.p.send_signal(signal.CTRL_C_EVENT)
       print('Fictrac stopping...')    
       time.sleep(10)
    except KeyboardInterrupt:
        pass
    time.sleep(10)

    # fictrac.p.kill()
    # time.sleep(10)

    fictrac_flush_socket(fictrac)    
    fictrac.sock.close()
    if not params.flag_dryrun:
        matrix.valveNumOld = matrix.valveNum
        matrix.valveNum = 1
        set_valve_motor(board, matrix)
        if mfc.fl1 is not None:
            mfc.fl1.set_flow_rate(0)
        if mfc.fl2 is not None:
            mfc.fl2.set_flow_rate(0)
        fDataFile.close()
        # P_vid = Process(target=save_video, args=(params,))
        # P_vid.start()
        save_video(params)
        matrix.saveImageFlag = False
        fictrac.resetErrorX = 0
        fictrac.resetErrorY = 0
        

def disconnect_matrix(params, matrix, fictrac, board, mfc):
    if not params.flag_dryrun:
        matrix.valveNumOld = matrix.valveNum
        matrix.valveNum = 1
        set_valve_motor(board, matrix)
        if mfc.fl1 is not None:
            mfc.fl1.set_flow_rate(0)
        if mfc.fl2 is not None:
            mfc.fl2.set_flow_rate(0)
    sys.exit(0)
