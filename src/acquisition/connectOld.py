import numpy as np
import socket, select, serial, signal, sys, asyncio
from pyfirmata import ArduinoMega, Arduino, util, INPUT
from alicat import FlowController
from matrixClasses import MFCclass
from plot import save_video
import datetime, time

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
    
    triggerPinState = False

    while triggerPinState == False:
        digital_val = board.digital[triggerPin].read()
        # digital_val = True
        if digital_val == False:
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


async def get_fl1(params):
    async with FlowController(address=params.flow_controller1_port, \
                              unit=params.flow_controller1_address) as \
    flow_controller1:
        print(await flow_controller1.get())
        return flow_controller1

async def get_fl2(params):
    async with FlowController(address=params.flow_controller2_port, \
                              unit=params.flow_controller2_address) as \
    flow_controller2:
        print(await flow_controller2.get())
        return flow_controller2
        

def connect_mfc(params):
    mfc = MFCclass
    # MFC connection

    try:
        mfc.fl1 = asyncio.run(get_fl1(params))
        print('Background MFC found!')
    except:
        mfc.fl1 = None
        print('Background MFC not found!')

    try:
        mfc.fl2 = asyncio.run(get_fl2(params))                
        print('Odor MFC found!')
    except:
        mfc.fl2 = None        
        print('Odor MFC not found!')

    return mfc

async def set_mfc(params, mfc, matrix):
    # MFC control
    if mfc.fl1 is not None:
        await mfc.fl1.set_flow_rate(min(matrix.fl1,params.mfc1_maxFlow))
    if mfc.fl2 is not None:
        await mfc.fl2.set_flow_rate(min(matrix.fl2,params.mfc2_maxFlow))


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
        
def disconnect(params, matrix, fictrac, board, mfc, fDataFile):
    try:
        fictrac.p.send_signal(signal.CTRL_C_EVENT)
        time.sleep(10)
    except KeyboardInterrupt:
        pass
    # fictrac.p.kill()
    fictrac.sock.close()
    if not params.flag_dryrun:
        matrix.valveNumOld = matrix.valveNum
        matrix.valveNum = 1
        set_valve_motor(board, matrix)
        fDataFile.close()
        matrix.fl1 = 0
        matrix.fl2 = 0
        asyncio.run(set_mfc(params, mfc, matrix))        
        save_video(params)

    sys.exit(0)
