import time
import numpy as np
from pyfirmata import Arduino,util,INPUT



arduino_port = "COM18"
triggerPin = 8

board = Arduino(arduino_port)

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

jump_dict = {1 : "00", 2 : "10", 3 : "01", 4 : "11"}
valve_array = [1, 2, 3, 4, 5, 6, 7, 8]

currentValve = 1
count = 0
triggerPinState = False

while triggerPinState == False:
    digital_val = board.digital[triggerPin].read()
    if digital_val == False:
        triggerPinState = True
    else:
        triggerPinState = False

while(triggerPinState):
    if count%2 == 0:
        updateState += 1
    else:
        updateState -= 1
    # nextValve = np.random.choice(valve_array)
    nextValve = int(input("Enter valve number: "))
    # nextValve = valve_array[count % len(valve_array)]
    if nextValve != currentValve:
        jump = nextValve - currentValve
        if abs(jump) > 4:
            jump = -1*np.sign(jump)*(8 - abs(jump))
        if np.sign(jump) > 0:
            direction = 1
        elif np.sign(jump) < 0:
            direction = 0
        command_string = f"{direction}{jump_dict[abs(jump)]}{updateState}" 
        print(f"V{currentValve} --> V{nextValve}, Jump = {jump}, Direction = {direction}, Update = {updateState}")
        board.digital[directionPin].write(int(command_string[0]))
        board.digital[jumpPin1].write(int(command_string[1]))
        board.digital[jumpPin2].write(int(command_string[2]))
        board.digital[updatePin].write(int(command_string[3]))

    currentValve = nextValve
    count += 1
    time.sleep(0.01)
