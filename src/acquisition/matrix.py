from matrixClasses import *
from connect import *
from fictrac import *
from flow import *
from write_output import *
from set_params import set_params
from scheduler import *
from plot import *
import time

if __name__ == '__main__':

    # set parameters
    params = set_params()

    # initialize variables
    matrix = matrixClass
    mfc = MFCclass
    board = ''

    matrix.lastBlockNumber = np.array([0,0])
    
    # arduino, MFC connections, and valve
    if not params.flag_dryrun:
        mfc = connect_mfc(params)
        board = connect_arduino(params)
        # asyncio.run(set_mfc(params, mfc, matrix))
        set_mfc(params, mfc, matrix)        
        motor_reset(board, matrix)
        set_valve_motor(board, matrix)

    # assign flow function
    (flow_func, flowData) = assign_flow_func(params)

    # data output file
    if not params.flag_dryrun:
        params.newFly = input('New fly? [y/n] ') or 'n'
        params.odor = input('Odor : ') or 'Air'
        fDataFile = write_header(params)
    else:
        fDataFile = -1

    # initialize plot
    pl = NBPlot(params, flowData, matrix)

    # start fictrac in background
    fictrac = start_fictrac(params)

    # initialize fictrac and time of the experiment
    getData_fictrac(fictrac, matrix)    
    scheduler_init(matrix)

    # skip = False
    valveNum = 1
    valveSwitch = False
    try:
        while matrix.time <= params.simulationDuration:

            # get tracking data from fictrac
            getData_fictrac(fictrac, matrix)

            # update position and velocity
            update_position_velocity(params, flowData, fictrac, matrix)            

            # get fl1, fl2, valvenum
            flow_func(params, fictrac, matrix)

            # set flow rates and valve
            if not params.flag_dryrun:
                # asyncio.run(set_mfc(params, mfc, matrix))
                set_mfc(params, mfc, matrix)
                set_valve_motor(board, matrix)

            # update the plot
            if matrix.plotFlag:
                pl.plot(params, fictrac, matrix)
            # write output to csv file
            write_values(params, fDataFile, fictrac, matrix)

            # wait till the next sampling period
            scheduler_wait(params, fictrac, matrix)
            
        raise Exception

    # except Exception as e:
    except:
        # print('Hakuna Matata ', e)
        pl.plot(params, fictrac, matrix, finished=True)
        # time.sleep(1)
        disconnect(params, matrix, fictrac, board, mfc, fDataFile)

