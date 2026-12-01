from matrixClasses import *
from connect import *
from fictrac import *
from flow import *
from write_output import *
from set_params import set_params
from scheduler import *
from plot import *
import select, sys, socket, msvcrt, os, signal
from importlib import reload
import threading


if __name__ == '__main__':

    # set parameters
    params = set_params()

    # initialize variables
    matrix = matrixClass()
    mfc = MFCclass
    board = ''
    fDataFile = -1

    matrix.lastBlockNumber = np.array([0,0])
    matrix.u_mag_max_array = np.zeros(5*params.samplingFrequency)
    matrix.xOrigin = params.xOrigin
    matrix.yOrigin = params.yOrigin
    
    # arduino, MFC connections, and valve
    if not params.flag_dryrun:
        mfc = connect_mfc(params)
        board = connect_arduino(params)
        set_mfc_thread = threading.Thread(target=set_mfc, \
                                          name="set_mfc_thread", \
                                          args=[params, mfc, matrix])
        set_mfc_thread.start()
        # set_mfc(params, mfc, matrix) 
        motor_reset(board, matrix)
 
    # assign flow function
    trial_flowPattern = params.flowPattern
    params.flowPattern = 'no_odor'
    (flow_func, flowData) = assign_flow_func(params)    

    # data output file
    if not params.flag_dryrun:
        params.newFly = input('New fly? [y/n] ') or 'n'
        params.odor = input('Odor : ') or 'Air'
    set_flyDir(params)

    # start fictrac in background
    fictrac = start_fictrac(params)
    time.sleep(1)
    
    # initialize plot
    pl = NBPlot(params, flowData, matrix)

    scheduler_init(matrix)    

    params.start_trial = 'n'
    num_trials = 0
    initial_run = True
    
    try:
        while params.start_trial!='x':

            # s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)    
            # read_sockets = select.select([s], [], [], 0.1)[0]
            # if msvcrt.kbhit(): read_sockets.append(sys.stdin)    
            # if read_sockets:
            #     params.start_trial = sys.stdin.readline().rstrip('\n')

            # get tracking data from fictrac
            getData_fictrac(params, fictrac, matrix)

            # update position and velocity
            update_position_velocity(params, flowData, fictrac, matrix)

            # get fl1, fl2, valvenum
            flow_func(params, fictrac, matrix)

            # set flow rates and valve
            if not params.flag_dryrun:
                if not set_mfc_thread.is_alive():
                    set_mfc_thread = threading.Thread(target=set_mfc, \
                                          name="set_mfc_thread", \
                                          args=[params, mfc, matrix])
                    set_mfc_thread.start()
                # set_mfc(params, mfc, matrix)                        
                set_valve_motor(board, matrix)

            # update the plot
            if matrix.plotFlag:
                pl.plot(params, fictrac, matrix)

            #max velocity
            print('Max velocity: ', matrix.u_mag_max)
            # wait till the next sampling period
            scheduler_wait(params, fictrac, matrix)                

            if (initial_run and matrix.time > 180) or \
               (not initial_run and  matrix.time > 60):
                params.start_trial = 'y'

            if params.start_trial=='y':
                pl.plot(params, fictrac, matrix, finished=True)
                time.sleep(1)                

                if not params.flag_dryrun:
                    matrix.fl1 = 0
                    matrix.fl2 = 0
                    if not set_mfc_thread.is_alive():
                        set_mfc_thread = threading.Thread( \
                                        target=set_mfc,\
                                        name="set_mfc_thread", \
                                        args=[params, mfc, matrix])
                        set_mfc_thread.start()
                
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
                
                num_trials += 1
                initial_run = False

                if not params.flag_dryrun:
                    matrix.valveNumOld = matrix.valveNum
                    matrix.valveNum = 1
                    set_valve_motor(board, matrix)

                # start fictrac in background
                fictrac = start_fictrac(params)
                time.sleep(1)                
                fictrac.resetErrorX = 0
                fictrac.resetErrorY = 0                
                    
                updateState = matrix.updateState
                matrix = matrixClass()
                matrix.updateState = updateState
                matrix.lastBlockNumber = np.array([0,0])
                matrix.u_mag_max_array = np.zeros(5*params.samplingFrequency)
                matrix.xOrigin = params.xOrigin
                matrix.yOrigin = params.yOrigin                
                matrix.saveImageFlag = True

                if not params.flag_dryrun:
                    if not set_mfc_thread.is_alive():                    
                        set_mfc_thread = threading.Thread(target=set_mfc, \
                                          name="set_mfc_thread", \
                                          args=[params, mfc, matrix])
                        set_mfc_thread.start()
                    # set_mfc(params, mfc, matrix)        

                params.flowPattern = trial_flowPattern
                (flow_func, flowData) = assign_flow_func(params)

                if not params.flag_dryrun:
                    fDataFile = write_header(params)
                    params.newFly = 'n'

                # initialize plot and start timer
                pl = NBPlot(params, flowData, matrix)
                fictrac_flush_socket(fictrac)
                scheduler_init(matrix)

                try:
                    while matrix.time <= params.simulationDuration:
                        # get tracking data from fictrac
                        getData_fictrac(params, fictrac, matrix)
                        
                        # update position and velocity
                        update_position_velocity(params, flowData, fictrac, matrix)
                        
                        # get fl1, fl2, valvenum
                        flow_func(params, fictrac, matrix)
                        
                        # set flow rates and valve
                        if not params.flag_dryrun:
                            if not set_mfc_thread.is_alive():
                                set_mfc_thread = threading.Thread( \
                                                target=set_mfc,\
                                                name="set_mfc_thread", \
                                                args=[params, mfc, matrix])
                                set_mfc_thread.start()
                            # set_mfc(params, mfc, matrix)
                            set_valve_motor(board, matrix)
                            
                        # update the plot
                        if matrix.plotFlag:
                            pl.plot(params, fictrac, matrix)
                            
                        # write output to csv file
                        write_values(params, fDataFile, fictrac, matrix)

                        print('Max velocity: ', matrix.u_mag_max)
                        
                        # wait till the next sampling period
                        scheduler_wait(params, fictrac, matrix)
                    raise Exception

                except Exception as e:
                # except:
                    print('Hakuna Matata 1 ', e)
                    pl.plot(params, fictrac, matrix, finished=True)
                    time.sleep(1)                    
                    disconnect_trial(params, matrix, fictrac, board, mfc, fDataFile)

                    if num_trials >= 5:
                        params.start_trial = 'x'
                    else:
                        params.start_trial = 'n'
                        updateState = matrix.updateState
                        matrix = matrixClass()
                        matrix.updateState = updateState
                        matrix.lastBlockNumber = np.array([0,0])
                        matrix.xOrigin = params.xOrigin
                        matrix.yOrigin = params.yOrigin                
                        params.flowPattern = 'no_odor'
                        (flow_func, flowData) = assign_flow_func(params)    
                        # start fictrac in background
                        fictrac = start_fictrac(params)
                        time.sleep(1)

                        # initialize plot
                        pl = NBPlot(params, flowData, matrix)
                        scheduler_init(matrix)                    


        raise Exception

    except Exception as e:
    # except:
        print('Hakuna Matata 2 ', e)
        pl.plot(params, fictrac, matrix, finished=True)
        time.sleep(1)        
        disconnect_matrix(params, matrix, fictrac, board, mfc)

