import datetime, time
import os
from math import pi
import re, glob

def set_flyDir(params):
    dataPath = os.path.join(os.getcwd(), '..', 'Data')
    dir_list = list(filter(os.path.isdir, [os.path.join(dataPath, f) for f in os.listdir(dataPath)]))
    dir_list = [os.path.basename(p) for p in dir_list]
    dir_list.sort(key=lambda f: int(re.sub('\D', '', f)))
    if params.newFly == 'y':
        params.flyStr = 'fly' + str(int(dir_list[-1][3:]) + 1)
        params.flyDir = os.path.join(dataPath,params.flyStr)
        os.mkdir(params.flyDir)
    else:
        params.flyStr =  'fly' + dir_list[-1][3:]
        params.flyDir = os.path.join(dataPath,params.flyStr)
    
    
def write_header(params):
    dataPath = os.path.join(os.getcwd(), '..', 'Data')

    if params.newFly == 'y':
        params.trialStr = 'trial1'
    else:
        currDir = os.getcwd()        
        os.chdir(params.flyDir)
        trial_list = glob.glob('./*.csv')
        os.chdir(currDir)
        trial_list.sort(key=lambda f: int(re.sub('\D', '', f)))
        if not trial_list:
            params.trialStr = 'trial1'
        else:
            params.trialStr = 'trial' + str( int( trial_list[-1][7:-4] ) + 1 )

    recordingSheet = os.path.join(dataPath, 'recordings.csv')
    fRecFile = open(recordingSheet, 'a')
    ts = datetime.datetime.now()
    timeStamp = '%d%02d%02d_%02d%02d%02d'  %(ts.year, ts.month, ts.day,\
                                                  ts.hour, ts.minute, ts.second)
    recStr = '%s,%s,%s,%d,%d,%d,%s,%s\n' %(params.flyStr, params.trialStr, timeStamp,\
                                         params.ballDia, \
                                         params.simulationDuration,\
                                         params.samplingFrequency, \
                                         params.flowPattern, params.odor)
    fRecFile.write(recStr)
    fRecFile.close()
    headerStr = 'currTime,loopTime,frameNum,x,y,u_mag,t_point,valveNum,fl1,fl2,'\
                'heading,u_angle,theta,prefPos,prefNeg,prefZero,pref\n'
    print(headerStr)
    outputFileName = os.path.join(params.flyDir,params.trialStr+'.csv')
    fDataFile = open(outputFileName, 'w')
    fDataFile.write(headerStr)

    return fDataFile

def write_values(params, fDataFile, fictrac, matrix):
    matrix.time_loop_end = time.time()
    loopTime = (matrix.time_loop_end - matrix.time_loop_start) * 1000

    dispString = 'currTime:%.3f | loopTime:%f| |frameNum:%d | x:%.3f | y:%.3f | u_mag:%.2f | t_point:%.3f | valveNum:%d | fl1:%.2f | fl2:%.2f | heading:%d | u_angle:%d | theta:%d | prefPos:%d | prefNeg:%d | prefZero:%d| pref:%f' \
            %(matrix.time, loopTime, fictrac.cnt, matrix.x_int, matrix.y_int, matrix.u_mag, \
              matrix.t, matrix.valveNum, matrix.fl1, matrix.fl2, fictrac.heading * 180/pi, \
              matrix.u_angle * 180/pi, matrix.theta * 180/pi, matrix.prefPos,matrix.prefNeg,matrix.prefZero,matrix.pref)
    print(dispString)

    if not params.flag_dryrun:
        csvString = '%.3f,%f,%d,%.3f,%.3f,%.2f,%.3f,%d,%.2f,%.2f,%d,%d,%d,%d,%d,%d,%f\n' \
                %(matrix.time, loopTime, fictrac.cnt, matrix.x_int, matrix.y_int, \
                  matrix.u_mag, matrix.t, matrix.valveNum, matrix.fl1, \
                  matrix.fl2, fictrac.heading * 180/pi, matrix.u_angle * 180/pi, \
                  matrix.theta * 180/pi,matrix.prefPos,matrix.prefNeg,matrix.prefZero,matrix.pref)
        fDataFile.write(csvString)


def write_header_bg(params):
    dataPath = os.path.join(os.getcwd(), '..', 'Data')

    if params.newFly == 'y':
        params.trialStr = 'trial1'
    else:
        currDir = os.getcwd()        
        os.chdir(params.flyDir)
        trial_list = glob.glob('./*.csv')
        os.chdir(currDir)
        trial_list.sort(key=lambda f: int(re.sub('\D', '', f)))
        if not trial_list:
            params.trialStr = 'trial1'
        else:
            params.trialStr = 'trial' + str( int( trial_list[-1][7:-4] ) + 1 )

    recordingSheet = os.path.join(dataPath, 'recordings.csv')
    fRecFile = open(recordingSheet, 'a')
    ts = datetime.datetime.now()
    timeStamp = '%d%02d%02d_%02d%02d%02d'  %(ts.year, ts.month, ts.day,\
                                                  ts.hour, ts.minute, ts.second)
    recStr = '%s,%s,%s,%d,%d,%d,%s,%s\n' %(params.flyStr, params.trialStr, timeStamp,\
                                         params.ballDia, \
                                         params.simulationDuration,\
                                         params.samplingFrequency, \
                                         params.flowPattern, params.odor)
    fRecFile.write(recStr)
    fRecFile.close()
    headerStr = 'currTime,loopTime,frameNum,x,y,u_mag,t_point,valveNum,fl1,fl2,'\
                'heading,u_angle,theta,prefPos,prefNeg,prefZero,pref\n'
    print(headerStr)
    outputFileName = os.path.join(params.flyDir,params.trialStr+'.csv')
    fDataFile = open(outputFileName, 'w')
    fDataFile.write(headerStr)

    return fDataFile
