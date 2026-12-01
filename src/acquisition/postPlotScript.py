from flow import *
from plot import *
from matrixClasses import *
from set_params import set_params
from scheduler import *
import pandas as pd


def getDataPost(fileName, matrix):
    fictrac = fictracClass
    outputTable = pd.read_csv(fileName, sep=" ")
    ind = round(matrix.time*params.samplingFrequency)
    fictrac.posy = outputTable.iat[ind, outputTable.columns.get_loc('x')]/10
    fictrac.posx = outputTable.iat[ind, outputTable.columns.get_loc('y')]/10
    fictrac.heading = outputTable.iat[ind, outputTable.columns.get_loc('heading')]
    if matrix.time==0:
        fictrac.posx0 = fictrac.posx
        fictrac.posy0 = fictrac.posy
    matrix.x_int = (fictrac.posx - fictrac.posx0) * params.ballDia / 2 / 1000 \
                    + matrix.xOrigin;
    matrix.y_int = (fictrac.posy - fictrac.posy0) * params.ballDia / 2 / 1000 \
                    + params.yOrigin;
    matrix.u_angle = outputTable.iat[ind, outputTable.columns.get_loc('u_angle')]
    matrix.theta = outputTable.iat[ind, outputTable.columns.get_loc('theta')]

    return fictrac


if __name__=="__main__":
    filePath = '/home/smith/matrix/Data/output/'
    # fileNameList = ['scheduler_2021920_2021920.csv']
    # fileNameList = [ 'scheduler_2021920_194455.csv', 'scheduler_2021920_194940.csv', 'scheduler_2021920_195427.csv', 'scheduler_2021920_195858.csv', 'scheduler_2021920_20153.csv', 'scheduler_2021920_202322.csv', 'scheduler_2021920_202910.csv', 'scheduler_2021920_203547.csv', 'scheduler_2021920_20409.csv', 'scheduler_2021920_204441.csv', 'scheduler_2021920_204629.csv']
    fileNameList = ['scheduler_2021920_182359.csv', 'scheduler_2021920_183433.csv', 'scheduler_2021920_191920.csv', 'scheduler_2021920_191950.csv', 'scheduler_2021920_192045.csv', 'scheduler_2021920_192650.csv', 'scheduler_2021920_192955.csv', 'scheduler_2021920_19307.csv ', 'scheduler_2021920_193346.csv', 'scheduler_2021920_194455.csv', 'scheduler_2021920_194940.csv', 'scheduler_2021920_195427.csv', 'scheduler_2021920_195858.csv', 'scheduler_2021920_20153.csv ', 'scheduler_2021920_202223.csv', 'scheduler_2021920_202242.csv', 'scheduler_2021920_20229.csv ', 'scheduler_2021920_202322.csv', 'scheduler_2021920_202910.csv', 'scheduler_2021920_203330.csv', 'scheduler_2021920_203547.csv', 'scheduler_2021920_20409.csv ', 'scheduler_2021920_204441.csv', 'scheduler_2021920_204629.csv', 'scheduler_2021921_13509.csv ', 'scheduler_2021921_135950.csv', 'scheduler_2021921_141041.csv', 'scheduler_2021921_141114.csv', 'scheduler_2021921_141137.csv', 'scheduler_2021921_141159.csv', 'scheduler_2021921_141419.csv', 'scheduler_2021921_141923.csv', 'scheduler_2021921_142427.csv', 'scheduler_2021921_142932.csv', 'scheduler_2021921_155926.csv', 'scheduler_2021921_161439.csv', 'scheduler_2021921_16430.csv ', 'scheduler_2021921_16935.csv']

    # fileNameList = [ 'scheduler_2021920_194455.csv']
    
    for fileName in fileNameList:    
        params = set_params()
        flowData = load_data(params)
        matrix = matrixClass

        pl = NBPlot(params, flowData, matrix)

        while matrix.time <= params.simulationDuration:

            try:
                fictrac = getDataPost(filePath+fileName, matrix)
            except:
                break

            scheduler_update(matrix)

            pl.plot(params, fictrac, flowData, matrix)

            waitTime = round(1+matrix.time*params.samplingFrequency)/params.samplingFrequency
            while time.time() - matrix.absTime < waitTime:
                pass
            matrix.oldTime = matrix.time
            matrix.time = time.time() - matrix.absTime

        save_video(fileName[:-4]+'_mod_flip.mp4')
        # try:
        #     save_video(fileName[:-4]+'_mod.mp4')
        # except:
        #     continue
