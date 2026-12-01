import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from math import pi, sin, cos, floor, ceil
from matrixClasses import figureClass
import multiprocessing as mp
import time, sys, os
import dataclasses
from set_params import set_params

class ProcessPlotter:

    def terminate(self):
        plt.close('all')
        self.pipe.close()

    def call_back(self):
        while self.pipe.poll():
            command = self.pipe.recv()
            if command is None:
                self.terminate()
                return False
            else:
                timeInd = command[0]
                heading = command[1]
                x_plot = command[2]
                y_plot = command[3]
                u_angle = command[4]
                theta = command[5]
                valveNum = command[6]
                blockChanged = command[7]
                flyDir = command[8]
                isOdor = command[9]
                u_mag = command[10]
                saveImageFlag = command[11]

                valString = f'ValveNum:{valveNum}'
                xPlotCurr = x_plot
                yPlotCurr = y_plot

                if blockChanged == True:
                    self.figure.x_arr = np.append(self.figure.x_arr, 0)
                    self.figure.x_arr_ma_air = np.ma.append(self.figure.x_arr_ma_air, 0)
                    self.figure.x_arr_ma_air[-1] = np.ma.masked                    
                    self.figure.x_arr_ma_odor = np.ma.append(self.figure.x_arr_ma_odor, 0)
                    self.figure.x_arr_ma_odor[-1] = np.ma.masked                    
                    self.figure.y_arr = np.append(self.figure.y_arr, 0)
                    self.figure.y_arr_ma_air = np.ma.append(self.figure.y_arr_ma_air, 0)
                    self.figure.y_arr_ma_air[-1] = np.ma.masked
                    self.figure.y_arr_ma_odor = np.ma.append(self.figure.y_arr_ma_odor, 0)
                    self.figure.y_arr_ma_odor[-1] = np.ma.masked

                self.figure.x_arr = np.append(self.figure.x_arr, xPlotCurr)
                self.figure.x_arr_ma_air = np.ma.append(self.figure.x_arr_ma_air,\
                                                        xPlotCurr)
                self.figure.x_arr_ma_odor = np.ma.append(self.figure.x_arr_ma_odor,\
                                                        xPlotCurr)
                self.figure.y_arr = np.append(self.figure.y_arr, yPlotCurr)
                self.figure.y_arr_ma_air = np.ma.append(self.figure.y_arr_ma_air, \
                                                        yPlotCurr)
                self.figure.y_arr_ma_odor = np.ma.append(self.figure.y_arr_ma_odor, \
                                                        yPlotCurr)
                if isOdor:
                    self.figure.x_arr_ma_air[-1] = np.ma.masked
                    self.figure.line3.set_xdata(self.figure.y_arr_ma_odor)
                    self.figure.line3.set_ydata(self.figure.x_arr_ma_odor)
                    # print(self.figure.x_arr_ma_odor, self.figure.y_arr_ma_odor)
                else:
                    self.figure.x_arr_ma_odor[-1] = np.ma.masked
                    self.figure.line1.set_xdata(self.figure.y_arr_ma_air)
                    self.figure.line1.set_ydata(self.figure.x_arr_ma_air)
                    # print(self.figure.x_arr_ma_air, self.figure.y_arr_ma_air)                    

                self.figure.line2.set_xdata(np.array([yPlotCurr]))
                self.figure.line2.set_ydata(np.array([xPlotCurr]))
                self.figure.vec1.remove()
                self.figure.vec1 = self.figure.ax.quiver(self.figure.y_arr[-1], self.figure.x_arr[-1], \
                                 sin(heading), cos(heading), color='r')
                try:
                    self.figure.vec2.remove()                    
                except:
                    pass
                if u_mag >= 1:
                    self.figure.vec2 = self.figure.ax.quiver(self.figure.y_arr[-1], self.figure.x_arr[-1], \
                                 sin(u_angle), cos(u_angle), color='g')
                # self.figure.vec3.remove()
                # self.figure.vec3 = self.figure.ax.quiver(self.figure.y_arr[-1], self.figure.x_arr[-1], sin(heading + \
                              # theta+pi/2), cos(heading+theta+pi/2), color='b')
                self.figure.textRef.remove()
                self.figure.textRef = self.figure.ax.text(self.figure.y_arr[-1]+cos(theta+heading+pi/2), \
                                  self.figure.x_arr[-1]+sin(theta+heading+pi/2), \
                                  valString, color='b')
                self.figure.fg.canvas.flush_events()
                if not flyDir=='' and saveImageFlag:
                    fileDir = os.path.dirname(os.path.abspath(__file__))
                    fileName = 'image' + str(timeInd) + '.png'
                    filePath = os.path.join(flyDir, fileName)
                    print(fileName)
                    plt.savefig(filePath)
                else:
                    plt.savefig('./image0.png')
        return True

    def __call__(self, pipe, params, flowData, matrix):    # flowData is 20x20
        params = set_params()        
        self.pipe = pipe
        self.figure = figureClass
        self.figure.fg, self.figure.ax = plt.subplots()
        # self.figure.ax.set_adjustable('datalim')
        self.figure.ax.axis("off")
        xPlotOrigin = np.median(flowData.x) + matrix.xOrigin
        yPlotOrigin = np.median(flowData.y) + matrix.yOrigin
        self.figure.h = self.figure.ax.imshow(flowData.t_all[:,:], cmap='Greys', \
                                              origin="lower", vmin=0, vmax=1)

        self.figure.x_arr, self.figure.y_arr = np.array(xPlotOrigin), \
                                               np.array(yPlotOrigin)
        self.figure.x_arr_ma_air = np.ma.array(self.figure.x_arr)
        self.figure.y_arr_ma_air = np.ma.array(self.figure.y_arr)
        self.figure.x_arr_ma_odor = np.ma.array(self.figure.x_arr)
        self.figure.y_arr_ma_odor = np.ma.array(self.figure.y_arr)        
        self.figure.line1, = self.figure.ax.plot(self.figure.y_arr_ma_air,\
                                                 self.figure.x_arr_ma_air, color='r')
        self.figure.line2, = self.figure.ax.plot(self.figure.y_arr, \
                                                 self.figure.x_arr, color='orange', \
                                                 marker='o', markersize=2)
        self.figure.line3, = self.figure.ax.plot(self.figure.y_arr_ma_odor,\
                                                 self.figure.x_arr_ma_odor, \
                                                 color='g')
        self.figure.vec1 = self.figure.ax.quiver(self.figure.y_arr,\
                                                 self.figure.x_arr, -1, 0, color='r')
        self.figure.vec2 = self.figure.ax.quiver(self.figure.y_arr, \
                                                 self.figure.x_arr, -1, 0, color='g')
        # self.figure.vec3 = self.figure.ax.quiver(self.figure.y_arr, \
                                                 # self.figure.x_arr, -1, 0, color='b')
        valString = f'ValveNum:{matrix.valveNum}'
        self.figure.textRef = self.figure.ax.text(62, 50, valString, color='b')
        
        timer = self.figure.fg.canvas.new_timer(interval=1000/params.plottingFrequency)
        timer.add_callback(self.call_back)
        timer.start()
        print('...plotting started')
        plt.show()

class NBPlot:
    def __init__(self, params, flowData, matrix):
        self.plot_pipe, plotter_pipe = mp.Pipe()
        self.plotter = ProcessPlotter()
        self.plot_process = mp.Process(
            target=self.plotter, args=(plotter_pipe, params, flowData, matrix,), daemon=True)
        self.plot_process.start()

    def plot(self, params, fictrac, matrix, finished=False):
        send = self.plot_pipe.send
        if finished:
            send(None)
            self.plot_pipe.close()
        else:
            timeInd = round(matrix.time*params.plottingFrequency)
            heading = fictrac.heading
            x_plot = matrix.x_plot
            y_plot = matrix.y_plot
            u_angle = matrix.u_angle
            theta = matrix.theta
            valveNum = matrix.valveNum
            blockChanged = matrix.blockChanged
            flyDir = params.flyDir
            saveImageFlag = matrix.saveImageFlag
            if matrix.fl2 > 0:
                isOdor = True
            else:
                isOdor = False
            u_mag = matrix.u_mag

            data = (timeInd,  heading, x_plot,\
                    y_plot, u_angle, theta, valveNum,\
                    blockChanged, flyDir, isOdor,u_mag, saveImageFlag)
            send(data)

def save_video(params):
    fileDir = os.path.dirname(os.path.abspath(__file__))
    imageIdentifier = 'image%d.png'
    imagePath = os.path.join(params.flyDir, imageIdentifier)
    # wait for plot to finish
    time.sleep(5)
    os.system(" ".join(["ffmpeg -r %d -start_number 0 -i" %(params.plottingFrequency), \
                        imagePath, "-c:v libx264 -crf 0", \
                        os.path.join(params.flyDir, params.trialStr + '.mp4')]))
    os.system("del " + os.path.join(params.flyDir, "image*"))
