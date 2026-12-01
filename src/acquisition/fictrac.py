import numpy as np
from math import pi
import os, subprocess, select, time
from matrixClasses import *
from socket import socket, AF_INET, SOCK_DGRAM, SO_REUSEADDR

def start_fictrac(params):
    # listening on fictrac output port
    fictrac = fictracClass
    HOST = '127.0.0.1'  # The (receiving) host IP address (sock_host)
    PORT = 65535         # The (receiving) host port (sock_port)
    fictrac.sock = socket(AF_INET, SOCK_DGRAM)
    fictrac.sock.bind((HOST, PORT))
    fictrac.sock.setblocking(0)

    # start fictrac
    currDir = os.getcwd()
    ficPath = os.path.join(currDir, '..', 'helper', 'fictrac.exe')
    configPath = os.path.join(currDir, '..', 'config', params.configFile)
    outputPath = os.path.join(params.flyDir, 'fictrac')
    if not os.path.isdir(outputPath):
        os.mkdir(outputPath)
    fictrac.p = subprocess.Popen([ficPath, configPath], cwd=outputPath, \
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        # creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    return fictrac

def check_speed(params, fictrac, toks):
    posxOld = fictrac.posx
    posyOld = fictrac.posy
    fictrac.posx = float(toks[15])
    fictrac.posy = float(toks[16])
    speed = np.linalg.norm([fictrac.posx - posxOld, fictrac.posy - posyOld]) \
              * params.ballDia * fictrac.frameRate
    if speed >= 200:
        fictrac.resetErrorX += posxOld - fictrac.posx
        fictrac.resetErrorY += posyOld - fictrac.posy
        # headingOld = fictrac.heading
        # fictrac.heading = float(toks[17])
        # fictrac.resetHeading = (fictrac.resetHeading + headingOld - \
        #                         fictrac.heading) % 2*pi
    

def getData_fictrac(params, fictrac, matrix):

    while True:
        ready = select.select([fictrac.sock], [], [], 0.1)
        if ready[0]:
            new_data = fictrac.sock.recv(1024)
            fictrac.data += new_data.decode('UTF-8')
            break
        else:
            print('retrying...')

    endline = fictrac.data.find("\n")
    line = fictrac.data[:endline]       # copy first frame
    fictrac.data = fictrac.data[endline+1:]     # delete first frame
    toks = line.split(", ")
    if ((len(toks) < 24) | (toks[0] != "FT")):
        print('Bad read')

    # check if there is a fictrac reset
    # check_speed(params, fictrac, toks)
    
    fictrac.cnt = int(toks[1])
    fictrac.posx = float(toks[15])
    fictrac.posy = float(toks[16])
    # fictrac.heading = (float(toks[17]) + fictrac.resetHeading) % 2*pi
    fictrac.heading = float(toks[17])

    if params.initial_heading=='right':
        fictrac.heading = (fictrac.heading + pi/2) % (2*pi)
        (fictrac.posx, fictrac.posy) = (-fictrac.posy, fictrac.posx)
    else:
        fictrac.heading = (fictrac.heading - pi/2) % (2*pi)
        (fictrac.posx, fictrac.posy) = (fictrac.posy, -fictrac.posx)
        
    fictrac.step_dir = float(toks[18])
    fictrac.step_mag = float(toks[19])
    fictrac.timestamp = float(toks[22])
    fictrac.deltaVec = np.array([float(toks[6]), float(toks[7]), float(toks[8])])
    if matrix.time==0:
        fictrac.posx0 = fictrac.posx
        fictrac.posy0 = fictrac.posy
    else:
        fictrac.frameRate = (fictrac.cnt - fictrac.cntOld) / (matrix.time - matrix.oldTime)
    fictrac.cntOld = fictrac.cnt



def fictrac_flush_socket(fictrac):
    try:
        while fictrac.sock.recv(1024):
            pass
    except:
        pass
