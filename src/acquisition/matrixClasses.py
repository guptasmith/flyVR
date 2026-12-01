import time
import numpy as np
from math import pi
from dataclasses import dataclass, field
from alicat import FlowController
from matplotlib.figure import Figure
# from matplotlib.axes._subplots import AxesSubplot
from matplotlib import axes
from matplotlib.image import AxesImage
from matplotlib.quiver import Quiver
from matplotlib.text import Text
from socket import socket
from subprocess import Popen


@dataclass
class paramsClass:
    flow_controller1_port:str = '/dev/ttyUSB0'  
    flow_controller1_address:str = 'R'
    flow_controller2_port:str = '/dev/ttyUSB1'
    flow_controller2_address:str = 'B'    
    arduino_address:str = '/dev/ttyUSB1'
    ballDia: float = 9
    nozzleDia: float = 1.5
    mfc1_maxFlow: int = 200
    mfc2_maxFlow: int = 100    
    simulationDuration: float = 300    # in seconds
    samplingFrequency: float = 10       # in Hz
    plottingFrequency: float = 2 # in seconds
    flowDataPath:str = 'Data/flow/straightPulse.npz'
    flowType:str = 'custom'
    configFile:str = 'configStreamFront.txt'
    xOrigin: float = 0
    yOrigin: float = 0
    flag_dryrun:bool = True
    flag_plotOutput:bool = True
    newFly: str = ''
    flyDir: str = ''
    flyStr: str = ''
    trialStr: str = ''    
    odor: str = ''
    start_trial: str = ''
    odor_side: str = 'right'
    initial_heading: str = 'right'

@dataclass
class flowDataClass:
    x: np.ndarray = field(default_factory=np.ndarray)
    y: np.ndarray = field(default_factory=np.ndarray)
    t_all: np.ndarray = field(default_factory=np.ndarray)
    u_all: np.ndarray = field(default_factory=np.ndarray)

@dataclass
class MFCclass:
    fl1: FlowController = None
    fl2: FlowController = None

@dataclass
class fictracClass:
    sock: socket
    p: Popen
    cnt: int
    cntOld: int
    posx: float = 0
    posy: float = 0
    posx0: float = 0 
    posy0: float = 0
    heading: float = 0
    resetErrorX: float = 0
    resetErrorY: float = 0
    resetHeading: float = 0
    step_dir: float = 0
    step_mag: float = 0
    data: str = ""
    frameRate: float = 0
    timestamp: float = 0
    deltaVec: np.ndarray = field(default_factory=np.ndarray)

@dataclass()
class matrixClass:
    time_loop_start: float = 0
    time_loop_end: float = 0    
    time: float = 0
    plotTime: float = 0
    plotFlag: bool = True
    absTime: float = 0
    oldTime: float = 0
    x_int: float = 0
    y_int: float = 0
    # resetX: float = 0
    # resetY: float = 0
    x_plot: float = 0
    y_plot: float = 0
    xOrigin: float = 0
    yOrigin: float = 0
    u_mag: float = 0
    u_mag_max_array: np.ndarray
    u_mag_max: float = 0
    u_angle: float = 0
    t: float = 0
    fl1: float = 0
    fl2: float = 0
    theta: float = pi/2
    valveNum: int = 1
    valveNumOld: int = 1
    blockChanged: bool = False
    # lastBlockNumber: np.ndarray = field(default_factory=np.ndarray)
    lastBlockNumber: list = field(default_factory=list)
    prefPos: int = 0
    prefNeg: int = 0
    prefZero: int = 0
    pref: float = 0
    updateState: int = 0
    saveImageFlag: bool = False

@dataclass
class figureClass:
    fg: Figure
    ax: axes
    h: AxesImage
    line1: list
    line2: list
    line3: list    
    vec1: Quiver
    vec2: Quiver
    vec3: Quiver
    textRef: Text
    x_arr: np.ndarray
    y_arr: np.ndarray
    x_arr_ma_odor: np.ma.core.MaskedArray
    y_arr_ma_odor: np.ma.core.MaskedArray
    x_arr_ma_air: np.ma.core.MaskedArray    
    y_arr_ma_air: np.ma.core.MaskedArray    
    areaX: np.ndarray
    areaY: np.ndarray
