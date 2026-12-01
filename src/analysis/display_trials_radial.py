import glob
import os
import re
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from math import ceil
import pandas as pd
import matplotlib.patches as patches

def get_unmasked_segments(x_ma, y_ma):
    
    # A valid segment must have both x and y unmasked
    valid = np.logical_not(np.ma.getmaskarray(x_ma) | np.ma.getmaskarray(y_ma))
    pass

    segments = []
    start = None

    for i in range(len(valid)):
        if valid[i]:
            if start is None:
                start = i
        else:
            if start is not None and i - start > 1:
                x = x_ma[start:i].filled(np.nan)
                y = y_ma[start:i].filled(np.nan)
                seg_points = np.array([y, x]).T.reshape(-1, 1, 2)
                segs = np.concatenate([seg_points[:-1], seg_points[1:]], axis=1)
                segments.extend(segs)
            start = None

    # Handle last segment if it ends valid
    if start is not None and len(valid) - start > 1:
        x = x_ma[start:].filled(np.nan)
        y = y_ma[start:].filled(np.nan)
        seg_points = np.array([y, x]).T.reshape(-1, 1, 2)
        segs = np.concatenate([seg_points[:-1], seg_points[1:]], axis=1)
        segments.extend(segs)

    return np.array(segments)



recordingData = pd.read_excel('../behavioral_data/Data_recordings.xlsx', \
                              sheet_name='Recordings')
colors = [(1, 0, 0),  # Red
          (0, 0, 0),  # Black
          (0, 0, 1)]  # Blue
cmap = LinearSegmentedColormap.from_list("red_black_blue", colors)
flyList = next(os.walk('../behavioral_data/'))[1]
odor_regex = re.compile('([a-zA-Z]+)(.*)')
trialNum = 6
# flyList = ['fly362', 'fly363', 'fly364', 'fly365', 'fly366', 'fly368', \
           # 'fly370', 'fly374', 'fly375', 'fly376', 'fly377', 'fly380']
flyList = ['fly399', 'fly401', 'fly402', 'fly405', 'fly407', 'fly408', 'fly412']
# Assuming flowData.x and flowData.y are 1D arrays that define the grid shape
height = 1000
width = 1000

# Get median values
x_med = 500
y_med = 500

# Create grid of indices
xv, yv = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')

# Compute distance from median
dist = np.sqrt((xv - x_med) ** 2 + (yv - y_med) ** 2)


for flyNum in flyList:
    # flyNum = 'fly258'
    fig = plt.figure()    
    flyDir = '../behavioral_data/' + flyNum
    os.chdir(flyDir)
    trialInd = 1
    plotInd = 1
    trial_list = glob.glob("*.csv")
    trial_list.sort(key=lambda f: int(re.sub('\\D', '', f)))
    trial_list = [item for item in trial_list if '_bg' not in item]
    trial_list = trial_list[:trialNum]
    for trialFile in trial_list[0:6]:
        trialStr = trialFile[:-4]
        
        ax = plt.subplot(2, 3, plotInd)

        for spine in ax.spines.values():
            spine.set_visible(False)

        currRow = recordingData[(recordingData['Individual ID']==flyNum) & \
                                (recordingData['Trial Number']==trialStr)]
        odor = currRow.iloc[0]['Odor']
        # try:
        #     odor = currRow.iloc[0]['Odor']
        # except:
        #     odor = 'Background'
        odor = odor.replace('_','\n')


        # Scale and assign to t_all
        if 'ACV' in odor:
            t_max = 1
        elif 'BEN' in odor:
            t_max = 1
        else:
            t_max = 1            
        t_all = (1 - dist / 500) * t_max
        
        ax.imshow(t_all[:,:], cmap='Greys', origin="lower", vmin=0, vmax=1)
        
        # Add a dashed circle
        circle = patches.Circle(
            (500, 500),       # center of the circle (x, y)
            250,                     # radius of the circle
            linewidth=2,                # thickness of the circle edge
            edgecolor='red',            # color of the circle
            facecolor='none',           # no fill
            linestyle='--'              # dashed line
        )
        ax.add_patch(circle)

        # Add a dashed circle
        circle = patches.Circle(
            (500, 500),       # center of the circle (x, y)
            500,                     # radius of the circle
            linewidth=2,                # thickness of the circle edge
            edgecolor='red',            # color of the circle
            facecolor='none'           # no fill
        )
        ax.add_patch(circle)

        # Add a dashed circle
        circle = patches.Circle(
            (500, 500),       # center of the circle (x, y)
            5,                     # radius of the circle
            linewidth=2,                # thickness of the circle edge
            edgecolor='red',            # color of the circle
            facecolor='none'           # no fill
        )
        ax.add_patch(circle)
        
        
        trialData = np.genfromtxt(trialFile, delimiter=',', skip_header=1)
        x = trialData[:, 3]
        y = trialData[:, 4]
        x_ma = np.ma.array([])
        y_ma = np.ma.array([])        
        y_dif = np.diff(y)
        x_dif = np.diff(x)        
        ind_jump_y = np.nonzero(abs(y_dif) > 80)[0]
        ind_jump_x = np.nonzero(abs(x_dif) > 80)[0]
        ind_jump = np.union1d(ind_jump_x, ind_jump_y)
        for ind in range(len(x)):
            x_ma = np.ma.append(x_ma, x[ind])
            y_ma = np.ma.append(y_ma, y[ind])            
            if ind in ind_jump:
                x_ma = np.ma.append(x_ma, 0)
                x_ma[-1] = np.ma.masked
                y_ma = np.ma.append(y_ma, 0)
                y_ma[-1] = np.ma.masked


        segments = get_unmasked_segments(x_ma, y_ma)        
        lc = LineCollection(segments, cmap=cmap, array=np.arange(3000))
        ax.add_collection(lc)

        plt.gca().set_aspect('equal')
        plt.xlim([0,1000])
        plt.ylim([0,1000])        
        # if trialInd % 2 == 1:
        plt.tick_params(left=False, right=False, bottom=False,
                        labelleft=False, labelbottom=False)
        plt.xlabel(odor)
        plt.title(trialStr, fontsize=10, pad=0.2)
        trialInd += 1
        plotInd += 1        

    # fig.subplots_adjust(right=0.99)
    # fig.subplots_adjust(right=0.9)    
    # cbar_ax = fig.add_axes([0.85, 0.15, 0.01, 0.7])
    ticks = np.linspace(0, 3000, 11)
    labels = np.linspace(0, 600, 11)
    cbar_ax = fig.add_axes([0.999, 0.25, 0.01, 0.5])    
    norm = mpl.colors.Normalize(vmin=0, vmax=3000)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ticks=ticks, cax=cbar_ax, label='Time(s)')
    cbar.ax.set_yticklabels([f"{l:.0f}" for l in labels])    
    plt.tight_layout()
    # plt.subplots_adjust(wspace=-0.75, hspace=0.3)
    # plt.subplots_adjust(wspace=0.1, hspace=-0.5)    
    plt.subplots_adjust(wspace=0.1, hspace=0.2)
    plt.savefig('./summary.png', bbox_inches='tight')
    plt.close()
    os.chdir('../')
