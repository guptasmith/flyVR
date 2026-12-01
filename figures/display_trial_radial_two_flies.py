import glob
import os
import re
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import pandas as pd
import matplotlib.patches as patches
import seaborn as sns

# This applies Seaborn's clean, publication-ready aesthetics to your Matplotlib plots automatically!
sns.set_theme(style="white", context="paper")

def get_unmasked_segments(x_ma, y_ma):
    valid = np.logical_not(np.ma.getmaskarray(x_ma) | np.ma.getmaskarray(y_ma))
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

    if start is not None and len(valid) - start > 1:
        x = x_ma[start:].filled(np.nan)
        y = y_ma[start:].filled(np.nan)
        seg_points = np.array([y, x]).T.reshape(-1, 1, 2)
        segs = np.concatenate([seg_points[:-1], seg_points[1:]], axis=1)
        segments.extend(segs)

    return np.array(segments)

# Load metadata
recordingData = pd.read_excel('../behavioral_data/Data_recordings.xlsx', sheet_name='Recordings')

# ==============================================================================
# --- 3. COLORMAP PALETTE ---
# Here are 10 highly visible colormaps that work great on a grayscale background.
# Change the string below to try a different one!
#
# 1. 'viridis' (Blue -> Green -> Yellow) *Recommended*
# 2. 'plasma'  (Purple -> Pink -> Yellow)
# 3. 'magma'   (Black -> Purple -> White)
# 4. 'cividis' (Dark Blue -> Yellow)
# 5. 'winter'  (Blue -> Green)
# 6. 'spring'  (Magenta -> Yellow)
# 7. 'YlGnBu'  (Yellow -> Green -> Blue)
# 8. 'PuBu'    (Purple -> Blue)
# 9. 'Wistia'  (Yellow -> Orange)
# 10. 'jet'    (Classic Blue -> Cyan -> Yellow -> Red)
# ==============================================================================

chosen_cmap_name = 'winter' 
cmap = plt.get_cmap(chosen_cmap_name)

# Select Flies
flyList = ['fly363', 'fly364'] 

height = 1000
width = 1000
x_med = 500
y_med = 500

xv, yv = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
dist = np.sqrt((xv - x_med) ** 2 + (yv - y_med) ** 2)

# --- 1. THE WHITESPACE FIX: Narrower figure to force columns together ---
fig = plt.figure(figsize=(14.5, 6.5))
plotInd = 1

for flyNum in flyList:
    flyDir = '../behavioral_data/' + flyNum
    if not os.path.exists(flyDir):
        print(f"Skipping {flyNum}, directory not found.")
        continue
        
    os.chdir(flyDir)
    
    trial_list = glob.glob("*.csv")
    trial_list.sort(key=lambda f: int(re.sub('\\D', '', f)))
    trial_list = [item for item in trial_list if '_bg' not in item]
    trial_list = trial_list[:6]
    
    for trialFile in trial_list:
        trialStr_original = trialFile[:-4]
        
        trialStr_display = trialStr_original.replace("trial", "trial ")
        
        ax = plt.subplot(2, 6, plotInd)

        for spine in ax.spines.values():
            spine.set_visible(False)

        # Lookup Odor
        currRow = recordingData[(recordingData['Individual ID']==flyNum) & \
                                (recordingData['Trial Number']==trialStr_original)]
        try:
            odor = currRow.iloc[0]['Odor']
        except:
            odor = 'Background'
            
        odor = odor.replace('_','\n')
        
        odor = re.sub(r'([A-Za-z]+)(\d+)', r'\1 \2', odor) 
        odor = re.sub(r'%(\d)', r'%x\1', odor)             
        
        t_all = (1 - dist / 500)
        t_all = np.clip(t_all, 0, 1) 
        
        ax.imshow(t_all[:,:], cmap='Greys', origin="lower", extent=[0, 1000, 0, 1000], vmin=0, vmax=1)
        
        circle = patches.Circle((500, 500), 250, linewidth=1, edgecolor='red', facecolor='none', linestyle='--')
        ax.add_patch(circle)
        circle = patches.Circle((500, 500), 500, linewidth=1, edgecolor='red', facecolor='none')
        ax.add_patch(circle)
        circle = patches.Circle((500, 500), 5, linewidth=1, edgecolor='red', facecolor='none')
        ax.add_patch(circle)
        
        # Load and prep trajectory data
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
        
        # --- 1. REDUCE WHITESPACE BY TIGHTENING LIMITS ---
        # Changed from [-50, 1050] to [-10, 1010]. 
        # This makes the circle fill the plot almost completely.
        plt.xlim([-10, 1010])
        plt.ylim([-10, 1010])
        
        plt.tick_params(left=False, right=False, bottom=False, labelleft=False, labelbottom=False)
        
        # --- 2. BRING TEXT CLOSER ---
        # Reduced labelpad and pad to tuck the text right against the circle.
        plt.xlabel(odor, labelpad=3, fontsize=11)
        plt.title(trialStr_display, fontsize=12, pad=3)
        
        plotInd += 1        

    os.chdir('../')

# --- 2. TIGHTER SUBPLOT ADJUSTMENTS ---
plt.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.20, wspace=0.0, hspace=0.4)

# Centered horizontal colorbar
cbar_ax = fig.add_axes([0.35, 0.08, 0.3, 0.03]) # [left, bottom, width, height]
ticks = np.linspace(0, 3000, 11)
labels = np.linspace(0, 600, 11)
norm = mpl.colors.Normalize(vmin=0, vmax=3000)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

cbar = fig.colorbar(sm, ticks=ticks, cax=cbar_ax, orientation='horizontal')
cbar.set_label('Time (s)', labelpad=8, fontsize=12)
cbar.ax.set_xticklabels([f"{l:.0f}" for l in labels])    

plt.savefig('./summary_2_flies.png', dpi=300, bbox_inches='tight')
plt.close()
