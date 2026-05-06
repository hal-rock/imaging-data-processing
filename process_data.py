### after run_suite2p gets fluorescence traces, align them with trials
### from the photodiode trace pointed at the stimulus presentation monitor
### also align facecam frame times with those, if you want that
### could easily make this run on args like run_suite2p instead of batched...
import os
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import ttest_ind
# this is where all the actual work is
from utils import proc_data_to_trials

base_path = '~/data_proc/data/' # probably not yours
mice = ['37R', '37L'] # my star pair of siblings
for mouse in mice:
    dates = os.listdir(f'{base_path}{mouse}/')
    # drop various other files in there
    dates = [date for date in dates if not date == 'cellreg' and 'mapping' not in date and 'desktop' not in date]
    for date in dates:
        path = f'/home/halrockwell/data_proc/data/{mouse}/{date}/'

        # threshold is for photodiode detecting a new trial onset
        # so a totally arbitrary value, found by rerunning till the right
        # number of trials are detected
        # needs to be reconfirmed if screen/photodiode are bumped substantially
        stim_trials, neu_trials = proc_data_to_trials([path], threshold=0.00305,
                            proc_cam=True)
        print(f'mouse {mouse} {date} stim trials: {stim_trials}, neural trials: {neu_trials}')
        if stim_trials != neu_trials:
            print('mismatch detected')
            with open('proc_log.txt', 'a') as f:
                # log mismatches for later checking
                f.write(f'{mouse} {date} stim {stim_trials} neu {neu_trials}\n')
