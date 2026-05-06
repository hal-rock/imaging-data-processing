### run CASCADE spike detection on dF/F traces
### we use CASCADE spikes for everything
### haven't been able to download it in the same env as suite2p
### but with a newer suite2p that might not be a problem
import os, sys
from cascade2p import checks
checks.check_packages()

import numpy as np
import scipy.io as sio
import ruamel.yaml as yaml
yaml = yaml.YAML(typ='rt')

from cascade2p import cascade # local folder
from cascade2p.utils import plot_dFF_traces, plot_noise_level_distribution, \
        plot_noise_matched_ground_truth, calculate_noise_levels
import matplotlib.pyplot as plt
import os

# this is just suite2p's 'preprocess' function
# which I imported separately b/c of library version compatibilities
# between suite2p and cascade
#from cascade_utils import preprocess_hal

def alt_load_neurons(s2p_fld):
    return np.load(f'{s2p_fld}/dff_cells.npy')

# GCaMP6 and 8s models
models = ['Global_EXC_30Hz_smoothing25ms', 'GC8s_EXC_30Hz_smoothing25ms_high_noise']

run_sessions = [('21N', '022424')] # for example
# I don't think cascade actually needs the seed...
np.random.seed(3952)

for mouse, date in rerun_sessions:
    if mouse in ['21N', '42N', '44N', '32L', '32L2', '42R', '42R2', '30N', '30N2', '30N3', '30N4']:
        model_name = models[0] # 6f mouse
    else:
        model_name = models[1] # 8s mouse
        # adjust accordingly
        s2p_fld = f'./data/{mouse}/{date}/runs/suite2p/plane0/'
        print(f'running {mouse} {date}')


        # G's loading and plotting, but my df/f
        frame_rate = 30.02 # in Hz
        traces = alt_load_neurons(s2p_fld)

        print('Number of neurons in dataset:', traces.shape[0])
        print('Number of timepoints in dataset:', traces.shape[1])

        cascade.download_model(model_name,verbose = 0)
        # need to break up cascade processing due to limited GPU VRAM
        # however many blocks fits in your GPU
        num_blocks = 5
        chunk_size = len(traces) // num_blocks
        preds = [cascade.predict(model_name, traces[i*chunk_size:(i+1)*chunk_size]) for i in range(num_blocks)]
        # get last few if not evenly divided
        if num_blocks * chunk_size < len(traces):
            preds.append(cascade.predict(model_name, traces[num_blocks * chunk_size:]))

        # then save all together
        spike_prob = np.concatenate(preds, axis=0)
        np.save(s2p_fld+'cascade_spks.npy',spike_prob)

        # include trial splitting in here for convenience
        def get_trial_data(resps, trial_times, f_before=30, f_after=60):
            '''
            resps: NxT, activity traces. N is irrelevant to this
            trial_times: vector indexing into T axis for each trial start
            f_before: number of frames before each trial to slice
            f_after: number of frames after each trial (start) to slice

            returns NxTrx(f_before + f_after) trial-by-trial traces
            '''
            # can handle this if I need to...
            #assert np.max(trial_times) + f_after < resps.shape[1]
            # throw out trials if too long/short
            if np.max(trial_times) + f_after >= resps.shape[1]:
                trial_times = trial_times[:-2]
            if np.min(trial_times) - f_before < 0:
                trial_times = trial_times[2:]

            return np.stack([resps[:, time-f_before:time+f_after] for
                time in trial_times], axis=1)

        # fine. moving on... split up new spikes into proc directory for convenience
        proc_fld = f'./data/{mouse}/{date}/proc/'
        if os.path.exists(f'{proc_fld}/spks.npy'):
            # reload with nans I guess for consistency
            new_spikes = spike_prob
            trial_idxs = np.load(f'{proc_fld}/trial_idxs.npy')
            spikes_tr = get_trial_data(new_spikes, trial_idxs)
            np.save(f'{proc_fld}/dff_casc_spks.npy', spikes_tr)

        del spike_prob # there was some reason for this, some RAM issues...
