# timing utility functions
import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import pickle as pkl

from scipy.ndimage import gaussian_filter
from scipy.signal import butter, lfilter, freqz
from suite2p.extraction.dcnv import preprocess
from scipy.interpolate import interp1d


def setup_subfolder(main_path, sub='proc'):
    '''ideally just run once, to setup subfolder for processed data'''
    assert os.path.exists(main_path) and os.path.isdir(main_path)
    sub_path = os.path.join(main_path, sub)
    if not os.path.exists(sub_path):
        os.mkdir(sub_path)
        print(f'creating path {sub_path} for processed data')

    return sub_path # why not

def get_traces_multiple_files(base_path, file_list):
    '''
    when running manually, I get multiple timing files, one
    per stimulus block. this basically just concatenates them,
    and returns the photodiode and imaging frame traces.
    '''
    # this is likely a very inefficient way to do this
    # but disk speed is probably the main killer here
    phdiode_trace = np.array([])
    img_trace = np.array([])
    cam_trace = np.array([])

    # make sure reading files in the right order
    print('multiple timing files detected, reading in this order:')
    print(f'{file_list}')
    for fname in file_list:
        fle = h5py.File(os.path.join(base_path, fname))
        # need time series for photodiode and imaging frames
        phdiode = np.array(fle['Screen Photodiode'])
        img = np.array(fle['Acquisition Frames'])
        cam = np.array(fle['Camera Frames'])
        phdiode_trace = np.append(phdiode_trace, phdiode)
        img_trace = np.append(img_trace, img)
        cam_trace = np.append(cam_trace, cam)
        fle.close()

    return phdiode_trace, img_trace, cam_trace

def get_stimuli_multiple_files(base_path, file_list):
    '''
    combine stimulus information across runs

    which orientation and which are plaids
    '''
    orientations = np.array([])
    plaids = np.array([])

    print('reading stimulus files in this order:')
    print(file_list)

    # load in first one to check if it's off-orthogonal or low contrast
    if len(file_list) > 0:
        with open(os.path.join(base_path, file_list[0]), 'rb') as fle:
            expt_data = pkl.load(fle)
        if 'halves' in expt_data.keys() or 'offs' in expt_data.keys():
            stims = [[], [], []]
        else:
            stims = [[], []]
    for fname in file_list:
        with open(os.path.join(base_path, fname), 'rb') as fle:
            expt_data = pkl.load(fle)
        oris = expt_data['oris']
        plds = expt_data['plaids'] # to allow for nice indexing
        conds = expt_data['conds']
        stims[0] += [oris[c] for c in conds]
        stims[1] += [plds[c] for c in conds]
        if 'halves' in expt_data.keys():
            stims[2] += [expt_data['halves'][c] for c in conds]
        elif 'offs' in expt_data.keys():
            stims[2] += [expt_data['offs'][c] for c in conds]
        #orientations = np.append(orientations, oris[expt_data['conds']])
        #plaids = np.append(plaids, plds[expt_data['conds']])

    print(f'{len(stims[0])} trials detected in stimulus files')
    stim_info = np.stack(stims)
    #stim_info = np.stack([orientations, plaids])

    return stim_info

### ABOVE: file handling, mostly
### BELOW: neural data handling, mostly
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

def proc_data_to_trials(paths, threshold=None, f_before=30, f_after=60,
        slow=False, proc_cam=True):
    '''
    process suite2p outputs + h5 timing files to
    save trial-by-trial Fneu and spiking data to a subfolder

    runs independently on each path in paths

    requires input at least to determine cutoff for timing file
    photodiode signal
    '''
    assert isinstance(paths, list) # TODO: couldn't I pass a tuple? who cares
    for path in paths:
        # save it here
        proc_dir = setup_subfolder(path)

        # find and load timing file(s)
        h5_files = [fname for fname in os.listdir(path) if 'h5' in fname]
        print(path)
        if len(h5_files) > 1:
            # don't want this but happens when I fuck up recordings
            # or run them manually...
            phdiode_trace, img_trace, cam_trace = get_traces_multiple_files(path, sorted(h5_files))
        else:
            timing_file = os.path.join(path, h5_files[0])
            print(f'using timing file: {timing_file}')
            fle = h5py.File(timing_file)
            # need time series for photodiode and imaging frames
            phdiode_trace = np.array(fle['Screen Photodiode'])
            img_trace = np.array(fle['Acquisition Frames'])
            if proc_cam:
                cam_trace = np.array(fle['Camera Frames'])
            else:
                cam_trace = None
            fle.close()

        # using default params from the function here, seem to work ok
        if cam_trace is None:
            trial_idxs = get_trial_idxs(img_trace, phdiode_trace, threshold=threshold, slow=slow)
            np.save(os.path.join(proc_dir, 'trial_idxs.npy'), trial_idxs) # added 041724
        else:
            trial_idxs, cam_idxs = get_trial_idxs(img_trace, phdiode_trace, threshold=threshold, slow=slow,
                                                  camera_trace = cam_trace)
            np.save(os.path.join(proc_dir, 'trial_idxs.npy'), trial_idxs) # added 041724
            np.save(os.path.join(proc_dir, 'cam_idxs.npy'), cam_idxs) # added 041724

        # find and load suite2p outputs
        suite2p_dir = os.path.join(path, 'runs/suite2p/plane0/')
        assert os.path.exists(suite2p_dir)
        # load in cell classification
        iscell = os.path.join(suite2p_dir, 'iscell.npy')
        iscell = np.load(iscell)[:, 0].astype(bool) # only want binary yes/no, not probs
        # only want traces for cells
        # 121324 destructively modify this to only work for new processing format. because I'm lazy
        f_raw = os.path.join(suite2p_dir, 'F_cells.npy')
        f_raw = np.load(f_raw)#[iscell]
        f_neu = os.path.join(suite2p_dir, 'Fneu_cells.npy')
        f_neu = np.load(f_neu)#[iscell]
        spks = os.path.join(suite2p_dir, 'cascade_spks.npy')
        spks = np.load(spks)#[iscell]
        if os.path.exists(os.path.join(suite2p_dir, 'alt_spks.npy')):
            alt_spks = np.load(os.path.join(suite2p_dir, 'alt_spks.npy'))[iscell]
        else:
            alt_spks = None
        # report some data abt lengths
        print(f'{spks.shape[1]} frames of neural data')


        ### more recently have removed the dF/F extraction here since I
        ### switched to a method used by the allen institute and moved running
        ### that to later in the pipeline
        ### but this is basically ok too
        # have to do correction myself here
        # cause baseline stuff doesn't work w/ trial-to-trial data
        #dF = f_raw - 0.7 * f_neu
        # TODO maybe make these args... probably are default suite2p params
        # except sig_baseline is documented confusingly
        #dF = preprocess(dF, baseline='maximin', win_baseline=120,
                #sig_baseline=10, fs=30.01)

        # now generate the responses to be saved
        # using the trial indices and the response timeseries
        f_dict = {'f_raw': f_raw, 'f_neu': f_neu, 'spks': spks}#, 'dF' : dF,
                #alt_spks': alt_spks}
        for name, resp in f_dict.items():
            # uses default f_before and f_after
            if resp is not None: # b/c alt spikes not always there
                trial_resps = get_trial_data(resp, trial_idxs, f_before, f_after)
                np.save(os.path.join(proc_dir, name), trial_resps)
        
        # and now do stimulus data too
        # TODO might have expt_data files in diff folder for other sessions
        expt_data_files = [fname for fname in sorted(os.listdir(path))
                if 'expt_data' in fname]
        stim_info = get_stimuli_multiple_files(path, expt_data_files)
        np.save(os.path.join(proc_dir, 'stim_info.npy'), stim_info)

    return stim_info.shape[1], trial_resps.shape[1] # to check if trials procced right

### ABOVE: mainly neural data processing stuff (as of 121123)
### BELOW: mainly timing data stuff, previously in time_utils.py
def get_crossings(trace, threshold, below=True):
    '''
    get indices where a threshold is crossed (from below)
    '''
    # where you flip over the threshold
    crossings = np.diff(np.sign(trace - threshold))

    # sign flips are 2 for below->above (default), -2 otherwise
    flip_val = 2 if below else -2

    # deal with cases where threshold is hit exactly
    # rare with floats but it hasppened to me
    hits = np.where(crossings == 1)[0]
    for i, hit in enumerate(hits):
        # just set where it reaches the threshold, not afterward
        if i % 2 == 0:
            crossings[hit] = flip_val
            # I guess this could happen at the very last timebin
            if hit + 1 < len(crossings):
                crossings[hit+1] = 0
    
    # and return indices of crossings now
    trial_times = np.where(crossings == flip_val)[0]
    return trial_times

def smooth_and_detrend_phdiode(phdiode_trace, subsample=400,
        sigma=5, trend_factor=500, slow=False):
    '''
    perform smoothing and 'detrending' (subtracting out a
    much smoother version for long-timescale trends, since I
    can't get a highpass filter working)

    also subsample since it's way higher resolution than needed
    (which makes smoothing really slow)

    by trial and error found to be pretty good for photodiode trace

    defaults are assuming 400Khz sampling I settled on
    '''
    # 072624 try to deal with 20khz recordings
    if len(phdiode_trace) < 1e8:
        # would be a 20khz recording
        subsample = 40
    if slow:
        # slow presentations, use params for those
        # TODO bit of a sloppy way to handle this
        sigma = 50
        trend_factor = 15000
    subsampled = phdiode_trace[::subsample]
    smoothed = gaussian_filter(subsampled, sigma)
    #more_sub = smoothed[::100]
    # TODO make this work for both fast and slow presentations!
    # ideally without a 3000-sigma frame gaussian filter -- slow
    trend = gaussian_filter(smoothed, trend_factor)

    return smoothed - trend

def get_phdiode_crossings(phdiode_trace, threshold=None):
    '''
    get trial times for a single session from the photodiode trace
    '''
    # subsample cause histogram too slow otherwise
    if threshold is None:
        # eyeball it
        plt.figure()
        plt.hist(phdiode_trace, bins=100)
        plt.xlabel('voltage')
        plt.title('histogram of photodiode trace')
        plt.show()
        threshold = float(input('voltage threshold for trials: '))

    return get_crossings(phdiode_trace, threshold)

def get_trial_idxs(imaging_trace, phdiode_trace, threshold=None, subsample=400,
        sigma=5, trend_factor=500, imaging_threshold=3.0, slow=False,
        camera_trace = None):
    '''
    combine smooth_and_detrend_phdiode and get_crossings_session
    to get trial start indices from the raw trace. using default args

    also combine with imaging frame time series
    '''
    # 072624 bit hacky (changes in two places) for 20KHz sessions
    if len(phdiode_trace) < 1e8:
        subsample = 40
    # photodiode requires some tricky processing
    filtered_trace = smooth_and_detrend_phdiode(phdiode_trace,
            subsample=subsample, sigma=sigma, trend_factor=trend_factor,
            slow=slow)
    # below requires input, unless I can find a hardcoded threshold
    # that works. or mathematically determine one. TODO I guess
    trial_idxs = get_phdiode_crossings(filtered_trace, threshold)
    trial_times = trial_idxs * subsample
    print(f'{len(trial_times)} trials detected')

    # now get imaging crossings, easily
    img_times = get_crossings(imaging_trace, imaging_threshold)

    # process camera trace if you have it
    if camera_trace is not None:
        camera_frames = get_camera_frames(camera_trace)
        cam_idxs = np.array([np.argmin(np.abs(img - camera_frames)) for
                             img in img_times])
        # this should be the index of the closest imaging frame
        # for each camera frame
        print(f'first imaging frame at camera frame {cam_idxs[0]}, last at {cam_idxs[-1]}')

    # and trial indices: start frames for each trial
    # this gets the closest frame to image presentation...
    # might want to always round down...
    #breakpoint
    trial_idxs = np.array([np.argmin(np.abs(img_times - trial_time)) for
        trial_time in trial_times])
    if trial_idxs[0] == 0:
        # sometimes this happens, it's not real
        trial_idxs = trial_idxs[1:]
        print(f'removing one incorrect trial at time 0')
    print(f'first trial at frame {trial_idxs[0]}, last at {trial_idxs[-1]}')

    if camera_trace is not None:
        return trial_idxs, cam_idxs
    return trial_idxs

def get_camera_frames(cam_trace, threshold=1.5, frame_less_than=500):
    '''
    get camera frame times. beginnings or ends?
    threshold of 2.0 is quite reliable
    4.0 is always above the signal, used to invert it
    '''
    # main issue here is dealing with the jumps around ends of recordings...
    # want to grab threshold crossing immediately followed by other crossing
    crossings = get_crossings(cam_trace, threshold)
    inv_crossings = get_crossings(cam_trace, threshold, below=False)

    # this detects an extra 8 in each direction corresponding to
    # starts/ends of blocks
    # anyway. want to ditch those
    if crossings[0] == 0:
        # sometimes weird shit in the very first sample?
        crossings = crossings[1:]
    up = crossings[:-1] # ditch last one, fake
    down = inv_crossings[1:] # ditch first one, fake, and align to ups
    diffs = down - up

    real_diffs = diffs < frame_less_than # 500 works for both 200Khz and 20Khz
    # since frames are about 400 200KHz samples apart
    # and other jumps are like 1 million plus

    # now just select those crossings
    real_crossings = up[real_diffs]
    return real_crossings

def translate_timestamps(from_ts, to_ts):
    '''
    translate timestamps of one series to another's indices
    does that make sense? #TODO
    '''
    # inspired by similar use of interp1d in facemap utils
    interp_func = interp1d(to_ts, np.arange(len(to_ts)), kind='nearest')
    # this maps timestamps (shared) to indices of target TS
    # so now just use this to map
    # should fill in NANs where it doesn't fit.
    mapped_ts = interp_func(from_ts)

    return mapped_ts

### BELOW: miscellaneous filtering code used at one point for some dF/F stuff
def butter_lowpass(cutoff, fs, order=5):
    return butter(order, cutoff, fs=fs, btype='low', analog=False)

def butter_lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = lfilter(b, a, data)
    return y

def low_pass_filt(data,cutoff): # cutoff in Hz
    order = 6
    fs = 30.0
    b, a = butter_lowpass(cutoff, fs, order)
    y = butter_lowpass_filter(data, cutoff, fs, order)
    return y
