### a helper function for loading the cross-registered green and red channel scans
### used for labeling the inhibitory cells
import numpy as np
import scipy
import matplotlib.pyplot as plt
import skimage
import skimage.io as skio
import os

from suite2p.registration.rigid import phasecorr, phasecorr_reference, shift_frame

def load_red_series(day_fld, hires=True, s=0.05, hires_only=True, green=False,
                    keep_hires=False, unweave_frames=False):
    '''
    load in all the red channel data you can
    weight average by dwell time * n_frames or something close to it

    also include green channel to cross-register with suite2p

    kind of finicky...
    '''
    fnames = os.listdir(day_fld)
    red_series = [day_fld + fname for fname in fnames if fname.startswith('1020_series')
            or fname.startswith('1040_series')]
    #red_frames = [skio.imread(series, plugin='tifffile')[:, 1] for
            #series in red_series]
    red_means = []
    red_ts = []
    for series in red_series:
        red_frame = skio.imread(series, plugin='tifffile')#[:, 1]
        red_means.append(red_frame.mean(0))
        red_ts.append(red_frame.shape[0])


    if hires_only:
        # only took hires, at start of recording, don't need to correlate with
        # lowres scan at beginning
        red_means = []
        red_ts = []
        hires_series = [day_fld + fname for fname in fnames
            if ('hires' in fname or 'highres' in fname) and 'series' in fname]
        print(hires_series)
        for series in hires_series:
            red_frame = skio.imread(series, plugin='tifffile')#[:, 1]
            # some setting in scanimage interleaves the red and green frames
            # so they're even and odd
            # I forget what exactly...
            if unweave_frames:
                idxs = np.arange(0, red_frame.shape[0], 2) + 1
                red_only_frame = red_frame[idxs]
                green_only_frame = red_frame[idxs - 1]
                red_frame = np.stack([green_only_frame, red_only_frame], axis=1)
            print(red_frame.shape)
            if not keep_hires:
                red_mean = skimage.transform.rescale(red_frame.mean(0), (1, 0.5, 0.5))
            else:
                red_mean = red_frame.mean(0) # still take mean across time
            # since I take these at the end, need to translate them to lowres means
            # this encodes the assumption I took lowres series as well
           
            red_means.append(red_mean)
            red_ts.append(red_frame.shape[0] * 2) # *2 because each frame double length
    elif hires:    # compute fourier-transformed (or something) image for registering with later series
        lowres_reference = phasecorr_reference(red_means[0][1], 1.2) # 1.2 sigma is fine
        hires_series = [day_fld + fname for fname in fnames
                if fname.startswith('hires_1020_series') or
                fname.startswith('hires_1040_series')]
        for series in hires_series:
            red_frame = skio.imread(series, plugin='tifffile')#[:, 1]
            red_mean = skimage.transform.rescale(red_frame.mean(0), (1, 0.5, 0.5))
            # since I take these at the end, need to translate them to lowres means
            # this encodes the assumption I took lowres series as well
            ymax, xmax, _ = phasecorr(red_mean[np.newaxis, 1], lowres_reference, 0.1, 0)
            red_mean = np.array([shift_frame(channel, ymax[0], xmax[0]) for
                channel in [red_mean[0], red_mean[1]]])

            red_means.append(red_mean)
            red_ts.append(red_frame.shape[0] * 2) # *2 because each frame double length

    # concatenate all together, weighted by time
    print(red_means[0].shape)
    full_mean = np.average(red_means, axis=0, weights=red_ts)
    print(full_mean.shape)
    red_mean = full_mean[1] - s * full_mean[0]# drop green now, maybe don't need it

    if not green:
        return red_mean
    else:
        return red_mean, full_mean[0]
