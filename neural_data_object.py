### class that organizes the data for a day, after preprocessing
### this is the main driver for later analysis scripts
### and bundles in various commonly-used analyses
### it's kind of a mess because of that
import os
import numpy as np
import tifffile
import cv2
import matplotlib.pyplot as plt

from scipy.stats import ttest_rel, pearsonr
from scipy.ndimage import gaussian_filter
from utils import get_trial_idxs, low_pass_filt
from suite2p.extraction.dcnv import preprocess

# I think I import these in other files sometimes
std_f_before = 30
std_f_after = 60

class NeuralData():
    def __init__(self, mouse, date, base_name='~/data_proc/data/',
            resp_start=std_f_before, resp_end=std_f_after,
            grey_start=2, grey_end=28,
            dff_spks=False, use_red_spks=False):
        '''
        docs
        '''
        # in case you want to reference it later
        self.mouse = mouse
        self.date = date
        # params for defining start/end of response
        # to allow wiggle room for spike timing errors etc.
        self.resp_start = resp_start
        self.resp_end = resp_end
        self.grey_start = grey_start
        self.grey_end = grey_end

        # locate where all the data is stored/will be stored
        self.base_dir = f'{base_name}{mouse}/{date}/'
        if not os.path.isdir(self.base_dir):
            print(f'base folder {self.base_dir} does not exist...')
            # raise some kind of error maybe for these
        self.facecam_dir = f'{self.base_dir}facecam/'
        if not os.path.isdir(self.facecam_dir):
            print(f'facecam folder {self.facecam_dir} not present, facecam files not copied over?')
        # facecam stats, loaded in when the relevant function is called
        # instead of on init, since they're kind of heavy I think?
        self.motion = None
        self.motSVD = None
        self.movSVD = None

        # assuming run_suite2p already run
        self.s2p_dir = f'{self.base_dir}runs/suite2p/plane0/'
        if not os.path.isdir(self.s2p_dir):
            print(f'suite2p folder {self.s2p_dir} does not exist, run suite2p')

        # assuming proc dir already created in process_data or other script
        self.proc_dir = f'{self.base_dir}proc/'
        if not os.path.isdir(self.proc_dir):
            print(f'proc folder {self.proc_dir} does not exist, run processing first')

        # assuming label_red_cells or similar already run
        if os.path.exists(f'{self.proc_dir}red_labels.npy'):
            self.red_labels = np.load(f'{self.proc_dir}red_labels.npy')
        else:
            print("not loading red labels since they don't exist")

        # now start loading in data
        self.iscell = np.load(self.s2p_dir + 'iscell.npy')[:, 0].astype(bool)
        # modified 022025 to get re-extracted F values
        self.F = np.load(self.s2p_dir + 'F_cells.npy')#[self.iscell]
        self.Fneu = np.load(self.s2p_dir + 'Fneu_cells.npy')#[self.iscell]
        # 012025 new processing setup, only ever wanna use cascades spikes
        # and the only non-trial-aligned ones are saved here
        if dff_spks:
            spks_file = self.s2p_dir + 'allen_dff_cascade_spks.npy'
        else:
            spks_file = self.s2p_dir + 'cascade_spks.npy'
        dff_file = self.s2p_dir + 'allen_dff_cells.npy'
        if os.path.exists(dff_file):
            self.proper_dff = np.load(dff_file)
        else:
            self.proper_dff = None
        if os.path.exists(spks_file):
            self.spks = np.load(spks_file)
        
        # load in separate red spikes
        # if using separate I-only cascade model for inhibitory cells
        # which I wouldn't particularly recommend
        if use_red_spks:
            assert self.red_labels is not None # would just not exist I think
            assert dff_spks # red spikes are dff only
            red_spks = np.load(self.s2p_dir + 'red_allen_dff_cascade_spks.npy')
            red_spks_tr = np.load(self.proc_dir + 'red_allen_dff_casc_spks.npy')
            self.spks[self.red_labels] = red_spks
            # fill in spks_tr later when that's loaded in

        # not sure I need ops but stat contains ROI positions -- important
        # ops is a dict when item is called to take it out
        if os.path.exists(self.s2p_dir + 'ops.npy'):
            self.ops = np.load(self.s2p_dir + 'ops.npy', allow_pickle=True).item()
        else:
            print("ops file doesn't exist... did reg_metrics delete it? :(")
        # stat is an nparray of dicts, one for each ROI
        self.stat = np.load(self.s2p_dir + 'stat.npy', allow_pickle=True)[self.iscell]

        # now, processed data -- trials etc.
        if dff_spks:
            # I named the trial-aligned spikes file poorly...
            self.spks_tr = np.load(self.proc_dir + 'newropil_dff_casc_spks.npy')
            if use_red_spks:
                self.spks_tr[self.red_labels] = red_spks_tr
        else:
            # here too...
            self.spks_tr = np.load(self.proc_dir + 'spks.npy')

        # only loading dF/F if done with the Allen method I guess
        # tho the bad (kinda) suite2p one can be calculated below...
        if self.proper_dff is not None:
            self.trial_idxs = np.load(self.proc_dir + 'trial_idxs.npy')
            self.dF_tr = np.array([self.proper_dff[:, t-std_f_before:t+std_f_after] for t in self.trial_idxs])
            self.dF_tr = np.transpose(self.dF_tr, (1, 0 ,2))
        if os.path.exists(self.proc_dir + 'trial_idxs.npy'):
            self.trial_idxs = np.load(self.proc_dir + 'trial_idxs.npy')
            # 103024 cascade spikes. no denoised version. may want to compute and save cascade noise levels...


    def get_dF(self, alpha=1.0, win_baseline=120, sig_baseline=10):
        '''
        return classic dF/F (compute it from scratch)
        '''
        f_minus = self.F - alpha * self.Fneu
        dF = preprocess(f_minus, baseline='maximin', win_baseline=win_baseline, sig_baseline=sig_baseline,
                        fs=30.01)
        return dF

    def get_snrs(self, alpha=1.0, win_baseline=120, sig_baseline=10,
                 cutoff=5):
        '''
        measure of SNR (normalized peak dF/F after (default) 5Hz lowpass filtering)
        for each cell. recomputes dF/F but it's pretty fast
        '''
        dF = self.get_dF(alpha, win_baseline, sig_baseline)
        dF_filt = np.array([low_pass_filt(dF[neu], cutoff) for neu in range(len(dF))])
        dF_norm = dF_filt / np.std(dF_filt, 1, keepdims=True)
        peaks = np.max(dF_norm, axis=1)

        return peaks
    
    def denoised_snr(self, alpha=1.0, win_baseline=120, sig_baseline=10):
        '''
        073124 alternative SNR metric based on R2 of 'denoised' trace
        needs that to have been loaded with 'new' spikes
        '''
        denoised = self.new_denoised
        dF = self.get_dF(alpha=alpha, win_baseline=win_baseline, sig_baseline=sig_baseline)
        leftover_var = np.mean((dF - denoised) ** 2, axis=1)
        base_var = np.var(dF, axis=1)
        r2s = 1 - (leftover_var / base_var)

        return r2s

    def get_trial_responses(self, dF=False, l=None, only_idxs=None):
        '''
        get stimulus-length list of trial-by-trial spiking responses

        also returns the unique stimulus values
        '''
        unique_stim = np.unique(self.stim_info, axis=1)
        relevant_resps = self.dF_tr if dF else self.l0_spks_tr if l == 0 else self.l1_spks_tr if l == 1 else self.spks_tr
        stim_info = np.copy(self.stim_info)

        if only_idxs is not None:
            # indices of trials to consider
            # pretty sure if this contains none of a particular stimulus
            # it'll still be in the list returned, just empty... which we want
            # tho it would later be dropped out in norm_trial_responses... so bit confusing
            stim_info = stim_info[:, only_idxs]
            unique_stim = np.unique(stim_info, axis=1)
            #print(relevant_resps.shape)
            #print(only_idxs.shape)
            relevant_resps = relevant_resps[:, only_idxs]
            #print(relevant_resps.shape)

        stim_responses = []
        for stim_idx in range(unique_stim.shape[1]):
            # matching orientation (first row) and plaid status (second row)
            idxs = np.all(stim_info == unique_stim[:, stim_idx][:, np.newaxis], axis=0) # handle potential third row of contrast/off-ortho
            resps = relevant_resps[:, idxs]
            stim_responses.append(resps)
        
        #print(unique_stim.T)
        #print(unique_stim.T.shape)

        return stim_responses, unique_stim.T

    def get_norm_trial_responses(self, dF=False, l=None, only_idxs=None, enforce_equal=False):
        '''
        get trial-by-trial responses for the normalization-related stimuli only

        also returns the unique stimulus values
        '''
        responses, stimuli = self.get_trial_responses(dF=dF, l=l, only_idxs=only_idxs)

        filtered_resps = []
        filtered_stim = []
        for stim_idx in range(stimuli.shape[0]):
            ori, plaid = stimuli[stim_idx][:2]
            if plaid == 1 or 1 in stimuli[stimuli[:, 0] == ori] or 1 in stimuli[stimuli[:, 0] == ori - 90]:
                filtered_resps.append(responses[stim_idx])
                filtered_stim.append(stimuli[stim_idx])

        # added 021125 to make last february mice have equal numbers of trials per stimulus
        # simplifying analysis greatly
        # just throw out the extra trials :P
        if enforce_equal:
            stim_counts = [r.shape[1] for r in filtered_resps]
            min_count = np.min(stim_counts)
            filtered_resps = [r[:, :min_count] for r in filtered_resps]

        return filtered_resps, np.array(filtered_stim)
    
    def get_osis(self, dF=False, l=None, only_idxs=None, circvar=True):
        '''
        orientation selectivity index from mazurek et al 2014,
        circular variance based if circvar, else simpler index
        based on max, min responses to gratings, to compare with other papers
        '''
        resps, stims = self.get_trial_responses(dF=dF, l=l, only_idxs=only_idxs)
        # ends up N x C with C conditions, N neurons
        ori_resps = np.array([resp[:, :, self.resp_start:self.resp_end].mean((1, 2)) for \
                     resp, stim in zip(resps, stims) if stim[1] == 0]).T
        oris = stims[stims[:, 1] == 0, 0]
        
        if circvar:
            # compute l_ori as in mazurek 2014
            top = ori_resps.dot(np.exp(2 * 1j * oris)) # 1j is i
            bot = ori_resps.sum(1)
            l_ori = np.abs(top / bot)
        else:
            # OSI from niell 2008 and other papers, (A-B)/(A+B) for pref grating and orthogonal
            _, pref_ori, _, nonpref_ori = self.normalization_indices(only_idxs=only_idxs, return_prefs=True, return_nonpref=True)
            all_resps = np.array([resp[:, :, self.resp_start:self.resp_end].mean((1, 2)) for \
                resp, stim in zip(resps, stims)]) # not just oris as above
            pref_resps = np.diag(all_resps[pref_ori])
            nonpref_resps = np.diag(all_resps[nonpref_ori])
            l_ori = (pref_resps - nonpref_resps) / (pref_resps + nonpref_resps)

        return l_ori

    def signal_corrs(self, vis_resp_only=False, easy=False, dF=False, l=None,
                     ori_only=False):
        '''
        signal corrs raw or from pospilis 2022 paper
        '''
        resps, stims = self.get_norm_trial_responses(dF=dF, l=l, enforce_equal=True) # don't want low-trial stimuli
        if vis_resp_only: # compatibility with other funcs I guess
            idxs = self.vis_responsive_cells(easy=easy)
            resps = [resp[idxs] for resp in resps] # oris only.. why is this here? TODO
            
        if ori_only:
            resps = [resp for resp, stim in zip(resps, stims) if stim[1] == 0] # oris only.. why is this here? TODO
        

        # ends up N x C with C conditions, N neurons
        avg_resps = np.array([resp[:, :, self.resp_start:self.resp_end].mean((1, 2)) for \
                    resp in resps]).T
        #if ori_only:
        #    avg_resps = avg_resps[:, stims[:, 1] == 0] #  leave out plaids -- TODO maybe implement for er_est too
        signal_corrs = np.corrcoef(avg_resps) # that simple?


        return signal_corrs

    def vis_responsive_cells(self, thresh=0.1, easy='both', only_idxs=None):
        '''
        return boolean index of visually responsive cells

        with mean response at least thresh% higher to some main
        stimulus than preceding grey

        if easy, then also statistical test for overall response
        to stimulus. if not, then needs to pass that for some
        particular plaid
        '''
        #resps, stimuli = self.get_norm_trial_responses()
        resps, stimuli = self.get_trial_responses(only_idxs=only_idxs)
        # not up to 30 to allow for some misplacement of spikes
        greys = [resp[:, :, self.grey_start:self.grey_end].mean(2) for resp in resps]
        stims = [resp[:, :, self.resp_start:self.resp_end].mean(2) for resp in resps]
        avg_greys = np.array([resp.mean(1) for resp in greys])
        avg_stim = np.array([resp.mean(1) for resp in stims])

        # check for at least 10% increase to some stimulus on avg
        # vast majority of cells pass this
        any_increases = []
        for stim in range(avg_greys.shape[0]):
            increases = (avg_stim[stim] - avg_greys[stim]) / avg_greys[stim]
            any_increases.append(increases)

        any_increases = np.any(np.array(any_increases) > thresh, axis=0)

        # test for statistically significant response to some grating
        # fewer cells pass this
        # too few!
        # now compute both "easy" (second) and "hard" versions
        any_sig_mods = []
        all_sig_mods = []
        n_oris = np.sum(stimuli[1] == 0)
        #n_oris = stimuli.shape[1]
        for stim in range(stimuli.shape[1]):
            if stimuli[1, stim] == 0:
                #if True:
                # not a plaid, consider
                t_res = ttest_rel(stims[stim], greys[stim], alternative='greater', axis=1)
                any_sig_mods.append(t_res.pvalue * n_oris < 0.05)
        any_sig_mods = np.any(np.array(any_sig_mods), axis=0)
        # combine all stimuli together
        # many more cells pass this... but should they? dubious
        all_stim_resps = np.concatenate(stims, axis=1)
        all_grey_resps = np.concatenate(greys, axis=1)
        t_res = ttest_rel(all_stim_resps, all_grey_resps, alternative='greater', axis=1)
        # misleadingly named here
        all_sig_mods = t_res.pvalue < 0.05

        # return one or either
        if easy == True:
            vis_resp = all_sig_mods
        if easy == False:
            vis_resp = any_sig_mods
        if easy == 'both':
            vis_resp = np.logical_or(any_sig_mods, all_sig_mods)

        return np.logical_and(any_increases, vis_resp)

    def pop_avg_corrs(self, vis_resp_only=True, easy='both', time_vary=False,
                      psth=False, only_cells=None, shuffle=False,
                      only_idxs=None):
        '''
        return noise correlation between cells and the rest of the population's
        average activity

        here vis_resp_only means getting corrs with only vis responsive cells' activity,
        and only getting them for vis responsive cells :/
        '''
        resps, stim = self.get_norm_trial_responses(only_idxs=only_idxs) # don't enforce equal. I guess
        if vis_resp_only:
            vis_resp = self.vis_responsive_cells(easy=easy)
            resps = [r[vis_resp] for r in resps]

        n_stim = len(resps)
        n_neu = len(resps[0])
        all_corrs = np.zeros((n_stim, n_neu))
        for s, resp in enumerate(resps):
            # resp is N x Tr x time
            resp = resp[:, :, self.resp_start:self.resp_end]
            if not time_vary:
                resp = np.nanmean(resp, 2)
            if psth:
                resp = np.nanmean(resp, 1)
            for n in range(n_neu):
                # need to compute all-but avg for each neuron separately to really b fair
                # using cascade spikes, can assume all are on "same scale" so use that
                # maybe should consider z-scoring but even that's not really appropriate
                # for long-tailed rate distributions which I have
                if only_cells is None:
                    cell_mask = np.ones((n_neu,), dtype=bool)
                else:
                    cell_mask = only_cells
                cell_mask[n] = False
                all_but = np.nanmean(resp[cell_mask], 0)
                #all_but = np.nanmean(np.delete(resp, n, axis=0), 0)
                if not shuffle:
                    neu_trace = resp[n]
                else:
                    neu_trace = np.copy(resp[n])
                    np.random.shuffle(neu_trace)
                all_corrs[s, n] = np.corrcoef(all_but.flatten(), neu_trace.flatten())[0, 1]
        return all_corrs

    def noise_correlations(self, vis_resp_only=False, easy=False, logs=False,
                           grand_corr=False, only_idxs=None, only_trials=None,
                           time_vary=False):
        '''
        return noise correlations between cells, separately for each
        stimulus. also list of corresponding stimulus identities
        '''
        resps, stimuli = self.get_norm_trial_responses(only_idxs=only_idxs)
        if vis_resp_only:
            idxs = self.vis_responsive_cells(easy=easy)
            resps = [resp[idxs] for resp in resps]
            if logs:
                resps = [np.log(resp + 0.01) for resp in resps]
        if only_trials is not None:
            resps = [resp[:, only_trials] for resp in resps]

        # compute noise correlations for each stimulus
        noise_corrs = np.empty((len(resps), len(resps[0]), len(resps[0])))
        for i, resp in enumerate(resps):
            # neurons by trials by time
            if time_vary: # not actually average, but varying timesteps
                avg_over_pres = resp[:, :, self.resp_start:self.resp_end].reshape((len(resp), -1))
            else:
                avg_over_pres = resp[:, :, self.resp_start:self.resp_end].mean(2)
            noise_corrs[i] = np.corrcoef(avg_over_pres)
        
        # separately compute all-stimulus corrs if desired
        # by subtracting mean response to each stimulus... is this done?
        # it could be...
        # (note: this is a bad idea and the corrs end up largely reflecting tuning corrs)
        if grand_corr:
            trial_avgs = [resp[:, :, self.resp_start:self.resp_end].mean((1, 2))
                                   for resp in resps]
            avg_sub_resps = [resp[:, :, self.resp_start:self.resp_end].mean(2) - avg.reshape(-1, 1)
                             for resp, avg in zip(resps, trial_avgs)]
            avg_sub_resps = np.concatenate(avg_sub_resps, axis=1)
            grand_corrs = np.corrcoef(avg_sub_resps)
            return noise_corrs, grand_corrs
        
        return noise_corrs

    def spatial_locations(self, vis_resp_only=False, easy=False):
        '''
        return y, x positions for each cell
        '''
        pos = np.array([cell['med'] for cell in self.stat])
        if vis_resp_only:
            pos = pos[self.vis_responsive_cells(easy=easy)]

        return pos

    def normalization_indices(self, vis_resp_only=False, return_prefs=False, return_nonpref=False,
                              only_idxs=None, sub_spont=False, song=False, only_bins=None,
                              dF=False, off_tuned=False, half_c=False):
        '''
        return normalization indices for each cell
        '''
        resps, stimuli = self.get_norm_trial_responses(only_idxs=only_idxs, dF=dF)

        # do half contrast filtering if noted
        if half_c:
            half_cs = stimuli[:, 2] == 1
            resps = [r for i, r in enumerate(resps) if half_cs[i]]
            stimuli = stimuli[half_cs][:, :2]
        else:
            # most of the time do nothing, for half contrast days select just full contrast
            if stimuli.shape[1] == 3:
                full_cs = stimuli[:, 2] == 0
                resps = [r for i, r in enumerate(resps) if full_cs[i]]
                stimuli = stimuli[full_cs][:, :2]
        #print(stimuli)
        #print(stimuli.shape)
        # 041425 change to median from mean for spontaneous
        spont_act = np.median(self.spks_tr[:, :, self.resp_start-20:self.resp_start-10].mean(2), 1)
        if vis_resp_only:
            idxs = self.vis_responsive_cells()
            resps = [resp[idxs] for resp in resps]
            spont_act = spont_act[idxs]
        # ends up stimuli x neurons x time
        avg_resps = np.array([resp.mean(1) for resp in resps])
        ori_resps = avg_resps[stimuli[:, 1] == 0]
        plaid_resps = avg_resps[stimuli[:, 1] == 1]

        # for each neuron, get preferred orientation
        # null is assumed opposite
        # plaid corresponds to orientation + null
        indices = np.empty(avg_resps.shape[1:2])
        pref_oris = np.empty(avg_resps.shape[1:2], dtype=int)
        pref_plaids = np.empty(avg_resps.shape[1:2], dtype=int)
        nonpref_oris = np.empty(avg_resps.shape[1:2], dtype=int)
        for neu in range(avg_resps.shape[1]):
            neu_ori_resps = ori_resps[:, neu, self.resp_start:self.resp_end].mean(1)
            pref_ori = np.argmax(neu_ori_resps)
            # off-tuned plaids -- default to 45 degrees off so defined for 21N, 42N, 44N too
            if off_tuned:
                n_oris = len(neu_ori_resps)
                if n_oris == 8:
                    pref_ori = (pref_ori + 2) % 8
                elif n_oris == 4:
                    pref_ori = (pref_ori + 1) % 4 # hardcoding my  two stimulus sets -- dumb
                else:
                    # I fucked up
                    print('aaaaaaaa')
                    pref_ori = None
            # this assumes my 4 orientations, 2 plaids setup in order
            #if pref_ori == 0 or pref_ori == 2:
            #    pref_plaid = 0
            #else:
            #    pref_plaid = 1
            pref_plaid = np.where(stimuli[stimuli[:, 1] == 1, 0] == stimuli[stimuli[:, 1] == 0, 0][pref_ori])[0]
            if len(pref_plaid) == 0:
                # for oris past 
                pref_plaid = np.where(stimuli[stimuli[:, 1] == 1, 0] == (stimuli[stimuli[:, 1] == 0, 0][pref_ori] - 90))[0]
            #nonpref_ori = (pref_ori + 2) % 4
            pref_plaid = pref_plaid[0] # .item() essentially
            nonpref_ori = np.argmax(stimuli[stimuli[:, 1] == 0, 0] == (stimuli[stimuli[:, 1] == 0, 0][pref_ori] + 90) % 180)
            #nonpref_ori = (stimuli[pref_ori, 0] + 90) % 180 # correct?

            # now can extract responses, compute NI
            if only_bins is not None:
                start_point = self.resp_start + only_bins[0]
                end_point = self.resp_start + only_bins[1]
            else:
                start_point = self.resp_start
                end_point = self.resp_end
            pref_resp = ori_resps[pref_ori, neu, start_point:end_point].mean()
            nonpref_resp = ori_resps[nonpref_ori, neu, start_point:end_point].mean()
            plaid_resp = plaid_resps[pref_plaid, neu, start_point:end_point].mean()
            # subtract spontaneous activity -- grey avged. if required. apparently most papers do this
            if sub_spont:
                pref_resp = pref_resp - spont_act[neu]
                nonpref_resp = nonpref_resp - spont_act[neu]
                plaid_resp = plaid_resp - spont_act[neu]

            if not song:
                indices[neu] = (pref_resp + nonpref_resp - plaid_resp) / (
                        pref_resp + nonpref_resp + plaid_resp)
                #indices[neu] = np.clip(indices[neu], -1, 1) # indices can fall out of -1, 1 if some resps are lower than spontaneous
            else:
                if plaid_resp == 0:
                    indices[neu] = np.nan
                else:
                    indices[neu] = (pref_resp + nonpref_resp) / plaid_resp
            # these being the indices into the resp/stim, in order
            # to use them to index right into corrs etc.
            # should probably be its own function...
            pref_oris[neu] = np.where(stimuli[:, 1] == 0)[0][pref_ori]
            pref_plaids[neu] = np.where(stimuli[:, 1] == 1)[0][pref_plaid]
            nonpref_oris[neu] = np.where(stimuli[:, 1] == 0)[0][nonpref_ori]

        if return_prefs:
            if return_nonpref:
                return indices, pref_oris, pref_plaids, nonpref_oris
            return indices, pref_oris, pref_plaids # might as well since I computed them here
        return indices

    def get_facecam_traces(self, num_pcs=20):
        '''
        load in and return facemap-processed traces. save them to
        self as well (but don't load in on object loading to avoid slowing that down)
        for now, return face motion, the 500 motion SVDs, and the 500 movie SVDs
        '''
        # kind of stupid basic error handling. need to have facecam copied, facemap run
        self.facemap_file = self.base_dir + 'face_vid_proc.npy' # hardcode this? for now...
        if not os.path.isdir(self.facecam_dir) or not os.path.exists(self.facemap_file):
            print('either facecam dir or facemap file missing, make sure everything is in place')
            return None

        # if this has run before, just use those
        # TODO this won't work if you want to rerun with diff num_pcs
        if self.motion is not None and self.motSVD is not None and self.movSVD is not None:
            return self.motion, self.motSVD, self.movSVD

        # deal with the february sessions with shorter recordings
        if self.date.startswith('02') and self.date.endswith('24'):
            imgs_per_block = 6100
        else:
            imgs_per_block = 6340
        imgs_total = imgs_per_block * 8

        # otherwise load in file, keep around for later use
        self.facemap_data = np.load(self.facemap_file, allow_pickle=True).item() # it's a dict
        # need to keep track of which frames are dropped to align with neural data
        # these were taken care of in convert_vids, just need to parse that
        # TODO maybe don't hardcode all these numbers... do they work for feb data? don't think so...
        dropped_fnames = os.listdir(self.facecam_dir + '/dropped/')
        runs = [int(fname[4:6]) for fname in dropped_fnames]
        frames = [int(fname[-9:-4]) for fname in dropped_fnames]
        frame_idxs = [(run - 1) * imgs_per_block + (frame - 1) for run, frame in zip(runs, frames)] # should be correctly 0-indexed

        # set up correctly-aligned data... let's get face motion, motSVD, and movSVD
        motion = np.full((imgs_total,), np.nan)
        motSVD = np.full((imgs_total, 500), np.nan)
        movSVD = np.full((imgs_total, 500), np.nan) # really going overboard hardcoding here
        # mask for values to keep nan
        mask = np.ones((imgs_total,), dtype=bool)
        mask[frame_idxs] = False
        motion[mask] = self.facemap_data['motion'][1]
        motSVD[mask] = self.facemap_data['motSVD'][1]
        movSVD[mask] = self.facemap_data['movSVD'][1]

        # now these are aligned with the cam_idxs
        # but you want to align them with the imaging frames
        # get_cam_idxs.py generated necessary data
        img_times = np.load(f'{self.proc_dir}img_crossings.npy')
        cam_times = np.load(f'{self.proc_dir}cam_crossings.npy')
        cam_frame_dists = np.load(f'{self.proc_dir}cam_frame_dists.npy') # minimum distances -- if too large, throw out that frame

        # need to figure out sampling rate from these... stupid
        med_img_time = np.median(np.diff(img_times))
        if med_img_time < 1000:
            sample_rate = 20000 # KHz, few recordings where I had this set by accident
        else:
            sample_rate = 20000000
        # use that to determine viable distances
        max_distance = 0.05 * sample_rate # 20 Hz camera frames should never be more than 1/20th second from an imaging frame
        bad_frames = cam_frame_dists > max_distance # use this as index for nans
        # but have to interpolate first

        # can only interp one dimension at a time afaict
        motion = np.interp(img_times, cam_times, motion)
        motSVD = np.array([np.interp(img_times, cam_times, motSVD[:, i]) for i in range(num_pcs)]).T
        movSVD = np.array([np.interp(img_times, cam_times, movSVD[:, i]) for i in range(num_pcs)]).T

        # now... set bad frames to nans
        motion[bad_frames] = np.nan
        motSVD[bad_frames] = np.nan
        movSVD[bad_frames] = np.nan

        # and save to self
        # TODO save to disk too? depends how long this takes...
        self.motion = motion
        self.motSVD = motSVD
        self.movSVD = movSVD

        return self.motion, self.motSVD, self.movSVD

    def get_facecam_traces_norm_trials(self, num_pcs=20, enforce_equal=False):
        '''
        get the facecam traces during normalizing stimulus trials
        parallel to the neural responses
        
        using these for partials, maybe other things too
        '''
        # first just get them
        motion, mot, mov = self.get_facecam_traces(num_pcs)

        # now... need to trial-align
        motion_tr = np.array([motion[t-std_f_before:t+std_f_after] for t in self.trial_idxs])
        motion_tr = motion_tr[np.newaxis, :, :] # give it the 1-length axis
        mot_tr = np.array([mot[t-std_f_before:t+std_f_after] for t in self.trial_idxs])
        mot_tr = np.transpose(mot_tr, (2, 0, 1))
        mov_tr = np.array([mov[t-std_f_before:t+std_f_after] for t in self.trial_idxs])
        mov_tr = np.transpose(mov_tr, (2, 0, 1))
        #print(motion_tr.shape)
        #print(mot_tr.shape)
        #print(mov_tr.shape)

        # now, get it sorted by stimuli like in norm_trial_responses
        # guess I'll just copy-paste from there... shitty
        responses, stimuli = self.get_trial_responses()
        #print(responses[0].shape)

        unique_stim = np.unique(self.stim_info, axis=1)
        filtered_traces = [[], [], []]
        trace_types = [motion_tr, mot_tr, mov_tr]
        for stim_idx in range(unique_stim.shape[1]):
            # matching orientation (first row) and plaid status (second row)
            ori, plaid = unique_stim[:, stim_idx]
            idxs = np.logical_and(self.stim_info[0] == unique_stim[0, stim_idx],
                    self.stim_info[1] == unique_stim[1, stim_idx])
            if plaid == 1 or 1 in unique_stim[:, unique_stim[0, :] == ori] or 1 in unique_stim[:, unique_stim[0, :] == ori - 90]:
                for i in range(3):
                    filtered_traces[i].append(trace_types[i][:, idxs])

        if enforce_equal:
            stim_counts = [r.shape[1] for r in filtered_traces[0]]
            min_count = np.min(stim_counts)
            for i in range(3):
                filtered_traces[i] = [r[:, :min_count] for r in filtered_traces[i]]
        
        return filtered_traces[0], filtered_traces[1], filtered_traces[2]
