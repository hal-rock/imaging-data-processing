### convert saved tiffs from facecam to avi, noting dropped framers
### in my experience the recording computer can't make a video on the fly
### (too slow to keep up w/ frames) so need to record tiffs then do this
### but this might not be necessary with a better machine than Wintermute
import ffmpeg
import os
import sys

n_runs = 8

mice = ['37R', '37L']
mousedates = pv_mice + sst_mice

base_dir = '~/data_proc/data/'
subfolder_to_save = '../'
dropped_frame_folder = 'dropped'
for mouse in mice:
    # get mousedates automatically
    # first skip wrong ones:
    if not os.path.isdir(f'data/{mouse}'):
        continue
    # useful if you're recording in 2024
    mousedates = [fname for fname in os.listdir(f'data/{mouse}') if fname.endswith('24')] # drop cellreg directory, mapping

    for date in mousedates:
        dir_name = f'{base_dir}/{mouse}/{date}/facecam/'
        if not os.path.exists(dir_name) or os.path.exists(f'{base_dir}/{mouse}/{date}/face_vid.avi'):
            continue # don't have facecam or already processed
        fnames = os.listdir(dir_name)

        if len(fnames) < 100:
            # frames missing for a few mice, can't bother
            with open('facecam_proc_log.txt', 'a') as f:
                f.write(f'{mouse} {date} facecam files missing, skipping') # log for later checking
            continue

        if not os.path.exists(dir_name + subfolder_to_save):
            os.mkdir(dir_name + subfolder_to_save)

        # deal with dropped frames by moving them all to a subfolder
        # to later read which frames they were, insert appropriate nans
        # pypylon, for Basler cams like my facecam, records them as empty tiffs
        # so can just detect those based on filesize
        if not os.path.exists(dir_name + dropped_frame_folder):
            os.mkdir(dir_name + dropped_frame_folder)
        os.system(f'find {dir_name} -type f -size -500k -exec mv "{{}}" {dir_name + dropped_frame_folder}/ \;')

        # now do ffmpeg on remaining files, which should complete
        inpts = ffmpeg.input(dir_name + f'/run_*.tif', pattern_type='glob', framerate=20).filter(
            'eq', gamma=2.0
        )
        output = inpts.output(dir_name + f'{subfolder_to_save}/face_vid.avi', vcodec='libx264', crf=0,
                    pix_fmt='yuv420p')
        output.run()
