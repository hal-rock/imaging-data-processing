### classify cells vs non-cell ROIs from suite2p outputs
### these are simple classifiers on various parametric features of cell shape/response
### fit automatically by suite2p to manual curations I performed
### separately for GCaMP6f and 8s
import numpy as np
import os
import shutil
import matplotlib.pyplot as plt

from suite2p.classification.classify import classify

# probably nobody's using 6f any more going forward but just in case
classifier_file = './8s_120524_classifier.npy'
#classifier_file = './6f_121124_classifier.npy'

mice = ['37R'] # for example
base_path = '/home/halrockwell/data_proc/data/'
for mouse in mice:
    dates = os.listdir(f'{base_path}{mouse}/')
    dates = [d for d in dates if len(d) == 6] # a new silly way to exclude the non-date entries
    for date in dates:
        s2p_dir = f'{base_path}{mouse}/{date}/runs/suite2p/plane0/'

        # backup old cell labels just in case
        iscell_file = f'{s2p_dir}iscell.npy'
        iscell_backup = f'{s2p_dir}orig_iscell.npy'
        shutil.copy2(iscell_file, iscell_backup)

        # load stat file and classify it
        stat = np.load(f'{s2p_dir}stat.npy', allow_pickle=True)
        new_iscell = classify(stat, classifier_file) # default keys presumably

        # and save new iscell
        np.save(iscell_file, new_iscell)

        # now plot cell and non-cell rois
        iscell_bin = new_iscell[:, 0] # just get the binary yes/no
        cell_img = np.zeros((512, 512))
        noncell_img = np.zeros((512, 512))
        for roi in range(len(stat)):
            if iscell_bin[roi]:
                cell_img[stat[roi]['ypix'], stat[roi]['xpix']] = 1
            else:
                noncell_img[stat[roi]['ypix'], stat[roi]['xpix']] = 1

        fig, axs = plt.subplots(1, 2)
        axs[0].imshow(cell_img)
        axs[1].imshow(noncell_img)
        axs[0].set_title('cells')
        axs[1].set_title('noncells')
        plt.savefig(f'{base_path}{mouse}/{date}/cell_classification.png')
        plt.close()
