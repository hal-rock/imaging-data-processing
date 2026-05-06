### run sessions through suite2p with a particular ops file
### can put this in a bash script to batch over sessions
### or tweak the python script to loop over your sessions instead
import numpy as np
import sys
import os

from suite2p.run_s2p import run_s2p

if len(sys.argv) == 5:
    # this is just how I choose to organize my data
    ops_file = sys.argv[1]
    drive_name = sys.argv[2]
    mouse = sys.argv[3]
    date = sys.argv[4]

    # different options for smoothing etc are better for (viral) gCAMP6f and 8s
    # the 6f ops here were largely tuned by Gabriella Wheeler Fox
    ops = np.load(ops_file, allow_pickle=True).item()
    # I record all my main tiffs (one per chunk, 8 chunks per session)
    # in a subdirectory 'runs', of the main directory for that recording session
    # while other scans sit in the main directory
    # we want suite2p only picking up on the runs
    dir_name = f'{drive_name}{mouse}/{date}/runs/'

    # check to not overwrite already-run session
    s2p_name = f'{dir_name}/suite2p/plane0/spks.npy'
    if not os.path.exists(s2p_name):
        db = {'data_path': [dir_name], 'num_workers': 5}
        run_s2p(ops=ops, db=db)
    else:
        print('suite2p already run here...')
else:
    # minimal error handling
    print('usage: python run_suite2p.py <ops_file> <data_drive> <mouse> <date>')
