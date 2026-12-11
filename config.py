"""Paths and constants shared by the scripts."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

# Indoor UWB positioning data set (DW1000, 4 environments, 8 anchors, 6 channels, 31 repetitions per point)
INDOOR_RAW = r"C:\Users\icons\Documents\연구\내 논문\26expertSystem\code\data\data_set\raw_data"
ENVS = ['environment0', 'environment1', 'environment2', 'environment3']
CHANNELS = [1, 2, 3, 4, 5, 7]

# Prepared arrays (prepare_indoor.py) and run outputs
PREP_DIR = os.path.join(ROOT, 'prepared')
RUNS_DIR = os.path.join(ROOT, 'runs')

# CIR window around the first-path index FP_INDEX (taps)
WIN_PRE = 16
WIN_POST = 48
WIN = WIN_PRE + WIN_POST

TAG_HEIGHT = 1.2   # all tag positions of the indoor set are at z = 1.2 m (2-D positioning with known height)


def run_dir(run, sub=''):
    d = os.path.join(RUNS_DIR, run, sub)
    os.makedirs(d, exist_ok=True)
    return d
