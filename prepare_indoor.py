"""Indoor data set raw CSV -> one npz per environment (prepared/<env>.npz).

Each raw row is one ranging measurement (tag point, anchor, channel, repetition). Kept per measurement:
  cir      (N, 3, WIN) float32  CIR window FP_INDEX-WIN_PRE .. FP_INDEX+WIN_POST-1: |h|, Re h, Im h, divided by the
                                 window's max |h| (shape only; the level is in the scalars)
  scalars  (N, K) float32       see SCALAR_NAMES
  nlos     (N,) int8            label of the data set (1 = NLOS)
  rng      (N,) float32         measured range (m)
  dist     (N,) float32         true 3-D tag-anchor distance (m)
  point    (N,) int16           index of the tag point (measurement folder) within the environment
  anchor   (N,) int8            anchor index 0..7 (A1..A8)
  channel  (N,) int8            UWB channel
  rep      (N,) int8            repetition 0..30
plus tag_xyz (P, 3) (tag coordinates written in the measurement rows; walking_path.csv differs by up to 0.19 m
for some points) and anchor_xyz (8, 3). Rows with range <= 0 (failed ranging) are dropped.

python prepare_indoor.py            all environments (one process each)
"""
import csv
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from config import CHANNELS, ENVS, INDOOR_RAW, PREP_DIR, WIN, WIN_POST, WIN_PRE

SCALAR_NAMES = ['range', 'rss', 'rss_fp', 'rss_minus_fp', 'log_fp1', 'log_fp2', 'log_fp3', 'log_stdev_noise',
                'log_cir_power', 'log_max_noise', 'log_rxpacc', 'fp_frac'] + [f'ch{c}' for c in CHANNELS]
C0 = 26   # first CIR column


def parse_row(r):
    fp = int(round(float(r[10])))
    lo, hi = fp - WIN_PRE, fp + WIN_POST
    n_taps = len(r) - C0
    h = np.zeros(WIN, dtype=np.complex64)
    a, b = max(lo, 0), min(hi, n_taps)
    h[a - lo:b - lo] = [complex(x.strip('()')) for x in r[C0 + a:C0 + b]]
    m = np.abs(h)
    s = m.max() or 1.0
    cir = np.stack([m / s, h.real / s, h.imag / s])
    rss, rss_fp = float(r[11]), float(r[12])
    fp1, fp2, fp3 = (float(x) for x in r[13:16])
    rxpacc = float(r[19])
    ch = int(r[20])
    sc = [float(r[9]), rss, rss_fp, rss - rss_fp,
          np.log1p(fp1), np.log1p(fp2), np.log1p(fp3), np.log1p(float(r[16])),
          np.log1p(float(r[17])), np.log1p(float(r[18])), np.log1p(rxpacc), fp / n_taps]
    sc += [1.0 if ch == c else 0.0 for c in CHANNELS]
    return cir, sc, ch


def prepare_env(env):
    base = os.path.join(INDOOR_RAW, env)
    anchors = list(csv.reader(open(os.path.join(base, 'anchors.csv'))))[1:]
    anchor_xyz = np.array([[float(v) for v in a[1:4]] for a in anchors], dtype=np.float32)
    names = [a[0] for a in anchors]
    out = {k: [] for k in ('cir', 'scalars', 'nlos', 'rng', 'dist', 'point', 'anchor', 'channel', 'rep')}
    n_skip = n_bad = 0
    tags = []
    for pi, d in enumerate(sorted(glob.glob(os.path.join(base, 'data', '*')))):
        tags.append(None)
        for f in sorted(glob.glob(os.path.join(d, 'ch*_A*.csv'))):
            rows = list(csv.reader(open(f)))[2:]
            for k, r in enumerate(rows):
                try:
                    tag = np.array([float(v) for v in r[2:5]], dtype=np.float32)
                    anc = np.array([float(v) for v in r[5:8]], dtype=np.float32)
                    cir, sc, ch = parse_row(r)
                except (ValueError, IndexError):
                    n_skip += 1
                    continue
                if tags[pi] is None:
                    tags[pi] = tag
                elif np.abs(tags[pi] - tag).max() > 1e-6:
                    raise ValueError(f"{d}: tag coordinates differ between rows")
                if float(r[9]) <= 0:
                    n_bad += 1
                    continue
                ai = int(np.argmin(np.abs(anchor_xyz - anc).sum(1)))
                out['cir'].append(cir)
                out['scalars'].append(sc)
                out['nlos'].append(1 if r[8].strip().upper() == 'NLOS' else 0)
                out['rng'].append(float(r[9]))
                out['dist'].append(float(np.linalg.norm(tag - anc)))
                out['point'].append(pi)
                out['anchor'].append(ai)
                out['channel'].append(ch)
                out['rep'].append(k)
    tag_xyz = np.array(tags, dtype=np.float32)
    arr = dict(cir=np.array(out['cir'], dtype=np.float32), scalars=np.array(out['scalars'], dtype=np.float32),
               nlos=np.array(out['nlos'], dtype=np.int8), rng=np.array(out['rng'], dtype=np.float32),
               dist=np.array(out['dist'], dtype=np.float32), point=np.array(out['point'], dtype=np.int16),
               anchor=np.array(out['anchor'], dtype=np.int8), channel=np.array(out['channel'], dtype=np.int8),
               rep=np.array(out['rep'], dtype=np.int8), tag_xyz=tag_xyz, anchor_xyz=anchor_xyz,
               anchor_names=np.array(names), scalar_names=np.array(SCALAR_NAMES))
    os.makedirs(PREP_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(PREP_DIR, f"{env}.npz"), **arr)
    err = arr['rng'] - arr['dist']
    return (f"{env}: {len(arr['rng'])} measurements, points {len(tag_xyz)}, unparsable {n_skip}, range<=0 dropped "
            f"{n_bad}, NLOS {arr['nlos'].mean():.3f}, range error LOS median {np.median(err[arr['nlos'] == 0]):+.3f} "
            f"NLOS median {np.median(err[arr['nlos'] == 1]):+.3f} m")


if __name__ == '__main__':
    with ProcessPoolExecutor(len(ENVS)) as ex:
        for msg in ex.map(prepare_env, ENVS):
            print(msg, flush=True)
