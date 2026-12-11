"""Ranging error of the test environments (leave-one-environment-out), with and without the network.

Error of a measurement = |corrected range - true distance|. Methods:
  raw          measured range
  cal          range - per-channel bias (median LOS range error of the 3 training environments)
  <run>        range - delta (network of runs/<run>, mean over the seeds found)
  <run>+gate   cal where the network says LOS (p_nlos <= 0.5), range - delta where it says NLOS
Subsets by the data set label: NLOS (shadow), LOS, all.

python evaluate.py --runs cnn mlp           -> runs/<first run>/ranging_summary.csv
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from config import ENVS, PREP_DIR, RUNS_DIR


def load(env):
    return np.load(os.path.join(PREP_DIR, f"{env}.npz"))


def channel_bias(test_env):
    """Per-channel median LOS range error over the other environments."""
    err, ch = [], []
    for e in ENVS:
        if e != test_env:
            d = load(e)
            m = d['nlos'] == 0
            err.append((d['rng'] - d['dist'])[m])
            ch.append(d['channel'][m])
    err, ch = np.concatenate(err), np.concatenate(ch)
    return {int(c): float(np.median(err[ch == c])) for c in np.unique(ch)}


def run_pred(run, env):
    """Seed-mean p_nlos and delta of one run, and the number of seeds."""
    fs = sorted(glob.glob(os.path.join(RUNS_DIR, run, f"pred_{env}_seed*.npz")))
    if not fs:
        return None, 0
    P = [np.load(f) for f in fs]
    return dict(p_nlos=np.mean([p['p_nlos'] for p in P], 0), delta=np.mean([p['delta'] for p in P], 0)), len(fs)


def metrics(a):
    return dict(n=len(a), median=np.median(a), mean=a.mean(), rmse=np.sqrt((a ** 2).mean()),
                p90=np.quantile(a, .9), within_30cm=(a <= .3).mean(), within_20cm=(a <= .2).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    args = ap.parse_args()
    rows = []
    for env in ENVS:
        d = load(env)
        err = d['rng'] - d['dist']
        b = np.vectorize(channel_bias(env).get)(d['channel'])
        est = {'raw': err, 'cal': err - b}
        for r in args.runs:
            pr, n = run_pred(r, env)
            if pr is None:
                continue
            est[r] = err - pr['delta']
            est[f"{r}+gate"] = np.where(pr['p_nlos'] > 0.5, err - pr['delta'], err - b)
            print(f"{env} {r}: {n} seeds, NLOS acc {((pr['p_nlos'] > 0.5) == d['nlos']).mean():.3f}")
        for sub, m in (('NLOS', d['nlos'] == 1), ('LOS', d['nlos'] == 0), ('all', np.ones(len(err), bool))):
            for k, e in est.items():
                rows.append(dict(env=env, subset=sub, method=k, **metrics(np.abs(e[m]))))
    D = pd.DataFrame(rows)
    order = list(dict.fromkeys(D.method))
    for sub in ('NLOS', 'all', 'LOS'):
        s = D[D.subset == sub]
        print(f"\n== {sub}: |range error| (m), mean over the 4 test environments")
        print(s.groupby('method')[['median', 'rmse', 'p90', 'within_30cm', 'within_20cm']].mean().loc[order].round(3).to_string())
        print(s.pivot_table(index='method', columns='env', values='median').loc[order].round(3).to_string())
    out = os.path.join(RUNS_DIR, args.runs[0], 'ranging_summary.csv')
    D.to_csv(out, index=False, float_format='%.4f')
    print(f"\nsaved {out}")


if __name__ == '__main__':
    main()
