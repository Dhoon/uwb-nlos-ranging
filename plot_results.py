"""Figures of the ranging results -> docs/figures/.

  fig1_nlos_cdf.png        CDF of |range error| of the NLOS measurements (all 4 test environments pooled)
  fig2_env_median.png      median |range error| of the NLOS measurements per test environment, 30 cm target line
  fig3_cir_los_nlos.png    mean CIR magnitude window (|h| / window max) of LOS and NLOS measurements

python plot_results.py --run cnn --base mlp
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config import ENVS, ROOT, WIN_PRE
from evaluate import channel_bias, load, run_pred

FIG_DIR = os.path.join(ROOT, 'docs', 'figures')
COL = {'raw': '#8c8c8c', 'mlp': '#e08a2c', 'cnn': '#2a6fdb'}
LABEL = {'raw': 'Raw range', 'mlp': 'MLP (no CIR)', 'cnn': 'CNN (CIR, proposed)'}
ENV_LABEL = {e: f'Env {i}' for i, e in enumerate(ENVS)}


def errors(run, base):
    """Per environment: |error| of the NLOS measurements for raw / base / run."""
    out = {}
    for env in ENVS:
        d = load(env)
        err = d['rng'] - d['dist']
        m = d['nlos'] == 1
        e = {'raw': np.abs(err[m])}
        for key, r in (('mlp', base), ('cnn', run)):
            pr, _ = run_pred(r, env)
            e[key] = np.abs((err - pr['delta'])[m])
        out[env] = e
    return out


def fig_cdf(E):
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in ('raw', 'mlp', 'cnn'):
        a = np.sort(np.concatenate([E[e][k] for e in ENVS]))
        ax.plot(a, np.arange(1, len(a) + 1) / len(a), color=COL[k], lw=2,
                label=f"{LABEL[k]} (median {np.median(a) * 100:.0f} cm)")
    ax.axvline(0.3, color='k', ls='--', lw=1)
    ax.text(0.31, 0.05, '30 cm', fontsize=9)
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel('|range error| (m)')
    ax.set_ylabel('CDF')
    ax.set_title('NLOS ranging error, unseen environments')
    ax.grid(alpha=.3)
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig1_nlos_cdf.png'), dpi=200)
    plt.close(fig)


def fig_env(E):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(len(ENVS) + 1)
    w = 0.26
    for i, k in enumerate(('raw', 'mlp', 'cnn')):
        v = [np.median(E[e][k]) for e in ENVS]
        v.append(np.mean(v))
        b = ax.bar(x + (i - 1) * w, np.array(v) * 100, w, color=COL[k], label=LABEL[k])
        ax.bar_label(b, fmt='%.0f', fontsize=8, padding=1)
    ax.axhline(30, color='k', ls='--', lw=1, label='Target 30 cm')
    ax.set_xticks(x, [ENV_LABEL[e] for e in ENVS] + ['Mean'])
    ax.set_ylabel('Median |range error| (cm)')
    ax.set_title('NLOS ranging error per test environment')
    ax.set_ylim(0, 80)
    ax.legend(fontsize=8, ncol=2, loc='upper left')
    ax.grid(axis='y', alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig2_env_median.png'), dpi=200)
    plt.close(fig)


def fig_cir():
    d = load(ENVS[0])
    rng = np.random.default_rng(0)
    taps = np.arange(d['cir'].shape[2]) - WIN_PRE
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for lab, name, c in ((0, 'LOS', '#2a9d5c'), (1, 'NLOS', '#d1495b')):
        idx = rng.choice(np.where(d['nlos'] == lab)[0], 5000, replace=False)
        m = d['cir'][idx, 0]
        mu, q1, q3 = m.mean(0), np.quantile(m, .25, 0), np.quantile(m, .75, 0)
        ax.plot(taps, mu, color=c, lw=2, label=name)
        ax.fill_between(taps, q1, q3, color=c, alpha=.15)
    ax.axvline(0, color='k', ls=':', lw=1)
    ax.text(0.5, 0.95, 'first path', fontsize=9)
    ax.set_xlabel('Tap relative to first-path index (1 tap ~ 1 ns)')
    ax.set_ylabel('|h| / window max')
    ax.set_title('CIR around the first path (Env 0, mean and IQR)')
    ax.legend()
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig3_cir_los_nlos.png'), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='cnn')
    ap.add_argument('--base', default='mlp')
    args = ap.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    E = errors(args.run, args.base)
    fig_cdf(E)
    fig_env(E)
    fig_cir()
    print(f"saved figures to {FIG_DIR}")


if __name__ == '__main__':
    main()
