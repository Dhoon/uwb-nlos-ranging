"""Leave-one-environment-out training of UWBNet (indoor data set).

For each test environment: train on the other three; 15 % of their tag points (all measurements of a point) are
held out for early stopping. Loss = BCE(NLOS) + Gaussian NLL(range error | predicted mean, log variance).
Range error target = measured range - true distance. Scalars are standardized with the training statistics.

python train.py --run cnn                 CIR CNN + scalars (proposed)
python train.py --run mlp --no-cir        scalars only (ablation)
Outputs runs/<run>/: model_<testenv>_seed<s>.pt, pred_<testenv>_seed<s>.npz (p_nlos, delta, logvar per test
measurement, in prepared/<env>.npz order), log.txt
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ENVS, PREP_DIR, run_dir
from model import UWBNet


def load(env):
    return dict(np.load(os.path.join(PREP_DIR, f"{env}.npz")))


def tensors(d, idx, mu, sd):
    return (torch.tensor(d['cir'][idx]), torch.tensor((d['scalars'][idx] - mu) / sd),
            torch.tensor(d['nlos'][idx].astype(np.float32)), torch.tensor((d['rng'] - d['dist'])[idx]))


def concat(ds):
    keys = ('cir', 'scalars', 'nlos', 'rng', 'dist', 'point')
    out = {k: np.concatenate([d[k] for d in ds]) for k in keys}
    out['group'] = np.concatenate([d['point'].astype(np.int64) + 1000 * i for i, d in enumerate(ds)])
    return out


def loss_fn(out, y_nlos, y_err):
    logit, delta, logvar = out
    bce = F.binary_cross_entropy_with_logits(logit, y_nlos)
    nll = 0.5 * (logvar + (y_err - delta) ** 2 * torch.exp(-logvar)).mean()
    return bce + nll, bce, nll


@torch.no_grad()
def predict(net, cir, sc, bs=4096):
    net.eval()
    outs = [net(cir[i:i + bs], sc[i:i + bs]) for i in range(0, len(sc), bs)]
    return [torch.cat([o[k] for o in outs]) for k in range(3)]


def train_fold(args, test_env, seed, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = concat([load(e) for e in ENVS if e != test_env])
    groups = np.unique(tr['group'])
    val_g = rng.choice(groups, int(0.15 * len(groups)), replace=False)
    is_val = np.isin(tr['group'], val_g)
    i_tr, i_va = np.where(~is_val)[0], np.where(is_val)[0]
    mu, sd = tr['scalars'][i_tr].mean(0), tr['scalars'][i_tr].std(0) + 1e-6
    # range-error outliers (failed ranging) are clipped for the regression target only
    tr['dist'] = np.where(np.abs(tr['rng'] - tr['dist']) > args.clip, tr['rng'] - np.sign(tr['rng'] - tr['dist']) * args.clip, tr['dist'])
    Ctr, Str, Ntr, Etr = tensors(tr, i_tr, mu, sd)
    Cva, Sva, Nva, Eva = tensors(tr, i_va, mu, sd)
    net = UWBNet(Str.shape[1], use_cir=not args.no_cir)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    best, best_state, wait = np.inf, None, 0
    log(f"[{test_env} s{seed}] train {len(i_tr)} val {len(i_va)} params {sum(p.numel() for p in net.parameters())}")
    for ep in range(args.epochs):
        t0 = time.time()
        net.train()
        perm = torch.randperm(len(Ntr))
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            loss, _, _ = loss_fn(net(Ctr[b], Str[b]), Ntr[b], Etr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        out = predict(net, Cva, Sva)
        vl, vb, vn = (x.item() for x in loss_fn(out, Nva, Eva))
        acc = ((out[0] > 0).float() == Nva).float().mean().item()
        mae = (Eva - out[1]).abs().median().item()
        log(f"[{test_env} s{seed}] ep {ep + 1:2d} train {tot / len(Ntr):.4f} val {vl:.4f} (bce {vb:.4f} nll {vn:.4f}) "
            f"val_acc {acc:.3f} val_med|err-delta| {mae:.3f} m {time.time() - t0:.0f}s")
        if vl < best - 1e-4:
            best, best_state, wait = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    net.load_state_dict(best_state)
    d = dict(run=args.run, n_scalar=Str.shape[1], use_cir=not args.no_cir, mu=mu, sd=sd, state=best_state)
    out_dir = run_dir(args.run)
    torch.save(d, os.path.join(out_dir, f"model_{test_env}_seed{seed}.pt"))
    te = load(test_env)
    Cte, Ste, Nte, Ete = tensors(te, np.arange(len(te['rng'])), mu, sd)
    logit, delta, logvar = predict(net, Cte, Ste)
    p = torch.sigmoid(logit).numpy()
    np.savez_compressed(os.path.join(out_dir, f"pred_{test_env}_seed{seed}.npz"), p_nlos=p, delta=delta.numpy(),
                        logvar=logvar.numpy())
    err = te['rng'] - te['dist']
    log(f"[{test_env} s{seed}] TEST nlos_acc {((p > 0.5) == te['nlos']).mean():.3f} "
        f"range |err| median raw {np.median(np.abs(err)):.3f} -> corrected {np.median(np.abs(err - delta.numpy())):.3f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--no-cir', action='store_true')
    ap.add_argument('--envs', nargs='+', default=ENVS, help='test environments (folds)')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=6)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--clip', type=float, default=3.0, help='|range error| clip of the regression target (m)')
    ap.add_argument('--threads', type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    f = open(os.path.join(run_dir(args.run), 'log.txt'), 'a', encoding='utf-8')

    def log(m):
        print(m, flush=True)
        f.write(m + '\n')
        f.flush()

    log(f"args {vars(args)}")
    for s in args.seeds:
        for e in args.envs:
            train_fold(args, e, s, log)


if __name__ == '__main__':
    main()
