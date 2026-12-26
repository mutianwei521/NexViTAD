"""Temporal drift on the timestamped production crops (names carry a 14-digit time stamp).

For every defect class with enough timestamped crops:
  fixed bank     : 50 OK windows of the FIRST month (the references collected at deployment)
  monthly bank   : 50 OK windows of the SAME month, those crops removed from the test set
Both are evaluated month by month (OK vs NG windows of the same crop). Uses the cached DINOv2 window tokens of
fpc_windows.py (cache_res<res>/), so nothing but the distance computation runs here.
Usage: python fpc_drift.py [--res 224]
"""
import os, sys, re, csv, json, argparse, collections
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_standard as e
import fpc_windows as fw

TS = re.compile(r'_(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})_PCS')
DEV = 'cuda'
N_SEEDS = 3


@torch.no_grad()
def main(res, n_bank):
    wins = fw.build_windows()
    cache = os.path.join(fw.OUTD, f'cache_res{res}')
    names = json.load(open(os.path.join(cache, 'names.json')))
    assert names == [r['path'] + '|' + str(r['ok']) for r in wins], 'cache does not match the window list'
    tok_ok = np.load(os.path.join(cache, 'ok.npy')); tok_ng = np.load(os.path.join(cache, 'ng.npy'))
    inside = np.array([fw.grid_geometry(res, r['side'], r['ng'][0], r['ng'][1], r['box'])[1] for r in wins])
    month = []
    for r in wins:
        m = TS.search(r['image'])
        month.append(f'{m.group(1)}-{m.group(2)}' if m else None)
    month = np.array(month)
    rows = []
    for c in range(7):
        ids = np.array([i for i, r in enumerate(wins) if r['class'] == c])
        ts = ids[month[ids] != None]
        if len(ts) < 400:
            print(f'{fw.CLASSES[c]}: {len(ts)} timestamped crops, skipped'); continue
        months = sorted(set(month[ts]))
        print(f'\n{fw.CLASSES[c]}: {len(ts)} timestamped crops in {len(months)} months ({months[0]} .. {months[-1]})')
        TO, TN, IN = tok_ok[ts], tok_ng[ts], inside[ts]
        # fixed bank from the first month that has enough crops
        first = months[[k for k, mo in enumerate(months) if (month[ts] == mo).sum() >= n_bank][0]]
        rng = np.random.RandomState(0)
        first_ids = np.where(month[ts] == first)[0]
        print(f'  fixed bank: {n_bank} OK windows from {first}, {N_SEEDS} draws (bank crops removed from every test month)')
        picks = [rng.choice(first_ids, n_bank, replace=False) for _ in range(N_SEEDS)]   # one draw per seed: the bank and the crops to exclude
        bank_fixed = [TO[p].reshape(-1, 384) for p in picks]
        excl = [set(p.tolist()) for p in picks]
        print('  month     n   AUROC fixed (centred)   AUROC monthly (centred)   paired fixed   paired monthly')
        for mo in months:
            pos = np.where(month[ts] == mo)[0]
            if len(pos) < n_bank + 30:
                continue
            auc = lambda a, b: e.auc_ap(torch.from_numpy(np.r_[a, b]).to(DEV), torch.from_numpy(np.r_[np.zeros(len(a)), np.ones(len(b))]).to(DEV))[0]
            fx, mo_ = [], []
            for s_ in range(N_SEEDS):
                keep = np.array([i for i in pos if i not in excl[s_]])          # fixed bank: its crops never tested
                so_f, _, xo = fw.score(TO[keep], bank_fixed[s_], res); sn_f, _, xn = fw.score(TN[keep], bank_fixed[s_], res)
                fx.append((auc(so_f, sn_f), auc(xo[:, 2], xn[:, 2]), float(np.mean(sn_f > so_f))))
                pick = rng.choice(pos, min(n_bank, len(pos)), replace=False)
                rest = np.setdiff1d(pos, pick)
                bank_m = TO[pick].reshape(-1, 384)
                so_m, _, xo = fw.score(TO[rest], bank_m, res); sn_m, _, xn = fw.score(TN[rest], bank_m, res)
                mo_.append((auc(so_m, sn_m), auc(xo[:, 2], xn[:, 2]), float(np.mean(sn_m > so_m))))
            f, m = np.mean(fx, 0), np.mean(mo_, 0)
            rows.append({'class': fw.CLASSES[c], 'month': mo, 'n': int(len(pos)), 'n_test': int(len(rest)), 'n_monthly_bank': int(len(rest)),
                         'auc_fixed': float(f[0]), 'auc_fixed_std': float(np.std([x[0] for x in fx])), 'paired_fixed': float(f[2]),
                         'auc_fixed_centred': float(f[1]),
                         'auc_monthly': float(m[0]), 'auc_monthly_std': float(np.std([x[0] for x in mo_])), 'paired_monthly': float(m[2]),
                         'auc_monthly_centred': float(m[1])})
            print(f'  {mo}  n={len(pos):4d} test={len(rest):4d}   {100 * f[0]:6.2f} ± {100 * np.std([x[0] for x in fx]):4.1f} ({100 * f[1]:5.1f}c)   '
                  f'{100 * m[0]:6.2f} ± {100 * np.std([x[0] for x in mo_]):4.1f} ({100 * m[1]:5.1f}c)      {100 * f[2]:5.1f}          {100 * m[2]:5.1f}')
    out = os.path.join(fw.OUTD, f'drift_res{res}.json')
    json.dump(rows, open(out, 'w'), indent=1); print('\nsaved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', type=int, default=224)
    ap.add_argument('--n_bank', type=int, default=50)
    a = ap.parse_args()
    main(a.res, a.n_bank)
