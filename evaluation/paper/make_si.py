"""Supplementary-only material that needs its own computation:
  * figS1  why "normal image vs defect image" is confounded on the production crops
           (a) cosine similarity of a crop to its nearest other crop, defects vs normals, DINOv2 global features
           (b) linear-probe AUROC "normal vs defect" transcribed from diag_gap.log
  * figS5 / SI_T_localisation.md  where the most anomalous token of an NG window falls
  * SI_T_diagnostics.md, SI_T_lowlevel.md, SI_T_pairing.md  numbers transcribed from diag_gap.log / diag_pair.log
"""
import os, sys, re, json, random
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV); sys.path.insert(0, HERE)
import fpc_windows as fw
import make_figures as mf

EN, MAIN5, MM = mf.EN, mf.MAIN5, mf.MM
plt.rcParams.update(mf.plt.rcParams)
T = os.path.join(HERE, 'tables')
os.makedirs(T, exist_ok=True)


def table(head, body, align=None):
    align = align or ('l' + 'r' * (len(head) - 1))
    out = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join({'l': ':---', 'r': '---:', 'c': ':---:'}[a] for a in align) + '|']
    out += ['| ' + ' | '.join(r) + ' |' for r in body]
    return '\n'.join(out) + '\n'


def figS1():
    z = np.load(os.path.join(REV, 'fpc', 'features_global.npz'), allow_pickle=False)
    F = torch.from_numpy(z['feat'].astype(np.float16)).to('cuda'); isd = torch.from_numpy(z['is_defect'] == 1).to('cuda')
    D, Nn = F[isd], F[~isd]
    with torch.no_grad():
        s_def = (D @ Nn.T).max(1)[0].float().cpu().numpy()                       # defect -> nearest normal
        S = Nn @ Nn.T; S.fill_diagonal_(-1); s_nor = S.max(1)[0].float().cpu().numpy()   # normal -> nearest other normal
        del S; torch.cuda.empty_cache()
        rs = np.random.RandomState(0)
        s_rnd = (D[torch.from_numpy(rs.choice(len(D), 20000)).to('cuda')] @ Nn[torch.from_numpy(rs.choice(len(Nn), 20000)).to('cuda')].T
                 ).diagonal().float().cpu().numpy()
    bins = np.linspace(0.2, 1.0, 81)
    sets = (('defect_to_nearest_normal', s_def), ('normal_to_nearest_normal', s_nor), ('random_pair', s_rnd))
    json.dump({'bins': bins.tolist(), 'hist': {k: np.histogram(v, bins)[0].tolist() for k, v in sets},
               'mean': {k: float(v.mean()) for k, v in sets}, 'p10': {k: float(np.percentile(v, 10)) for k, v in sets}},
              open(os.path.join(HERE, 'similarity_hist.json'), 'w'), indent=1)
    # (b) probe AUROCs from the saved log (order: A, B, C, E, F originals, F q75, F originals again, F q90, G)
    rx = re.compile(r'\s+([A-G])\.\s+.+?\s+n=\s*\d+\s+\(pos\s*\d+\)\s+AUROC ([\d.]+)')
    vals = [float(m.group(2)) for line in open(os.path.join(HERE, 'diag_gap.log'), encoding='utf-8', errors='replace') for m in [rx.match(line)] if m]
    assert len(vals) == 9, vals
    labels = ['all crops', 'legacy defect crops only', 'timestamped defect crops only', 'crops whose defect box covers <= 1% of the image',
              '4,000 vs 4,000 originals (BMP normal / JPEG defect)', 'normal crops re-encoded as JPEG, quality 75', 'normal crops re-encoded as JPEG, quality 90',
              'normal crops of the "train" folder vs "val"+"test" folders']
    vals = [vals[k] for k in (0, 1, 2, 3, 4, 5, 7, 8)]; cols = ['#b2182b'] * 7 + ['#4d4d4d']
    fig, axes = plt.subplots(2, 1, figsize=(190 * MM, 100 * MM), gridspec_kw={'height_ratios': [1, 1.25]})
    ax = axes[0]; bc = (bins[:-1] + bins[1:]) / 2
    H = json.load(open(os.path.join(HERE, 'similarity_hist.json')))['hist']
    ax.fill_between(bc, H['random_pair'], color='#999999', alpha=0.35, label='random defect / normal pair')
    ax.plot(bc, H['normal_to_nearest_normal'], color='#2166ac', lw=1.3, label='normal crop -> nearest other normal crop')
    ax.plot(bc, H['defect_to_nearest_normal'], color='#b2182b', lw=1.3, label='defect crop -> nearest normal crop')
    ax.set_xlabel('cosine similarity of DINOv2 global features'); ax.set_ylabel('crops'); ax.set_xlim(0.2, 1.0)
    ax.legend(frameon=False, fontsize=6.3, loc='upper left'); ax.set_title('(a) The two sets share almost no structures', loc='left')
    ax = axes[1]; y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=cols, edgecolor='white', height=0.65)
    for yi, v in zip(y, vals):
        ax.text(v - 0.012, yi, f'{v:.3f}', va='center', ha='right', fontsize=6.5, color='white')
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.4); ax.set_xlim(0, 1.0); ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel('AUROC of a linear probe "normal vs defect" (5-fold CV)'); ax.axvline(0.5, color='#888888', ls='--', lw=0.8)
    ax.set_title('(b) ... and a linear probe separates them without the defect', loc='left')
    fig.subplots_adjust(hspace=0.55)
    mf.save(fig, 'figS1_confound')


def localisation():
    wins, tok_ok, tok_ng, inside = mf.load()
    rng = random.Random(0); rows = []
    for c in MAIN5:
        ids = [i for i, r in enumerate(wins) if r['class'] == fw.CLASSES.index(c)]; rng.shuffle(ids)
        bank = np.concatenate([tok_ok[i] for i in ids[:200]], 0).astype(np.float16)
        test = ids[200:900]
        with torch.no_grad():
            t = torch.from_numpy(np.ascontiguousarray(tok_ng[test].astype(np.float16))).to('cuda').reshape(-1, 384)
            B = torch.from_numpy(np.ascontiguousarray(bank)).to('cuda')
            best = torch.full((t.shape[0], 1), -1.0, device='cuda', dtype=torch.float16)
            for b in range(0, B.shape[0], 100000):
                best = torch.maximum(best, (t @ B[b:b + 100000].T).max(1, keepdim=True)[0])
        arg = (1 - best.float()).reshape(len(test), 256).argmax(1).cpu().numpy()
        dist = []
        for k, i in enumerate(test):
            r = wins[i]; tok = r['side'] / 16
            cy, cx = (arg[k] // 16 + 0.5) * tok, (arg[k] % 16 + 0.5) * tok
            bx1, by1, bx2, by2 = [v - o for v, o in zip(r['box'], (r['ng'][0], r['ng'][1], r['ng'][0], r['ng'][1]))]
            dist.append(max(bx1 - cx, 0, cx - bx2, by1 - cy, 0, cy - by2) / tok)
        dist = np.array(dist)
        rows.append((EN[c], float((dist == 0).mean()), float(((dist > 0) & (dist < 1)).mean()), float(((dist >= 1) & (dist < 2)).mean()),
                     float(((dist >= 2) & (dist < 4)).mean()), float((dist >= 4).mean())))
    json.dump(rows, open(os.path.join(HERE, 'localisation.json'), 'w'), indent=1)
    body = [[r[0]] + [f'{100 * v:.1f}' for v in r[1:]] for r in rows]
    open(os.path.join(T, 'SI_T_localisation.md'), 'w', encoding='utf-8').write(
        table(['Class', 'Inside the box', 'Adjacent (< 1 token outside)', '1-2 tokens', '2-4 tokens', 'More than 4 tokens'], body, 'lrrrrr'))
    fig, ax = plt.subplots(figsize=(90 * MM, 48 * MM))
    y = np.arange(len(rows))[::-1]; left = np.zeros(len(rows))
    parts = ((1, 'inside the box', '#2ca02c'), (2, 'adjacent, < 1 token outside', '#a6d96a'), (3, '1-2 tokens', '#fee08b'), (4, '2-4 tokens', '#fdae61'), (5, 'more than 4 tokens', '#d73027'))
    for k, lab, col in parts:
        vals = 100 * np.array([r[k] for r in rows]); ax.barh(y, vals, left=left, color=col, label=lab, edgecolor='white', height=0.6); left += vals
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 100)
    ax.set_xlabel('Position of the most anomalous token of the NG window (% of crops)')
    ax.legend(frameon=False, fontsize=6.0, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.17), handlelength=1.0, columnspacing=0.8); ax.set_axisbelow(True)
    mf.save(fig, 'figS5_localisation')


def diagnostics_tables():
    body = [['A', 'All crops', '35,980 (19,749 defects)', '0.995'], ['B', 'Legacy defect crops only', '29,604 (13,373)', '0.998'],
            ['C', 'Timestamped defect crops only', '22,607 (6,376)', '0.998'], ['E', 'Crops whose defect box covers <= 1% of the image', '18,834 (2,603)', '0.993'],
            ['F', '4,000 vs 4,000, originals (BMP normal / JPEG defect)', '8,000', '0.998'], ['F', 'Normal crops re-encoded as JPEG, quality 75', '8,000', '0.994'],
            ['F', 'Normal crops re-encoded as JPEG, quality 90', '8,000', '0.995'], ['G', 'Normal crops of the "train" folder vs "val"+"test" folders', '4,000', '0.495']]
    open(os.path.join(T, 'SI_T_diagnostics.md'), 'w', encoding='utf-8').write(
        table(['Probe', 'Comparison', 'Crops (defects)', 'AUROC'], body, 'cllr'))
    body = [['Normal set', '59.2', '34.4', '10.7', '304'], ['Defect crops, legacy naming', '66.1', '36.8', '8.7', '259'], ['Defect crops, timestamped naming', '66.6', '50.8', '6.5', '248']]
    open(os.path.join(T, 'SI_T_lowlevel.md'), 'w', encoding='utf-8').write(
        table(['Set', 'Brightness', 'Contrast (std)', 'Sharpness (2nd difference)', 'Median side (px)'], body, 'lrrrr'))
    body = [['Ink loss', '0.721', 'P000 13.3, P022 11.7, P002 9.8, P001 8.7, P015 8.2'],
            ['Gold scratch', '0.766', 'P001 19.0, P000 15.2, P002 9.9, P003 5.8'],
            ['Copper exposure', '0.773', 'P010 15.9, P019 7.4, P039 6.9, P036 6.0'],
            ['Gold stain', '0.780', 'P001 7.0, P000 5.1, P010 5.0'],
            ['Adhesive residue', '0.688', 'P002 13.4, P010 10.6, P015 10.3, P000 9.3, P001 7.9, P017 5.7'],
            ['Film misalignment', '0.737', 'P029 31.6, P000 13.4, P031 9.2, P019 8.8, P001 8.6'],
            ['Stiffener misalignment', '0.699', 'P002 37.6, P000 16.4, P001 12.2, P013 7.6, P015 7.5']]
    open(os.path.join(T, 'SI_T_pairing.md'), 'w', encoding='utf-8').write(
        table(['Defect class', 'Mean similarity to the nearest normal crop', 'Product groups of the nearest normal crop (share of crops, %)'], body, 'lrl'))


if __name__ == '__main__':
    for t in (sys.argv[1:] or ['figS1', 'localisation', 'diagnostics_tables']):
        globals()[t]()
