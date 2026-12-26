"""Figures of the manuscript and the supplementary material, all generated from the result files.

Usage: python make_figures.py [fig1 fig2 fig3 fig4 fig5 figS1 ...]      (default: all)
Outputs: figures/<name>.png (300 dpi, for the Word build) and figures/<name>.pdf (vector, for LaTeX)
"""
import os, sys, json, re, csv, random, collections
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
sys.path.insert(0, HERE)
import fpc_windows as fw
import eval_standard as e

FIG = os.path.join(HERE, 'figures')
os.makedirs(FIG, exist_ok=True)
N = json.load(open(os.path.join(HERE, 'numbers.json'), encoding='utf-8'))
EN = {'掉油墨': 'Ink loss', '金面划伤': 'Gold scratch', '露铜': 'Copper exposure', '金面脏污': 'Gold stain', '板面粘胶': 'Adhesive residue'}
MAIN5 = ['掉油墨', '金面划伤', '露铜', '金面脏污', '板面粘胶']
COL = {'掉油墨': '#1f77b4', '金面划伤': '#e07b00', '露铜': '#2ca02c', '金面脏污': '#d62728', '板面粘胶': '#7f4fbf'}
MM = 1 / 25.4
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42})


def save(fig, name, also_pdf=True):
    fig.savefig(os.path.join(FIG, name + '.png'), dpi=300, bbox_inches='tight', pad_inches=0.02)
    if also_pdf:
        fig.savefig(os.path.join(FIG, name + '.pdf'), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig); print('saved', name, flush=True)


def g(key):
    return N[key]


# ============================================================================= data-driven figures
BANK_LABEL = {'public200': 'MVTec-AD normal images', 'cross': 'Other defect types', 'normalset200': 'Normal set, whole images',
              'normalcrop200_q75': 'Normal set, same-scale crops', 'retrieved5': 'Normal set, 5 nearest per crop',
              'self_ng10_contam': 'Same class, 10 NG, contaminated', 'self_ng10': 'Same class, 10 NG, clean', 'self_ng_all': 'Same class, all NG, clean',
              'self_ok10': 'Same class, 10 OK', 'self_ok50': 'Same class, 50 OK', 'self_ok_all': 'Same class, all OK'}
GROUPS = [('Other data', ['public200', 'cross', 'normalset200', 'normalcrop200_q75', 'retrieved5']),
          ('Same class, weak labels', ['self_ng10_contam', 'self_ng10', 'self_ng_all']),
          ('Same class, box-free windows', ['self_ok10', 'self_ok50', 'self_ok_all'])]


def fig3():
    items = [x for gname, bs in GROUPS for x in [('header', gname)] + [('bank', b) for b in bs]]
    fig, ax = plt.subplots(figsize=(140 * MM, 92 * MM))
    ticks, ylabels, y, bands = [], [], 0.0, []
    for kind, name in items:
        if kind == 'header':
            bands.append((y - 0.45, y, name)); y += 0.75
            ax.text(34.5, y - 0.75 + 0.37, name, ha='left', va='center', fontsize=7.8, fontweight='bold', color='#222222')
            y += 0.0
            continue
        for c in MAIN5:
            ax.plot(100 * g(f'fpc.r224.{name}.{EN[c]}.img_auc'), y, 'o', ms=4.2, color=COL[c], markeredgecolor='white', markeredgewidth=0.5, zorder=3)
        ax.plot(100 * g(f'fpc.r224.{name}.mean5.img_auc'), y, 'D', ms=6, color='black', zorder=4)
        ticks.append(y); ylabels.append(BANK_LABEL[name]); y += 1.0
        bands[-1] = (bands[-1][0], y - 0.5, name)
    for a, b, name in bands:
        ax.hlines(b, 34, 98.5, color='#bbbbbb', lw=0.6)
    ax.axvline(50, color='#888888', ls='--', lw=0.8, zorder=1)
    ax.text(50.6, -0.55, 'chance', fontsize=6.8, color='#666666', va='center')
    ax.set_yticks(ticks); ax.set_yticklabels(ylabels)
    ax.set_ylim(y - 0.4, -1.0); ax.set_xlim(34, 98.5)
    ax.set_xlabel('Window-level AUROC, OK window vs NG window of the same crop (%)')
    ax.grid(axis='x', color='#dddddd', lw=0.5, zorder=0); ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker='o', ls='', color=COL[c], label=EN[c]) for c in MAIN5]
    handles.append(plt.Line2D([], [], marker='D', ls='', color='black', label='Mean of the 5 classes'))
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=6, frameon=False, handletextpad=0.2, columnspacing=1.0)
    save(fig, 'fig3_reference_sources')


def fig4():
    classes = ['掉油墨', '金面划伤', '金面脏污']
    fig, axes = plt.subplots(1, 3, figsize=(190 * MM, 60 * MM), sharey=True)
    for ax, c in zip(axes, classes):
        months = sorted({k.split('.')[2] for k in N if k.startswith(f'drift.{EN[c]}.') and k.endswith('.n_n')})
        x = np.arange(len(months))
        fx = np.array([100 * g(f'drift.{EN[c]}.{m}.auc_fixed') for m in months]); fxsd = np.array([100 * g(f'drift.{EN[c]}.{m}.auc_fixed_sd') for m in months])
        mo = np.array([100 * g(f'drift.{EN[c]}.{m}.auc_monthly') for m in months]); mosd = np.array([100 * g(f'drift.{EN[c]}.{m}.auc_monthly_sd') for m in months])
        ax.axhline(50, color='#888888', ls='--', lw=0.8)
        ax.errorbar(x, fx, yerr=fxsd, marker='o', ms=4.5, lw=1.4, color='#b2182b', capsize=2, label='Bank built in the first month, then fixed')
        ax.errorbar(x, mo, yerr=mosd, marker='s', ms=4, lw=1.4, color='#2166ac', capsize=2, ls='--', label='Bank rebuilt from the same month')
        for xi, m in zip(x, months):
            ax.annotate(f'n={g(f"drift.{EN[c]}.{m}.n_n"):.0f}', (xi, 33.5), ha='center', fontsize=6, color='#555555')
        ax.set_xticks(x); ax.set_xticklabels([f'{m[2:4]}/{m[5:]}' for m in months])
        ax.set_title(EN[c]); ax.set_ylim(32, 102); ax.set_xlabel('Production month (YY/MM)'); ax.margins(x=0.12)
        ax.grid(axis='y', color='#e6e6e6', lw=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel('Window-level AUROC (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.045))
    fig.subplots_adjust(top=0.84, wspace=0.06)
    save(fig, 'fig4_drift')


def figS2():
    fig, ax = plt.subplots(figsize=(90 * MM, 62 * MM))
    xs = [10, 50, 1000]
    for c in MAIN5:
        ys = [100 * g(f'fpc.r224.{b}.{EN[c]}.img_auc') for b in ('self_ok10', 'self_ok50', 'self_ok_all')]
        ax.plot(xs, ys, 'o-', ms=4, lw=1.1, color=COL[c], label=EN[c])
    ys = [100 * g(f'fpc.r224.{b}.mean5.img_auc') for b in ('self_ok10', 'self_ok50', 'self_ok_all')]
    ax.plot(xs, ys, 'D-', ms=5.5, lw=2, color='black', label='Mean of 5 classes')
    ax.set_xscale('log'); ax.set_xticks(xs); ax.set_xticklabels(['10', '50', 'all\n(leave-one-fold-out)'])
    ax.set_xlabel('Box-free OK windows of the same class\nin the reference library')
    ax.set_ylabel('Window-level AUROC (%)'); ax.set_ylim(55, 92)
    ax.grid(axis='y', color='#e6e6e6', lw=0.5); ax.legend(frameon=True, framealpha=0.9, edgecolor='none', fontsize=6.5, loc='lower right')
    save(fig, 'figS3_coverage')


def figS3():
    banks = ['self_ok10', 'self_ok50', 'self_ok_all', 'cross', 'self_ng10', 'normalcrop200_q75']
    feats = [('r224s', 'DINOv2-S, 224 px', '#9ecae1'), ('r448', 'DINOv2-S, 448 px', '#08519c'), ('hiera2', 'Hiera-H stage 2', '#fdae6b'), ('hiera1', 'Hiera-H stage 1', '#d94801')]
    fig, ax = plt.subplots(figsize=(140 * MM, 55 * MM))
    w = 0.2
    for i, (rk, name, col) in enumerate(feats):
        vals = [100 * g(f'fpc.{rk}.{b}.mean5.img_auc') for b in banks]
        ax.bar(np.arange(len(banks)) + (i - 1.5) * w, vals, w, color=col, label=name, edgecolor='white', linewidth=0.5)
    ax.set_xticks(np.arange(len(banks))); ax.set_xticklabels(['Same class,\n10 OK', 'Same class,\n50 OK', 'Same class,\nall OK', 'Other defect\ntypes', 'Same class,\n10 NG, clean', 'Normal set,\nsame-scale crops'])
    ax.set_ylabel('Window-level AUROC (%)'); ax.set_ylim(40, 95); ax.axhline(50, color='#888888', ls='--', lw=0.8)
    ax.legend(frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.12)); ax.grid(axis='y', color='#e6e6e6', lw=0.5); ax.set_axisbelow(True)
    save(fig, 'figS4_features')


def figS6():
    fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 48 * MM))
    for ax, (ds, tag) in zip(axes, (('MVTec AD', 'mvtec_11-1'), ('VisA', 'visa_11-1'))):
        R = json.load(open(os.path.join(REV, 'results', f'{tag}_results.json')))
        per = collections.defaultdict(list); per448 = collections.defaultdict(list)
        R4 = json.load(open(os.path.join(REV, 'results', f'{tag}_dino448_results.json')))
        for k, r in R.items():
            cfg, cat, s = k.split('|')
            if cfg == 'dino_knn': per[cat].append(r['img_auc'])
        for k, r in R4.items():
            cfg, cat, s = k.split('|')
            if cfg == 'dino_knn': per448[cat].append(r['img_auc'])
        cats = sorted(per); x = np.arange(len(cats))
        ax.bar(x - 0.2, [100 * np.mean(per[c]) for c in cats], 0.4, color='#9ecae1', label='DINOv2-S, 224 px', edgecolor='white', linewidth=0.5)
        ax.bar(x + 0.2, [100 * np.mean(per448[c]) for c in cats], 0.4, color='#08519c', label='DINOv2-S, 448 px', edgecolor='white', linewidth=0.5)
        ax.set_xticks(x); ax.set_xticklabels([c.replace('_', ' ') for c in cats], rotation=45, ha='right'); ax.set_title(ds)
        ax.set_ylim(40, 103); ax.grid(axis='y', color='#e6e6e6', lw=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel('Image AUROC (%)'); axes[1].legend(frameon=False, loc='lower right')
    save(fig, 'figS2_percategory_public')


# ============================================================================= image-based figures
@torch.no_grad()
def dist_map(tok, bank):
    g_ = 16
    t = torch.from_numpy(tok.astype(np.float16)).to('cuda')
    B = torch.from_numpy(np.ascontiguousarray(bank)).to('cuda')
    best = torch.full((t.shape[0], 1), -1.0, device='cuda', dtype=torch.float16)
    for b in range(0, B.shape[0], 100000):
        best = torch.maximum(best, (t @ B[b:b + 100000].T).max(1, keepdim=True)[0])
    return (1 - best.float()).reshape(g_, g_).cpu().numpy()


def load():
    wins = fw.build_windows()
    cache = os.path.join(fw.OUTD, 'cache_res224')
    assert json.load(open(os.path.join(cache, 'names.json'))) == [r['path'] + '|' + str(r['ok']) for r in wins]
    tok_ok = np.load(os.path.join(cache, 'ok.npy'), mmap_mode='r'); tok_ng = np.load(os.path.join(cache, 'ng.npy'), mmap_mode='r')
    inside = np.array([fw.grid_geometry(224, r['side'], r['ng'][0], r['ng'][1], r['box'])[1] for r in wins]).reshape(len(wins), 16, 16)
    return wins, tok_ok, tok_ng, inside


def windows_of_crop(im, r, zoom=1.0):
    out = {}
    for key in ('ok', 'ng', 'placebo'):
        if r[key]:
            x, y = r[key]; s = r['side']
            out[key] = im.crop((x, y, x + s, y + s)).convert('RGB')
    return out


def rect(ax, x0, y0, x1, y1, color, lw=1.2):
    ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, lw=lw))


def fig2():
    """protocol: two crops with their OK / NG / placebo windows"""
    wins, tok_ok, tok_ng, inside = load()
    picks = []
    for c, want_side in (('露铜', (104, 112)), ('掉油墨', (98, 110))):
        cand = [w for w in wins if w['class'] == fw.CLASSES.index(c) and w['placebo'] and want_side[0] <= w['side'] <= want_side[1] and min(w['W'], w['H']) >= 225]
        picks.append(sorted(cand, key=lambda w: w['image'])[len(cand) // 3])
    fig = plt.figure(figsize=(140 * MM, 98 * MM))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.36], hspace=0.08, wspace=0.05)
    for k, (r, c) in enumerate(zip(picks, ('露铜', '掉油墨'))):
        im = Image.open(r['path']).convert('RGB'); W, H = im.size; s = r['side']
        ax = fig.add_subplot(gs[0, 3 * k:3 * k + 3]); ax.imshow(im); ax.axis('off')
        for key, col in (('ok', '#19d31f'), ('ng', '#ff2020'), ('placebo', '#1f6fd3')):
            if r[key]: rect(ax, *r[key], r[key][0] + s, r[key][1] + s, col, 1.6 if key != 'ng' else 1.6)
        rect(ax, *r['box'], color='#ffe600', lw=1.2)
        ax.set_title(f'{EN[c]}  (window side {s} px)', fontsize=7.6, pad=4)
        tiles = [('ok', 'OK window', '#19d31f'), ('ng', 'NG window', '#ff2020'), ('placebo', 'Placebo window', '#1f6fd3')]
        for j, (key, lab, col) in enumerate(tiles):
            a = fig.add_subplot(gs[1, 3 * k + j]); a.imshow(windows_of_crop(im, r)[key]); a.axis('off')
            if key == 'ng':
                bx1, by1, bx2, by2 = [v - o for v, o in zip(r['box'], (r['ng'][0], r['ng'][1], r['ng'][0], r['ng'][1]))]
                rect(a, bx1, by1, bx2, by2, '#ffe600', 1.4)
            for sp in a.spines.values(): sp.set_edgecolor(col); sp.set_linewidth(2.2)
    ax0 = None
    fig.text(0.0, -0.035, 'green: OK window', color='#0f9a15', ha='left', fontsize=7.2)
    fig.text(0.27, -0.035, 'red: NG window', color='#e01b1b', ha='left', fontsize=7.2)
    fig.text(0.50, -0.035, 'blue: placebo window', color='#1f6fd3', ha='left', fontsize=7.2)
    fig.text(0.78, -0.035, 'yellow: defect box (dilated by 4 px)', color='#8a7f00', ha='left', fontsize=7.2)
    save(fig, 'fig2_protocol')


def fig5():
    """mechanism: three rows"""
    wins, tok_ok, tok_ng, inside = load()
    rng = random.Random(0)
    chosen = []
    specs = [('露铜', 'hit_quiet'), ('掉油墨', 'hit_ok_hot'), ('金面划伤', 'miss')]
    for c, kind in specs:
        ids = [i for i, r in enumerate(wins) if r['class'] == fw.CLASSES.index(c)]
        rng_local = random.Random(1); rng_local.shuffle(ids)
        bank = np.concatenate([tok_ok[i] for i in ids[:200]], 0).astype(np.float16)
        cand = ids[200:800]
        D = np.array([dist_map(tok_ng[i], bank) for i in cand]); DO = np.array([dist_map(tok_ok[i], bank) for i in cand])
        ins = inside[cand].reshape(len(cand), -1)
        arg_in = ins[np.arange(len(cand)), D.reshape(len(cand), -1).argmax(1)]
        contrast = np.array([np.nan_to_num((d * inside[i]).sum() / inside[i].sum() - (d * ~inside[i]).sum() / (~inside[i]).sum()) for d, i in zip(D, cand)])
        if kind == 'hit_quiet':
            ok_ = np.where(arg_in & (contrast > np.percentile(contrast, 70)) & (DO.max((1, 2)) < D.max((1, 2)) - 0.03))[0]
        elif kind == 'hit_ok_hot':
            ok_ = np.where(arg_in & (contrast > 0.02) & (DO.max((1, 2)) > D.max((1, 2)) + 0.03))[0]
        else:
            ok_ = np.where(~arg_in & (D.max((1, 2)) > 0.25))[0]
        j = ok_[len(ok_) // 2] if len(ok_) else int(np.argmax(contrast))
        chosen.append((cand[j], D[j], DO[j], kind, len(ok_)))
        print('  ', EN[c], kind, 'candidates', len(ok_), wins[cand[j]]['image'])
    fig = plt.figure(figsize=(150 * MM, 92 * MM))
    gs = fig.add_gridspec(3, 3, wspace=0.05, hspace=0.08)
    NL = chr(10)
    status = {0: 'detected;' + NL + 'OK window quiet', 1: 'detected;' + NL + 'OK window looks novel', 2: 'missed:' + NL + 'maximum outside the box'}
    for row, (i, d, do, kind, _) in enumerate(chosen):
        r = wins[i]; im = Image.open(r['path']).convert('RGB'); s = r['side']
        ax = fig.add_subplot(gs[row, 0]); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for key, col in (('ok', '#19d31f'), ('ng', '#ff2020')): rect(ax, *r[key], r[key][0] + s, r[key][1] + s, col, 1.6)
        rect(ax, *r['box'], '#ffe600', 1.1)
        ax.text(0.03, 0.04, EN[fw.CLASSES[r['class']]] + '\n' + status[row], transform=ax.transAxes, ha='left', va='bottom', fontsize=6.8, linespacing=1.25,
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.85))
        vmax = float(max(d.max(), do.max()))
        for col, (key, dm) in enumerate((('ng', d), ('ok', do)), start=1):
            x, y = r[key]
            a = fig.add_subplot(gs[row, col]); a.imshow(im.crop((x, y, x + s, y + s))); a.set_xticks([]); a.set_yticks([])
            a.imshow(dm, cmap='jet', vmin=0, vmax=vmax, extent=(-0.5, s - 0.5, s - 0.5, -0.5), interpolation='bilinear', alpha=0.45)
            if key == 'ng':
                bx1, by1, bx2, by2 = [v - o for v, o in zip(r['box'], (x, y, x, y))]; rect(a, bx1, by1, bx2, by2, '#ffe600', 1.3)
            for sp in a.spines.values(): sp.set_visible(True); sp.set_edgecolor('#ff2020' if key == 'ng' else '#19d31f'); sp.set_linewidth(2.2)
            a.text(0.03, 0.97, f'image score {dm.max():.2f}', transform=a.transAxes, ha='left', va='top', fontsize=6.6,
                   bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
            if row == 0:
                a.set_title('NG window + anomaly map' if key == 'ng' else 'OK window + anomaly map', fontsize=7.5, pad=4)
    save(fig, 'fig5_mechanism')


def figS4():
    """gallery: one detected and one missed NG window per class"""
    wins, tok_ok, tok_ng, inside = load()
    rng = random.Random(0)
    rows = []
    for c in MAIN5:
        ids = [i for i, r in enumerate(wins) if r['class'] == fw.CLASSES.index(c)]; rng.shuffle(ids)
        bank = np.concatenate([tok_ok[i] for i in ids[:200]], 0).astype(np.float16)
        cand = ids[200:700]
        D = np.array([dist_map(tok_ng[i], bank) for i in cand]); DO = np.array([dist_map(tok_ok[i], bank) for i in cand])
        ins = inside[cand].reshape(len(cand), -1)
        arg_in = ins[np.arange(len(cand)), D.reshape(len(cand), -1).argmax(1)]
        hit = np.where(arg_in)[0]; miss = np.where(~arg_in)[0]
        for j in (hit[len(hit) // 2] if len(hit) else 0, miss[len(miss) // 2] if len(miss) else 0):
            rows.append((cand[j], D[j], DO[j], bool(arg_in[j])))
    fig = plt.figure(figsize=(140 * MM, 190 * MM))
    gs = fig.add_gridspec(len(rows), 3, wspace=0.03, hspace=0.10)
    for row, (i, d, do, hit) in enumerate(rows):
        r = wins[i]; im = Image.open(r['path']).convert('RGB'); s = r['side']; vmax = float(max(d.max(), do.max()))
        ax = fig.add_subplot(gs[row, 0]); ax.imshow(im); ax.axis('off')
        for key, col in (('ok', '#19d31f'), ('ng', '#ff2020')): rect(ax, *r[key], r[key][0] + s, r[key][1] + s, col, 1.6)
        ax.set_ylabel(f'{EN[fw.CLASSES[r["class"]]]}: {"max inside box" if hit else "max outside box"}\nNG {d.max():.2f}, OK {do.max():.2f}', fontsize=6.5)
        for col, (key, dm) in enumerate((('ng', d), ('ok', do)), start=1):
            x, y = r[key]
            a = fig.add_subplot(gs[row, col]); a.imshow(im.crop((x, y, x + s, y + s))); a.axis('off')
            a.imshow(dm, cmap='jet', vmin=0, vmax=vmax, extent=(-0.5, s - 0.5, s - 0.5, -0.5), interpolation='bilinear', alpha=0.45)
            if key == 'ng':
                bx1, by1, bx2, by2 = [v - o for v, o in zip(r['box'], (x, y, x, y))]; rect(a, bx1, by1, bx2, by2, '#ffe600', 1.2)
    save(fig, 'figS6_gallery')


# ============================================================================= schematic
def box(ax, x, y, w, h, title, sub='', fc='#f4f4f4', ec='#444444', lw=1.0, ts=7.8, ss=6.6, tc='black'):
    """rectangle with a bold title line and an optional lighter sub-line (both centred)"""
    ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.006,rounding_size=0.012', fc=fc, ec=ec, lw=lw))
    if sub:
        ax.text(x + w / 2, y + h * 0.66, title, ha='center', va='center', fontsize=ts, fontweight='bold', color=tc)
        ax.text(x + w / 2, y + h * 0.29, sub, ha='center', va='center', fontsize=ss, color='#333333', linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=ts, fontweight='bold', color=tc, linespacing=1.2)


def arrow(ax, x0, y0, x1, y1, color='#444444', lw=1.0):
    ax.add_patch(patches.FancyArrowPatch((x0, y0), (x1, y1), arrowstyle='-|>', mutation_scale=9, lw=lw, color=color, shrinkA=0, shrinkB=0))


def fig1():
    fig = plt.figure(figsize=(190 * MM, 72 * MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.06)
    # ---------------- (a) the two bottlenecks
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.set_title('(a) Where the bottleneck can sit', loc='left', fontsize=8.5)
    box(ax, 0.00, 0.715, 0.29, 0.17, 'Target image', 'few, unlabelled', fc='#e8f1fb')
    box(ax, 0.345, 0.715, 0.27, 0.17, 'Encoder $\Phi$', 'foundation model', fc='#fde9d9', ec='#c0390b', lw=1.6, ts=7.4, ss=6.2)
    box(ax, 0.675, 0.715, 0.27, 0.17, 'Patch tokens', 'of the target image', ts=7.4, ss=6.2)
    box(ax, 0.025, 0.385, 0.27, 0.17, 'Reference library $R$', 'coverage, purity, currency', fc='#e4f3e4', ec='#1e7a1e', lw=1.6, ts=7.4, ss=6.2)
    box(ax, 0.675, 0.385, 0.27, 0.17, 'Nearest neighbour', 'in $R$, and its distance', ts=7.4, ss=6.2)
    box(ax, 0.675, 0.055, 0.27, 0.17, 'Anomaly map', 'and image score', fc='#f2f2f2', ts=7.4, ss=6.2)
    arrow(ax, 0.29, 0.80, 0.345, 0.80); arrow(ax, 0.615, 0.80, 0.675, 0.80); arrow(ax, 0.81, 0.715, 0.81, 0.555)
    arrow(ax, 0.295, 0.47, 0.675, 0.47, color='#1e7a1e'); arrow(ax, 0.81, 0.385, 0.81, 0.225)
    ax.text(0.50, 0.925, 'bottleneck 1: should $\Phi$ be adapted?  (E1)', ha='center', fontsize=6.9, color='#c0390b')
    ax.text(0.16, 0.305, 'bottleneck 2: what does $R$ contain?  (E2, E3)', ha='center', fontsize=6.9, color='#1e7a1e')
    # ---------------- (b) the three experiments
    ax = fig.add_subplot(gs[1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.set_title('(b) Three experiments, one question', loc='left', fontsize=8.5)
    ax.text(0.0, 0.90, 'Which bottleneck limits detection across domains, $\Phi$ or $R$?', fontsize=6.9, fontweight='bold', va='center')
    cards = [('E1   Public benchmarks', ['MVTec AD and VisA, standard protocol', 'vary $\Phi$: adapted or frozen;  $R$ fixed', 'Table 1']),
             ('E2   Production data', ['19,749 AOI crops, paired windows', '$\Phi$ frozen;  vary the source of $R$', 'Table 3, Fig. 3']),
             ('E3   Production data', ['same crops, timestamped', '$\Phi$ frozen;  contaminate $R$,  let $R$ age', 'Fig. 5'])]
    for k, (t, lines) in enumerate(cards):
        y = 0.86 - k * 0.285
        ax.add_patch(patches.FancyBboxPatch((0.0, y - 0.245), 1.0, 0.255, boxstyle='round,pad=0.004,rounding_size=0.02', fc='#fafafa', ec='#777777', lw=0.8))
        ax.text(0.03, y - 0.035, t, fontsize=7.5, fontweight='bold', va='center')
        ax.text(0.03, y - 0.105, lines[0], fontsize=6.5, va='center')
        ax.text(0.03, y - 0.165, lines[1], fontsize=6.5, va='center')
        ax.text(0.97, y - 0.165, lines[2], fontsize=6.5, va='center', ha='right', color='#1e7a1e', fontweight='bold')
    save(fig, 'fig1_design')


if __name__ == '__main__':
    todo = sys.argv[1:] or ['fig1', 'fig2', 'fig3', 'fig4', 'fig5', 'figS2', 'figS3', 'figS4', 'figS6']
    for t in todo:
        globals()[t]()
