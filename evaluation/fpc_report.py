"""Compact tables from the paired-window results: mean over the five classes with >= 1000 usable crops
(protective-film / stiffener misalignment have too few and are listed separately).
Usage: python fpc_report.py [res] [feature]
"""
import os, sys, json, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fpc_windows import CLASSES

res = int(sys.argv[1]) if len(sys.argv) > 1 else 224
feat = sys.argv[2] if len(sys.argv) > 2 else 'dino_s'
R = json.load(open(os.path.join(HERE, 'fpc', f'paired_windows_{"" if feat == "dino_s" else feat + "_"}res{res}.json'), encoding='utf-8'))
MAIN = ['掉油墨', '金面划伤', '露铜', '金面脏污', '板面粘胶']
g = collections.defaultdict(lambda: collections.defaultdict(list))
for k, r in R.items():
    cfg, c, s = k.split('|')
    g[cfg][c].append(r)
rows = []
for cfg in g:
    cs = [c for c in MAIN if c in g[cfg]]
    if not cs: continue
    m = lambda f: np.nanmean([np.nanmean([x.get(f, np.nan) for x in g[cfg][c]]) for c in cs])
    sd = lambda f: np.nanstd([np.nanmean([x.get(f, np.nan) for x in g[cfg][c]]) for c in cs])
    per = ' '.join(f'{100 * np.nanmean([x.get("img_auc", np.nan) for x in g[cfg][c]]):5.1f}' for c in MAIN)
    perc = ' '.join(f'{100 * np.nanmean([x.get("auc_topk", np.nan) for x in g[cfg][c]]):5.1f}' if c in g[cfg] else '    -' for c in MAIN)
    rows.append((m('img_auc'), cfg, per, perc, m('auc_topk'), sd('img_auc'), m('paired_acc'), m('placebo_auc'), m('plsub_auc'), m('hit'), m('chance'), m('contrast_pos'), g[cfg][cs[0]][0]['n_test']))
rows.sort(key=lambda r: (not r[1].startswith(('self_ok', 'retrieve', 'retrieved')), -r[0]))
print(f'features {feat}, {res} px. mean over {len(MAIN)} classes; per-class columns: ' + ' '.join(MAIN))
print(f'{"bank":20s} {"AUROC":>6s} {"±":>4s} | per class (max)             | per class (top2%-median)    | paired | placebo | NG-plac | hit | chance | contrast>0 | n')
for r in rows:
    print(f'{r[1]:20s} {100 * r[0]:6.2f} {100 * r[5]:4.1f} | {r[2]} | {r[3]} | {100 * r[6]:5.1f}  | {100 * r[7]:6.1f}  | {100 * r[8]:5.1f}  | {100 * r[9]:4.1f} | {100 * r[10]:5.1f}  | {100 * r[11]:5.1f}      | {r[12]}')
print('\nother classes:')
for c in CLASSES:
    if c in MAIN: continue
    for cfg in sorted(g):
        if c in g[cfg]:
            rs = g[cfg][c]; m = lambda f: np.nanmean([x.get(f, np.nan) for x in rs])
            print(f'  {cfg:20s} {c:6s} n={rs[0]["n_test"]:4d} AUROC {100 * m("img_auc"):5.1f} topk {100 * m("auc_topk"):5.1f} hit {100 * m("hit"):4.1f} (chance {100 * m("chance"):4.1f})')
