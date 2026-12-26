"""Content-based analysis of the relation between Production defect crops and normal crops.

Inputs : evaluation/fpc/features_global.npz (from fpc_extract.py), the manifests and YOLO labels.
Outputs: console summary, evaluation/fpc/pairing_top5.csv, contact sheets for visual verification.
"""
import os, sys, csv, re, collections
import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.environ.get('FPC_DIR', os.path.join(ROOT, '实际缺陷图像'))   # production crops (not public): manifest.csv, images/, labels/, ok_negatives_manifest.csv
NPZ = os.path.join(HERE, 'fpc', 'features_global.npz')
OUT_CSV = os.path.join(HERE, 'fpc', 'pairing_top5.csv')
SHEET_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'fpc')
CLASSES = ['掉油墨', '金面划伤', '露铜', '金面脏污', '板面粘胶', '保护膜偏位', '补强偏位']
SLUG = ['diao_youmo', 'jinmian_huashang', 'lutong', 'jinmian_zangwu', 'banmian_nianjiao', 'baohumo_pianwei', 'buqiang_pianwei']
NEW = re.compile(r'newFPC_\w+?__.+?__(Panel\d+)_(\d{14})_(PCS\d+)-(\d+)_(Side[AB])')
DEV = 'cuda'

z = np.load(NPZ, allow_pickle=False)
F = torch.from_numpy(z['feat'].astype(np.float32)).to(DEV)
isd, cls, key, path, W, H = z['is_defect'], z['cls'], z['key'], z['path'], z['w'].astype(int), z['h'].astype(int)
del z
di = np.where(isd == 1)[0]; ni = np.where(isd == 0)[0]
D, N = F[di], F[ni]
pgrp = np.array([k.split('_')[0] for k in key[ni]])
is_new = np.array([bool(NEW.match(k)) for k in key[di]])
print(f'defect crops {len(di)} | normal crops {len(ni)} | P-groups {len(set(pgrp))}')

# ---------------------------------------------------------------- 1. nearest normal references for every defect crop
S = D @ N.T                                         # cosine similarity (features are L2-normalised)
top5 = S.topk(5, dim=1)
s1, s2 = top5.values[:, 0].cpu().numpy(), top5.values[:, 1].cpu().numpy()
nn_idx = top5.indices.cpu().numpy()                 # positions into ni
del S; torch.cuda.empty_cache()

# normal -> nearest other normal, as the reference level of "same structure" similarity
Sn = N @ N.T
Sn.fill_diagonal_(-1)
n1 = Sn.max(1)[0].cpu().numpy()
del Sn; torch.cuda.empty_cache()
print('\n[similarity] defect -> nearest normal: mean %.3f  p10 %.3f  median %.3f' % (s1.mean(), np.percentile(s1, 10), np.median(s1)))
print('[similarity] normal  -> nearest other normal: mean %.3f  p10 %.3f  median %.3f' % (n1.mean(), np.percentile(n1, 10), np.median(n1)))
rng = np.random.RandomState(0)
rand = (D[rng.choice(len(D), 3000)] @ N[rng.choice(len(N), 3000)].T).diagonal().cpu().numpy()
print('[similarity] random defect / normal pair: mean %.3f  p90 %.3f' % (rand.mean(), np.percentile(rand, 90)))

# ---------------------------------------------------------------- 2. which P-groups do the defect classes point to
print('\n[top-1 normal P-group per defect class]  (share of crops; only groups >= 5%)')
cls_d = cls[di]
cls2groups = {}
for c in range(7):
    cnt = collections.Counter(pgrp[nn_idx[cls_d == c, 0]])
    tot = sum(cnt.values())
    main = [(g, round(100 * v / tot, 1)) for g, v in cnt.most_common() if 100 * v / tot >= 5]
    cls2groups[CLASSES[c]] = main
    print(f'  {CLASSES[c]:6s} n={tot:5d} sim1={s1[cls_d == c].mean():.3f} -> {main}')
print('\n[same, split by population: timestamped (newFPC) vs legacy]')
for c in range(7):
    for flag, name in ((True, 'newFPC'), (False, 'legacy')):
        m = (cls_d == c) & (is_new == flag)
        if m.sum() == 0: continue
        cnt = collections.Counter(pgrp[nn_idx[m, 0]]); tot = sum(cnt.values())
        print(f'  {CLASSES[c]:6s} {name:7s} n={tot:5d} sim1={s1[m].mean():.3f} -> {[(g, round(100 * v / tot, 1)) for g, v in cnt.most_common(4)]}')

# ---------------------------------------------------------------- 3. reverse assignment: normal crop -> nearest defect class
Snd = (N @ D.T)
nn_cls = cls_d[Snd.argmax(1).cpu().numpy()]
nsim = Snd.max(1)[0].cpu().numpy()
del Snd; torch.cuda.empty_cache()
print('\n[per P-group] normal images, nearest defect class mix (top-3), mean similarity to that class')
group_tab = collections.defaultdict(collections.Counter)
for j, i in enumerate(ni):
    group_tab[pgrp[i]][CLASSES[nn_cls[j]]] += 1
pg_sim = collections.defaultdict(list)
for j, i in enumerate(ni): pg_sim[pgrp[i]].append(float(nsim[j]))
for g in sorted(group_tab):
    tot = sum(group_tab[g].values())
    print(f'  {g}: n={tot:5d} sim={np.mean(pg_sim[g]):.3f} -> {[(k, round(100 * v / tot, 1)) for k, v in group_tab[g].most_common(3)]}')

# ---------------------------------------------------------------- 4. shortcut checks: size / format / linear separability
dw, dh = W[di], H[di]; nw, nh = W[ni], H[ni]
q = lambda a: np.percentile(a, [10, 50, 90]).round(0)
print('\n[shortcut] defect size  w p10/50/90', q(dw), 'h', q(dh), '| aspect (w/h) ', q(dw / dh))
print('[shortcut] normal  size  w p10/50/90', q(nw), 'h', q(nh), '| aspect (w/h) ', q(nw / nh))
ext_d = collections.Counter(os.path.splitext(p)[1].lower() for p in path[di]); ext_n = collections.Counter(os.path.splitext(p)[1].lower() for p in path[ni])
print('[shortcut] formats: defect', dict(ext_d), '| normal', dict(ext_n))
X = F.cpu().numpy(); y = isd.astype(int)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
yp = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method='predict_proba')[:, 1]
print('[shortcut] logistic regression normal vs defect on DINOv2 global features, 5-fold CV: AUROC %.3f' % roc_auc_score(y, yp))

# ---------------------------------------------------------------- 5. save pairing table
with open(OUT_CSV, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['defect_image', 'defect_class', 'population', 'sim1', 'sim2'] + [f'nn{k}_image' for k in range(1, 6)] + [f'nn{k}_sim' for k in range(1, 6)])
    for j, i in enumerate(di):
        w.writerow([os.path.basename(path[i]), CLASSES[cls_d[j]], 'newFPC' if is_new[j] else 'legacy', round(float(s1[j]), 4), round(float(s2[j]), 4)]
                   + [os.path.basename(path[ni[k]]) for k in nn_idx[j]] + [round(float(v), 4) for v in top5.values[j].cpu().numpy()])
print('\nsaved', OUT_CSV)

# ---------------------------------------------------------------- 6. contact sheets: defect crop (+GT box) and its top-3 normal neighbours
rows_txt = list(csv.DictReader(open(os.path.join(DATA, 'manifest.csv'), encoding='utf-8')))
boxes = collections.defaultdict(list)
for r in rows_txt:
    lp = os.path.join(DATA, *r['target_label'].replace('\\', '/').split('/')[-3:])
    if os.path.exists(lp):
        for line in open(lp, encoding='utf-8'):
            p = line.split()
            if len(p) >= 5: boxes[os.path.basename(r['target_image'])].append(tuple(map(float, p[1:5])))
cw, ch = 170, 190
sheet = Image.new('RGB', (4 * cw, 7 * ch), 'white'); dr = ImageDraw.Draw(sheet)
rs = np.random.RandomState(1)
for c in range(7):
    idx = np.where(cls_d == c)[0]
    pick = rs.choice(idx, 3, replace=False)
    for r_i, j in enumerate(pick):
        col = r_i
        im = Image.open(path[di[j]]).convert('RGB'); ow, oh = im.size
        dd = ImageDraw.Draw(im)
        for xc, yc, bw, bh in boxes[os.path.basename(path[di[j]])]:
            dd.rectangle([float(xc) * ow - float(bw) * ow / 2, float(yc) * oh - float(bh) * oh / 2, float(xc) * ow + float(bw) * ow / 2, float(yc) * oh + float(bh) * oh / 2], outline=(255, 0, 0), width=max(1, ow // 200))
        x0 = col * cw; y0 = c * ch
        t = im.copy(); t.thumbnail((cw - 6, ch - 40)); sheet.paste(t, (x0 + 3, y0 + 26))
        dr.text((x0 + 3, y0 + 2), f'{CLASSES[c]} {"new" if is_new[j] else "old"} {float(s1[j]):.2f}', fill=(200, 0, 0))
        dr.rectangle([x0 + 1, y0, x0 + cw - 2, y0 + ch - 2], outline=(180, 180, 180))
        # the three nearest normal crops, drawn small in a strip
        for k in range(3):
            nk = ni[nn_idx[j][k]]
            tn = Image.open(path[nk]).convert('RGB'); tn.thumbnail((54, 54))
            sheet.paste(tn, (x0 + 3 + k * 56, y0 + ch - 62))
            dr.text((x0 + 3 + k * 56, y0 + ch - 8), f'{key[nk][:9]} {float(top5.values[j][k]):.2f}'[:15], fill=(0, 0, 160))
out = os.path.join(SHEET_DIR, 'pair_examples.png'); sheet.save(out); print('saved', out)
