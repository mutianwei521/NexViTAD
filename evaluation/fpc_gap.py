"""Where does the normal-vs-defect domain gap come from?

Probes (5-fold logistic regression on DINOv2 global features unless stated):
  A. all crops                       E. only crops with a tiny GT box (<= 1% of the image)
  B. legacy defect crops only        F. normals re-encoded as JPEG in memory (quality matched to the defect JPEGs)
  C. timestamped crops only          G. normals of the original 'train' vs 'val/test' folders (is the normal set itself shifted?)
  D. low-level statistics per set
"""
import os, sys, io, csv, re, collections
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_standard as e

ROOT = os.path.dirname(HERE)
DATA = os.environ.get('FPC_DIR', os.path.join(ROOT, '实际缺陷图像'))   # production crops (not public): manifest.csv, images/, labels/, ok_negatives_manifest.csv
z = np.load(os.path.join(HERE, 'fpc', 'features_global.npz'), allow_pickle=False)
F = z['feat'].astype(np.float32); isd = z['is_defect']; cls = z['cls']; key = z['key']; path = z['path']
W, H = z['w'].astype(int), z['h'].astype(int)
NEW = re.compile(r'newFPC_')
is_new = np.array([bool(NEW.match(k)) for k in key])
csv.field_size_limit(10 ** 9)
rows = list(csv.DictReader(open(os.path.join(DATA, 'manifest.csv'), encoding='utf-8')))
bsplit = collections.defaultdict(lambda: collections.Counter())
for r in rows: bsplit[r['class_name']][r['split']] += 1
area = np.zeros(len(path))
for i in np.where(isd == 1)[0]:
    lp = os.path.join(DATA, *path[i].replace('\\', '/').split('/')[-3:]).replace('images', 'labels')
    lp = re.sub(r'\.jpg$', '.txt', path[i].replace(os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep))
    try:
        for line in open(lp, encoding='utf-8'):
            p = line.split()
            if len(p) >= 5: area[i] += float(p[3]) * float(p[4])
    except OSError:
        pass


def lr_auc(X, y, tag):
    yp = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        yp[te] = LogisticRegression(max_iter=3000, C=1.0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    print(f'  {tag:58s} n={len(y):6d} (pos {int(y.sum())})  AUROC {roc_auc_score(y, yp):.3f}', flush=True)


print('[A-C] logistic regression, normal (0) vs defect (1), DINOv2 global features, 5-fold CV')
d = isd == 1
lr_auc(F, isd.astype(int), 'A. all crops')
for flag, name in ((False, 'legacy'), (True, 'timestamped')):
    m = (~d) | (d & (is_new == flag))
    lr_auc(F[m], isd[m].astype(int), f'{"B" if not flag else "C"}. {"timestamped" if flag else "legacy"} defect crops only')
print('[E] crops whose GT box covers <= 1% of the image (the defect cannot explain global separability)')
tiny = d & (area > 0) & (area <= 0.01)
m = (~d) | tiny
lr_auc(F[m], isd[m].astype(int), 'E. tiny-defect crops only')

print('[D] low-level statistics (median over images): brightness, contrast, sharpness, R/G/B means')
def lowlevel(paths, n=1500, rs=np.random.RandomState(0)):
    pick = rs.choice(len(paths), min(n, len(paths)), replace=False)
    out = []
    for i in pick:
        a = np.asarray(Image.open(paths[i]).convert('RGB'), dtype=np.float32)
        g = a.mean(2)
        lap = np.abs(np.diff(g, 2, axis=0)).mean() + np.abs(np.diff(g, 2, axis=1)).mean()
        out.append([g.mean(), g.std(), lap, a[..., 0].mean(), a[..., 1].mean(), a[..., 2].mean()])
    return np.median(np.array(out), 0).round(1)
print('  normal             ', lowlevel(path[~d]), '| size med', int(np.median(W[~d])))
print('  defect legacy      ', lowlevel(path[d & ~is_new]), '| size med', int(np.median(W[d & ~is_new])))
print('  defect timestamped ', lowlevel(path[d & is_new]), '| size med', int(np.median(W[d & is_new])))
q = collections.Counter()
for p in path[d][:3000]:
    try:
        t = Image.open(p).quantization
        q[t[0][0] if isinstance(t[0], (list, tuple)) else list(t[0])[:1]] += 1
    except Exception:
        pass
print('  JPEG luma quant table first coefficient of defect crops (most common):', q.most_common(4))

print('[F] normals re-encoded as JPEG in memory (quality 75 / 90), features recomputed')
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(mean=e.MEAN, std=e.STD)])
e.dino_model = e.load_dinov2()
def feats(pths):
    out = np.zeros((len(pths), F.shape[1]), np.float32)
    with torch.no_grad():
        for lo in range(0, len(pths), 64):
            x = torch.stack([tf(Image.open(p).convert('RGB')) for p in pths[lo:lo + 64]]).to(e.DEV)
            o = e.dino_model.forward_features(x)
            out[lo:lo + len(x)] = torch.cat([o['x_norm_clstoken'], o['x_norm_patchtokens'].mean(1)], -1).cpu().numpy()
    return out
rs = np.random.RandomState(0)
ni = np.where(~d)[0]; di = np.where(d)[0]
sub_n = rs.choice(ni, 4000, replace=False); sub_d = rs.choice(di, 4000, replace=False)
for qy in (75, 90):
    mem = []
    for i in sub_n:
        buf = io.BytesIO(); Image.open(path[i]).convert('RGB').save(buf, format='JPEG', quality=qy); buf.seek(0); mem.append(buf.getvalue())
    tmp = os.path.join(HERE, 'fpc', f'_tmp_normal_q{qy}'); os.makedirs(tmp, exist_ok=True)
    pths = []
    for k, b in enumerate(mem):
        p = os.path.join(tmp, f'{k}.jpg'); open(p, 'wb').write(b); pths.append(p)
    Xn = feats(pths); Xd = feats(path[sub_d])
    X0 = feats(path[sub_n])
    for p in pths: os.remove(p)
    os.rmdir(tmp)
    y = np.r_[np.zeros(len(sub_n)), np.ones(len(sub_d))]
    lr_auc(np.r_[X0, Xd], y, f'F. 4000 vs 4000, originals (BMP normal / JPG defect)')
    lr_auc(np.r_[Xn, Xd], y, f'F. normals re-encoded JPEG q={qy}')

print('[G] is the normal set internally shifted? original folder train vs val/test')
src = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(DATA, 'ok_negatives_manifest.csv'), encoding='utf-8')):
    src[r['split']].append(os.path.join(DATA, *r['target_image'].replace('\\', '/').split('/')[-3:]))
tr, oth = src['train'], src['val'] + src['test']
a = rs.choice(len(tr), 2000, replace=False); b = rs.choice(len(oth), 2000, replace=False)
X = np.r_[feats([tr[i] for i in a]), feats([oth[i] for i in b])]; y = np.r_[np.zeros(2000), np.ones(2000)]
lr_auc(X, y, 'G. normal train folder vs normal val+test folders (2000 vs 2000)')
print('defect class x original split:', {k: dict(v) for k, v in bsplit.items()})
