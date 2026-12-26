"""X1: adapted against frozen NexViTAD features on the production crops (evaluation/fpc_fused.py) -> numbers.json.

Adds
  fpc.x1.<source>.<library>.<Class>.<metric>          mean / sd (_sd) over the seeded draws of the library
  fpc.x1.<source>.<library>.mean5.<metric>            mean / sd over the five production classes
  fpc.x1.diff.<A>_minus_<B>.<library>.img_auc         paired AUROC difference on the same crops and libraries,
                                                     .lo / .hi = 95% bootstrap interval over crops within classes
  fpc.x1s.*                                          window AUROC of each of the twelve single-decoder checkpoints
and the table fragments SI_T_fused.md, SI_T_fused_checkpoints.md.
Run after collect.py and before derived_numbers.py.
"""
import os, sys, json, collections
import numpy as np
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
import fpc_windows as fw

EN = {'掉油墨': 'Ink loss', '金面划伤': 'Gold scratch', '露铜': 'Copper exposure', '金面脏污': 'Gold stain', '板面粘胶': 'Adhesive residue',
      '保护膜偏位': 'Protective-film misalignment', '补强偏位': 'Stiffener misalignment'}
MAIN5 = ['掉油墨', '金面划伤', '露铜', '金面脏污', '板面粘胶']
LABEL = {'dino_s': 'DINOv2 ViT-S/14, frozen', 'dino_blur': 'DINOv2 ViT-S/14, blurred input', 'hiera': 'Hiera-H, frozen',
         'frozenHD': 'Hiera-H + DINOv2, frozen', 'trained:single': 'NexViTAD, single decoder', 'trained:mtlpseudo': 'NexViTAD, multi-task + pseudo-labels'}
LIB = {'self_ok10': '10 OK windows', 'self_ok50': '50 OK windows', 'public200': '200 MVTec-AD normal images'}
N = json.load(open(os.path.join(HERE, 'numbers.json'), encoding='utf-8'))


def put(k, v):
    N[k] = float(v)


def load(name):
    p = os.path.join(REV, 'fpc', name)
    if not os.path.exists(p):
        return {}
    R = json.load(open(p, encoding='utf-8')); R.pop('_meta', None)
    g = collections.defaultdict(list)
    for k, r in R.items():
        src, lib, c, s = k.split('|'); g[(src, lib, c)].append(r)
    return g


def pm(key, dec=1):
    v = N.get(key); sd = N.get(key + '_sd')
    if v is None:
        return '–'
    return f'{100 * v:.{dec}f}' + (f' ± {100 * sd:.{dec}f}' if sd else '')


def table(head, body, align=None):
    align = align or ('l' + 'r' * (len(head) - 1))
    out = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join({'l': ':---', 'r': '---:', 'c': ':---:'}[a] for a in align) + '|']
    return '\n'.join(out + ['| ' + ' | '.join(r) + ' |' for r in body]) + '\n'


def auc(pos, neg):
    r = rankdata(np.concatenate([neg, pos]))
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


X1 = load('fused_res224_x1.json')
M = ('img_auc', 'paired_acc', 'auc_centered', 'placebo_auc', 'hit', 'chance', 'contrast_pos')
SK = lambda src: src.replace(':', '_')            # placeholders of the sources admit no colon
for (src, lib, c), rs in X1.items():
    for f in M:
        put(f'fpc.x1.{SK(src)}.{lib}.{EN[c]}.{f}', np.nanmean([r.get(f, np.nan) for r in rs]))
        put(f'fpc.x1.{SK(src)}.{lib}.{EN[c]}.{f}_sd', np.nanstd([r.get(f, np.nan) for r in rs]))
for src, lib in sorted({(s, l) for (s, l, c) in X1}):
    for f in M:
        per = [N[f'fpc.x1.{SK(src)}.{lib}.{EN[c]}.{f}'] for c in MAIN5 if (src, lib, c) in X1 and np.isfinite(N[f'fpc.x1.{SK(src)}.{lib}.{EN[c]}.{f}'])]
        if per:                                                       # a class without placebo windows leaves no placebo AUROC
            put(f'fpc.x1.{SK(src)}.{lib}.mean5.{f}', np.mean(per)); put(f'fpc.x1.{SK(src)}.{lib}.mean5.{f}_sd', np.std(per))
            put(f'fpc.x1.{SK(src)}.{lib}.mean5.n_classes_{f}_n', len(per))
    put(f'fpc.x1.{SK(src)}.{lib}.mean5.n_classes_n', sum((src, lib, c) in X1 for c in MAIN5))

# ---- paired differences with a bootstrap over crops (same crops and the same seeded libraries for every source)
SC = os.path.join(REV, 'fpc', 'fused_scores')


def scores(tag, src, lib, c):
    """per-crop window scores [seed, crop, (OK, NG, placebo)] of one (source, library, class); NaN for crops drawn into the library"""
    pre = f'{tag}_{src}__{lib}__{c}__'.replace(':', '_')      # fpc_fused: {tag}_{key with | -> __ and : -> _}
    ks = sorted(int(f[len(pre):-4]) for f in os.listdir(SC) if f.startswith(pre) and f.endswith('.npy'))
    return (np.stack([np.load(os.path.join(SC, pre + f'{s}.npy')) for s in ks]), ks) if ks else (None, ks)


HELD_OUT = {1: 'carpet', 2: 'transistor', 3: 'pill', 4: 'bottle', 5: 'toothbrush', 6: 'leather', 7: 'capsule', 8: 'tile', 9: 'cable', 10: 'hazelnut',
            11: 'wood', 12: 'metal nut'}


def boot_diff(A, B, lib, tag='_x1', B_=1000):
    cls = [c for c in MAIN5 if (A, lib, c) in X1 and (B, lib, c) in X1 and scores(tag, A, lib, c)[0] is not None
           and scores(tag, B, lib, c)[0] is not None]
    if not cls:
        return None
    rng = np.random.RandomState(0)
    aucs = {c: (scores(tag, A, lib, c), scores(tag, B, lib, c)) for c in cls}
    point, boots = [], []
    for c in cls:
        (sa, ks), (sb, _) = aucs[c]
        d = [auc(sa[s][:, 1][np.isfinite(sa[s][:, 0])], sa[s][:, 0][np.isfinite(sa[s][:, 0])]) -
             auc(sb[s][:, 1][np.isfinite(sb[s][:, 0])], sb[s][:, 0][np.isfinite(sb[s][:, 0])]) for s in range(len(ks))]
        point.append(np.mean(d))
    obs = float(np.mean(point))
    for _ in range(B_):
        per = []
        for c in cls:
            (sa, ks), (sb, _) = aucs[c]
            idx = rng.randint(0, sa.shape[1], sa.shape[1]); dd = []
            for s in range(len(ks)):
                va, vb = np.isfinite(sa[s][idx, 0]), np.isfinite(sb[s][idx, 0])
                dd.append(auc(sa[s][idx, 1][va], sa[s][idx, 0][va]) - auc(sb[s][idx, 1][vb], sb[s][idx, 0][vb]))
            per.append(np.mean(dd))
        boots.append(np.mean(per))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, lo, hi, sum(len(scores(tag, A, lib, c)[1]) for c in cls)


PAIRS = [('trained:single', 'frozenHD'), ('trained:mtlpseudo', 'frozenHD'), ('frozenHD', 'dino_blur'), ('hiera', 'dino_blur'), ('dino_blur', 'dino_s'),
         ('trained:single', 'dino_s'), ('trained:mtlpseudo', 'dino_s')]
for A, B in PAIRS:
    for lib in ('self_ok10', 'self_ok50', 'public200'):
        if not any((A, lib, c) in X1 and (B, lib, c) in X1 for c in MAIN5):
            continue
        bd = boot_diff(A, B, lib)
        if bd is None:
            continue
        obs, lo, hi, n = bd
        k = f'fpc.x1.diff.{SK(A)}_minus_{SK(B)}.{lib}'
        put(k + '.img_auc', obs); put(k + '.lo', lo); put(k + '.hi', hi); put(k + '.n_pairs_n', n)
        print(f'{k}: {100 * obs:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]')
_x = [abs(N[f'fpc.x1.diff.{SK(A)}_minus_{SK(B)}.self_ok50.img_auc']) for A, B in (PAIRS[0], PAIRS[1], PAIRS[5], PAIRS[6])
      if f'fpc.x1.diff.{SK(A)}_minus_{SK(B)}.self_ok50.img_auc' in N]
if _x:                                                             # largest change of the two adapted checkpoints against either frozen encoder
    put('derived.x1.max_abs_change', max(_x))
    put('derived.x1.max_change', max(N[f'fpc.x1.diff.{SK(A)}_minus_{SK(B)}.self_ok50.img_auc'] for A, B in (PAIRS[0], PAIRS[1], PAIRS[5], PAIRS[6])
                                     if f'fpc.x1.diff.{SK(A)}_minus_{SK(B)}.self_ok50.img_auc' in N))

# ---- sensitivity to the choice of checkpoint
XS = load('fused_res224_x1s.json')
cks = sorted({src for (src, lib, c) in XS})
for src in cks:                                                     # per-checkpoint means on the smaller subset
    per = [np.nanmean([r['img_auc'] for r in XS[(src, 'self_ok50', c)]]) for c in MAIN5 if (src, 'self_ok50', c) in XS]
    put(f'fpc.x1s.{SK(src)}.mean5.img_auc', np.mean(per)); put(f'fpc.x1s.{SK(src)}.mean5.img_auc_sd', np.std(per))
    for c in MAIN5:
        if (src, 'self_ok50', c) in XS:
            put(f'fpc.x1s.{SK(src)}.{EN[c]}.img_auc', np.nanmean([r['img_auc'] for r in XS[(src, 'self_ok50', c)]]))
if cks:
    v = [N[f'fpc.x1s.{SK(src)}.mean5.img_auc'] for src in cks]
    put('fpc.x1s.min', min(v)); put('fpc.x1s.max', max(v)); put('fpc.x1s.mean', np.mean(v)); put('fpc.x1s.n_n', len(v))

# the library under every feature source: public normal images against 50 OK windows of the class
_srcs = [s for s in ('dino_s', 'dino_blur', 'hiera', 'frozenHD', 'trained_single', 'trained_mtlpseudo') if f'fpc.x1.{s}.public200.mean5.img_auc' in N]
if _srcs:
    put('derived.x1.public_min', min(N[f'fpc.x1.{s}.public200.mean5.img_auc'] for s in _srcs))
    put('derived.x1.public_max', max(N[f'fpc.x1.{s}.public200.mean5.img_auc'] for s in _srcs))
    put('derived.x1.ok50_min', min(N[f'fpc.x1.{s}.self_ok50.mean5.img_auc'] for s in _srcs))
    put('derived.x1.ok50_max', max(N[f'fpc.x1.{s}.self_ok50.mean5.img_auc'] for s in _srcs))

json.dump(N, open(os.path.join(HERE, 'numbers.json'), 'w'), indent=1, ensure_ascii=False)
print('x1 numbers written; sources:', sorted({s for (s, l, c) in X1}), '| checkpoints:', len(cks))

# ---- tables
T = os.path.join(HERE, 'tables')
os.makedirs(T, exist_ok=True)
body = []
for src in ('dino_s', 'dino_blur', 'hiera', 'frozenHD', 'trained:single', 'trained:mtlpseudo'):
    if not any((src, l, c) in X1 for l in LIB for c in MAIN5):
        continue
    for lib in ('self_ok10', 'self_ok50', 'public200'):
        k = f'fpc.x1.{SK(src)}.{lib}.mean5'
        if (src, lib, MAIN5[0]) not in X1:
            continue
        body.append([LABEL[src], LIB[lib], pm(k + '.img_auc'), pm(k + '.paired_acc'), pm(k + '.placebo_auc'), pm(k + '.hit'), f"{100 * N[k + '.chance']:.1f}"])
open(os.path.join(T, 'SI_T_fused.md'), 'w', encoding='utf-8').write(table(
    ['Features', 'Reference library', 'Window AUROC', 'Paired acc.', 'Placebo AUROC', 'Pointing hit', 'Chance'], body, 'llrrrrr'))
body = []
if cks:
    for src in cks:
        body.append([HELD_OUT[int(src[len('trained:ck'):])]] + [f"{100 * N.get(f'fpc.x1s.{SK(src)}.{EN[c]}.img_auc', np.nan):.1f}" for c in MAIN5]
                    + [f"**{100 * N[f'fpc.x1s.{SK(src)}.mean5.img_auc']:.1f}**"])
    open(os.path.join(T, 'SI_T_fused_checkpoints.md'), 'w', encoding='utf-8').write(table(
        ['Held-out category of the checkpoint'] + [EN[c] for c in MAIN5] + ['Mean'], body, 'lrrrrrr'))
print('tables written')
