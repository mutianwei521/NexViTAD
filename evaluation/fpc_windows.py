"""Production FPC crops: gap-free paired-window evaluation of memory-bank anomaly detection.

Why paired windows
  The normal set (BMP, P###_D####) and the defect set (JPG) differ as populations (a linear probe on DINOv2
  global features separates them with AUROC 0.995 even for crops whose defect covers < 1% of the image), so
  "normal image vs defect image" is not a valid image-level test. Instead, every single-box defect crop yields
  two windows of the SAME side: an OK window that avoids the (dilated) defect box and an NG window that contains
  it. Both come from the same crop, so acquisition, product, period and format are identical by construction.
  When the crop has a second box-free strip, a PLACEBO window (same side, different position, no defect) is
  scored against the OK window as a control: its AUROC must be ~0.5.

Memory banks (patch tokens of DINOv2 ViT-S/14; tokens overlapping a defect box are never used, except in the
deliberately contaminated configuration)
  cross            : up to N NG windows from each of the OTHER defect classes (cross-type transfer)
  self_ok10/50     : 10 / 50 OK windows of the same class (few-shot normal), those crops removed from the test set
  self_ok_all      : 5-fold: OK windows of the other four folds
  *_own            : same bank plus the test crop's own OK window (box-free region of the same image); because the
                     own window cannot be a negative of itself, the negatives are then the placebo windows
  retrieve20       : BIASED, kept only as a cautionary example. The 20 OK windows of the other crops that are most
                     similar to the crop's own OK window. Retrieval by similarity to the negative reference makes
                     the OK window look normal by construction (placebo AUROC ~87 instead of ~50), so its OK-vs-NG
                     AUROC (~95) is an artefact and must not be reported as detection performance.
  self_ng10        : 10 NG windows of the same class, defect tokens removed (weak labels only), crops removed from test
  self_ng10_contam : the same, but defect tokens kept (memory-bank contamination)
  self_ng_all      : 5-fold: defect-free tokens of all NG windows of the other folds
  normalset10/200  : 10 / 200 images of the existing normal set, whole image resized (domain-shifted reference)
  normalcrop200    : 200 windows of the class-median side at random positions of normal images (same magnification)
  normalcrop200_q75: the same after in-memory JPEG re-encoding at the quality of the defect crops
  retrieved5       : per crop, 3x3 windows of the 5 most similar normal images (pairing_top5.csv)
  public200        : 200 MVTec-AD train-good images (public data only)

Window scores: plain maximum of the token distance map, and background-centred variants of the same map
(max - median, mean of the top 2% - median) that cancel window-specific offsets.
Metrics per class: window-level AUROC / AP / F1-max (OK vs NG), paired accuracy (NG score > OK score of the same
crop), placebo AUROC, pointing hit rate on NG windows (most anomalous token inside the defect box, with its chance
level) and the within-window contrast (mean distance of the box tokens minus mean distance of the other tokens).
Usage: python fpc_windows.py --res 224 [--classes ...] [--configs ...] [--max_crops N] [--feat dino_s|hiera1|hiera2|hiera3]
                                  [--tag suffix] [--selftest [sheet.png]]
"""
import os, sys, csv, json, time, random, argparse, collections, io
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_standard as e

ROOT = os.path.dirname(HERE)
DATA = os.environ.get('FPC_DIR', os.path.join(ROOT, '实际缺陷图像'))   # production crops (not public): manifest.csv, images/, labels/, ok_negatives_manifest.csv
OUTD = os.path.join(HERE, 'fpc')
CLASSES = ['掉油墨', '金面划伤', '露铜', '金面脏污', '板面粘胶', '保护膜偏位', '补强偏位']
ALL_CONFIGS = ['cross', 'self_ok10', 'self_ok50', 'self_ok_all', 'self_ng10', 'self_ng10_contam', 'self_ng_all',
               'normalset10', 'normalset200', 'normalcrop200', 'normalcrop200_q75', 'retrieved5', 'public200',
               'self_ok10_own', 'self_ok_all_own',
               'retrieve20', 'retrieve20_own']          # biased (see docstring), cautionary example only
MARGIN, S_MIN, N_PER_CLASS = 4, 96, 150
SEEDS = {'cross': 3, 'normalset200': 3, 'normalcrop200': 3, 'normalcrop200_q75': 3, 'public200': 3,
         'self_ok_all': 1, 'self_ok_all_own': 1, 'self_ng_all': 1, 'retrieve20': 1, 'retrieve20_own': 1, 'retrieved5': 1}
DEV = 'cuda'
RES = [224]
TAG = ''                    # suffix of the result files (smoke tests)
RESCORE = [None]            # --rescore_from: earlier results file; only the box-dependent fields (hit, chance, contrast*) are recomputed
FEAT = ['dino_s']          # 'dino_s' = DINOv2 ViT-S/14 patch tokens; 'hiera1'..'hiera3' = frozen Hiera-H stage outputs (224 px)
grid = lambda res: res // 14 if FEAT[0] == 'dino_s' else {1: 56, 2: 28, 3: 14}[int(FEAT[0][-1])] * res // 224   # tokens per side
dim = lambda: 384 if FEAT[0] == 'dino_s' else {1: 256, 2: 512, 3: 1024}[int(FEAT[0][-1])]
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def rel(p):
    return os.path.join(DATA, *p.replace('\\', '/').split('/')[-3:])


# ----------------------------------------------------------------------------- geometry
def strips(W, H, bx1, by1, bx2, by2):
    """(side, x, y) of the largest square inside each of the four box-free strips, largest side first"""
    l, r, t, b = min(bx1, H), min(W - bx2, H), min(W, by1), min(W, H - by2)
    return sorted([(l, 0, (H - l) // 2), (r, bx2, (H - r) // 2), (t, (W - t) // 2, 0), (b, (W - b) // 2, by2)], reverse=True)


def window_position(s, W, H, bx1, by1, bx2, by2):
    """top-left of a square of side s that contains the dilated box (box roughly centred), or None"""
    xs = (max(0, bx2 - s), min(bx1, W - s)); ys = (max(0, by2 - s), min(by1, H - s))
    if xs[0] > xs[1] or ys[0] > ys[1]:
        return None
    return (xs[0] + xs[1]) // 2, (ys[0] + ys[1]) // 2


def build_windows():
    """one row per usable crop: OK window (box-free), NG window (contains the box), optional placebo window"""
    csv.field_size_limit(10 ** 9)
    rows = list(csv.DictReader(open(os.path.join(DATA, 'manifest.csv'), encoding='utf-8')))
    out = []
    for r in rows:
        W, H = int(r['image_width']), int(r['image_height'])
        boxes = []
        for line in open(rel(r['target_label']), encoding='utf-8'):
            p = line.split()
            if len(p) >= 5:
                xc, yc, bw, bh = map(float, p[1:5])
                boxes.append((max(0, (xc - bw / 2) * W), max(0, (yc - bh / 2) * H), min(W, (xc + bw / 2) * W), min(H, (yc + bh / 2) * H)))
        if len(boxes) != 1:
            continue
        x1, y1, x2, y2 = boxes[0]
        box = [int(max(0, x1 - MARGIN)), int(max(0, y1 - MARGIN)), int(min(W, x2 + MARGIN)), int(min(H, y2 + MARGIN))]
        st = strips(W, H, *box)
        s, ox, oy = st[0]
        if s < S_MIN:
            continue
        ng = window_position(s, W, H, *box)
        if ng is None:
            continue
        pl = (st[1][1], st[1][2]) if st[1][0] >= s else None
        if pl == (ox, oy):
            pl = None
        out.append({'image': r['target_image'].replace('\\', '/').split('/')[-1], 'class': CLASSES.index(r['class_name']),
                    'path': rel(r['target_image']), 'W': W, 'H': H, 'side': s, 'ok': (ox, oy), 'ng': ng, 'placebo': pl, 'box': box})
    return out


def grid_geometry(res, side, wx, wy, box):
    """token grid of a window: tokens overlapping the box (never used as reference) and the hit set (token centre
    inside the box; falls back to the overlapping tokens when the box is smaller than a token)"""
    g = grid(res)
    t = side / g
    j = np.arange(g)
    x0, x1 = j * t, (j + 1) * t
    bx1, by1, bx2, by2 = box[0] - wx, box[1] - wy, box[2] - wx, box[3] - wy
    over_j = (x0 < bx2 - 0.5) & (x1 > bx1 + 0.5)            # >= 1 px of overlap
    over_i = (x0 < by2 - 0.5) & (x1 > by1 + 0.5)
    overlap = over_i[:, None] & over_j[None, :]
    c = (j + 0.5) * t
    inside = (c[:, None] >= by1) & (c[:, None] <= by2) & (c[None, :] >= bx1) & (c[None, :] <= bx2)   # rows: y-range, columns: x-range
    hit = inside if inside.any() else overlap
    return overlap.reshape(-1), hit.reshape(-1)


def check_geometry(wins):
    """OK / placebo windows never touch the dilated box, NG window contains it, everything inside the crop"""
    bad = 0
    for r in wins:
        s, (bx1, by1, bx2, by2) = r['side'], r['box']
        for key, must_be_free in (('ok', True), ('placebo', True), ('ng', False)):
            if r[key] is None:
                continue
            x, y = r[key]
            inside_crop = 0 <= x and 0 <= y and x + s <= r['W'] and y + s <= r['H']
            free = x + s <= bx1 or x >= bx2 or y + s <= by1 or y >= by2
            contains = x <= bx1 and y <= by1 and x + s >= bx2 and y + s >= by2
            bad += not (inside_crop and (free if must_be_free else contains))
    return bad


def selftest(sheet_path):
    wins = build_windows()
    cnt = collections.Counter(CLASSES[r['class']] for r in wins)
    plc = collections.Counter(CLASSES[r['class']] for r in wins if r['placebo'])
    print('usable crops', len(wins), dict(cnt)); print('with placebo  ', sum(plc.values()), dict(plc))
    print('geometry violations:', check_geometry(wins))
    sides = np.array([r['side'] for r in wins]); bw = np.array([r['box'][2] - r['box'][0] for r in wins]); bh = np.array([r['box'][3] - r['box'][1] for r in wins])
    print('window side p10/50/90', np.percentile(sides, [10, 50, 90]).round(0), '| dilated box w p50', np.median(bw), 'h p50', np.median(bh))
    for res in (224, 448):
        g = grid(res)
        tok = sides / g
        hit = np.array([grid_geometry(res, r['side'], r['ng'][0], r['ng'][1], r['box'])[1].sum() for r in wins])
        ov = np.array([grid_geometry(res, r['side'], r['ng'][0], r['ng'][1], r['box'])[0].sum() for r in wins])
        print(f'res {res}: token = {tok.mean():.1f} px of the crop | hit tokens per window p10/50/90 {np.percentile(hit, [10, 50, 90])} | chance {100 * hit.mean() / g / g:.1f}% | overlap tokens p50 {np.median(ov)}')
        for c in range(7):
            m = np.array([r['class'] == c for r in wins])
            if m.any(): print(f'   {CLASSES[c]:6s} chance {100 * hit[m].mean() / g / g:5.1f}%  (box {bw[m].mean():.0f}x{bh[m].mean():.0f} px, window {sides[m].mean():.0f} px)')
    if sheet_path:
        cw, ch = 330, 250
        sheet = Image.new('RGB', (4 * cw, 7 * ch), 'white'); dr = ImageDraw.Draw(sheet)
        rs = np.random.RandomState(3)
        for c in range(7):
            ids = np.where(np.array([r['class'] == c for r in wins]))[0]
            if not len(ids): continue
            for k, i in enumerate(rs.choice(ids, min(4, len(ids)), replace=False)):
                r = wins[i]; im = Image.open(r['path']).convert('RGB'); d = ImageDraw.Draw(im)
                for key, col in (('ok', (0, 220, 0)), ('placebo', (0, 120, 255)), ('ng', (255, 0, 0))):
                    if r[key]: d.rectangle([r[key][0], r[key][1], r[key][0] + r['side'] - 1, r[key][1] + r['side'] - 1], outline=col, width=2)
                d.rectangle(r['box'], outline=(255, 255, 0), width=2)
                im.thumbnail((cw - 6, ch - 24)); sheet.paste(im, (k * cw + 3, c * ch + 20))
                dr.text((k * cw + 3, c * ch + 3), f'{CLASSES[c]} side {r["side"]} box {bw[i]}x{bh[i]} crop {r["W"]}x{r["H"]}', fill=(0, 0, 0))
        sheet.save(sheet_path); print('saved', sheet_path)


# ----------------------------------------------------------------------------- features
def tf(res):
    return T.Compose([T.Resize((res, res)), T.ToTensor(), T.Normalize(mean=e.MEAN, std=e.STD)])


@torch.no_grad()
def tokens_of(items, res):
    """items: (path, x, y, side, jpeg_quality); side None = whole image -> L2-normalised tokens float16 [N, g*g, dim]"""
    if FEAT[0] == 'dino_s':                                         # the encoders are loaded on demand: a rescoring run may not need them
        if getattr(e, 'dino_model', None) is None:
            e.dino_model = e.load_dinov2()
    elif getattr(e, 'hiera_model', None) is None:
        e.hiera_model = e.load_hiera()
    out = np.zeros((len(items), grid(res) ** 2, dim()), np.float16)
    t = tf(res); B = 32 if res <= 224 else 8
    for lo in range(0, len(items), B):
        xs = []
        for p, x, y, s, q in items[lo:lo + B]:
            im = Image.open(p).convert('RGB')
            if q:
                buf = io.BytesIO(); im.save(buf, format='JPEG', quality=q); im = Image.open(io.BytesIO(buf.getvalue())).convert('RGB')
            if s is not None:
                im = im.crop((x, y, x + s, y + s))
            xs.append(t(im))
        x = torch.stack(xs).to(DEV)
        if FEAT[0] == 'dino_s':
            f = e.dino_model.forward_features(x)['x_norm_patchtokens']
        else:
            _, hf = e.hiera_model(x, return_intermediates=True)
            h = hf[int(FEAT[0][-1]) - 1]
            if h.shape[1] != h.shape[2]:                                            # [B, C, h, w] -> [B, h, w, C]
                h = h.permute(0, 2, 3, 1)
            f = h.reshape(h.shape[0], h.shape[1] * h.shape[2], h.shape[3])
        out[lo:lo + len(xs)] = torch.nn.functional.normalize(f, dim=-1).half().cpu().numpy()
    if RESCORE[0]:                                                  # in a rescoring run the encoder is needed here only; free its memory for the banks
        if FEAT[0] == 'dino_s':
            e.dino_model = None
        else:
            e.hiera_model = None
        torch.cuda.empty_cache()
    return out


def extract(wins, res, which):
    return tokens_of([(r['path'], r[which][0], r[which][1], r['side'], None) for r in wins], res)


# ----------------------------------------------------------------------------- scoring
@torch.no_grad()
def score(test_tokens, bank, res, hit=None, own=None, chunk_tokens=4096, bank_chunk=100000):
    """per window: image score (max cosine distance to the bank), flat index of the most anomalous token, and `ex`:
    [mean distance of the box tokens, of the other tokens (NaN without `hit`),
     background-centred scores: max - median, mean of the top 2% - median, max - mean].
    The centred scores cancel a window-specific offset (position, product, illumination) that the plain maximum
    carries. `own` adds per-window reference tokens."""
    g, D = grid(res), dim()
    bank = torch.from_numpy(np.ascontiguousarray(bank)).to(DEV)
    per = max(1, chunk_tokens // (g * g))
    bank_chunk = max(20000, min(bank_chunk, int(1.5e8 // (2 * per * g * g))))     # similarity block of at most ~150 MB (stage 1 has 3136 tokens per window)
    img, arg = np.zeros(len(test_tokens), np.float32), np.zeros(len(test_tokens), np.int64)
    ex = np.full((len(test_tokens), 5), np.nan, np.float32)
    for lo in range(0, len(test_tokens), per):
        hi = min(lo + per, len(test_tokens))
        t = torch.from_numpy(test_tokens[lo:hi]).to(DEV).reshape(-1, D)
        best = torch.full((t.shape[0], 1), -1.0, device=DEV, dtype=torch.float16)
        for b in range(0, bank.shape[0], bank_chunk):
            best = torch.maximum(best, (t @ bank[b:b + bank_chunk].T).max(1, keepdim=True)[0])
        if own is not None:
            o = torch.from_numpy(np.ascontiguousarray(own[lo:hi])).to(DEV)
            sim_own = torch.einsum('btd,bsd->bts', t.view(hi - lo, g * g, D), o).max(2)[0]
            best = torch.maximum(best, sim_own.reshape(-1, 1))
        d = (1 - best.float()).reshape(-1, g * g)
        mx, md, mu = d.max(1)[0], d.median(1).values, d.mean(1)
        tp = d.topk(max(1, (g * g) // 50), 1).values.mean(1)
        img[lo:hi] = mx.cpu().numpy(); arg[lo:hi] = d.argmax(1).cpu().numpy()
        if hit is not None:
            h = torch.from_numpy(hit[lo:hi]).to(DEV)
            hm = (d * h).sum(1) / h.sum(1); rm = (d * ~h).sum(1) / (~h).sum(1)
        else:
            hm = rm = torch.full_like(mx, float('nan'))
        ex[lo:hi] = torch.stack([hm, rm, mx - md, tp - md, mx - mu], 1).cpu().numpy()
    return img, arg, ex


def segments(cfg, c, seed, ids, idx_ng, TO, TN, OV, tok_ng, ov_ng, normal_paths, pair, public_paths, side_c):
    """yield (bank tokens, test positions into ids); the test positions partition range(len(ids)).
    bank None = the bank is built per crop by the caller"""
    rng = random.Random(1000 * seed + 17)
    n = len(ids)
    base = cfg[:-4] if cfg.endswith('_own') else cfg
    if base == 'cross':
        parts = []
        for c2 in range(len(CLASSES)):
            if c2 == c: continue
            cand = sorted(idx_ng[c2]); rng.shuffle(cand)
            parts += [tok_ng[i][~ov_ng[i]] for i in cand[:N_PER_CLASS]]
        yield np.concatenate(parts, 0), np.arange(n)
    elif base.startswith('self_ok'):
        k = base[len('self_ok'):].strip('_')
        if k == 'all':
            perm = list(range(n)); rng.shuffle(perm)
            for f in np.array_split(np.array(perm), 5):
                yield np.concatenate([TO[i] for i in range(n) if i not in set(f)]), f
        else:
            pick = set(rng.sample(range(n), int(k)))
            yield np.concatenate([TO[i] for i in pick]), np.array([i for i in range(n) if i not in pick])
    elif base in ('retrieve20', 'retrieved5'):
        yield None, np.arange(n)
    elif base.startswith('self_ng'):
        k = base[len('self_ng'):].replace('_contam', '').strip('_')
        clean = 'contam' not in base
        if k == 'all':
            perm = list(range(n)); rng.shuffle(perm)
            for f in np.array_split(np.array(perm), 5):
                yield np.concatenate([TN[i][~OV[i]] for i in range(n) if i not in set(f)]), f
        else:
            pick = set(rng.sample(range(n), int(k)))
            yield np.concatenate([TN[i][~OV[i]] if clean else TN[i] for i in pick]), np.array([i for i in range(n) if i not in pick])
    elif base.startswith('normalset'):
        pick = rng.sample(range(len(normal_paths)), int(base[len('normalset'):]))
        yield tokens_of([(normal_paths[i], None, None, None, None) for i in pick], RES[0]).reshape(-1, dim()), np.arange(n)
    elif base.startswith('normalcrop'):
        q = 75 if base.endswith('_q75') else None
        items, tries = [], 0
        while len(items) < 200 and tries < 1000:
            tries += 1
            p = normal_paths[rng.randrange(len(normal_paths))]
            with Image.open(p) as im:
                W, H = im.size
            if min(W, H) <= side_c:
                continue
            items.append((p, rng.randrange(W - side_c + 1), rng.randrange(H - side_c + 1), side_c, q))
        yield tokens_of(items, RES[0]).reshape(-1, dim()), np.arange(n)
    elif base == 'public200':
        pick = rng.sample(range(len(public_paths)), 200)
        yield tokens_of([(public_paths[i], None, None, None, None) for i in pick], RES[0]).reshape(-1, dim()), np.arange(n)
    else:
        raise ValueError(cfg)


def evaluate(res, configs, classes, max_crops):
    RES[0] = res
    wins = build_windows()
    with open(os.path.join(OUTD, 'windows.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['image', 'class', 'side', 'ok_x', 'ok_y', 'ng_x', 'ng_y', 'placebo_x', 'placebo_y', 'box'])
        for r in wins: w.writerow([r['image'], CLASSES[r['class']], r['side'], *r['ok'], *r['ng'], *(r['placebo'] or ('', '')), ' '.join(map(str, r['box']))])
    csv.field_size_limit(10 ** 9)
    normal_paths = [rel(r['target_image']) for r in csv.DictReader(open(os.path.join(DATA, 'ok_negatives_manifest.csv'), encoding='utf-8'))]
    pair = {}
    pf = os.path.join(OUTD, 'pairing_top5.csv')
    if os.path.exists(pf):
        by_name = {os.path.basename(p): p for p in normal_paths}
        for r in csv.DictReader(open(pf, encoding='utf-8')):
            pair[r['defect_image']] = [by_name[r[f'nn{k}_image']] for k in range(1, 6) if r[f'nn{k}_image'] in by_name]
    public_paths = []
    for cat in sorted(os.listdir(e.TEST_DIR)):
        d = os.path.join(e.TEST_DIR, cat, 'images')
        if os.path.isdir(d):
            public_paths += [os.path.join(d, n) for n in sorted(os.listdir(d)) if '-train-good-' in n]
    rng = np.random.RandomState(0)
    keep = np.zeros(len(wins), bool)
    for c in classes:
        ids = np.where(np.array([r['class'] == c for r in wins]))[0]
        keep[rng.choice(ids, min(max_crops, len(ids)), replace=False)] = True
    wins = [r for k, r in enumerate(wins) if keep[k]]
    idx_ng = collections.defaultdict(list)
    for i, r in enumerate(wins): idx_ng[r['class']].append(i)
    log(f'usable crops {len(wins)} |', dict(collections.Counter(CLASSES[r["class"]] for r in wins)), '| placebo', sum(r['placebo'] is not None for r in wins), '| MVTec train-good', len(public_paths), '| paired crops', len(pair))
    cache = os.path.join(OUTD, f'cache_res{res}{TAG}' if FEAT[0] == 'dino_s' else f'cache_{FEAT[0]}_res{res}{TAG}')
    names = [r['path'] + '|' + str(r['ok']) for r in wins]
    cached = os.path.exists(os.path.join(cache, 'names.json')) and json.load(open(os.path.join(cache, 'names.json'))) == names
    if not cached:                                                  # the encoders are only needed when the features are extracted (tokens_of loads them on demand)
        if FEAT[0] == 'dino_s':
            e.dino_model = e.load_dinov2()
        else:
            e.hiera_model = e.load_hiera()
    geo = np.array([grid_geometry(res, r['side'], r['ng'][0], r['ng'][1], r['box']) for r in wins])
    ov_ng, inside = geo[:, 0], geo[:, 1]
    log('features ...'); t0 = time.time()
    if cached:
        tok_ok, tok_ng = np.load(os.path.join(cache, 'ok.npy')), np.load(os.path.join(cache, 'ng.npy'))
    else:
        tok_ok, tok_ng = extract(wins, res, 'ok'), extract(wins, res, 'ng')
        os.makedirs(cache, exist_ok=True); json.dump(names, open(os.path.join(cache, 'names.json'), 'w'))
        np.save(os.path.join(cache, 'ok.npy'), tok_ok); np.save(os.path.join(cache, 'ng.npy'), tok_ng)
    has_pl = np.array([r['placebo'] is not None for r in wins])
    pl_idx = np.where(has_pl)[0]; pl_pos = {i: k for k, i in enumerate(pl_idx)}
    tok_pl = extract([wins[i] for i in pl_idx], res, 'placebo') if has_pl.any() else None
    log(f'features done ({time.time() - t0:.0f} s)')
    results = {}
    suffix = f'{FEAT[0]}_' if FEAT[0] != 'dino_s' else ''
    res_file = os.path.join(OUTD, f'paired_windows_{suffix}res{res}{TAG}.json')
    if os.path.exists(res_file): results.update(json.load(open(res_file)))
    OLD = json.load(open(RESCORE[0], encoding='utf-8')) if RESCORE[0] else {}
    DONE = set()
    if RESCORE[0]:
        DONE = {k for k, v in results.items() if isinstance(v, dict) and v.get('rescored')}     # rescored by an interrupted earlier run
        results.update({k: v for k, v in OLD.items() if k not in DONE})             # every other record is kept as it was
        log(f'rescoring the box-dependent fields of {len(OLD) - len(DONE)} of {len(OLD)} records from', RESCORE[0])
    for c in classes:
        ids = np.array(idx_ng[c])
        if len(ids) < 50:
            log(f'{CLASSES[c]}: only {len(ids)} usable crops, skipped'); continue
        TO, TN, OV, IN = tok_ok[ids], tok_ng[ids], ov_ng[ids], inside[ids]
        side_c = int(np.median([wins[i]['side'] for i in ids]))
        n = len(ids)
        for cfg in configs:
            for s in range(SEEDS.get(cfg, 5)):
                key = f'{cfg}|{CLASSES[c]}|{s}'
                if (not RESCORE[0] and key in results) or (RESCORE[0] and (key not in OLD or key in DONE)): continue
                old = OLD.get(key) if RESCORE[0] else None
                t0 = time.time()
                so, sn = (np.full(n, np.nan, np.float32) for _ in range(2))
                an = np.zeros(n, np.int64)
                so_ex, sn_ex = (np.full((n, 5), np.nan, np.float32) for _ in range(2))
                sp, sp_ex, n_bank = {}, {}, 0
                own_mode = cfg.endswith('_own')      # negatives = placebo windows; the own OK window is no negative of itself

                def run(pos, bank, own=None):
                    """score the OK / NG (and placebo) windows of the crops at positions pos against one bank"""
                    o = None if own is None else own[pos]
                    if RESCORE[0]:                                          # NG windows only
                        sn[pos], an[pos], x = score(TN[pos], bank, res, hit=IN[pos], own=o); sn_ex[pos] = x
                        for i in pos:
                            if ids[i] in pl_pos: sp[i] = np.nan
                        return
                    so[pos], _, x = score(TO[pos], bank, res, own=None if (o is None or own_mode) else o); so_ex[pos] = x
                    sn[pos], an[pos], x = score(TN[pos], bank, res, hit=IN[pos], own=o); sn_ex[pos] = x
                    pl = [i for i in pos if ids[i] in pl_pos]
                    if pl:
                        s_pl, _, x = score(tok_pl[[pl_pos[ids[i]] for i in pl]], bank, res, own=None if own is None else own[pl])
                        for k, i in enumerate(pl):
                            sp[i], sp_ex[i] = s_pl[k], x[k]

                if cfg.startswith('retrieve20'):                  # content-matched OK windows of the other crops
                    desc = torch.nn.functional.normalize(torch.from_numpy(TO.astype(np.float32).mean(1)).to(DEV), dim=-1)
                    top = (desc @ desc.T).topk(21, dim=1).indices.cpu().numpy()[:, 1:]
                    for i in range(n):
                        run(np.array([i]), TO[top[i]].reshape(-1, dim()), TO if own_mode else None)
                    n_bank = 20 * TO.shape[1]
                elif cfg == 'retrieved5':
                    cache_r = {}
                    for i in range(n):
                        b = retrieved_bank(wins[ids[i]], pair.get(wins[ids[i]]['image'], []), cache_r)
                        if b is not None:
                            run(np.array([i]), b); n_bank = max(n_bank, len(b))
                else:
                    own = TO if cfg.endswith('_own') else None
                    for bank, pos in segments(cfg, c, s, ids, idx_ng, TO, TN, OV, tok_ng, ov_ng, normal_paths, pair, public_paths, side_c):
                        n_bank = len(bank); run(pos, bank, own)
                m = ~np.isnan(sn)
                if m.sum() < 50: continue
                kk = np.array(sorted(sp))                              # crops with a placebo window
                if own_mode:
                    if len(kk) < 30:
                        log(f'  {key}: skipped, only {len(kk)} crops with a placebo window'); continue
                    m = np.zeros(n, bool); m[kk] = True                # negatives = placebo windows
                if RESCORE[0]:
                    v = m.copy(); v[m] = ~np.isnan(sn_ex[m, 1])       # windows whose box leaves background tokens
                    old.update(hit=float(np.mean(IN[m, an[m].astype(int)])), chance=float(IN[m].mean()),
                               contrast=float(np.mean(sn_ex[v, 0] - sn_ex[v, 1])), contrast_pos=float(np.mean(sn_ex[v, 0] > sn_ex[v, 1])),
                               n_contrast=int(v.sum()), rescored='hit/chance/contrast after the hit-mask fix')
                    results[key] = old
                    json.dump(results, open(res_file, 'w'), indent=1)
                    log(f'  {key}: hit {old["hit"]:.3f} (chance {old["chance"]:.3f}) contrast {old["contrast"]:+.4f} ({old["contrast_pos"]:.2f}) ({time.time() - t0:.1f}s)')
                    continue
                if own_mode:
                    neg, neg_ex, pos_, pos_ex = np.array([sp[k] for k in kk]), np.array([sp_ex[k] for k in kk]), sn[kk], sn_ex[kk]
                else:
                    neg, neg_ex, pos_, pos_ex = so[m], so_ex[m], sn[m], sn_ex[m]
                Y = torch.from_numpy(np.r_[np.zeros(len(neg)), np.ones(len(pos_))]).to(DEV)

                def am(k=None):                                        # AUROC / AP / F1 of a window score (None = plain maximum)
                    S = torch.from_numpy(np.r_[neg if k is None else neg_ex[:, k], pos_ if k is None else pos_ex[:, k]]).to(DEV)
                    return e.auc_ap(S, Y)[0], e.auc_ap(S, Y)[1], e.f1_max(S, Y)

                def au(a, b):
                    return e.auc_ap(torch.from_numpy(np.r_[a, b]).to(DEV), torch.from_numpy(np.r_[np.zeros(len(a)), np.ones(len(b))]).to(DEV))[0]

                mm = am(); v = m.copy(); v[m] = ~np.isnan(sn_ex[m, 1])   # windows whose box leaves background tokens
                r = {'n_test': int(len(neg) + len(pos_)), 'img_auc': mm[0], 'img_ap': mm[1], 'img_f1max': mm[2],
                     'paired_acc': float(np.mean(pos_ > neg)),
                     'auc_centered': am(2)[0], 'auc_topk': am(3)[0], 'auc_excess': am(4)[0],
                     'f1_centered': am(2)[2], 'paired_centered': float(np.mean(pos_ex[:, 2] > neg_ex[:, 2])),
                     'hit': float(np.mean(IN[m, an[m].astype(int)])), 'chance': float(IN[m].mean()),
                     'contrast': float(np.mean(sn_ex[v, 0] - sn_ex[v, 1])), 'contrast_pos': float(np.mean(sn_ex[v, 0] > sn_ex[v, 1])), 'n_contrast': int(v.sum()),
                     'mean_score_ok': float(neg.mean()), 'mean_score_ng': float(pos_.mean()), 'bank_tokens': int(n_bank),
                     'seconds': round(time.time() - t0, 1)}
                if len(kk) >= 30:
                    spl, spl_ex = np.array([sp[k] for k in kk]), np.array([sp_ex[k] for k in kk])
                    r.update(n_placebo=len(kk), placebo_auc=au(so[kk], spl), placebo_auc_c=au(so_ex[kk, 2], spl_ex[:, 2]),
                             plsub_auc=au(spl, sn[kk]), plsub_auc_c=au(spl_ex[:, 2], sn_ex[kk, 2]), plsub_paired=float(np.mean(sn[kk] > spl)))
                results[key] = r
                json.dump(results, open(res_file, 'w'), indent=1)
                log(f'  {key}: auc {r["img_auc"]:.4f} centred {r["auc_centered"]:.4f} topk {r["auc_topk"]:.4f} paired {r["paired_acc"]:.3f} '
                    f'placebo {r.get("placebo_auc", float("nan")):.3f} hit {r["hit"]:.3f} (chance {r["chance"]:.3f}) contrast {r["contrast"]:+.4f} ({r["contrast_pos"]:.2f}) ({r["seconds"]}s)')
    summarise(res, configs, classes, results)
    return results


def retrieved_bank(w, normals, cache):
    """3x3 windows of the crop's side (rounded to 8 px) from each retrieved normal image"""
    if not normals: return None
    s = max(8, 8 * round(w['side'] / 8))
    parts = []
    for p in normals[:5]:
        k = (p, s)
        if k not in cache:
            with Image.open(p) as im: W, H = im.size
            if min(W, H) <= s: cache[k] = np.zeros((0, grid(RES[0]) ** 2, dim()), np.float16)
            else:
                xs = sorted({0, (W - s) // 2, W - s}); ys = sorted({0, (H - s) // 2, H - s})
                cache[k] = tokens_of([(p, x, y, s, None) for y in ys for x in xs], RES[0])
        parts.append(cache[k].reshape(-1, dim()))
    b = np.concatenate(parts, 0)
    return b if len(b) else None


def summarise(res, configs, classes, results):
    F = ('img_auc', 'auc_centered', 'auc_topk', 'paired_acc', 'paired_centered', 'placebo_auc', 'placebo_auc_c', 'plsub_auc', 'plsub_auc_c',
         'hit', 'chance', 'contrast', 'contrast_pos')
    lines = [f'Production FPC crops, paired windows (OK / NG of equal side from the same crop), features {FEAT[0]} at {res} px, % , mean ± std over seeds.',
             'window AUROC = OK vs NG with the plain maximum of the token distance map; centred = max - median and top2% = mean of the top 2% - median of the same map;',
             'placebo AUROC = OK vs placebo (control, ~50 expected); NG-vs-placebo = same crops, placebo as negatives. For *_own banks the own OK window is',
             'an extra reference and the negatives are the placebo windows. pointing hit = most anomalous token inside the defect box (chance = box share);',
             'contrast>0 = share of NG windows whose box tokens are more anomalous than the other tokens of the same window.',
             '', '| bank | class | n crops | window AUROC | AUROC centred | AUROC top2% | paired acc | placebo AUROC | placebo centred | NG-vs-placebo | pointing hit | chance | contrast>0 |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for cfg in configs:
        rows = []
        for c in classes:
            rs = [results[k] for k in results if k.startswith(f'{cfg}|{CLASSES[c]}|')]
            if not rs: continue
            rows.append(rs)
            m = lambda f: np.nanmean([r.get(f, np.nan) for r in rs]); sd = lambda f: np.nanstd([r.get(f, np.nan) for r in rs])
            cell = lambda f: f'{100 * m(f):.2f} ± {100 * sd(f):.2f}'
            lines.append(f'| {cfg} | {CLASSES[c]} | {rs[0]["n_test"]} | {cell("img_auc")} | {cell("auc_centered")} | {cell("auc_topk")} | {cell("paired_acc")} | '
                         f'{cell("placebo_auc")} | {cell("placebo_auc_c")} | {cell("plsub_auc")} | {cell("hit")} | {100 * m("chance"):.1f} | {cell("contrast_pos")} |')
        if rows:
            ns = min(len(r) for r in rows)
            per_seed = [{f: float(np.nanmean([r[s].get(f, np.nan) for r in rows])) for f in F} for s in range(ns)]
            mean = {f: float(np.nanmean([p[f] for p in per_seed])) for f in F}; std = {f: float(np.nanstd([p[f] for p in per_seed])) for f in F}
            c2 = lambda f: f'{100 * mean[f]:.2f} ± {100 * std[f]:.2f}'
            lines.append(f'| {cfg} | **mean of {len(rows)} classes** | | **{c2("img_auc")}** | **{c2("auc_centered")}** | {c2("auc_topk")} | {c2("paired_acc")} | '
                         f'{c2("placebo_auc")} | {c2("placebo_auc_c")} | {c2("plsub_auc")} | {c2("hit")} | {100 * mean["chance"]:.1f} | {c2("contrast_pos")} |')
    text = '\n'.join(lines) + '\n'
    sf = f'{FEAT[0]}_' if FEAT[0] != 'dino_s' else ''
    open(os.path.join(OUTD, f'paired_windows_{sf}res{res}{TAG}_summary.md'), 'w', encoding='utf-8').write(text)
    log('\n' + text)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', type=int, default=224)
    ap.add_argument('--classes', default='')
    ap.add_argument('--configs', default=','.join(ALL_CONFIGS))
    ap.add_argument('--max_crops', type=int, default=10 ** 9)
    ap.add_argument('--tag', default='')
    ap.add_argument('--feat', default='dino_s', help='dino_s | hiera1 | hiera2 | hiera3')
    ap.add_argument('--rescore_from', default='', help='earlier results file: recompute only hit / chance / contrast')
    ap.add_argument('--selftest', nargs='?', const='default', default=None, help='geometry checks only, optional contact-sheet path')
    a = ap.parse_args()
    if a.selftest is not None:
        selftest(None if a.selftest == 'default' else a.selftest); sys.exit()
    classes = [CLASSES.index(c) for c in a.classes.split(',')] if a.classes else list(range(7))
    TAG = a.tag
    FEAT[0] = a.feat
    RESCORE[0] = a.rescore_from or None
    evaluate(a.res, a.configs.split(','), classes, a.max_crops)
