"""Production FPC crops with the fused multi-level features of NexViTAD: adapted against frozen encoders.

Feature sources (all read from one encoder pass)
  dino_s     DINOv2 ViT-S/14 patch tokens, plain resize (the protocol of fpc_windows.py; one 16x16 level)
  dino_blur  the same tokens from the blurred copy that NexViTAD feeds to DINOv2 (E1 'dino_knn')
  hiera      frozen Hiera-H, four stages (56, 28, 14, 7 px stride at 224 px)
  frozenHD   frozen Hiera-H with the blurred DINOv2 tokens resized to every stage (E1 'frozen_knn')
  trained:*  adapters + DINO projection of one NexViTAD checkpoint (E1 'trained_knn')

Scoring
  The protocol of fpc_windows.py applied per level and fused as in E1. Tokens of every level are L2-normalised and
  the distance map of a level is 1 - max cosine similarity to the tokens of the library at that level. The maps are
  averaged on the token grid of the finest level, and the window score is the plain maximum of the fused map (also
  max - median). With one level this is exactly fpc_windows.py. Stage 1 of Hiera (56x56) is average-pooled 2x2 so
  that the finest level does not dominate the cost; --pool0 0 disables this for every source.
Libraries
  self_ok10 / self_ok50 : OK windows of the same class, the same seeded draws as fpc_windows.py (drawn from all
                          usable crops of the class; the drawn crops leave the test set of that draw)
  public200             : 200 MVTec-AD train-good images, whole image resized (draw 0 of fpc_windows.py)
Usage: python fpc_fused.py --sources dino_s,hiera,frozenHD --ckpts single=DIR,mtl=DIR --libs self_ok50,public200
                             [--seeds 5] [--max_crops 500] [--classes 0,1] [--pool0 1] [--tag smoke]
"""
import os, sys, io, json, time, random, argparse, zlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_standard as e
import run_info
import fpc_windows as fw

OUTD = fw.OUTD
RES = 224
POOL0 = [True]
DEV = 'cuda'
SOURCES, CKPTS, TAG = [], {}, ['']
NEED_HIERA = lambda: any(s not in ('dino_s', 'dino_blur') for s in SOURCES)
log = fw.log


# ----------------------------------------------------------------------------- models
def load_one(d):
    """adapters + DINO projection of one NexViTAD checkpoint directory (as eval_standard.load_checkpoints, one dir)"""
    import hieraAdapter, dinov2Projection
    cat = None
    txt = os.path.join(d, 'combination_summary.txt')
    if os.path.exists(txt):
        for enc in ('utf-8', 'gbk'):
            try:
                lines = open(txt, encoding=enc).read().splitlines()
            except UnicodeDecodeError:
                continue
            for line in lines:
                if run_info.is_test(line):
                    cat = line.split(':')[1].strip()
            if cat:
                break
    ck = torch.load(os.path.join(d, 'final_model.pth'), map_location='cpu')
    adapters = [hieraAdapter.HieraAdapter(dim, 64).to(DEV).eval() for dim in [256, 512, 1024, 2048]]
    for a, s in zip(adapters, ck['adapters']):
        a.load_state_dict(s)
    proj = dinov2Projection.DinoFeatureProjection(input_dim=384).to(DEV).eval()
    proj.load_state_dict(ck['dino_proj'])
    info = {'adapters': adapters, 'proj': proj, 'dir': os.path.basename(d), 'heldout': cat,
            'n_targets': len(ck.get('target_dirs', [])), 'keys': sorted(ck.keys())}
    del ck
    return info


@torch.no_grad()
def encode(items, bs=4):
    """items: (path, x, y, side, jpeg quality); side None = whole image.
    -> per item and source a list of level maps [h, w, C] (float32, GPU)"""
    out = []
    for lo in range(0, len(items), bs):
        xs, xss = [], []
        for p, x, y, s, q in items[lo:lo + bs]:
            im = Image.open(p).convert('RGB')
            if q:
                buf = io.BytesIO(); im.save(buf, format='JPEG', quality=q); im = Image.open(io.BytesIO(buf.getvalue())).convert('RGB')
            if s is not None:
                im = im.crop((x, y, x + s, y + s))
            xs.append(e.transform(im))
            torch.manual_seed(zlib.crc32(f'{p}|{x},{y},{s}'.encode()))     # the blur sigma is random in NexViTAD
            xss.append(e.transform1(im))
        xb, xb_s = torch.stack(xs).to(DEV), torch.stack(xss).to(DEV)
        du = e.dino_model.forward_features(xb)['x_norm_patchtokens']
        db = hf = None
        if NEED_HIERA():
            _, hfb = e.hiera_model(xb, return_intermediates=True)
            hf = [f if f.shape[1] == f.shape[2] else f.permute(0, 2, 3, 1) for f in hfb]      # -> [B, h, w, C]
            db = e.dino_model.forward_features(xb_s)['x_norm_patchtokens']
        g = xb.shape[-1] // 14
        for b in range(len(xs)):
            feats = {}
            d1 = du[b].reshape(g, g, -1).float()
            if 'dino_s' in SOURCES:
                feats['dino_s'] = [d1]
            if hf is not None:
                h1 = [f[b].float() for f in hf]
                db1 = db[b].reshape(g, g, -1).float()
                if 'dino_blur' in SOURCES:
                    feats['dino_blur'] = [db1]
                if 'hiera' in SOURCES:
                    feats['hiera'] = h1
                if 'frozenHD' in SOURCES:
                    feats['frozenHD'] = e.level_features(h1, db1, 'frozen_knn')
                for name, ck in CKPTS.items():
                    feats[f'trained:{name}'] = e.level_features(h1, db1, 'trained_knn', ck)
            out.append(feats)
    return out


def prep(levels):
    """[h, w, C] float32 -> [N, C] fp16 unit tokens, stage 1 optionally average-pooled 2x2"""
    out = []
    for li, f in enumerate(levels):
        if li == 0 and POOL0[0] and f.shape[0] > 28:
            f = F.avg_pool2d(f.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
        out.append(F.normalize(f.reshape(-1, f.shape[-1]), dim=-1).half())
    return out


@torch.no_grad()
def fused_maps(levels, banks):
    """levels: [N, C] unit tokens of one window; banks: per seed a list of level banks ([n, N, C] or [M, C]).
    -> per seed the mean over levels of the (1 - max cosine similarity) maps on the grid of the finest level
    (the finest level enters with its own values, coarser levels bilinearly resized), [g0, g0] float32"""
    ns = len(banks)
    out = [None] * ns
    g0 = int(round(levels[0].shape[0] ** 0.5))
    for li, t in enumerate(levels):
        g = int(round(t.shape[0] ** 0.5))
        bl = [b[li].reshape(-1, t.shape[1]) for b in banks]
        per = max(1, int(3e8 // (2 * bl[0].shape[0] * t.shape[0])))      # seeds per matmul: similarity block <= ~300 MB
        best = torch.empty(t.shape[0], ns, device=DEV, dtype=torch.float16)
        for lo in range(0, ns, per):
            sim = t @ torch.cat(bl[lo:lo + per], 0).T                     # [N, per * M], seed-major
            best[:, lo:lo + per] = sim.view(t.shape[0], len(bl[lo:lo + per]), bl[0].shape[0]).max(2)[0]
            del sim
        for s in range(ns):
            d = (1 - best[:, s].float()).reshape(1, 1, g, g)
            mp = d[0, 0] if li == 0 else F.interpolate(d, size=(g0, g0), mode='bilinear', align_corners=False)[0, 0]
            out[s] = mp if out[s] is None else out[s] + mp
    return [o / len(levels) for o in out]


# ----------------------------------------------------------------------------- geometry
def box_mask(side, wx, wy, box, g):
    """g x g cells of the square window: cells whose centre lies in the dilated box (window coordinates, crop px);
    the cells overlapping the box by >= 1 px if that set is empty. Same rule as fpc_windows.grid_geometry."""
    t = side / g
    j = np.arange(g)
    x0, x1 = j * t, (j + 1) * t
    bx1, by1, bx2, by2 = box[0] - wx, box[1] - wy, box[2] - wx, box[3] - wy
    over = (x0 < bx2 - 0.5) & (x1 > bx1 + 0.5)
    c = (j + 0.5) * t
    inside = (c[:, None] >= by1) & (c[:, None] <= by2) & (c[None, :] >= bx1) & (c[None, :] <= bx2)
    if not inside.any():
        inside = over[:, None] & over[None, :]
    return inside.reshape(-1)


def public_paths():
    out = []
    for cat in sorted(os.listdir(e.TEST_DIR)):
        d = os.path.join(e.TEST_DIR, cat, 'images')
        if os.path.isdir(d):
            out += [os.path.join(d, n) for n in sorted(os.listdir(d)) if '-train-good-' in n]
    return out


def auc(a, b):
    """AUROC of b (positives) against a (negatives)"""
    return e.auc_ap(torch.from_numpy(np.r_[a, b]).to(DEV), torch.from_numpy(np.r_[np.zeros(len(a)), np.ones(len(b))]).to(DEV))[0]


def mem():
    return f'alloc {torch.cuda.memory_allocated() / 2 ** 30:.2f} peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} free {torch.cuda.mem_get_info()[0] / 2 ** 30:.2f} GB'


# ----------------------------------------------------------------------------- main
def main(a):
    POOL0[0] = bool(a.pool0)
    SOURCES[:] = [s for s in a.sources.split(',') if s]
    for kv in filter(None, a.ckpts.split(',')):
        name, d = kv.split('=', 1)
        CKPTS[name] = load_one(d if os.path.isabs(d) else os.path.join(e.ROOT, d))
        SOURCES.append(f'trained:{name}')
        log('checkpoint', name, CKPTS[name]['dir'], '| held-out', CKPTS[name]['heldout'], '| targets', CKPTS[name]['n_targets'])
    seeds = list(range(a.seeds))
    libs = a.libs.split(',')
    wins = fw.build_windows()
    cls = np.array([r['class'] for r in wins])
    classes = [int(c) if c.isdigit() else fw.CLASSES.index(c) for c in a.classes.split(',')] if a.classes else list(range(7))
    keep = np.zeros(len(wins), bool)
    rng = np.random.RandomState(0)
    for c in range(7):                                                  # the draw of fpc_windows.evaluate
        ids = np.where(cls == c)[0]
        keep[rng.choice(ids, min(a.max_crops, len(ids)), replace=False)] = True
    e.dino_model = e.load_dinov2()
    if NEED_HIERA():
        e.hiera_model = e.load_hiera()
    res_file = os.path.join(OUTD, f'fused_res{RES}{a.tag}.json')
    results = {}
    if os.path.exists(res_file):
        results.update(json.load(open(res_file)))
    results['_meta'] = {'sources': SOURCES, 'pool0': POOL0[0], 'max_crops': a.max_crops, 'seeds': seeds, 'libs': libs,
                        'ckpts': {k: {kk: v[kk] for kk in ('dir', 'heldout', 'n_targets')} for k, v in CKPTS.items()}}
    pp = public_paths() if 'public200' in libs else []
    t_all = time.time()
    log(f'usable crops {len(wins)} | kept {int(keep.sum())} | sources {SOURCES} | pool0 {POOL0[0]} |', mem())
    for c in classes:
        ids_full = np.where(cls == c)[0]
        if len(ids_full) < 50:
            log(f'{fw.CLASSES[c]}: only {len(ids_full)} usable crops, skipped'); continue
        sub = np.where((cls == c) & keep)[0]
        pos = {i: k for k, i in enumerate(sub)}
        n_full = len(ids_full)
        picks = {}
        for lib in libs:
            for s in seeds:
                if lib.startswith('self_ok'):
                    picks[(lib, s)] = [int(ids_full[i]) for i in sorted(random.Random(1000 * s + 17).sample(range(n_full), int(lib[len('self_ok'):])))]
                elif lib == 'public200':
                    picks[(lib, s)] = sorted(random.Random(1000 * s + 17).sample(range(len(pp)), 200))
        pick_set = {k: set(v) for k, v in picks.items()}
        todo = [(src, lib, s) for src in SOURCES for lib in libs for s in seeds if f'{src}|{lib}|{fw.CLASSES[c]}|{s}' not in results]
        if not todo:
            log(f'[{fw.CLASSES[c]}] complete, skipped'); continue
        t0 = time.time()
        # ---- libraries: OK windows of the drawn crops (seed order; duplicates kept so that every draw is one slice)
        lib_ids, sl = [], {}
        for (lib, s), rows in picks.items():
            if lib == 'public200':
                continue
            sl[(lib, s)] = (len(lib_ids), len(lib_ids) + len(rows))
            lib_ids += rows
        banks = {}

        def prepped_all(items, bs=8):
            """per source, the unit tokens of every level for each item: one encoder pass, small batches
            (the float32 maps of a whole library are never held at once)"""
            P = {src: [] for src in SOURCES}
            for lo in range(0, len(items), bs):
                enc = encode(items[lo:lo + bs], bs=bs)
                for feats in enc:
                    for src in SOURCES:
                        P[src].append(prep(feats[src]))
                del enc
            return P

        if lib_ids:
            PL = prepped_all([(wins[i]['path'], *wins[i]['ok'], wins[i]['side'], None) for i in lib_ids])
            for src in SOURCES:
                P = PL[src]
                per = [torch.stack([p[li] for p in P]) for li in range(len(P[0]))]
                for (lib, s), (lo, hi) in sl.items():
                    banks[(src, lib, s)] = [r[lo:hi] for r in per]
                del per, P
            del PL
        if 'public200' in libs:
            for s in seeds:
                PP = prepped_all([(pp[i], None, None, None, None) for i in picks[('public200', s)]])
                for src in SOURCES:
                    P = PP[src]
                    banks[(src, 'public200', s)] = [torch.stack([p[li] for p in P], 0) for li in range(len(P[0]))]   # [images, N, C]
                    del P
                del PP
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        nb = sorted({(k[1], k[2], v[0].shape[0]) for k, v in banks.items() if k[0] == SOURCES[-1]})
        log(f'[{fw.CLASSES[c]}] crops full {n_full} kept {len(sub)} | bank (library, seed, windows) {nb} ({time.time() - t0:.0f} s) | {mem()}')
        # ---- test windows: OK / NG of every kept crop, placebo when the crop has one; hit masks per token grid
        items, which, crop_of = [], [], []
        for i in sub:
            r = wins[i]
            for key in ('ok', 'ng', 'placebo'):
                if r[key] is not None:
                    items.append((r['path'], *r[key], r['side'], None)); which.append(key); crop_of.append(i)
        grid = {src: int(round(banks[(src, libs[0], seeds[0])][0].shape[1] ** 0.5)) for src in SOURCES}
        masks, mt = {}, {}
        for src in SOURCES:
            if grid[src] not in masks:
                masks[grid[src]] = np.stack([box_mask(wins[q]['side'], *wins[q]['ng'], wins[q]['box'], grid[src]) for q in sub])
                mt[grid[src]] = [torch.from_numpy(m).to(DEV) for m in masks[grid[src]]]
        S = {(src, lib): {k: np.full((len(seeds), len(sub)), np.nan, np.float32) for k in ('ok', 'ng', 'pl', 'ok_c', 'ng_c', 'hit', 'con')}
             for src in SOURCES for lib in libs}
        t1 = time.time(); n_maps = 0
        for lo in range(0, len(items), a.bs):
            enc = encode(items[lo:lo + a.bs], bs=a.bs)
            for k, feats in enumerate(enc):
                i, key = crop_of[lo + k], which[lo + k]
                j = pos[i]
                for src in SOURCES:
                    lv = prep(feats[src])
                    hm = mt[grid[src]][j]
                    for lib in libs:
                        maps = fused_maps(lv, [banks[(src, lib, s)] for s in seeds])
                        n_maps += len(maps)
                        for s, m in zip(seeds, maps):
                            flat = m.reshape(-1)
                            mx = float(flat.max())
                            R = S[(src, lib)]
                            if key == 'ok':
                                R['ok'][s, j] = mx; R['ok_c'][s, j] = mx - float(flat.median())
                            elif key == 'ng':
                                R['ng'][s, j] = mx; R['ng_c'][s, j] = mx - float(flat.median())
                                R['hit'][s, j] = float(hm[int(flat.argmax())])
                                R['con'][s, j] = float(flat[hm].mean() - flat[~hm].mean())
                            else:
                                R['pl'][s, j] = mx
                    del lv
                del feats
            del enc
            if (lo // a.bs) % 40 == 0:
                el = time.time() - t1
                log(f'  {min(lo + a.bs, len(items))}/{len(items)} windows | {el:.0f} s | maps {n_maps} ({n_maps / max(el, 1e-6):.0f}/s) | {mem()}')
        # ---- metrics per (source, library, seed); crops drawn into the library of a seed leave its test set
        for src in SOURCES:
            for lib in libs:
                for s in seeds:
                    key = f'{src}|{lib}|{fw.CLASSES[c]}|{s}'
                    if key in results:
                        continue
                    R = S[(src, lib)]
                    m = np.array([i not in pick_set[(lib, s)] for i in sub])
                    so, sn = R['ok'][s][m], R['ng'][s][m]
                    sc = torch.from_numpy(np.r_[so, sn]).to(DEV)
                    Y = torch.from_numpy(np.r_[np.zeros(len(so)), np.ones(len(sn))]).to(DEV)
                    kk = np.array([k for k, i in enumerate(sub) if wins[i]['placebo'] is not None and m[k]], int)
                    r = {'n_test': int(2 * m.sum()), 'grid': grid[src], 'img_auc': e.auc_ap(sc, Y)[0], 'img_ap': e.auc_ap(sc, Y)[1],
                         'img_f1max': e.f1_max(sc, Y), 'paired_acc': float(np.mean(sn > so)),
                         'auc_centered': auc(R['ok_c'][s][m], R['ng_c'][s][m]),
                         'paired_centered': float(np.mean(R['ng_c'][s][m] > R['ok_c'][s][m])),
                         'hit': float(np.mean(R['hit'][s][m])), 'chance': float(masks[grid[src]][m].mean()),
                         'contrast': float(np.mean(R['con'][s][m])), 'contrast_pos': float(np.mean(R['con'][s][m] > 0)),
                         'mean_score_ok': float(so.mean()), 'mean_score_ng': float(sn.mean()),
                         'bank_windows': int(len(pick_set[(lib, s)])), 'seconds': round(time.time() - t1, 1)}
                    if len(kk) >= 30:
                        r.update(n_placebo=len(kk), placebo_auc=auc(R['ok'][s][kk], R['pl'][s][kk]),
                                 plsub_paired=float(np.mean(R['ng'][s][kk] > R['pl'][s][kk])))
                    results[key] = r
                    if a.save_scores:
                        np.save(os.path.join(OUTD, 'fused_scores', f'{a.tag}_{key.replace("|", "__").replace(":", "_")}.npy'),
                                np.stack([R['ok'][s], R['ng'][s], R['pl'][s]], 1))
                    log(f'  {key}: auc {r["img_auc"]:.4f} centred {r["auc_centered"]:.4f} paired {r["paired_acc"]:.3f} '
                        f'placebo {r.get("placebo_auc", float("nan")):.3f} hit {r["hit"]:.3f} (chance {r["chance"]:.3f}) contrast {r["contrast"]:+.4f}')
        json.dump(results, open(res_file, 'w'), indent=1)
        if a.save_scores:
            np.save(os.path.join(OUTD, 'fused_scores', f'{a.tag}_crops_{c}_{fw.CLASSES[c]}.npy'), np.array(sub))
        del banks, S
        torch.cuda.empty_cache()
        log(f'[{fw.CLASSES[c]}] done ({time.time() - t0:.0f} s)')
    log(f'done ({time.time() - t_all:.0f} s) ->', res_file)
    summarise(results)


def summarise(results):
    F = ('img_auc', 'paired_acc', 'auc_centered', 'placebo_auc', 'hit', 'chance', 'contrast_pos')
    lines = ['Production FPC crops, fused multi-level features, paired windows, % ; mean over classes and seeds (sd over seeds).',
             '| source | library | classes | window AUROC | paired acc | centred AUROC | placebo AUROC | pointing hit | chance | contrast>0 |', '|---|---|---|---|---|---|---|---|---|---|']
    for src in results['_meta']['sources']:
        for lib in results['_meta']['libs']:
            per = []
            for s in results['_meta']['seeds']:
                rs = [v for k, v in results.items() if k.startswith(f'{src}|{lib}|') and k.endswith(f'|{s}')]
                if rs:
                    per.append({f: float(np.nanmean([r.get(f, np.nan) for r in rs])) for f in F})
            if not per:
                continue
            mean = {f: np.mean([p[f] for p in per]) for f in F}
            sd = {f: np.std([p[f] for p in per]) for f in F}
            cell = lambda k: f'{100 * mean[k]:.1f} ± {100 * sd[k]:.1f}'
            lines.append(f'| {src} | {lib} | {len(rs)} | {cell("img_auc")} | {cell("paired_acc")} | {cell("auc_centered")} | {cell("placebo_auc")} | '
                         f'{cell("hit")} | {100 * mean["chance"]:.1f} | {cell("contrast_pos")} |')
    text = '\n'.join(lines) + '\n'
    open(os.path.join(OUTD, f'fused_summary{RES}{TAG[0]}.md'), 'w', encoding='utf-8').write(text)
    log('\n' + text)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sources', default='dino_s,dino_blur,hiera,frozenHD')
    ap.add_argument('--ckpts', default='', help='name=checkpoint_dir[,...]; adds a source trained:name each')
    ap.add_argument('--libs', default='self_ok10,self_ok50')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--max_crops', type=int, default=500, help='crops kept per class (fixed draw); 0 = all')
    ap.add_argument('--classes', default='')
    ap.add_argument('--pool0', type=int, default=1)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--tag', default='')
    ap.add_argument('--save_scores', type=int, default=1)
    a = ap.parse_args()
    if a.max_crops <= 0:
        a.max_crops = 10 ** 9
    TAG[0] = a.tag
    os.makedirs(os.path.join(OUTD, 'fused_scores'), exist_ok=True)
    main(a)
