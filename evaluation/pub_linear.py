"""E1, a second adaptation family: a linear read-out of frozen DINOv2 patch features, trained on the source categories.

Patch tokens: DINOv2 ViT-S/14, 16 x 16 per image, plain resize, L2-normalised and standardised with the training statistics.
A patch is anomalous when at least a quarter of its cell is covered by a defect mask; patches of normal images are normal.

  linear     logistic regression on all anomalous patches of the official test images of the eleven source categories
             and as many normal source patches (class-balanced). The target is scored without any image of it.
  linear_fs  the same positives, but the negatives are the patch tokens of the K = 10 normal train images of the target
             (the few-shot library of the memory bank, same seeded draws as eval_standard) plus as many normal source
             patches: source defect knowledge added on top of the few-shot normals.

Target scores: decision value per token, bilinear to 224 px, image score = maximum of the Gaussian-smoothed map (sigma 4);
image-level AUROC / AP / max F1, pooled pixel-level AUROC / AP / max F1 and AUPRO as in eval_standard.
Usage: python pub_linear.py --dataset mvtec|visa [--tag mvtec_11-1_linear]
"""
import os, sys, json, time, random, argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_standard as e

DEV = 'cuda'
G, K = 16, 10
SEEDS = 5
log = e.log


def items(cat, dataset):
    return e.list_category(cat) if dataset == 'mvtec' else e.list_category_visa(cat)


@torch.no_grad()
def tokens(paths):
    """unit-norm patch tokens [n, G*G, 384] fp16 of images (plain resize)"""
    out = np.zeros((len(paths), G * G, 384), np.float16)
    for lo in range(0, len(paths), 8):
        xs = [e.transform(Image.open(p).convert('RGB')) for p in paths[lo:lo + 8]]
        out[lo:lo + len(xs)] = F.normalize(e.dino_model.forward_features(torch.stack(xs).to(DEV))['x_norm_patchtokens'], dim=-1).half().cpu().numpy()
    return out


def mask_fraction(mp, thr):
    m = (np.array(Image.open(mp).convert('L').resize((e.OUT, e.OUT), Image.NEAREST)) > thr).astype(np.float32)
    return F.avg_pool2d(torch.from_numpy(m)[None, None], e.OUT // G).reshape(-1).numpy()


def readout(pos, neg, C):
    """standardised logistic regression; returns the scorer"""
    X = np.concatenate([pos, neg]).astype(np.float32); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(X), y)
    return lambda t: clf.decision_function(sc.transform(t.astype(np.float32)))


def auc_np(pos, neg):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([neg, pos]))
    return (r[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main(a):
    e.DATASET[0] = a.dataset
    thr = 127 if a.dataset == 'mvtec' else 0
    cats = sorted(os.listdir(e.TRAIN_DIR)) if a.dataset == 'mvtec' else \
        sorted({r['object'] for r in e.csv.DictReader(open(os.path.join(e.VISA_DIR, 'split_csv', '1cls.csv')))})
    cats = [c for c in cats if c not in ('grid', 'screw', 'zipper')] if a.dataset == 'mvtec' else cats
    e.dino_model = e.load_dinov2()
    cache = os.path.join(e.RES_DIR, f'linear_cache_{a.dataset}.npz')
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        TOK, FRAC, LAB, TG = ({c: z[k][i] for i, c in enumerate(z['cats'])} for k in ('tok', 'frac', 'lab', 'tg'))
        cats = [c for c in z['cats'] if c in TOK]
    else:
        TOK, FRAC, LAB, TG = {}, {}, {}, {}
        t0 = time.time()
        for c in cats:
            test, train_good = items(c, a.dataset)
            TOK[c] = tokens([p for p, mp, _ in test]); TG[c] = tokens(train_good)
            FRAC[c] = np.stack([mask_fraction(mp, thr) if mp is not None else np.zeros(G * G, np.float32) for p, mp, _ in test])
            LAB[c] = np.array([int(t[2]) for t in test])
            log(f'features {c}: {len(test)} test and {len(train_good)} train-normal images ({time.time() - t0:.0f} s)')
        np.savez(cache, tok=np.array([TOK[c] for c in cats], dtype=object), frac=np.array([FRAC[c] for c in cats], dtype=object),
                 lab=np.array([LAB[c] for c in cats], dtype=object), tg=np.array([TG[c] for c in cats], dtype=object), cats=np.array(cats))
    M = ['img_auc', 'img_ap', 'img_f1max', 'pix_auc', 'pix_ap', 'pix_f1max', 'aupro']
    results = {}
    res_file = os.path.join(e.RES_DIR, f'{a.tag}_results.json')
    if os.path.exists(res_file):
        results.update(json.load(open(res_file)))
    for c in cats:
        test, train_good = items(c, a.dataset)
        masks = [torch.from_numpy(((np.array(Image.open(mp).convert('L').resize((e.OUT, e.OUT), Image.NEAREST)) > thr)).astype(np.uint8)).reshape(-1).to(DEV)
                 if mp is not None else torch.zeros(e.OUT * e.OUT, dtype=torch.uint8, device=DEV) for p, mp, _ in test]
        labels = torch.tensor(LAB[c], device=DEV)
        rng = np.random.RandomState(0)
        pos = np.concatenate([TOK[s].reshape(-1, 384)[(FRAC[s] >= 0.25).reshape(-1)] for s in cats if s != c])
        per = int(np.ceil(len(pos) / (len(cats) - 1)))                # as many normal source patches as anomalous ones, spread over the sources
        src_norm = np.concatenate([TOK[s].reshape(-1, 384)[rng.choice(np.where(((FRAC[s] == 0) & (LAB[s] == 0)[:, None]).reshape(-1))[0], per, replace=False)]
                                   for s in cats if s != c])
        tgt = TOK[c].reshape(-1, 384)
        runs = [('linear', 0, src_norm[:len(pos)])] + \
               [('linear_fs', s, np.concatenate([TG[c][sorted(random.Random(1000 * s + 17).sample(range(len(train_good)), K))].reshape(-1, 384), src_norm[:len(pos)]]))
                for s in range(SEEDS)]
        for cfg, s, neg in runs:
            key = f'{cfg}|{c}|{s}'
            if key in results:
                continue
            t0 = time.time()
            f = readout(pos, neg, a.C)
            dec = np.concatenate([f(tgt[lo:lo + 65536]) for lo in range(0, len(tgt), 65536)]).reshape(len(test), G, G)
            maps, scores = [], []
            for d in dec:
                m = F.interpolate(torch.from_numpy(d)[None, None], size=(e.OUT, e.OUT), mode='bilinear', align_corners=False)[0, 0]
                maps.append(m.reshape(-1)); scores.append(torch.from_numpy(gaussian_filter(m.numpy(), sigma=4, mode='reflect')).max())
            scores = torch.stack(scores).to(DEV)
            pix, gt = torch.cat(maps).to(DEV), torch.cat(masks)
            per_img = [e.auc_ap(maps[i].to(DEV), masks[i])[0] for i, t in enumerate(test) if t[2]]
            r = {'n_test': len(test), 'n_defect': int(sum(t[2] for t in test)), 'n_train_good': K if cfg == 'linear_fs' else 0,
                 'n_patches': int(len(pos) + len(neg)), 'n_pos': int(len(pos)),
                 'img_auc': e.auc_ap(scores, labels)[0], 'img_ap': e.auc_ap(scores, labels)[1], 'img_f1max': e.f1_max(scores, labels),
                 'pix_auc': e.auc_ap(pix, gt)[0], 'pix_ap': e.auc_ap(pix, gt)[1], 'pix_f1max': e.f1_max(pix, gt),
                 'aupro': e.aupro([m.to(DEV) for m in maps], masks), 'pix_auc_perimg': float(np.mean(per_img)), 'seconds': round(time.time() - t0, 1)}
            results[key] = r
            json.dump(results, open(res_file, 'w'), indent=1)
            log(f'  {key}: {len(pos)} positive, {len(neg)} negative patches | img_auc {r["img_auc"]:.4f} img_ap {r["img_ap"]:.4f} '
                f'pix_auc {r["pix_auc"]:.4f} pix_ap {r["pix_ap"]:.4f} aupro {r["aupro"]:.4f} ({r["seconds"]}s)')
    summary = {}
    for cfg in ('linear', 'linear_fs'):
        rs = [v for k, v in results.items() if k.startswith(cfg + '|')]
        if rs:
            per_cat = sorted({k.split('|')[1] for k in results if k.startswith(cfg + '|')})
            summary[cfg] = {'mean': {m: float(np.mean([np.mean([results[k][m] for k in results if k.startswith(cfg + '|') and k.split('|')[1] == c]) for c in per_cat])) for m in M},
                              'std': {m: float(np.std([np.mean([results[k][m] for k in results if k.startswith(cfg + '|') and k.split('|')[1] == c]) for c in per_cat])) for m in M},
                              'n_seeds': len([k for k in results if k.startswith(cfg + '|') and k.split('|')[1] == per_cat[0]]), 'n_categories': len(per_cat)}
    json.dump(summary, open(os.path.join(e.RES_DIR, f'{a.tag}_summary.json'), 'w'), indent=1)
    for cfg, v in summary.items():
        log('summary ' + cfg, {k: round(x, 4) for k, x in v['mean'].items()})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='mvtec', choices=['mvtec', 'visa'])
    ap.add_argument('--C', type=float, default=1.0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    a.tag = a.tag or f'{a.dataset}_11-1_linear'
    main(a)
