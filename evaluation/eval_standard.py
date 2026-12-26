"""Standard-metric re-evaluation of memory-bank inference on the local MVTec AD copy.

Feature sources (all scored by distance to the nearest normal prototype / memory patch):
  trained_proto / trained_knn : adapters + DINO projection from the authors' single-decoder
                                checkpoints (11 source categories; held-out category is tested)
  frozen_proto   / frozen_knn : raw Hiera-H + DINOv2 ViT-S/14 features, no training at all
  dino_proto                  : DINOv2 patch tokens only
  hiera_proto                 : Hiera-H four levels only

Protocol
  * official MVTec train/test split (file names carry "-train-good-" / "-test-good-")
  * memory bank: K normal TRAIN images per category, 5 seeded draws
  * test set: every official test image (good + all defect types)
  * layer fusion: each level's distance map is divided by the mean residual of the memory
    bank at that level (reference-only statistic), upsampled and averaged

Metrics
  image AUROC / AP / F1-max (score = max of the Gaussian-smoothed map, sigma = 4)
  pooled pixel AUROC / AP / F1-max, AUPRO integrated up to FPR = 0.3
  pix_auc_perimg: the authors' earlier metric (per-image pixel AUROC, defect images only),
  reported only to relate old and new numbers

Differences from the original evaluate_all_models.py: normal images are in the test set,
masks are resized with NEAREST, no per-image min-max normalisation, pooled metrics.
Usage: python eval_standard.py [--categories bottle,hazelnut] [--seeds 5] [--K 10] [--configs a,b]
"""
import os, sys, csv, json, time, glob, random, argparse, collections, zlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from scipy.ndimage import gaussian_filter
from skimage.measure import label as cc_label
from sklearn.cluster import KMeans

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import run_info
if os.environ.get('TORCH_HUB_DIR'):              # optional: folder with the torch.hub cache (encoder code and weights), as in the training scripts
    torch.hub.set_dir(os.environ['TORCH_HUB_DIR'])
DEV = 'cuda'
HIERA_URL = 'https://dl.fbaipublicfiles.com/hiera/hiera_huge_224.pth'   # the checkpoint the training scripts load through hiera.hiera_huge_224(pretrained=True)
SIZES = [(56, 56), (28, 28), (14, 14), (7, 7)]
OUT = 224
TRAIN_DIR = os.environ.get('MVTEC_TRAIN_DIR', os.path.join(ROOT, 'dataset', 'Train', 'mvtec_anomaly_detection'))
TEST_DIR = os.environ.get('MVTEC_TEST_DIR', os.path.join(ROOT, 'dataset', 'Test', 'mvtec_anomaly_detection'))
CKPT_GLOB = os.path.join(ROOT, 'outputs_traverse2_single_decoder', 'mvtec_combinations', 'combination_*_size_11')
VISA_DIR = os.environ.get('VISA_DIR', os.path.join(ROOT, 'dataset', 'VisA_20220922'))   # official release incl. split_csv/1cls.csv
DATASET = ['mvtec']
RES_DIR = os.path.join(HERE, 'results')
ALL_CONFIGS = ['trained_proto', 'frozen_proto', 'dino_proto', 'hiera_proto', 'trained_knn', 'frozen_knn', 'dino_knn', 'hiera_knn']

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
# identical to the transforms in crossDomainTest4.py / evaluate_all_models.py
transform = T.Compose([T.Resize((OUT, OUT)), T.ToTensor(), T.Normalize(mean=MEAN, std=STD)])
DINO_RES = [224]            # input side of the DINOv2 branch (Hiera always runs at OUT; maps and masks stay at OUT)


BLUR = [True]              # the authors' pipeline feeds DINOv2 a randomly blurred copy, also at inference


def make_transform1(res):
    ops = [T.GaussianBlur(9, sigma=(0.1, 2.0))] if BLUR[0] else []
    return T.Compose(ops + [T.Resize((res, res)), T.CenterCrop((res, res)), T.ToTensor(), T.Normalize(mean=MEAN, std=STD)])


transform1 = make_transform1(DINO_RES[0])


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ----------------------------------------------------------------------------- models
def load_hiera():
    import hiera
    slim = os.path.join(HERE, 'hiera_huge_224_model_state.pth')
    if not os.path.exists(slim):
        # the official checkpoint (8 GB: model_state + optimizer_state + scaler_state)
        full = torch.hub.load_state_dict_from_url(HIERA_URL, map_location='cpu')   # torch.hub cache (<hub>/checkpoints), downloaded on first use
        sd_all = full['model_state']
        n_cls = sd_all['head.projection.weight'].shape[0]
        model = hiera.hiera_huge_224(num_classes=n_cls)
        own = model.state_dict()
        sd = collections.OrderedDict((k, v) for k, v in sd_all.items() if k in own)
        torch.save(sd, slim)
        log('saved slim hiera weights:', slim, '| kept', len(sd), 'of', len(sd_all), 'tensors')
        del full, sd_all
    else:
        sd = torch.load(slim, map_location='cpu')
        model = hiera.hiera_huge_224(num_classes=sd['head.projection.weight'].shape[0])
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing[:3], unexpected[:3])
    return model.to(DEV).eval()


def load_dinov2():
    local = os.path.join(torch.hub.get_dir(), 'facebookresearch_dinov2_main')
    if not os.path.isdir(os.path.join(local, 'dinov2')):       # torch.hub clones the DINOv2 repository on first use
        local = 'facebookresearch/dinov2'
    m = torch.hub.load(local, 'dinov2_vits14', source='github' if local == 'facebookresearch/dinov2' else 'local',
                      skip_validation=True)           # no call of the GitHub API (rate-limited on shared networks)
    return m.to(DEV).eval()


def ckpt_meta(path):
    """python objects of a torch checkpoint (zip format) without loading the tensors: only data.pkl is read"""
    import zipfile, io, pickle

    class Stub:
        def __init__(self, *a, **k): pass

    class MetaUnpickler(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod == 'torch._utils' and name.startswith('_rebuild_tensor'):
                return lambda *a: None
            if mod.startswith(('torch', 'numpy', '_codecs')):
                return name if name.endswith('Storage') else Stub
            try:
                return super().find_class(mod, name)
            except Exception:                                      # noqa
                return Stub

        def persistent_load(self, pid):
            return None

    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith('/data.pkl')][0]
        return MetaUnpickler(io.BytesIO(z.read(name)), encoding='latin1').load()


def load_checkpoints(pattern=CKPT_GLOB):
    """held-out test category -> adapters + dino projection of the matching checkpoint.
    The held-out category comes from combination_summary.txt; without such a file it is the one category of the
    experiment (the union of the source categories over all checkpoints) that the checkpoint was not trained on."""
    import hieraAdapter, dinov2Projection
    import re
    out = {}
    dirs = [d for d in sorted(glob.glob(pattern)) if os.path.exists(os.path.join(d, 'final_model.pth'))]
    info = []
    for d in dirs:
        cat, trained = None, set()
        txt = os.path.join(d, 'combination_summary.txt')
        if os.path.exists(txt):
            for enc in ('utf-8', 'gbk'):
                try:
                    lines = open(txt, encoding=enc).read().splitlines()
                except UnicodeDecodeError:
                    continue
                for line in lines:
                    if run_info.is_test(line):       # the English label, or the Chinese one of runs made with the original scripts
                        cat = line.split(':')[1].strip()
                if cat:
                    break
        if cat is None:
            meta = ckpt_meta(os.path.join(d, 'final_model.pth'))
            cats = {c for c in os.listdir(TEST_DIR) if os.path.isdir(os.path.join(TEST_DIR, c, 'images'))}
            for t in meta.get('target_dirs', []) or []:
                s = ' '.join(str(x) for x in (t if isinstance(t, (list, tuple)) else [t]))
                trained |= {c for c in cats if re.search(r'[\\/]' + re.escape(c) + r'[\\/]', s)}
        info.append((d, cat, trained))
    universe = set().union(*(t for _, c, t in info if c is None)) if any(c is None for _, c, t in info) else set()
    for d, cat, trained in info:
        if cat is None:
            rest = sorted(c for c in universe if c not in trained)
            cat = rest[0] if len(rest) == 1 else f'UNMAPPED({",".join(rest)})'
        log('checkpoint', os.path.basename(d), '-> held-out', cat)
        ck = torch.load(os.path.join(d, 'final_model.pth'), map_location='cpu')
        adapters = [hieraAdapter.HieraAdapter(dim, 64).to(DEV).eval() for dim in [256, 512, 1024, 2048]]
        for a, s in zip(adapters, ck['adapters']):
            a.load_state_dict(s)
        proj = dinov2Projection.DinoFeatureProjection(input_dim=384).to(DEV).eval()
        proj.load_state_dict(ck['dino_proj'])
        out[cat] = {'adapters': adapters, 'proj': proj, 'dir': os.path.basename(d)}
        del ck
    return out


# ----------------------------------------------------------------------------- data
def list_category_visa(cat):
    """official VisA 1-class split: train normals / test normals + test anomalies (with masks)"""
    test, train_good = [], []
    for r in csv.DictReader(open(os.path.join(VISA_DIR, 'split_csv', '1cls.csv'))):
        if r['object'] != cat:
            continue
        img = os.path.join(VISA_DIR, *r['image'].split('/'))
        if r['split'] == 'train':
            train_good.append(img)
        else:
            test.append((img, os.path.join(VISA_DIR, *r['mask'].split('/')) if r['mask'] else None, r['label'] == 'anomaly'))
    return test, train_good


def list_category(cat):
    test, train_good = [], []
    if DATASET[0] == 'visa':
        return list_category_visa(cat)
    img_dir = os.path.join(TRAIN_DIR, cat, 'images')
    gt_dir = os.path.join(TRAIN_DIR, cat, 'ground_truth')
    for n in sorted(os.listdir(img_dir)):
        if not n.endswith('.png'):
            continue
        parts = n[:-4].split('-')
        test.append((os.path.join(img_dir, n), os.path.join(gt_dir, parts[2], f'{parts[3]}_mask.png'), True))
    norm_dir = os.path.join(TEST_DIR, cat, 'images')
    for n in sorted(os.listdir(norm_dir)):
        p = os.path.join(norm_dir, n)
        if '-test-good-' in n:
            test.append((p, None, False))
        elif '-train-good-' in n:
            train_good.append(p)
    return test, train_good


def read_item(path, mask_path):
    img = Image.open(path).convert('RGB')
    x = transform(img)
    torch.manual_seed(zlib.crc32(os.path.basename(path).encode()))   # the blur sigma is random in the original code
    x_s = transform1(img)
    if mask_path is None:
        g = np.zeros((OUT, OUT), dtype=np.uint8)
    else:
        thr = 127 if DATASET[0] == 'mvtec' else 0          # MVTec masks are 0/255 (anti-aliased edges), VisA masks are 0/1
        g = (np.array(Image.open(mask_path).convert('L').resize((OUT, OUT), Image.NEAREST)) > thr).astype(np.uint8)
    return x[None].to(DEV), x_s[None].to(DEV), torch.from_numpy(g).to(DEV)


# ----------------------------------------------------------------------------- features
@torch.no_grad()
def backbone(x, x_s):
    _, hf = hiera_model(x, return_intermediates=True)
    g = x_s.shape[-1] // 14
    d = dino_model.forward_features(x_s)['x_norm_patchtokens'].reshape(1, g, g, -1)[0]
    return [f[0].half().cpu() for f in hf], d.half().cpu()


def to_gpu(feat):
    hf, d = feat
    return [f.float().to(DEV) for f in hf], d.float().to(DEV)


@torch.no_grad()
def level_features(hf, d, cfg, ck=None):
    if cfg.startswith('dino'):
        return [d]
    if cfg.startswith('hiera'):
        return hf
    dres = [F.interpolate(dr.permute(2, 0, 1)[None], size=s, mode='bilinear', align_corners=False)[0].permute(1, 2, 0)
            for dr, s in zip([d] * 4, SIZES)]
    if cfg.startswith('frozen'):
        return [torch.cat([a, b], -1) for a, b in zip(hf, dres)]
    ref = [ad(f) for ad, f in zip(ck['adapters'], hf)]
    pr = ck['proj'](*[t[None] for t in dres])
    return [torch.cat([a, b[0]], -1) for a, b in zip(ref, pr)]


# ----------------------------------------------------------------------------- memory bank / scoring
def cdist2(a, b, chunk=8192):
    """squared euclidean distances via float32 matmul (chunked over b).
    Hiera's deeper levels hold massive-activation channels (|x| up to ~1e4); half precision
    overflows / cancels there, so float32 is required."""
    out = torch.empty(a.shape[0], b.shape[0], device=a.device)
    a2 = (a * a).sum(1)[:, None]
    for lo in range(0, b.shape[0], chunk):
        bc = b[lo:lo + chunk]
        out[:, lo:lo + chunk] = (a2 + (bc * bc).sum(1)[None] - 2 * a @ bc.T).clamp_(min=0)
    return out


def sinkhorn_kmeans(feat, n_clusters, epsilon=0.05, max_iter=100):
    """same update rule as crossDomainTest4_inference.sinkhorn_kmeans (n_init=1 for speed)"""
    km = KMeans(n_clusters=n_clusters, n_init=1, random_state=42).fit(feat.cpu().numpy())
    prot = torch.from_numpy(km.cluster_centers_).to(feat.device)
    for _ in range(max_iter):
        dist = torch.cdist(feat, prot)
        p = torch.softmax(-dist / epsilon, dim=1)
        p = p / p.sum(dim=0, keepdim=True)            # column normalisation: broadcasts [1, K] over rows
        p = p / p.sum(dim=1, keepdim=True)
        prot = torch.matmul(p.T, feat) / p.sum(dim=0, keepdim=True).T
    return prot


class Memory:
    """normal reference for one (category, seed, config): prototypes or full patch memory + per-level scale"""

    def __init__(self, feats_per_image, use_knn, n_protos):
        self.levels = []
        for li in range(len(feats_per_image[0])):
            per_img = [f[li].reshape(-1, f[li].shape[-1]) for f in feats_per_image]
            x = torch.cat(per_img, 0)
            if use_knn:
                # residual scale: distance of each memory patch to its nearest neighbour from ANOTHER image
                res = []
                for i, xi in enumerate(per_img):
                    dd = cdist2(xi, x)
                    lo = sum(p.shape[0] for p in per_img[:i])
                    dd[:, lo:lo + xi.shape[0]] = float('inf')
                    res.append(dd.min(1)[0].sqrt())
                self.levels.append((x, torch.cat(res).mean()))
            else:
                prot = sinkhorn_kmeans(x, n_protos)
                self.levels.append((prot, torch.cdist(x, prot).min(1)[0].mean()))

    @torch.no_grad()
    def map(self, feats):
        out = None
        n = len(self.levels)
        for f, (ref, scale) in zip(feats, self.levels):
            x = f.reshape(-1, f.shape[-1])
            d = torch.cdist(x, ref).min(1)[0] if ref.shape[0] <= 1000 else cdist2(x, ref).min(1)[0].sqrt()
            m = (d / scale).reshape(1, 1, *f.shape[:2])
            m = F.interpolate(m, size=(OUT, OUT), mode='bilinear', align_corners=False)[0, 0]
            out = m / n if out is None else out + m / n
        return out


def gauss_blur(m, sigma=4):
    """image-score smoothing; identical to scipy.ndimage.gaussian_filter(mode='reflect') as in PatchCore"""
    return torch.from_numpy(gaussian_filter(m.detach().cpu().numpy(), sigma=sigma, mode='reflect')).to(m.device)


# ----------------------------------------------------------------------------- metrics (GPU)
def group_stats(scores, labels):
    order = torch.argsort(scores, descending=True)
    s, l = scores[order], labels[order]
    new = torch.ones_like(s, dtype=torch.bool)
    new[1:] = s[1:] != s[:-1]
    gid = torch.cumsum(new, 0) - 1
    n = int(gid[-1]) + 1
    gp = torch.zeros(n, dtype=torch.float64, device=s.device).index_add_(0, gid, l)
    gc = torch.zeros(n, dtype=torch.float64, device=s.device).index_add_(0, gid, torch.ones_like(l))
    return gp, gc


def auc_ap(scores, labels):
    scores, labels = scores.reshape(-1), labels.reshape(-1)
    assert scores.shape == labels.shape, (scores.shape, labels.shape)
    gp, gc = group_stats(scores.double(), labels.double())
    tp, fp = torch.cumsum(gp, 0), torch.cumsum(gc, 0) - torch.cumsum(gp, 0)
    npos, nneg = tp[-1], fp[-1]
    before = torch.cumsum(gc, 0) - gc                                   # items ranked ABOVE the group
    n = gc.sum()
    rank_sum = (gp * (n + 1 - before - (gc + 1) / 2)).sum()              # ascending-rank sum of the positives
    auc = (rank_sum - npos * (npos + 1) / 2) / (npos * nneg)
    prec, rec = tp / (tp + fp), tp / npos
    ap = ((rec - torch.cat([rec.new_zeros(1), rec[:-1]])) * prec).sum()
    return float(auc), float(ap)


def f1_max(scores, labels, T=200):
    scores, labels = scores.reshape(-1), labels.reshape(-1)
    assert scores.shape == labels.shape, (scores.shape, labels.shape)
    sn = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
    k = torch.ceil(sn * T).clamp_(0, T).long()
    pos, neg = labels > 0, labels == 0
    hp = torch.bincount(k[pos], minlength=T + 1).double()
    hn = torch.bincount(k[neg], minlength=T + 1).double()
    suf = lambda h: torch.cumsum(torch.flip(h, [0]), 0)          # suf[b] = sum_{j >= b} h[j]
    tp = torch.cat([suf(hp)[1:], hp.new_zeros(1)])                # positives with k > i
    fp = torch.cat([suf(hn)[1:], hn.new_zeros(1)])
    valid = (tp + fp) > 0
    if not bool(valid.any()):
        return 0.0
    prec, rec = tp[valid] / (tp + fp)[valid], tp[valid] / pos.sum()
    f1 = 2 * prec * rec / (prec + rec)
    return float(torch.nan_to_num(f1, nan=0.0).max())         # F1 := 0 where precision = recall = 0


def aupro(maps, masks, T=200):
    allm = torch.cat(maps)
    mn, mx = allm.min(), allm.max()
    region_frac, pred_pos, n_normal = [], [], 0
    for m, g in zip(maps, masks):
        m, g = m.reshape(-1).to(DEV), g.reshape(-1).to(DEV)
        sn = (m - mn) / (mx - mn + 1e-12)
        k = torch.ceil(sn * T).clamp_(0, T).long()
        norm = g == 0
        n_normal += int(norm.sum())
        below = torch.cumsum(torch.bincount(k[norm], minlength=T + 1), 0)
        pred_pos.append(int(norm.sum()) - below[:T])
        side = int(round(g.numel() ** 0.5))                           # connected components need the 2-D layout
        lab = torch.from_numpy(cc_label(g.view(side, side).cpu().numpy())).to(DEV).reshape(-1)
        anom = lab > 0
        if anom.any():
            r = lab[anom] - 1
            R = int(r.max()) + 1
            cnt = torch.bincount(r * (T + 1) + k[anom], minlength=R * (T + 1)).reshape(R, T + 1).double()
            below_r = torch.cumsum(cnt, 1)
            size = cnt.sum(1, keepdim=True)
            region_frac.append((size - below_r[:, :T]) / size)
    pro = torch.cat(region_frac, 0).mean(0).cpu().numpy() if region_frac else np.ones(T)
    fpr = torch.stack(pred_pos).sum(0).double().cpu().numpy() / n_normal
    keep = fpr <= 0.3
    if keep.sum() < 2:
        return 0.0
    xs, ys = fpr[keep], pro[keep]
    xs, ys = np.append(xs, 0.3), np.append(ys, np.interp(0.3, fpr, pro))
    o = np.argsort(xs)
    return float(np.trapz(ys[o], xs[o]) / 0.3)


def self_test():
    from sklearn.metrics import roc_auc_score, average_precision_score
    g = torch.Generator().manual_seed(0)
    s = torch.round(torch.rand(300000, generator=g) * 50) / 50          # with ties
    y = (torch.rand(300000, generator=g) < (s * 0.8)).numpy()
    auc, ap = auc_ap(s, torch.from_numpy(y))
    ref_auc, ref_ap = roc_auc_score(y, s.numpy()), average_precision_score(y, s.numpy())
    assert abs(auc - ref_auc) < 1e-6 and abs(ap - ref_ap) < 1e-6, (auc, ref_auc, ap, ref_ap)
    # F1-max against a brute-force loop
    sn = ((s - s.min()) / (s.max() - s.min())).numpy(); yy = y.astype(bool)
    best = 0.0
    for t in np.linspace(0, 1, 200):                  # brute-force reference
        pred = sn > t
        tp, npred = (pred & yy).sum(), pred.sum()
        if tp == 0 or npred == 0:
            continue
        p, r = tp / npred, tp / yy.sum()
        best = max(best, 2 * p * r / (p + r))
    got = f1_max(s, torch.from_numpy(y.astype(np.float32)))
    assert abs(got - best) < 0.005, (got, best)
    # AUPRO against a brute-force loop
    maps = [torch.rand(64 * 64, generator=g) for _ in range(4)]
    masks = []
    for i in range(4):
        mk = np.zeros((64, 64), np.uint8)
        if i < 3:
            mk[10:20, 10:20] = 1
            mk[40:45, 40:42] = 1
        masks.append(torch.from_numpy(mk).reshape(-1))
    fast = aupro(maps, masks, T=40)
    allv = torch.cat(maps); mn, mx = allv.min(), allv.max()
    pros, fprs = [], []
    for i in range(40):
        t = i / 40
        frac = []; fr = 0                     # PRO = unweighted mean of per-region overlap
        for m, gmask in zip(maps, masks):
            pred = ((m - mn) / (mx - mn)) > t
            fr += (pred & (gmask == 0)).sum().item()
            lab = cc_label(gmask.reshape(64, 64).numpy())
            for r in range(1, lab.max() + 1):
                reg = torch.from_numpy(lab == r).reshape(-1)
                frac.append(((pred & reg).sum() / reg.sum()).item())
        pros.append(np.mean(frac)); fprs.append(fr / sum(int((gm == 0).sum()) for gm in masks))
    pros, fprs = np.array(pros), np.array(fprs)
    keep = fprs <= 0.3
    xs, ys = np.append(fprs[keep], 0.3), np.append(pros[keep], np.interp(0.3, fprs, pros))
    o = np.argsort(xs); slow = np.trapz(ys[o], xs[o]) / 0.3
    assert abs(fast - slow) < 1e-6, (fast, slow)
    # memory bank / scoring on random features
    feats = [[torch.randn(h, w, 8, generator=g).to(DEV) for (h, w) in SIZES] for _ in range(3)]
    for knn in (False, True):
        mem = Memory(feats, use_knn=knn, n_protos=4)
        m = mem.map([torch.randn(h, w, 8, generator=g).to(DEV) for (h, w) in SIZES])
        assert m.shape == (OUT, OUT) and bool(torch.isfinite(m).all()), (knn, m.shape)
    # Gaussian smoothing against scipy (PyTorch's 'reflect' pad does not repeat the edge pixel)
    x = torch.rand(OUT, OUT, generator=g)
    diff = float(np.abs(gauss_blur(x.to(DEV)).cpu().numpy() - gaussian_filter(x.numpy(), sigma=4, mode='reflect')).max())
    assert diff < 2e-3, diff
    # distance helper against a double-precision reference, with massive-activation channels and tiny chunks.
    # The matmul formula cancels, so the error is compared with eps * max norm^2, not with the distance itself.
    a, b = torch.randn(37, 96, generator=g), torch.randn(61, 96, generator=g)
    a[:, 0] = 7000 * torch.rand(37, generator=g); b[:, 0] = 7000 * torch.rand(61, generator=g)
    ref2 = torch.cdist(a.to(DEV).double(), b.to(DEV).double()) ** 2
    got_d = cdist2(a.to(DEV), b.to(DEV), chunk=7)
    rel = float((got_d - ref2).abs().max()) / float((b.to(DEV).double() ** 2).sum(1).max())
    assert rel < 1e-6 and bool(torch.isfinite(got_d).all()), rel
    # the metric functions on CUDA tensors (image level and per-image level)
    lab_c = torch.from_numpy(y).to(DEV).long()
    masks_c = [(torch.rand(224 * 224, generator=g) > 0.8).to(DEV) for _ in range(2)]
    maps_c = [torch.rand(224 * 224, generator=g).to(DEV) for _ in range(2)]
    sc = s.to(DEV)
    cuda_auc, cuda_ap = auc_ap(sc, lab_c)
    assert abs(cuda_auc - ref_auc) < 1e-6 and abs(cuda_ap - ref_ap) < 1e-6, (cuda_auc, cuda_ap)
    per = [auc_ap(maps_c[i], masks_c[i])[0] for i in range(2)]
    assert 0 <= per[0] <= 1 and 0 <= per[1] <= 1, per
    f1_c = f1_max(sc, lab_c)
    assert abs(f1_c - got) < 0.005, (f1_c, got)
    log('self-test OK | auc %.4f ap %.4f | f1max %.4f | aupro %.4f | memory ok | blur max diff %.1e | cdist err / max norm^2 %.1e'
        % (auc, ap, best, fast, diff, rel))


# ----------------------------------------------------------------------------- main
def evaluate_category(cat, ckpts, seeds, K, n_protos, configs):
    test, train_good = list_category(cat)
    log(f'[{cat}] test images {len(test)} (defect {sum(t[2] for t in test)}) | train-good {len(train_good)}')
    draws = {s: random.Random(1000 * s + 17).sample(range(len(train_good)), K) for s in seeds}
    need = sorted({i for d in draws.values() for i in d})
    mem_feat = {}
    for i in need:
        mem_feat[i] = backbone(*read_item(train_good[i], None)[:2])
    test_feat, masks = [], []
    for p, mp, _ in test:
        x, x_s, g = read_item(p, mp)
        test_feat.append(backbone(x, x_s))
        masks.append(g.reshape(-1))
    labels = torch.tensor([int(t[2]) for t in test], device=DEV)
    for cfg in configs:
        for s in seeds:
            key = f'{cfg}|{cat}|{s}'
            if key in RESULTS:
                continue
            t0 = time.time()
            ck = ckpts.get(cat) if cfg.startswith('trained') else None
            if ck is None and cfg.startswith('trained'):
                log('  no checkpoint for', cat); continue
            fl = [level_features(*to_gpu(mem_feat[i]), cfg, ck) for i in draws[s]]
            memory = Memory(fl, use_knn=cfg.endswith('knn'), n_protos=n_protos)
            maps, img_scores = [], []
            for feat in test_feat:
                m = memory.map(level_features(*to_gpu(feat), cfg, ck))
                maps.append(m.reshape(-1)); img_scores.append(gauss_blur(m).max())
            img_scores = torch.stack(img_scores)
            pix = torch.cat(maps)
            gt = torch.cat(masks)
            per_img = [auc_ap(maps[i], masks[i])[0] for i, t in enumerate(test) if t[2]]
            r = {'n_test': len(test), 'n_defect': int(sum(t[2] for t in test)), 'n_train_good': len(train_good),
                 'img_auc': auc_ap(img_scores, labels)[0], 'img_ap': auc_ap(img_scores, labels)[1],
                 'img_f1max': f1_max(img_scores, labels),
                 'pix_auc': auc_ap(pix, gt)[0], 'pix_ap': auc_ap(pix, gt)[1], 'pix_f1max': f1_max(pix, gt),
                 'aupro': aupro(maps, masks), 'pix_auc_perimg': float(np.mean(per_img))}
            r['seconds'] = round(time.time() - t0, 1)
            RESULTS[key] = r
            save()
            log(f'  {key}: img_auc {r["img_auc"]:.4f} pix_auc {r["pix_auc"]:.4f} pix_ap {r["pix_ap"]:.4f} '
                f'aupro {r["aupro"]:.4f} ({r["seconds"]}s)')
            del memory, fl
            torch.cuda.empty_cache()


def save():
    os.makedirs(RES_DIR, exist_ok=True)
    with open(os.path.join(RES_DIR, f'{TAG}_results.json'), 'w') as f:
        json.dump(RESULTS, f, indent=1)
    keys = sorted(RESULTS)
    if keys:
        metrics = [m for m in RESULTS[keys[0]] if m not in ('seconds',)]
        with open(os.path.join(RES_DIR, f'{TAG}_per_category.csv'), 'w', newline='') as f:
            f.write('config,category,seed,' + ','.join(metrics) + '\n')
            for k in keys:
                cfg, cat, s = k.split('|')
                f.write(f'{cfg},{cat},{s},' + ','.join(str(RESULTS[k][m]) for m in metrics) + '\n')


def summarise(configs, seeds, K):
    cats = sorted({k.split('|')[1] for k in RESULTS})
    blur_txt = '' if BLUR[0] else ', no blur'
    lines = ['| config | image AUROC | image AP | image F1-max | pixel AUROC | pixel AP | pixel F1-max | AUPRO | old per-image pix AUROC |',
             '|---|---|---|---|---|---|---|---|---|']
    summary = {}
    for cfg in configs:
        per_seed = []
        for s in seeds:
            rows = [RESULTS[k] for k in RESULTS if k.startswith(f'{cfg}|') and k.endswith(f'|{s}')]
            if len(rows) == len(cats):
                per_seed.append({m: float(np.mean([r[m] for r in rows])) for m in rows[0] if m not in ('seconds', 'n_test', 'n_defect', 'n_train_good')})
        if not per_seed:
            continue
        ms = list(per_seed[0])
        mean = {m: float(np.mean([p[m] for p in per_seed])) for m in ms}
        std = {m: float(np.std([p[m] for p in per_seed])) for m in ms}
        summary[cfg] = {'mean': mean, 'std': std, 'n_seeds': len(per_seed), 'n_categories': len(cats)}
        cell = lambda m: f'{100 * mean[m]:.2f} ± {100 * std[m]:.2f}'
        lines.append(f'| {cfg} | {cell("img_auc")} | {cell("img_ap")} | {cell("img_f1max")} | {cell("pix_auc")} | {cell("pix_ap")} | '
                     f'{cell("pix_f1max")} | {cell("aupro")} | {cell("pix_auc_perimg")} |')
    text = f'[{TAG}] {DATASET[0]}, 11 source / 1 target (all {len(cats)} held-out categories), K={K} normal train images, DINOv2 input {DINO_RES[0]} px{blur_txt}, '
    text += f'mean ± std over {len(seeds)} seeded memory-bank draws. Values in %.\n\n' + '\n'.join(lines) + '\n'
    with open(os.path.join(RES_DIR, f'{TAG}_summary.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    with open(os.path.join(RES_DIR, f'{TAG}_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    return text


RESULTS = {}
TAG = 'mvtec_11-1'
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--categories', default='')
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--K', type=int, default=10)
    ap.add_argument('--protos', type=int, default=30)
    ap.add_argument('--configs', default=','.join(ALL_CONFIGS))
    ap.add_argument('--ckpt_glob', default=CKPT_GLOB, help="checkpoints of the 'trained_*' configurations")
    ap.add_argument('--tag', default=TAG, help="prefix of the result files")
    ap.add_argument('--dataset', default='mvtec', choices=['mvtec', 'visa'])
    ap.add_argument('--dino_res', type=int, default=224, help='input side of the DINOv2 branch (dino_* configs only)')
    ap.add_argument('--no_blur', action='store_true', help='feed DINOv2 the unblurred image (dino_* configs only)')
    a = ap.parse_args()
    DINO_RES[0] = a.dino_res
    BLUR[0] = not a.no_blur
    transform1 = make_transform1(a.dino_res)
    DATASET[0] = a.dataset
    configs = a.configs.split(',')
    seeds = list(range(a.seeds))
    TAG = a.tag
    res_file = os.path.join(RES_DIR, f'{TAG}_results.json')
    if os.path.exists(res_file):
        RESULTS.update(json.load(open(res_file)))
    os.makedirs(RES_DIR, exist_ok=True)
    log('gpu:', torch.cuda.get_device_name(0), '| free VRAM GB', round(torch.cuda.mem_get_info()[0] / 1e9, 2))
    self_test()
    hiera_model, dino_model = load_hiera(), load_dinov2()
    ckpts = load_checkpoints(a.ckpt_glob)
    log('checkpoints:', {k: v['dir'] for k, v in ckpts.items()})
    all_cats = sorted(os.listdir(TRAIN_DIR)) if DATASET[0] == 'mvtec' else         sorted({r['object'] for r in csv.DictReader(open(os.path.join(VISA_DIR, 'split_csv', '1cls.csv')))})
    cats = a.categories.split(',') if a.categories else all_cats
    for cat in cats:
        evaluate_category(cat, ckpts, seeds, a.K, a.protos, configs)
    log('\n' + summarise(configs, seeds, a.K))
