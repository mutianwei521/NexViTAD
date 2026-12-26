"""Extract DINOv2 ViT-S/14 global features (cls token | mean patch token, 768-d) for every production FPC crop.

Outputs evaluation/fpc/features_global.npz with:
  feat   float16 [N, 768]  (L2-normalised)
  is_defect uint8 [N]      1 = defect crop, 0 = normal crop
  cls    int16 [N]         defect class id (-1 for normal)
  key    str   [N]         normal: 'P000_D0000(1)' / defect: stem
  w, h   int16 [N]         original pixel size
Usage: python fpc_extract.py
"""
import os, sys, csv, re, time
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_standard as e   # model loaders (offline)

ROOT = os.path.dirname(HERE)
DATA = os.environ.get('FPC_DIR', os.path.join(ROOT, '实际缺陷图像'))   # production crops (not public): manifest.csv, images/, labels/, ok_negatives_manifest.csv
OUT = os.path.join(HERE, 'fpc')
CLASSES = ['掉油墨', '金面划伤', '露铜', '金面脏污', '板面粘胶', '保护膜偏位', '补强偏位']
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(mean=e.MEAN, std=e.STD)])
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def rel(p):
    return os.path.join(DATA, *p.replace('\\', '/').split('/')[-3:])


def items():
    csv.field_size_limit(10 ** 9)
    out = []
    for r in csv.DictReader(open(os.path.join(DATA, 'ok_negatives_manifest.csv'), encoding='utf-8')):
        s = os.path.basename(r['source_image']).rsplit('.', 1)[0]
        m = re.match(r'(P\d+_D\d+(?:\(\d+\))?)', s)
        out.append((rel(r['target_image']), 0, -1, m.group(1) if m else '?'))
    for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv'), encoding='utf-8')):
        out.append((rel(r['target_image']), 1, CLASSES.index(r['class_name']), r['stem']))
    return out


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    its = items()
    log('images:', len(its), '| defects', sum(i[1] for i in its))
    e.dino_model = e.load_dinov2()
    feats = np.zeros((len(its), 768), np.float16)       # [cls token | mean patch token], as in AnomalyDINO
    w, h = np.zeros(len(its), np.int16), np.zeros(len(its), np.int16)
    B = 64
    t0 = time.time()
    with torch.no_grad():
        for lo in range(0, len(its), B):
            batch, idx = [], []
            for i in range(lo, min(lo + B, len(its))):
                p = its[i][0]
                try:
                    im = Image.open(p).convert('RGB')
                except Exception as ex:
                    log('cannot read', p, ex); continue
                w[i], h[i] = im.size
                batch.append(tf(im)); idx.append(i)
            x = torch.stack(batch).to(e.DEV)
            o = e.dino_model.forward_features(x)
            f = torch.cat([o['x_norm_clstoken'], o['x_norm_patchtokens'].mean(1)], -1)
            f = torch.nn.functional.normalize(f, dim=-1).cpu().numpy().astype(np.float16)
            for j, i in enumerate(idx):
                feats[i] = f[j]
            if (lo // B) % 50 == 0:
                log('%d / %d  (%.1f img/s)' % (lo, len(its), (lo + len(idx)) / (time.time() - t0)))
    np.savez_compressed(os.path.join(OUT, 'features_global.npz'), feat=feats, is_defect=np.array([i[1] for i in its], np.uint8),
                        cls=np.array([i[2] for i in its], np.int16), key=np.array([i[3] for i in its]),
                        path=np.array([i[0] for i in its]), w=w, h=h)
    log('saved', os.path.join(OUT, 'features_global.npz'), feats.shape, '| %.0fs' % (time.time() - t0))
