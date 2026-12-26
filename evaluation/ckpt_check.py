"""Provenance check of the E1 'trained_knn' results: recompute every seed of one category of eval_standard with a given
checkpoint directory and compare with the stored result files. Read-only.
Usage: python ckpt_check.py DATASET CATEGORY TAG DIR     (TAG = the stored run the directory should reproduce)"""
import os, sys, json, random
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval_standard as e
import fpc_fused as ff

ds, cat, tag, d = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
e.DATASET[0] = ds
stored = json.load(open(os.path.join(HERE, 'results', f'{tag}_results.json'), encoding='utf-8'))
e.hiera_model = e.load_hiera(); e.dino_model = e.load_dinov2()
test, train_good = e.list_category(cat)
feats, masks = [], []
for p, mp, _ in test:
    x, x_s, g = e.read_item(p, mp); feats.append(e.backbone(x, x_s)); masks.append(g.reshape(-1))
labels = torch.tensor([int(t[2]) for t in test], device=e.DEV)
ck = ff.load_one(d if os.path.isabs(d) else os.path.join(e.ROOT, d))
print('\n', d, '| held-out', ck['heldout'], '| targets', ck['n_targets'], '| keys', ck['keys'], flush=True)
for s in range(5):
    draw = random.Random(1000 * s + 17).sample(range(len(train_good)), 10)
    mem = [e.backbone(*e.read_item(train_good[i], None)[:2]) for i in draw]
    fl = [e.level_features(*e.to_gpu(f), 'trained_knn', ck) for f in mem]
    memory = e.Memory(fl, use_knn=True, n_protos=30)
    maps, sc = [], []
    for f in feats:
        m = memory.map(e.level_features(*e.to_gpu(f), 'trained_knn', ck)); maps.append(m.reshape(-1)); sc.append(e.gauss_blur(m).max())
    sc = torch.stack(sc); pix = torch.cat(maps); gt = torch.cat(masks)
    k = f'trained_knn|{cat}|{s}'
    st = stored[k]
    print(f'  seed {s}: recomputed img {e.auc_ap(sc, labels)[0]:.5f} pix {e.auc_ap(pix, gt)[0]:.5f} | stored {tag}: img {st["img_auc"]:.5f} pix {st["pix_auc"]:.5f}', flush=True)
    del memory, fl
