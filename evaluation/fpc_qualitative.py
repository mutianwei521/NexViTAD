"""Qualitative figure for the paired-window protocol: for each main class one detected and one missed NG window.

Columns: crop with its OK / NG windows | NG window | NG anomaly map | OK window | OK anomaly map.
Maps = cosine distance of every DINOv2 token to the nearest token of a bank of 200 OK windows of the same class
(tokens from the cached 224 px features of fpc_windows.py; the chosen crops are not in the bank).
Usage: python fpc_qualitative.py [out.png]
"""
import os, sys, json, random
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fpc_windows as fw
import eval_standard as e

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(fw.OUTD, 'qualitative_examples.png')
RES, DEV, CELL = 224, 'cuda', 200
MAIN = ['掉油墨', '金面划伤', '露铜', '金面脏污', '板面粘胶']
G = RES // 14


@torch.no_grad()
def dist_map(tok, bank):
    t = torch.from_numpy(tok.astype(np.float16)).to(DEV)
    best = torch.full((t.shape[0], 1), -1.0, device=DEV, dtype=torch.float16)
    B = torch.from_numpy(np.ascontiguousarray(bank)).to(DEV)
    for b in range(0, B.shape[0], 100000):
        best = torch.maximum(best, (t @ B[b:b + 100000].T).max(1, keepdim=True)[0])
    return (1 - best.float()).reshape(G, G).cpu().numpy()


def cmap(x):
    """jet-like colour map, x in [0, 1] -> H x W x 3 uint8"""
    import matplotlib
    try:
        cm = matplotlib.colormaps['jet']
    except AttributeError:
        from matplotlib import cm as _cm
        cm = _cm.get_cmap('jet')
    return (cm(x)[..., :3] * 255).astype(np.uint8)


def panel(im, x, y, s, box=None, d=None, vmax=None):
    """crop the window, draw the (window-relative) box, overlay the map"""
    w = im.crop((x, y, x + s, y + s)).convert('RGB').resize((CELL, CELL), Image.BILINEAR)
    if d is not None:
        m = Image.fromarray(d).resize((CELL, CELL), Image.BILINEAR)
        a = (np.array(m).astype(np.float32) / vmax).clip(0, 1)
        over = Image.fromarray(cmap(a)).convert('RGB')
        w = Image.blend(w, over, 0.45)
    dr = ImageDraw.Draw(w)
    if box is not None:
        bx1, by1, bx2, by2 = [(v - o) * CELL / s for v, o in zip(box, (x, y, x, y))]
        dr.rectangle([bx1, by1, bx2, by2], outline=(255, 255, 0), width=2)
    return w


def main():
    wins = fw.build_windows()
    cache = os.path.join(fw.OUTD, f'cache_res{RES}')
    assert json.load(open(os.path.join(cache, 'names.json'))) == [r['path'] + '|' + str(r['ok']) for r in wins]
    tok_ok = np.load(os.path.join(cache, 'ok.npy'), mmap_mode='r'); tok_ng = np.load(os.path.join(cache, 'ng.npy'), mmap_mode='r')
    inside = np.array([fw.grid_geometry(RES, r['side'], r['ng'][0], r['ng'][1], r['box'])[1] for r in wins]).reshape(len(wins), G, G)
    sheet = Image.new('RGB', (5 * (CELL + 6), len(MAIN) * 2 * (CELL + 26)), 'white')
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 14)          # labels carry Chinese class names
    except OSError:
        font = None
    rng = random.Random(0)
    for ci, c in enumerate(MAIN):
        ids = [i for i, r in enumerate(wins) if r['class'] == fw.CLASSES.index(c)]
        rng.shuffle(ids)
        bank = np.concatenate([tok_ok[i] for i in ids[:200]], 0).astype(np.float16)
        cand = ids[200:700]
        dmax = np.array([dist_map(tok_ng[i], bank) for i in cand])
        arg_in = inside[cand].reshape(len(cand), -1)[np.arange(len(cand)), dmax.reshape(len(cand), -1).argmax(1)]
        contrast = np.array([(d * inside[i]).sum() / inside[i].sum() - (d * ~inside[i]).sum() / (~inside[i]).sum() for d, i in zip(dmax, cand)])
        hit = np.where(arg_in & (contrast > np.percentile(contrast, 80)))[0]
        miss = np.where(~arg_in)[0]
        pick = [hit[len(hit) // 2] if len(hit) else int(np.argmax(contrast)), miss[len(miss) // 2] if len(miss) else int(np.argmin(contrast))]
        for k, j in enumerate(pick):
            i = cand[j]; r = wins[i]; im = Image.open(r['path']).convert('RGB')
            vmax = float(np.percentile(dmax[j], 99.5)) + 1e-6
            row = (ci * 2 + k) * (CELL + 26)
            crop = im.copy(); dd = ImageDraw.Draw(crop)
            for key, col in (('ok', (0, 220, 0)), ('ng', (255, 40, 40))):
                dd.rectangle([r[key][0], r[key][1], r[key][0] + r['side'] - 1, r[key][1] + r['side'] - 1], outline=col, width=3)
            crop.thumbnail((CELL, CELL))
            tiles = [crop, panel(im, *r['ng'], r['side'], r['box']), panel(im, *r['ng'], r['side'], r['box'], dmax[j], vmax),
                     panel(im, *r['ok'], r['side'], None, dist_map(tok_ok[i], bank), vmax)]
            for col, t in enumerate(tiles):
                sheet.paste(t, (col * (CELL + 6) + 3, row + 22))
            dr.text((4, row + 4), f'{c}  {"max inside box" if arg_in[j] else "max outside box (miss)"}  NG score {dmax[j].max():.3f}  '
                                  f'OK score {dist_map(tok_ok[i], bank).max():.3f}  contrast {contrast[j]:+.3f}', fill=(0, 0, 0), font=font)
        print(c, 'done', flush=True)
    sheet.save(OUT); print('saved', OUT)


if __name__ == '__main__':
    main()
