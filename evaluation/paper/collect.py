"""Collect every number that the manuscript quotes into paper/numbers.json (flat, dotted keys, fractions) and write the
markdown table fragments into paper/tables/.  The manuscript templates reference these keys, so text and tables cannot
drift apart.  Nothing here is computed anew; everything comes from the result files of the evaluation runs.
"""
import os, sys, csv, json, re, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
sys.path.insert(0, REV)
import fpc_windows as fw

OUT = {'_meta': 'fractions unless the key ends with _n / _count / _px / _sec; sd = standard deviation'}
DATA = os.environ.get('FPC_DIR', os.path.join(fw.ROOT, '实际缺陷图像'))

EN = {'掉油墨': 'Ink loss', '金面划伤': 'Gold scratch', '露铜': 'Copper exposure', '金面脏污': 'Gold stain', '板面粘胶': 'Adhesive residue',
      '保护膜偏位': 'Film misalignment', '补强偏位': 'Stiffener misalignment'}
MAIN5 = ['掉油墨', '金面划伤', '露铜', '金面脏污', '板面粘胶']


def put(key, val):
    assert key not in OUT, key
    if isinstance(val, (np.floating, float)) and not np.isfinite(val):
        val = None                                   # undefined (e.g. no placebo window for a class) -> printed as '-'
    OUT[key] = float(val) if isinstance(val, (np.floating, np.integer)) else val


# ----------------------------------------------------------------------------- public benchmarks
PUB_TAGS = ['mvtec_11-1', 'mvtec_11-1_mtl_pseudo_v2', 'mvtec_11-1_linear', 'mvtec_11-1_dino448', 'mvtec_11-1_dino448_noblur',
            'visa_11-1', 'visa_11-1_linear', 'visa_11-1_dino448', 'visa_11-1_dino448_noblur']
METRICS = ['img_auc', 'img_ap', 'img_f1max', 'pix_auc', 'pix_ap', 'pix_f1max', 'aupro']
pub = {}
for tag in PUB_TAGS:
    ds = tag.split('_')[0]
    S = json.load(open(os.path.join(REV, 'results', f'{tag}_summary.json')))
    R = json.load(open(os.path.join(REV, 'results', f'{tag}_results.json')))
    pub[tag] = {'summary': S, 'per': collections.defaultdict(list)}
    for k, r in R.items():
        cfg, cat, s = k.split('|')
        pub[tag]['per'][(cfg, cat)].append(r)
    for cfg, v in S.items():
        for m in METRICS:
            put(f'pub.{tag}.{cfg}.{m}', v['mean'][m])
            put(f'pub.{tag}.{cfg}.{m}_sd', v['std'][m])
        put(f'pub.{tag}.{cfg}.n_seeds', v['n_seeds'])
        put(f'pub.{tag}.{cfg}.n_categories', v['n_categories'])
    # scoring time per test image (features pre-extracted, one memory bank + all test images of a category)
    for cfg in S:
        t = []
        for (c2, cat), rs in pub[tag]['per'].items():
            if c2 == cfg:
                for r in rs:
                    t.append(r['seconds'] / r['n_test'])
        put(f'pub.{tag}.{cfg}.sec_per_img', float(np.mean(t)))

# paired seed-wise differences: trained minus frozen (MVTec / VisA at 224)
for tag in ('mvtec_11-1', 'visa_11-1'):
    R = json.load(open(os.path.join(REV, 'results', f'{tag}_results.json')))
    for proto in ('proto', 'knn'):
        d = []
        for k, r in R.items():
            cfg, cat, s = k.split('|')
            if cfg == f'trained_{proto}':
                d.append(r['img_auc'] - R[f'frozen_{proto}|{cat}|{s}']['img_auc'])
        put(f'pub.{tag}.diff_trained_minus_frozen_{proto}.img_auc', float(np.mean(d)))
        put(f'pub.{tag}.diff_trained_minus_frozen_{proto}.img_auc_sd', float(np.std(d)))
        put(f'pub.{tag}.diff_trained_minus_frozen_{proto}.n_pairs_n', len(d))
        put(f'pub.{tag}.diff_trained_minus_frozen_{proto}.n_frozen_better_n', int(sum(x < 0 for x in d)))


# multi-task + pseudo-label checkpoints (one run, same draws) against the frozen encoders of the single-decoder run;
# the linear read-outs (no adapters; 'linear' uses no target image, 'linear_fs' the K target normals) against frozen
# DINOv2 with the nearest-neighbour memory of the same K images
_R = {t: json.load(open(os.path.join(REV, 'results', f'{t}_results.json'))) for t in ('mvtec_11-1', 'mvtec_11-1_mtl_pseudo_v2', 'visa_11-1')}
for proto in ('proto', 'knn'):
    d = [r['img_auc'] - _R['mvtec_11-1'][f'frozen_{proto}|{k.split("|")[1]}|{k.split("|")[2]}']['img_auc']
         for k, r in _R['mvtec_11-1_mtl_pseudo_v2'].items() if k.startswith(f'trained_{proto}|')]
    put('pub.mvtec_11-1_mtl_pseudo_v2.diff_trained_minus_frozen_%s.img_auc' % proto, float(np.mean(d)))
    put('pub.mvtec_11-1_mtl_pseudo_v2.diff_trained_minus_frozen_%s.img_auc_sd' % proto, float(np.std(d)))
    put('pub.mvtec_11-1_mtl_pseudo_v2.diff_trained_minus_frozen_%s.n_pairs_n' % proto, len(d))
    put('pub.mvtec_11-1_mtl_pseudo_v2.diff_trained_minus_frozen_%s.n_frozen_better_n' % proto, int(sum(x < 0 for x in d)))
for tag, base in (('mvtec_11-1_linear', 'mvtec_11-1'), ('visa_11-1_linear', 'visa_11-1')):
    RL = json.load(open(os.path.join(REV, 'results', f'{tag}_results.json')))
    for cfg in ('linear', 'linear_fs'):
        seeds = (0,) if cfg == 'linear' else range(5)
        d = [np.mean([RL[f'{cfg}|{cat}|{s}']['img_auc'] - np.mean([_R[base][f'dino_knn|{cat}|{s2}']['img_auc'] for s2 in range(5)]) for s in seeds])
             for cat in sorted({k.split('|')[1] for k in RL})]
        put(f'pub.{tag}.{cfg}.diff_minus_dino_knn.img_auc', float(np.mean(d))); put(f'pub.{tag}.{cfg}.diff_minus_dino_knn.img_auc_sd', float(np.std(d)))
        put(f'pub.{tag}.{cfg}.diff_minus_dino_knn.n_categories_n', len(d)); put(f'pub.{tag}.{cfg}.diff_minus_dino_knn.n_memory_better_n', int(sum(x < 0 for x in d)))
    put(f'pub.{tag}.linear.n_pos.mean', float(np.mean([r['n_pos'] for r in RL.values()])) / 1000)      # thousand positive training patches

# ----------------------------------------------------------------------------- production crops: data description
csv.field_size_limit(10 ** 9)
rows = list(csv.DictReader(open(os.path.join(DATA, 'manifest.csv'), encoding='utf-8')))
TS = re.compile(r'_(\d{4})(\d{2})\d{8}_PCS')
wins = fw.build_windows()
usable = collections.Counter(w['class'] for w in wins)
put('data.n_crops_n', len(rows))
single = collections.Counter()
for r in rows:
    nbox = sum(1 for line in open(os.path.join(DATA, *r['target_label'].replace('\\', '/').split('/')[-3:]), encoding='utf-8') if len(line.split()) >= 5)
    if nbox == 1: single[r['class_name']] += 1
months_all = collections.Counter()
for c in fw.CLASSES:
    rs = [r for r in rows if r['class_name'] == c]
    areas, bw, bh, ts = [], [], [], []
    for r in rs:
        W, H = int(r['image_width']), int(r['image_height'])
        for line in open(os.path.join(DATA, *r['target_label'].replace('\\', '/').split('/')[-3:]), encoding='utf-8'):
            p = line.split()
            if len(p) >= 5:
                areas.append(float(p[3]) * float(p[4])); bw.append(float(p[3]) * W); bh.append(float(p[4]) * H)
        m = TS.search(r['stem'])
        if m: ts.append(f'{m.group(1)}-{m.group(2)}'); months_all[(c, f'{m.group(1)}-{m.group(2)}')] += 1
    ws = [w['side'] for w in wins if w['class'] == fw.CLASSES.index(c)]
    k = f'data.{EN[c]}'
    put(f'{k}.n_crops_n', len(rs)); put(f'{k}.n_single_box_n', single[c]); put(f'{k}.n_usable_n', usable[fw.CLASSES.index(c)])
    put(f'{k}.box_w_px', float(np.median(bw))); put(f'{k}.box_h_px', float(np.median(bh))); put(f'{k}.box_area', float(np.median(areas)))
    put(f'{k}.window_px', float(np.median(ws)) if ws else float('nan'))
    put(f'{k}.n_timestamped_n', len(ts))
    if ts:
        ms = sorted(set(ts)); put(f'{k}.month_first', ms[0]); put(f'{k}.month_last', ms[-1]); put(f'{k}.n_months_n', len(ms))
put('data.n_usable_n', len(wins))
put('data.n_placebo_n', sum(w['placebo'] is not None for w in wins))
put('data.month_first', min(m for (_, m) in months_all)); put('data.month_last', max(m for (_, m) in months_all))
put('data.n_normals_n', sum(1 for _ in csv.DictReader(open(os.path.join(DATA, 'ok_negatives_manifest.csv'), encoding='utf-8'))))


# ----------------------------------------------------------------------------- production crops: paired windows
def load_run(name):
    R = json.load(open(os.path.join(REV, 'fpc', f'{name}.json'), encoding='utf-8'))
    g = collections.defaultdict(list)
    for k, r in R.items():
        cfg, c, s = k.split('|'); g[(cfg, c)].append(r)
    return g


RUNS = {'r224': 'paired_windows_res224', 'r224s': 'paired_windows_res224_sub400', 'r448': 'paired_windows_res448',
        'hiera2': 'paired_windows_hiera2_res224', 'hiera1': 'paired_windows_hiera1_res224'}
F = ['img_auc', 'auc_centered', 'auc_topk', 'img_ap', 'img_f1max', 'paired_acc', 'paired_centered', 'hit', 'chance', 'contrast', 'contrast_pos',
     'placebo_auc', 'placebo_auc_c', 'plsub_auc', 'n_test']
runs = {k: load_run(v) for k, v in RUNS.items()}
for rk, g in runs.items():
    cfgs = sorted({cfg for (cfg, c) in g})
    for cfg in cfgs:
        for c in MAIN5 + ['保护膜偏位', '补强偏位']:
            if (cfg, c) not in g: continue
            rs = g[(cfg, c)]
            for f in F:
                vals = [r.get(f, np.nan) for r in rs]
                put(f'fpc.{rk}.{cfg}.{EN[c]}.{f}', float(np.nanmean(vals)))
                put(f'fpc.{rk}.{cfg}.{EN[c]}.{f}_sd', float(np.nanstd(vals)))
            put(f'fpc.{rk}.{cfg}.{EN[c]}.n_seeds_n', len(rs))
        for f in F:
            per = [np.nanmean([r.get(f, np.nan) for r in g[(cfg, c)]]) for c in MAIN5 if (cfg, c) in g]
            if per and np.isfinite(np.nanmean(per)):
                put(f'fpc.{rk}.{cfg}.mean5.{f}', float(np.nanmean(per))); put(f'fpc.{rk}.{cfg}.mean5.{f}_sd', float(np.nanstd(per)))
        ncls = sum(1 for c in MAIN5 if (cfg, c) in g)
        if ncls:
            put(f'fpc.{rk}.{cfg}.mean5.n_classes_n', ncls)

# paired 448 minus 224 on the same subsets
for cfg in ('self_ok10', 'self_ok50', 'self_ok_all', 'cross', 'self_ng10', 'normalcrop200_q75'):
    d = []
    for c in MAIN5:
        if (cfg, c) in runs['r224s'] and (cfg, c) in runs['r448']:
            d.append(np.mean([r['img_auc'] for r in runs['r448'][(cfg, c)]]) - np.mean([r['img_auc'] for r in runs['r224s'][(cfg, c)]]))
    if d:
        put(f'fpc.resolution_gain.{cfg}.img_auc', float(np.mean(d))); put(f'fpc.resolution_gain.{cfg}.img_auc_sd', float(np.std(d)))

# ----------------------------------------------------------------------------- drift
D = json.load(open(os.path.join(REV, 'fpc', 'drift_res224.json')))
drift = collections.defaultdict(list)
for r in D: drift[r['class']].append(r)
for c, rs in drift.items():
    put(f'drift.{EN[c]}.n_months_n', len(rs))
    for r in rs:
        for f in ('auc_fixed', 'auc_monthly', 'paired_fixed', 'paired_monthly'):
            put(f'drift.{EN[c]}.{r["month"]}.{f}', r[f])
        put(f'drift.{EN[c]}.{r["month"]}.auc_fixed_sd', r['auc_fixed_std']); put(f'drift.{EN[c]}.{r["month"]}.auc_monthly_sd', r['auc_monthly_std'])
        put(f'drift.{EN[c]}.{r["month"]}.n_n', r['n'])
        put(f'drift.{EN[c]}.{r["month"]}.n_test_n', r.get('n_test', r['n']))
        put(f'drift.{EN[c]}.{r["month"]}.fixed_minus_monthly', r['auc_fixed'] - r['auc_monthly'])
    last = rs[-1]; first = rs[0]
    put(f'drift.{EN[c]}.first_month', first['month']); put(f'drift.{EN[c]}.last_month', last['month'])
    put(f'drift.{EN[c]}.fixed_drop', first['auc_fixed'] - last['auc_fixed'])
    put(f'drift.{EN[c]}.refresh_gain_last', last['auc_monthly'] - last['auc_fixed'])

json.dump(OUT, open(os.path.join(HERE, 'numbers.json'), 'w'), indent=1, ensure_ascii=False)
print('numbers:', len(OUT) - 1)


# ----------------------------------------------------------------------------- table fragments
def pm(key, scale=100, dec=1):
    """mean +- sd cell (fractions -> %)"""
    if OUT.get(key) is None:
        return '–'
    sd = OUT.get(key + '_sd')
    if not sd:                                      # single run (seed sd = 0): no spread to report
        return f"{scale * OUT[key]:.{dec}f}"
    return f"{scale * OUT[key]:.{dec}f} ± {scale * sd:.{dec}f}"


def table(head, body, align=None):
    align = align or ('l' + 'r' * (len(head) - 1))
    out = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join({'l': ':---', 'r': '---:', 'c': ':---:'}[a] for a in align) + '|']
    out += ['| ' + ' | '.join(r) + ' |' for r in body]
    return '\n'.join(out) + '\n'


T = os.path.join(HERE, 'tables')
os.makedirs(T, exist_ok=True)

# ---- main Table 1: public benchmarks, adaptation vs frozen features
# Checkpoints on disk (evaluation/ckpt_scan.txt): MVTec-AD has a single-decoder tree and one multi-task tree whose
# decoders carry a pseudo-label head on the target (11 source decoders + 1); VisA has one multi-task tree without that head.
# The earlier "multi-task decoders" row of MVTec-AD was a second evaluation of the pseudo-label checkpoints and is dropped.
PAIRS = {'trained_proto': '30 prototypes', 'trained_knn': 'patch kNN', 'frozen_proto': '30 prototypes', 'frozen_knn': 'patch kNN',
         'dino_proto': '30 prototypes', 'dino_knn': 'patch kNN', 'linear': 'none', 'linear_fs': 'the K normal images'}
ROWS = {'mvtec': [('Adapted features, single decoder', 'mvtec_11-1', ('trained_proto', 'trained_knn')),
                  ('Adapted features, multi-task decoders + pseudo-labels', 'mvtec_11-1_mtl_pseudo_v2', ('trained_proto', 'trained_knn')),
                  ('Linear read-out, source defects', 'mvtec_11-1_linear', ('linear', 'linear_fs')),
                  ('Frozen Hiera-H + DINOv2, 224 px', 'mvtec_11-1', ('frozen_proto', 'frozen_knn')),
                  ('Frozen DINOv2, 224 px', 'mvtec_11-1', ('dino_proto', 'dino_knn')),
                  ('Frozen DINOv2, 448 px', 'mvtec_11-1_dino448', ('dino_proto', 'dino_knn'))],
        'visa': [('Adapted features, multi-task decoders', 'visa_11-1', ('trained_proto', 'trained_knn')),
                 ('Linear read-out, source defects', 'visa_11-1_linear', ('linear', 'linear_fs')),
                 ('Frozen Hiera-H + DINOv2, 224 px', 'visa_11-1', ('frozen_proto', 'frozen_knn')),
                 ('Frozen DINOv2, 224 px', 'visa_11-1', ('dino_proto', 'dino_knn')),
                 ('Frozen DINOv2, 448 px', 'visa_11-1_dino448', ('dino_proto', 'dino_knn'))]}
M1 = ('img_auc', 'img_ap', 'pix_auc', 'pix_ap', 'aupro')
for ds in ('mvtec', 'visa'):
    body, vals = [], []
    for name, tag, cfgs in ROWS[ds]:
        for cfg in cfgs:
            k = f'pub.{tag}.{cfg}'
            vals.append([OUT[f'{k}.{m}'] for m in M1])
            body.append([name, PAIRS[cfg]] + [pm(f'{k}.{m}') for m in M1])
    best = [max(v[i] for v in vals) for i in range(len(M1))]
    for r, v in zip(body, vals):                    # bold the best value of each column
        for i in range(len(M1)):
            if v[i] == best[i]:
                r[2 + i] = f'**{r[2 + i]}**'
    open(os.path.join(T, f'main_T1_{"MVTec" if ds == "mvtec" else "VisA"}.md'), 'w', encoding='utf-8').write(
        table(['Features', 'Memory', 'Image AUROC', 'Image AP', 'Pixel AUROC', 'Pixel AP', 'AUPRO'], body, 'llrrrrr'))

# ---- main Table 2: reference sources on the production crops (224 px, full set)
GROUPS = [('Other data as reference', [('public200', 'MVTec-AD normal images (200)'), ('cross', 'Other defect types (up to 150 NG windows per class, box tokens removed)'),
                                        ('normalcrop200_q75', 'Existing normal-image set, same-scale crops (200)'),
                                        ('normalset200', 'Existing normal-image set, whole images (200)'),
                                        ('retrieved5', 'Existing normal set, 5 most similar images per crop')]),
          ('Same class, weak labels only (defect crops)', [('self_ng10_contam', '10 NG windows, defect tokens kept (contaminated)'),
                                                           ('self_ng10', '10 NG windows, defect tokens removed'), ('self_ng_all', 'All NG windows, defect tokens removed')]),
          ('Same class, box-free windows', [('self_ok10', '10 OK windows'), ('self_ok50', '50 OK windows'), ('self_ok_all', 'All other OK windows')])]
body = []
for gname, items in GROUPS:
    body.append([f'*{gname}*', '', '', '', '', '', '', ''])
    for cfg, label in items:
        k = f'fpc.r224.{cfg}'
        cells = []
        for c in MAIN5:
            if (cfg, c) in runs['r224']:
                cells.append(pm(f'{k}.{EN[c]}.img_auc'))
            else:
                cells.append('–')
        body.append([label] + cells + [f"**{pm(k + '.mean5.img_auc')}**", pm(f'{k}.mean5.placebo_auc')])
open(os.path.join(T, 'main_T2_reference.md'), 'w', encoding='utf-8').write(
    table(['Reference library', 'Ink loss', 'Gold scratch', 'Copper expl.', 'Gold stain', 'Adhesive', 'Mean (5 classes)', 'Placebo AUROC'], body, 'lrrrrrrr'))

# ---- SI tables
# S2: every public-benchmark configuration
RUN_LABEL = {'mvtec_11-1': 'MVTec-AD, single decoder', 'mvtec_11-1_mtl_pseudo_v2': 'MVTec-AD, multi-task + pseudo-labels',
             'mvtec_11-1_linear': 'MVTec-AD, linear read-out', 'mvtec_11-1_dino448': 'MVTec-AD, DINOv2 at 448 px',
             'mvtec_11-1_dino448_noblur': 'MVTec-AD, DINOv2 at 448 px, unsmoothed',
             'visa_11-1': 'VisA, multi-task decoders', 'visa_11-1_linear': 'VisA, linear read-out', 'visa_11-1_dino448': 'VisA, DINOv2 at 448 px',
             'visa_11-1_dino448_noblur': 'VisA, DINOv2 at 448 px, unsmoothed'}
CFG_LABEL = {'trained_proto': 'adapted, prototypes', 'trained_knn': 'adapted, patch kNN', 'frozen_proto': 'frozen H+D, prototypes',
             'frozen_knn': 'frozen H+D, patch kNN', 'dino_proto': 'frozen DINOv2, prototypes', 'dino_knn': 'frozen DINOv2, patch kNN',
             'hiera_proto': 'frozen Hiera-H, prototypes', 'hiera_knn': 'frozen Hiera-H, patch kNN',
             'linear': 'read-out, sources', 'linear_fs': 'read-out, sources + K normals'}
body = []
for tag in PUB_TAGS:
    for cfg, v in pub[tag]['summary'].items():
        k = f'pub.{tag}.{cfg}'
        body.append([RUN_LABEL.get(tag, tag), CFG_LABEL.get(cfg, cfg), pm(f'{k}.img_auc'), pm(f'{k}.img_ap'), pm(f'{k}.img_f1max'), pm(f'{k}.pix_auc'), pm(f'{k}.pix_ap'),
                     pm(f'{k}.pix_f1max'), pm(f'{k}.aupro'), f"{1000 * OUT[k + '.sec_per_img']:.0f}"])
open(os.path.join(T, 'SI_T_public_all.md'), 'w', encoding='utf-8').write(table(
    ['Run', 'Configuration', 'Image AUROC', 'Image AP', 'Image F1', 'Pixel AUROC', 'Pixel AP', 'Pixel F1', 'AUPRO', 'ms / image'], body, 'llrrrrrrrr'))

# S3: per-category image AUROC, key configurations
body = []
for ds, tag in (('MVTec AD', 'mvtec_11-1'), ('VisA', 'visa_11-1')):
    cats = sorted({cat for (cfg, cat) in pub[tag]['per']})
    body.append([f'*{ds}*', '', '', '', '', '', '', '', ''])
    for cat in cats:
        cells = [f"{100 * np.mean([r['img_auc'] for r in pub[tag]['per'][(cfg, cat)]]):.1f}" for cfg in
                 ('trained_proto', 'trained_knn', 'frozen_knn', 'dino_proto', 'dino_knn', 'hiera_knn')]
        cells += [f"{100 * np.mean([r['img_auc'] for r in pub[f'{tag}_linear']['per'][(cfg, cat)]]):.1f}" for cfg in ('linear', 'linear_fs')]
        body.append([cat] + cells)
open(os.path.join(T, 'SI_T_public_percategory.md'), 'w', encoding='utf-8').write(table(
    ['Category', 'Adapted, proto', 'Adapted, kNN', 'Frozen H+D, kNN', 'Frozen DINOv2, proto', 'Frozen DINOv2, kNN', 'Frozen Hiera, kNN',
     'Read-out, sources', 'Read-out, sources + K normals'], body, 'lrrrrrrrr'))

# S1: data description
body = []
for c in fw.CLASSES:
    k = f'data.{EN[c]}'
    ts = f"{OUT[k + '.n_timestamped_n']:.0f} ({OUT[k + '.month_first']} to {OUT[k + '.month_last']})" if OUT[k + '.n_timestamped_n'] else '–'
    body.append([f'{EN[c]} ({c})', f"{OUT[k + '.n_crops_n']:.0f}", f"{OUT[k + '.n_single_box_n']:.0f}", f"{OUT[k + '.box_w_px']:.0f} x {OUT[k + '.box_h_px']:.0f}",
                 f"{100 * OUT[k + '.box_area']:.1f}", f"{OUT[k + '.n_usable_n']:.0f}", f"{OUT[k + '.window_px']:.0f}", ts])
open(os.path.join(T, 'SI_T_data.md'), 'w', encoding='utf-8').write(table(
    ['Class', 'Crops', 'Single-box crops', 'Median box (px)', 'Box area (% of crop)', 'Usable crops', 'Median window (px)', 'Timestamped crops (months)'], body, 'lrrrrrrr'))

# S5: full reference-library table with all score variants (224 px)
ORDER = ['public200', 'cross', 'normalset10', 'normalset200', 'normalcrop200', 'normalcrop200_q75', 'retrieved5', 'self_ng10_contam', 'self_ng10', 'self_ng_all',
         'self_ok10', 'self_ok50', 'self_ok_all', 'self_ok10_own', 'self_ok_all_own']
body = []
for cfg in ORDER:
    k = f'fpc.r224.{cfg}'
    if (cfg, MAIN5[0]) not in runs['r224']: continue
    body.append([cfg, pm(f'{k}.mean5.img_auc'), pm(f'{k}.mean5.auc_topk'), pm(f'{k}.mean5.paired_acc'),
                 pm(f'{k}.mean5.placebo_auc'), pm(f'{k}.mean5.plsub_auc'), pm(f'{k}.mean5.hit'), pm(f'{k}.mean5.contrast_pos')])
open(os.path.join(T, 'SI_T_reference_full.md'), 'w', encoding='utf-8').write(table(
    ['Bank', 'AUROC (max)', 'AUROC (top2%-median)', 'Paired acc.', 'Placebo AUROC', 'NG-vs-placebo AUROC', 'Pointing hit', 'Box hotter than background'], body, 'lrrrrrrr'))
# test-crop counts and chance levels of this table are the same for whole library types; the SI text quotes them (derived_numbers.py)

# S5b: biased retrieval example
body = []
for cfg in ('retrieve20', 'retrieve20_own'):
    k = f'fpc.r224.{cfg}.mean5'
    body.append([cfg, f"{OUT[k + '.n_test']:.0f}", pm(k + '.img_auc'), pm(k + '.placebo_auc'), pm(k + '.plsub_auc')])
open(os.path.join(T, 'SI_T_retrieval_bias.md'), 'w', encoding='utf-8').write(table(['Bank', 'Test crops', 'AUROC', 'Placebo AUROC', 'NG-vs-placebo AUROC'], body, 'lrrrr'))

# S6: per-class localisation
body = []
for cfg in ('cross', 'normalcrop200_q75', 'self_ok10', 'self_ok_all'):
    for c in MAIN5:
        k = f'fpc.r224.{cfg}.{EN[c]}'
        body.append([cfg, EN[c], pm(k + '.hit'), f"{100 * OUT[k + '.chance']:.1f}", pm(k + '.contrast_pos'), pm(k + '.auc_topk'), pm(k + '.paired_acc')])
open(os.path.join(T, 'SI_T_reference_perclass.md'), 'w', encoding='utf-8').write(table(
    ['Bank', 'Class', 'Pointing hit', 'Chance', 'Box hotter than background', 'AUROC (top2%-median)', 'Paired acc.'], body, 'llrrrrr'))

# S7: resolution and backbone on identical 400-crop subsets
body = []
for cfg in ('self_ok10', 'self_ok50', 'self_ok_all', 'cross', 'self_ng10', 'normalcrop200_q75'):
    for rk, label in (('r224s', 'DINOv2-S, 224 px'), ('r448', 'DINOv2-S, 448 px'), ('hiera2', 'Hiera-H stage 2, 224 px'), ('hiera1', 'Hiera-H stage 1, 224 px')):
        k = f'fpc.{rk}.{cfg}.mean5'
        if (cfg, MAIN5[0]) not in runs[rk]: continue
        cells = [f"{100 * OUT[f'fpc.{rk}.{cfg}.{EN[c]}.img_auc']:.1f}" if (cfg, c) in runs[rk] else '–' for c in MAIN5]
        body.append([cfg, label] + cells + [f"**{100 * OUT[k + '.img_auc']:.1f}**", f"{100 * OUT[k + '.hit']:.1f}"])
open(os.path.join(T, 'SI_T_resolution_backbone.md'), 'w', encoding='utf-8').write(
    table(['Bank', 'Features', 'Ink loss', 'Gold scratch', 'Copper expl.', 'Gold stain', 'Adhesive', 'Mean', 'Pointing hit'], body, 'llrrrrrrr'))

# S8: drift
body = []
for c in ('掉油墨', '金面划伤', '金面脏污'):
    for r in drift[c]:
        k = f'drift.{EN[c]}.{r["month"]}'
        body.append([EN[c], r['month'], f"{r['n']}", f"{r.get('n_test', r['n'])}", pm(k + '.auc_fixed'), pm(k + '.auc_monthly'), pm(k + '.paired_fixed'), pm(k + '.paired_monthly')])
open(os.path.join(T, 'SI_T_drift.md'), 'w', encoding='utf-8').write(
    table(['Class', 'Month', 'Crops', 'Test crops', 'AUROC, fixed bank', 'AUROC, same-month bank', 'Paired acc., fixed', 'Paired acc., same-month'], body, 'llrrrrrr'))

print('tables written:', sorted(os.listdir(T)))
