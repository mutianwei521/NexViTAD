"""Numbers the text quotes but no single result file holds (differences, ranges, log-parsed diagnostics).
Adds 'derived.*', 'diag.*' and 'loc.*' keys to numbers.json; every value is computed from keys already there
or parsed from the diagnostic logs, never typed in."""
import json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, 'numbers.json')
N = json.load(open(P, encoding='utf-8'))
g = N.get
put = lambda k, v: N.__setitem__(k, None if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v))

# ---- public benchmarks: what raising the input resolution of the frozen model buys
for tag, short in (('mvtec_11-1', 'mvtec'), ('visa_11-1', 'visa')):
    for m in ('img_auc', 'pix_auc', 'aupro', 'img_ap'):
        put(f'derived.pub.{short}.res_gain.{m}', g(f'pub.{tag}_dino448.dino_knn.{m}') - g(f'pub.{tag}.dino_knn.{m}'))
        put(f'derived.pub.{short}.res_gain_aupro_vs_adapted.{m}', g(f'pub.{tag}_dino448.dino_knn.{m}') - g(f'pub.{tag}.trained_knn.{m}'))
    put(f'derived.pub.{short}.adapted_minus_frozen.aupro', g(f'pub.{tag}.trained_knn.aupro') - g(f'pub.{tag}.frozen_knn.aupro'))
    put(f'derived.pub.{short}.blur_effect.img_auc', g(f'pub.{tag}_dino448_noblur.dino_knn.img_auc') - g(f'pub.{tag}_dino448.dino_knn.img_auc'))
    d = [abs(g(f'pub.{tag}.diff_trained_minus_frozen_{p}.img_auc')) for p in ('knn', 'proto')]
    put(f'derived.pub.{short}.max_abs_adaptation_effect', max(d))
_adapt = [abs(g(f'pub.{t}.diff_trained_minus_frozen_{p}.img_auc')) for t in ('mvtec_11-1', 'visa_11-1', 'mvtec_11-1_mtl_pseudo_v2') for p in ('knn', 'proto')]
put('derived.pub.max_abs_adaptation_effect', max(_adapt))                         # adapters and decoders against the frozen encoders
for _c, _n in (('linear', 'linear'), ('linear_fs', 'linearfs')):
    for _d in ('mvtec', 'visa'):
        put(f'derived.pub.{_n}_minus_dino_knn.{_d}', g(f'pub.{_d}_11-1_linear.{_c}.diff_minus_dino_knn.img_auc'))
        put(f'derived.pub.{_n}_minus_dino_knn.{_d}_sd', g(f'pub.{_d}_11-1_linear.{_c}.diff_minus_dino_knn.img_auc_sd'))
for _d in ('mvtec', 'visa'):                                                   # held-out categories in which the read-out is not behind the memory
    for _c, _n in (('linear', 'linear'), ('linear_fs', 'linearfs')):
        put(f'derived.pub.{_n}_ahead.{_d}_n', g(f'pub.{_d}_11-1_linear.{_c}.diff_minus_dino_knn.n_categories_n')
            - g(f'pub.{_d}_11-1_linear.{_c}.diff_minus_dino_knn.n_memory_better_n'))

# ---- production data
MAIN5 = ['Ink loss', 'Gold scratch', 'Copper exposure', 'Gold stain', 'Adhesive residue']
put('derived.data.main5_usable', sum(g(f'data.{c}.n_usable_n') for c in MAIN5))
put('derived.data.main5_crops', sum(g(f'data.{c}.n_crops_n') for c in MAIN5))
put('derived.data.share_usable', g('data.n_usable_n') / g('data.n_crops_n'))

# ---- reference libraries
C = ['cross', 'normalset200', 'normalcrop200_q75', 'retrieved5', 'self_ng10', 'self_ng_all', 'self_ok10', 'self_ok50', 'self_ok_all']
put('derived.fpc.library_min', min(g(f'fpc.r224.{c}.mean5.img_auc') for c in C))
put('derived.fpc.library_max', max(g(f'fpc.r224.{c}.mean5.img_auc') for c in C))
put('derived.fpc.self_ok10_minus_cross', g('fpc.r224.self_ok10.mean5.img_auc') - g('fpc.r224.cross.mean5.img_auc'))
put('derived.fpc.self_ok10_minus_best_other', g('fpc.r224.self_ok10.mean5.img_auc') - max(g(f'fpc.r224.{c}.mean5.img_auc') for c in
                                                                                    ('public200', 'cross', 'normalset10', 'normalset200', 'normalcrop200', 'normalcrop200_q75', 'retrieved5')))
put('derived.fpc.self_ok_all_minus_self_ok10', g('fpc.r224.self_ok_all.mean5.img_auc') - g('fpc.r224.self_ok10.mean5.img_auc'))
put('derived.fpc.self_ok50_minus_self_ok10', g('fpc.r224.self_ok50.mean5.img_auc') - g('fpc.r224.self_ok10.mean5.img_auc'))
put('derived.fpc.contamination_cost', g('fpc.r224.self_ng10.mean5.img_auc') - g('fpc.r224.self_ng10_contam.mean5.img_auc'))
put('derived.fpc.contamination_hit_cost', g('fpc.r224.self_ng10.mean5.hit') - g('fpc.r224.self_ng10_contam.mean5.hit'))
put('derived.fpc.ok10_minus_ng10', g('fpc.r224.self_ok10.mean5.img_auc') - g('fpc.r224.self_ng10.mean5.img_auc'))
put('derived.fpc.public_minus_chance', g('fpc.r224.public200.mean5.img_auc') - 0.5)
put('derived.fpc.resolution_gain.min', min(g(f'fpc.resolution_gain.{c}.img_auc') for c in ('cross', 'normalcrop200_q75', 'self_ng10', 'self_ok10', 'self_ok50', 'self_ok_all')))
put('derived.fpc.resolution_gain.max', max(g(f'fpc.resolution_gain.{c}.img_auc') for c in ('cross', 'normalcrop200_q75', 'self_ng10', 'self_ok10', 'self_ok50', 'self_ok_all')))
VALID = ['public200', 'cross', 'normalset10', 'normalset200', 'normalcrop200', 'normalcrop200_q75', 'retrieved5', 'self_ng10', 'self_ng10_contam', 'self_ng_all',
         'self_ok10', 'self_ok50', 'self_ok_all']
put('derived.fpc.placebo.min', min(g(f'fpc.r224.{c}.mean5.placebo_auc') for c in VALID))
put('derived.fpc.placebo.max', max(g(f'fpc.r224.{c}.mean5.placebo_auc') for c in VALID))
put('derived.fpc.hit.min', min(g(f'fpc.r224.{c}.mean5.hit') for c in ('self_ok10', 'self_ok50', 'self_ok_all')))
put('derived.fpc.hit.max', max(g(f'fpc.r224.{c}.mean5.hit') for c in ('self_ok10', 'self_ok50', 'self_ok_all')))
for c in MAIN5:
    ks = ['public200', 'cross', 'normalset200', 'normalcrop200_q75', 'retrieved5', 'self_ng10', 'self_ng_all', 'self_ok10', 'self_ok50', 'self_ok_all']
    put(f'derived.fpc.range.{c}', max(g(f'fpc.r224.{k}.{c}.img_auc') for k in ks) - min(g(f'fpc.r224.{k}.{c}.img_auc') for k in ks))
    put(f'derived.fpc.ok10_minus_public.{c}', g(f'fpc.r224.self_ok10.{c}.img_auc') - g(f'fpc.r224.public200.{c}.img_auc'))
put('derived.fpc.range.min', min(g(f'derived.fpc.range.{c}') for c in MAIN5))
put('derived.fpc.range.max', max(g(f'derived.fpc.range.{c}') for c in MAIN5))
# features (side branch)
for b in ('cross', 'self_ng10', 'self_ok10', 'self_ok_all', 'normalcrop200_q75'):
    put(f'derived.fpc.hiera2_minus_dino.{b}', g(f'fpc.hiera2.{b}.mean5.img_auc') - g(f'fpc.r224s.{b}.mean5.img_auc'))
    put(f'derived.fpc.hiera1_minus_dino.{b}', g(f'fpc.hiera1.{b}.mean5.img_auc') - g(f'fpc.r224s.{b}.mean5.img_auc'))
    put(f'derived.fpc.dino448_minus_dino224.{b}', g(f'fpc.r448.{b}.mean5.img_auc') - g(f'fpc.r224s.{b}.mean5.img_auc'))
# drift
put('derived.drift.ink_loss_drop', g('drift.Ink loss.fixed_drop'))
put('derived.drift.ink_loss_first', g('drift.Ink loss.2026-02.auc_fixed'))
put('derived.drift.ink_loss_last', g('drift.Ink loss.2026-07.auc_fixed'))
put('derived.drift.refresh_gain.min', min(g(f'drift.{c}.refresh_gain_last') for c in ('Ink loss', 'Gold scratch', 'Gold stain')))
put('derived.drift.refresh_gain.max', max(g(f'drift.{c}.refresh_gain_last') for c in ('Ink loss', 'Gold scratch', 'Gold stain')))
put('derived.drift.first_month_gap', g('drift.Ink loss.2026-02.auc_fixed') - g('drift.Ink loss.2026-02.auc_monthly'))
put('derived.drift.monthly_min', min(g(f'drift.Ink loss.{m}.auc_monthly') for m in ('2026-02', '2026-04', '2026-05', '2026-06', '2026-07')))
put('derived.drift.monthly_max', max(g(f'drift.Ink loss.{m}.auc_monthly') for m in ('2026-02', '2026-04', '2026-05', '2026-06', '2026-07')))
put('derived.drift.n_months_ink', 5)

# ---- diagnostics parsed from the logs (same expressions as make_si.py)
rx = re.compile(r'\s+([A-G])\.\s+.+?\s+n=\s*\d+\s+\(pos\s*\d+\)\s+AUROC ([\d.]+)')
v = [float(m.group(2)) for line in open(os.path.join(HERE, 'diag_gap.log'), encoding='utf-8', errors='replace') for m in [rx.match(line)] if m]
# order in the log: A, B, C, E, F originals, F q75, F originals again, F q90, G
for k, x in zip(('all', 'legacy', 'timestamped', 'smallbox', 'format', 'jpeg75', 'jpeg90', 'folders'), [v[i] for i in (0, 1, 2, 3, 4, 5, 7, 8)]):
    put(f'diag.probe.{k}', x)
S = json.load(open(os.path.join(HERE, 'similarity_hist.json')))
for k in ('defect_to_nearest_normal', 'normal_to_nearest_normal', 'random_pair'):
    put(f'diag.sim.{k}.mean', S['mean'][k]); put(f'diag.sim.{k}.p10', S['p10'][k])
L = json.load(open(os.path.join(HERE, 'localisation.json')))
for r in L:
    for name, x in zip(('inside', 'adjacent', 't12', 't24', 'far'), r[1:]):
        put(f'loc.{r[0]}.{name}', x)
put('loc.inside.min', min(r[1] for r in L)); put('loc.inside.max', max(r[1] for r in L))

# ---- added for the manuscript text
put('derived.fpc.span_okall_minus_public', g('fpc.r224.self_ok_all.mean5.img_auc') - g('fpc.r224.public200.mean5.img_auc'))
put('derived.data.misaligned_usable', g('data.Film misalignment.n_usable_n') + g('data.Stiffener misalignment.n_usable_n'))
put('derived.data.box_side.min', min(min(g(f'data.{c}.box_w_px'), g(f'data.{c}.box_h_px')) for c in MAIN5))
put('derived.data.box_side.max', max(max(g(f'data.{c}.box_w_px'), g(f'data.{c}.box_h_px')) for c in MAIN5))
put('derived.data.n_classes', len({k.split('.')[1] for k in N if k.startswith('data.') and k.endswith('.n_crops_n') and k != 'data.n_crops_n'}))
put('derived.fpc.ok_all_bank_mean', g('derived.data.main5_usable') / 5)
put('derived.fpc.chance.min', min(g(f'fpc.r224.self_ok10.{c}.chance') for c in MAIN5))
put('derived.fpc.chance.max', max(g(f'fpc.r224.self_ok10.{c}.chance') for c in MAIN5))
put('derived.fpc.ok50_sd.min', min(g(f'fpc.r224.self_ok50.{c}.img_auc_sd') for c in MAIN5))
put('derived.fpc.ok50_sd.max', max(g(f'fpc.r224.self_ok50.{c}.img_auc_sd') for c in MAIN5))
_pc = []
for tag in ('mvtec_11-1', 'visa_11-1'):
    for cfg in ('trained', 'frozen', 'dino', 'hiera'):
        if g(f'pub.{tag}.{cfg}_knn.img_auc') is not None:
            _pc.append(g(f'pub.{tag}.{cfg}_knn.img_auc') - g(f'pub.{tag}.{cfg}_proto.img_auc'))
_pc.append(g('pub.mvtec_11-1_dino448.dino_knn.img_auc') - g('pub.mvtec_11-1_dino448.dino_proto.img_auc'))
put('derived.pub.proto_cost.min', min(_pc)); put('derived.pub.proto_cost.max', max(_pc))
put('derived.pub.proto_cost.mvtec_min', min(x for t, x in zip([t for t in ('mvtec_11-1', 'visa_11-1') for c in ('trained', 'frozen', 'dino', 'hiera')] + ['mvtec_11-1'], _pc) if t == 'mvtec_11-1'))
put('derived.pub.proto_cost.mvtec_max', max(x for t, x in zip([t for t in ('mvtec_11-1', 'visa_11-1') for c in ('trained', 'frozen', 'dino', 'hiera')] + ['mvtec_11-1'], _pc) if t == 'mvtec_11-1'))
put('derived.pub.proto_cost.dino_mvtec', g('pub.mvtec_11-1.dino_knn.img_auc') - g('pub.mvtec_11-1.dino_proto.img_auc'))
put('derived.fpc.public_hit_minus_chance', g('fpc.r224.public200.mean5.hit') - g('fpc.r224.public200.mean5.chance'))

for c in MAIN5:
    put(f'loc.{c}.beyond', g(f'loc.{c}.t24') + g(f'loc.{c}.far'))
_banks = ['public200', 'cross', 'normalset200', 'normalcrop200_q75', 'retrieved5', 'self_ng10', 'self_ng_all', 'self_ok10', 'self_ok50', 'self_ok_all']
_best = {c: max(g(f'fpc.r224.{k}.{c}.img_auc') for k in _banks) for c in MAIN5}
put('derived.fpc.best.min', min(_best.values())); put('derived.fpc.best.max', max(_best.values()))
put('derived.fpc.best_gap', max(_best.values()) - min(_best.values()))

# ---- per-category gain of the input resolution (from the per-category result files)
import csv as _csv, collections as _co
_csv.field_size_limit(10 ** 9)
def _pc(tag, cfg):
    d = _co.defaultdict(list)
    for r in _csv.DictReader(open(os.path.join(os.path.dirname(HERE), 'results', f'{tag}_per_category.csv'), encoding='utf-8')):
        if r['config'] == cfg:
            d[r['category']].append(float(r['img_auc']))
    return {k: sum(v) / len(v) for k, v in d.items()}
for _short, _tag in (('mvtec', 'mvtec_11-1'), ('visa', 'visa_11-1')):
    _a, _b = _pc(_tag, 'dino_knn'), _pc(_tag + '_dino448', 'dino_knn')
    _g = [_b[k] - _a[k] for k in _a]
    put(f'derived.pub.{_short}.res_gain_pos_n', sum(x > 0 for x in _g)); put(f'derived.pub.{_short}.n_categories', len(_g))
    put(f'derived.pub.{_short}.res_gain_cat.min', min(_g)); put(f'derived.pub.{_short}.res_gain_cat.max', max(_g))
    put(f'derived.pub.{_short}.res_gain_neg_n', sum(x < -0.005 for x in _g))
_dm = [k.split('.')[2] for k in N if k.startswith('drift.Ink loss.') and k.endswith('.n_test_n')]
put('derived.drift.n_test.min', min(g(f'drift.Ink loss.{m}.n_test_n') for m in _dm))
put('derived.drift.n_test.max', max(g(f'drift.Ink loss.{m}.n_test_n') for m in _dm))
put('derived.drift.first_gap.ink', g('drift.Ink loss.2026-02.auc_monthly') - g('drift.Ink loss.2026-02.auc_fixed'))
put('derived.drift.first_gap.scratch', abs(g('drift.Gold scratch.2026-03.auc_monthly') - g('drift.Gold scratch.2026-03.auc_fixed')))
put('derived.drift.peak_drop_ink', max(g(f'drift.Ink loss.{m}.auc_fixed') for m in _dm) - g('drift.Ink loss.2026-07.auc_fixed'))

_t7 = ['public200', 'cross', 'normalset10', 'normalset200', 'normalcrop200', 'normalcrop200_q75', 'retrieved5', 'self_ng10_contam', 'self_ng10', 'self_ng_all',
       'self_ok10', 'self_ok50', 'self_ok_all', 'self_ok10_own', 'self_ok_all_own']
_t7 = [c for c in _t7 if g(f'fpc.r224.{c}.mean5.n_test') is not None]
put('derived.fpc.tableS7.n_test.min', min(g(f'fpc.r224.{c}.mean5.n_test') for c in _t7)); put('derived.fpc.tableS7.n_test.max', max(g(f'fpc.r224.{c}.mean5.n_test') for c in _t7))
put('derived.fpc.tableS7.chance.min', min(g(f'fpc.r224.{c}.mean5.chance') for c in _t7)); put('derived.fpc.tableS7.chance.max', max(g(f'fpc.r224.{c}.mean5.chance') for c in _t7))

json.dump(N, open(P, 'w', encoding='utf-8'), indent=0, ensure_ascii=False)
for k in sorted(N):
    if k.startswith(('derived.', 'diag.', 'loc.')) and not k.startswith('derived.fpc.range.') and 'ok10_minus_public' not in k:
        print(f'{k} = {N[k]}')
