"""List every NexViTAD checkpoint in the known training folders without reading tensor data: the legacy torch.save
format is a pickle followed by raw storage, so a stub unpickler recovers the python objects (target_dirs, key names,
list lengths) in milliseconds. Prints mtime, decoder layout and the MVTec-AD category that is NOT trained on.
Usage: python ckpt_scan.py ROOT   (read-only)"""
import os, sys, glob, time, re, pickle, collections, io, zipfile


class Stub:
    def __init__(self, *a, **k): pass


class MetaUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == 'torch._utils' and name.startswith('_rebuild_tensor'):
            return lambda storage, offset, size, stride, *a: ('tensor', tuple(size))
        if mod.startswith(('torch', 'numpy', '_codecs')):
            return name if name.endswith('Storage') else Stub
        try:
            return super().find_class(mod, name)
        except Exception:                                      # noqa
            return Stub

    def persistent_load(self, pid):
        return ('storage', pid[2] if len(pid) > 2 else None, pid[4] if len(pid) > 4 else None)


def load_meta(path):
    """torch.save zip format: only <archive>/data.pkl is read; tensor storages are stubs"""
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith('/data.pkl')][0]
        return MetaUnpickler(io.BytesIO(z.read(name)), encoding='latin1').load()


root = sys.argv[1]
CATS = ['bottle', 'cable', 'capsule', 'carpet', 'hazelnut', 'leather', 'metal_nut', 'pill', 'tile', 'toothbrush', 'transistor', 'wood']
pats = ['outputs/final_model.pth', 'outputs/training_*/final_model.pth', 'outputs_traverse*/training_*/final_model.pth',
        'outputs_traverse2_single_decoder/mvtec_combinations/*/final_model.pth']
files = sorted({f for p in pats for f in glob.glob(os.path.join(root, p))}, key=os.path.getmtime)
print(len(files), 'checkpoints', flush=True)
for p in files:
    try:
        ck = load_meta(p)
        names = []
        for t in ck.get('target_dirs', []) or []:
            s = ' '.join(str(x) for x in (t if isinstance(t, (list, tuple)) else [t]))
            names += [c for c in CATS if re.search(r'[\\/]' + c + r'[\\/]', s)]
        dec = {k: len(v) for k, v in ck.items() if isinstance(v, (list, tuple)) and k != 'target_dirs'}
        held = [c for c in CATS if c not in names]
        print(time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(p))), os.path.relpath(p, root), '| targets', len(ck.get('target_dirs', []) or []),
              '| held-out', ','.join(held), '|', dec, '| MB', round(os.path.getsize(p) / 2 ** 20), flush=True)
    except Exception as ex:                                      # noqa
        print(os.path.relpath(p, root), 'ERR', repr(ex)[:100], flush=True)
print('scan done', flush=True)
