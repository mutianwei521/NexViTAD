"""Arrange the official MVTec-AD and VisA releases into the folder layout that the scripts of this repository expect.

    python prepare_data.py mvtec <official mvtec_anomaly_detection folder>     -> dataset/Train, dataset/Test
    python prepare_data.py visa  <official VisA folder>                         -> dataset/Train/VisA, dataset/Test/VisA
    options: --out <root folder> (default: dataset)    --link  hard links instead of copies (source and destination on one drive)

MVTec-AD  (https://www.mvtec.com/company/research/datasets/mvtec-ad, CC BY-NC-SA 4.0)
    Train/mvtec_anomaly_detection/<category>/images/<category>-test-<defect>-<id>.png       labelled defects of the 12 source categories
    Train/mvtec_anomaly_detection/<category>/ground_truth/<defect>/<id>_mask.png
    Test/mvtec_anomaly_detection/<category>/images/<category>-{train,test}-good-<id>.png    every normal image of the 15 categories
VisA  (https://github.com/amazon-science/spot-diff, CC BY 4.0)
    Train/VisA/<object>/Data/Images/Anomaly, Data/Masks/Anomaly, image_anno.csv
    Test/VisA/<object>/Data/Images/Anomaly, Data/Images/Normal, Data/Masks/Anomaly, image_anno.csv
    (the original project kept a full copy of every object in both folders; the scripts read only these sub-folders)
The file names are kept, so the official splits stay visible ("-train-good-" / "-test-good-") and the
re-evaluation (evaluation/eval_standard.py) reads the same folders.
"""
import argparse
import os
import shutil

SOURCES = ['bottle', 'cable', 'capsule', 'carpet', 'hazelnut', 'leather', 'metal_nut', 'pill', 'tile', 'toothbrush', 'transistor', 'wood']
IMAGE_EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')


def place(src, dst, link):
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
        return 'kept'
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if link:
        try:
            os.link(src, dst)
            return 'linked'
        except OSError:
            pass
    shutil.copy2(src, dst)
    return 'copied'


def place_all(src_dir, dst_dir, link, images_only=False):
    """every file of src_dir -> dst_dir; -> number of files"""
    n = 0
    for f in sorted(os.listdir(src_dir)):
        if images_only and not f.lower().endswith(IMAGE_EXT):
            continue
        place(os.path.join(src_dir, f), os.path.join(dst_dir, f), link)
        n += 1
    return n


def prepare_mvtec(root, out, link):
    train = os.path.join(out, 'Train', 'mvtec_anomaly_detection')
    test = os.path.join(out, 'Test', 'mvtec_anomaly_detection')
    for c in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        n_def = n_mask = 0
        if c in SOURCES:                                   # labelled defects of a source category
            for d in sorted(os.listdir(os.path.join(root, c, 'test'))):
                if d != 'good':
                    n_def += place_all(os.path.join(root, c, 'test', d), os.path.join(train, c, 'images'), link, images_only=True)
            for d in sorted(os.listdir(os.path.join(root, c, 'ground_truth'))):
                n_mask += place_all(os.path.join(root, c, 'ground_truth', d), os.path.join(train, c, 'ground_truth', d), link)
        n_good = 0
        for split in ('train', 'test'):
            n_good += place_all(os.path.join(root, c, split, 'good'), os.path.join(test, c, 'images'), link)
        print('%-12s %-26s defect images %3d, masks %3d | normal images %4d' % (
            c, 'source category' if c in SOURCES else 'target only', n_def, n_mask, n_good))


def prepare_visa(root, out, link):
    for o in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, 'Data'))):
        d, n = os.path.join(root, o), {}
        anno = os.path.join(d, 'image_anno.csv')
        n['anomaly'] = place_all(os.path.join(d, 'Data', 'Images', 'Anomaly'), os.path.join(out, 'Train', 'VisA', o, 'Data', 'Images', 'Anomaly'), link)
        n['masks'] = place_all(os.path.join(d, 'Data', 'Masks', 'Anomaly'), os.path.join(out, 'Train', 'VisA', o, 'Data', 'Masks', 'Anomaly'), link)
        if os.path.exists(anno):
            place(anno, os.path.join(out, 'Train', 'VisA', o, 'image_anno.csv'), link)
            place(anno, os.path.join(out, 'Test', 'VisA', o, 'image_anno.csv'), link)
        n['anomaly'] += place_all(os.path.join(d, 'Data', 'Images', 'Anomaly'), os.path.join(out, 'Test', 'VisA', o, 'Data', 'Images', 'Anomaly'), link)
        n['normal'] = place_all(os.path.join(d, 'Data', 'Images', 'Normal'), os.path.join(out, 'Test', 'VisA', o, 'Data', 'Images', 'Normal'), link)
        n['masks'] += place_all(os.path.join(d, 'Data', 'Masks', 'Anomaly'), os.path.join(out, 'Test', 'VisA', o, 'Data', 'Masks', 'Anomaly'), link)
        print('%-11s anomaly images %3d, masks %3d (train and test) | normal images %4d' % (o, n['anomaly'], n['masks'], n['normal']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Arrange the official MVTec-AD or VisA release into the folder layout of this repository.')
    ap.add_argument('dataset', choices=['mvtec', 'visa'])
    ap.add_argument('source', help='the official release: mvtec_anomaly_detection/ or the VisA folder with <object>/Data/...')
    ap.add_argument('--out', default='dataset', help='root of the arranged copy (default: dataset)')
    ap.add_argument('--link', action='store_true', help='hard links instead of copies (same drive)')
    a = ap.parse_args()
    if not os.path.isdir(a.source):
        raise SystemExit('not a folder: ' + a.source)
    (prepare_mvtec if a.dataset == 'mvtec' else prepare_visa)(a.source, a.out, a.link)
    print('done ->', os.path.abspath(a.out))
