"""Full-validation, streaming CRF comparison for fixed box-SAM checkpoints."""
import argparse
from functools import partial
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/Mine'
PARAMS = dict(iterations=10, gaussian_sxy=3, gaussian_weight=3,
              bilateral_sxy=40, bilateral_srgb=40, bilateral_weight=3)
VARIANTS = ['raw', 'rgb_crf', 'rgbd_crf']


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def worker(name, p, out):
    import cv2
    from weakclip_densecrf_postprocess import refine_probabilities
    from weakclip_rgbd_crf import refine_rgbd
    cv2.setNumThreads(1)
    out = Path(out)
    rgb = np.array(Image.open(DATA/'JPEGImages'/(name+'.jpg')).convert('RGB'))
    depth = np.asarray(Image.open(DATA/'Depth'/(name+'.png')))
    assert p.shape == (16, *rgb.shape[:2]) and np.isfinite(p).all()
    assert np.allclose(p.sum(0), 1, atol=1e-4)
    q = refine_probabilities(rgb, p, **PARAMS)
    raw = p.argmax(0).astype(np.uint8)
    rgb_map = q.argmax(0).astype(np.uint8)
    depth_map, info = refine_rgbd(rgb, p, depth, rgb_map, sigma=.025, **PARAMS)
    maps = [raw, rgb_map, depth_map]
    for kind, image in zip(VARIANTS, maps):
        Image.fromarray(image).save(out/kind/(name+'.png'))
    # Dense GT is used only after all predictions have been produced and saved.
    gt = np.asarray(Image.open(DATA/'SegmentationClass'/(name+'.png')))
    valid = gt < 16
    hist = [np.bincount(16*gt[valid].astype(np.int64)+image[valid],
                       minlength=256).reshape(16, 16).tolist() for image in maps]
    row = dict(id=name, hist=hist, depth_info=info)
    save(out/'per_image'/(name+'.json'), row)
    return row


def metrics(hist):
    h = np.asarray(hist, dtype=np.float64)
    tp = h.diagonal(); target = h.sum(1); predicted = h.sum(0)
    def ratio(a, b):
        return np.divide(a, b, out=np.zeros_like(a), where=b>0)
    iou = ratio(tp, target+predicted-tp)
    precision = ratio(tp, predicted); recall = ratio(tp, target)
    f1 = ratio(2*tp, target+predicted)
    present = target+predicted > 0
    return dict(mIoU=float(iou[present].mean()*100),
                aAcc=float(tp.sum()/h.sum()*100),
                macro_precision=float(precision[present].mean()*100),
                macro_recall=float(recall[present].mean()*100),
                macro_f1=float(f1[present].mean()*100),
                IoU=(iou*100).tolist(), precision=(precision*100).tolist(),
                recall=(recall*100).tolist(), f1=(f1*100).tolist())


def main(config, checkpoint, out, workers):
    os.chdir(ROOT); sys.path.insert(0, str(ROOT))
    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_state_dict
    from mmseg.datasets import build_dataset, build_dataloader
    from mmseg.models import build_segmentor
    import weakclip
    import cv2
    torch.set_num_threads(2); cv2.setNumThreads(1)
    for sub in ['per_image']+VARIANTS:
        (out/sub).mkdir(parents=True, exist_ok=True)
    cfg = Config.fromfile(str(config))
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    assert cfg.model.get('seg_label_mode', 'none') == 'none'
    assert cfg.model.get('seg_inference_mode', 'argmax') == 'argmax'
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    names = [Path(x['filename']).stem for x in dataset.img_infos]
    assert len(names) == len(set(names)) == 1576
    assert names == (DATA/'ImageSets/Segmentation/val.txt').read_text().split()
    train = (DATA/'ImageSets/Segmentation/train.txt').read_text().split()
    assert len(set(train)) == 1595 and not set(names).intersection(train)
    provenance = dict(checkpoint=str(checkpoint), config=str(config),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
        scripts_sha256={f: hashlib.sha256((ROOT/'tools'/f).read_bytes()).hexdigest()
                        for f in [Path(__file__).name, 'weakclip_densecrf_postprocess.py', 'weakclip_rgbd_crf.py',
                                  'boundaries.py']},
        params=PARAMS, sigma_d=.025, depth_dir=str(DATA/'Depth'),
        images=names, classes=list(dataset.CLASSES),
        unary='Negative log of original float32 softmax; no hard-label unaries',
        fallback='No class/YOLO fallback; missing/constant depth uses matched RGB CRF',
        inference='Original RGB, no GT labels/boxes, no delta, no new scale fusion')
    if (out/'provenance.json').exists():
        assert json.loads((out/'provenance.json').read_text()) == provenance
    else:
        save(out/'provenance.json', provenance)
    records = {n: json.loads((out/'per_image'/(n+'.json')).read_text())
               for n in names if (out/'per_image'/(n+'.json')).exists()}
    def snapshot():
        totals = np.zeros((3, 16, 16), dtype=np.int64)
        for row in records.values(): totals += np.asarray(row['hist'], np.int64)
        results = {k: metrics(h) for k, h in zip(VARIANTS, totals)} if records else {}
        complete = len(records) == len(names)
        save(out/'summary.json', dict(state='complete' if complete else 'running',
             completed=len(records), total=len(names), classes=list(dataset.CLASSES),
             results=results, updated_unix=time.time()))
        print('PROGRESS', out.name, len(records), '/', len(names),
              {k: round(v['mIoU'], 4) for k, v in results.items()}, flush=True)
    snapshot()
    if len(records) == len(names): return
    cfg.model.class_names = list(dataset.CLASSES)
    model = build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg'))
    state = torch.load(str(checkpoint), map_location='cpu')['state_dict']
    for key in ['tse._attr_features', 'tse._attr_flag']: state.pop(key, None)
    load_state_dict(model, state, strict=True); del state
    model = MMDataParallel(model.cuda(), device_ids=[0]).eval()
    dataset.img_infos = [x for x in dataset.img_infos if Path(x['filename']).stem not in records]
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0,
                             dist=False, shuffle=False, persistent_workers=False)
    pending = set()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        with torch.no_grad():
            for batch in loader:
                metas = batch['img_metas'][0].data[0]
                name = Path(metas[0]['ori_filename']).stem
                p = model.module.inference(batch['img'][0].cuda(), metas, rescale=True)[0].cpu().numpy().astype(np.float32)
                pending.add(pool.submit(worker, name, p, str(out)))
                if len(pending) >= workers + 1:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for job in done:
                        row = job.result(); records[row['id']] = row
                    snapshot()
        for job in pending:
            row = job.result(); records[row['id']] = row
        snapshot()


def count_boundaries(out, stages, name):
    from boundaries import image_counts
    with Image.open(DATA / "SegmentationClass" / (name + ".png")) as im:
        gt = np.asarray(im)
    masks = []
    for stage in stages:
        with Image.open(out / stage / (name + ".png")) as im:
            masks.append(np.asarray(im))
    return image_counts(gt, masks)


def boundaries(out, workers):
    import boundaries as boundary
    report = json.loads((out/'summary.json').read_text())
    assert report['state'] == 'complete' and report['completed'] == 1576
    boundary.self_test()
    names = (DATA/'ImageSets/Segmentation/val.txt').read_text().split()
    total = np.zeros((len(VARIANTS), 2, 16, 4), dtype=np.int64)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for i, count in enumerate(pool.map(partial(count_boundaries, out, VARIANTS), names, chunksize=4), 1):
            total += count
            if i % 100 == 0 or i == len(names):
                print('BOUNDARY', i, '/', len(names), flush=True)
    save(out/'boundary_summary.json', dict(state='complete', images=len(names), classes=report['classes'],
         results=boundary.summaries(total, VARIANTS), counts=total[:len(VARIANTS)].tolist()))
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    main(args.config.resolve(), args.checkpoint.resolve(), output, args.workers)
    boundaries(output, args.workers)
