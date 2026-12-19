"""Measure the three manuscript inference pipelines on MUSeg validation images."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image

from evaluate import DATA, ROOT, save
from weakclip_densecrf_postprocess import refine_probabilities
from weakclip_rgbd_crf import refine_rgbd

METHODS = ('raw', 'rgb_crf', 'rgbd_crf')


def read_image(path, rgb=False):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB') if rgb else image)


def cpu_model():
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if line.startswith('model name'):
            return line.split(':', 1)[1].strip()
    raise RuntimeError('CPU model unavailable')


def verify_hash(path, expected):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise RuntimeError(f'Archived input changed: {path}')


@torch.no_grad()
def measure(model, batch, rgb, depth, params, sigma):
    metas = batch['img_metas'][0].data[0]
    torch.cuda.synchronize()
    start = perf_counter()
    p = model.inference(batch['img'][0].cuda(), metas, rescale=True)[0].cpu().numpy()
    p = p.astype(np.float32, copy=False)
    forward = perf_counter() - start

    start = perf_counter()
    raw = p.argmax(0).astype(np.uint8)
    argmax = perf_counter() - start

    start = perf_counter()
    rgb_mask = refine_probabilities(rgb, p, **params).argmax(0).astype(np.uint8)
    rgb_crf = perf_counter() - start

    start = perf_counter()
    rgbd_mask, _ = refine_rgbd(rgb, p, depth, rgb_mask, sigma=sigma, **params)
    depth_extra = perf_counter() - start

    # The RGB-D path first computes RGB CRF for missing-depth pixels.
    return (raw, rgb_mask, rgbd_mask), (forward, argmax, rgb_crf, depth_extra)


def snapshot(out, rows, count, metadata):
    forward, argmax, rgb, extra = np.asarray(rows).T * 1000

    def stats(values):
        return dict(mean=float(values.mean()), sd=float(values.std()),
                    median=float(np.median(values)), p95=float(np.percentile(values, 95)))

    totals = (forward + argmax, forward + rgb, forward + rgb + extra)
    crf = (np.zeros_like(rgb), rgb, rgb + extra)
    results = {method: dict(total_ms=stats(total), crf_ms=stats(post))
               for method, total, post in zip(METHODS, totals, crf)}
    save(out / 'summary.json', dict(metadata, completed=len(rows), total=count,
         state='complete' if len(rows) == count else 'running',
         results=results, forward_ms=stats(forward), rgbd_extra_ms=stats(extra)))
    print(f'{len(rows)}/{count}: ' + ', '.join(
        f'{k} {v["total_ms"]["mean"]:.1f} ms/image' for k, v in results.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--image', help='Benchmark a single validation image by ID')
    parser.add_argument('--repeats', type=int, default=1)
    args = parser.parse_args()
    archive_dir = args.archive.resolve()
    if args.repeats < 1 or (not args.image and args.repeats != 1):
        parser.error('--repeats must be positive; multiple repeats require --image')
    sys.path.insert(0, str(ROOT))

    from mmcv import Config
    from mmcv.runner import load_state_dict
    from mmseg.datasets import build_dataloader, build_dataset
    from mmseg.models import build_segmentor
    import weakclip  # noqa: F401; registers models and datasets

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    archive = json.loads((archive_dir / 'provenance.json').read_text())
    for key in ('config', 'checkpoint'):
        verify_hash(archive[key], archive[key + '_sha256'])
    for script, digest in archive['scripts_sha256'].items():
        verify_hash(ROOT / 'tools' / script, digest)
    cfg = Config.fromfile(archive['config'])
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    names = [Path(image['filename']).stem for image in dataset.img_infos]
    assert names == archive['images'] and len(set(names)) == 1576
    if args.image:
        if args.image not in names:
            parser.error('--image must be part of the archived validation split')
        dataset.img_infos = [dataset.img_infos[names.index(args.image)]]
        names = [args.image]
    cfg.model.class_names = list(dataset.CLASSES)
    model = build_segmentor(cfg.model, test_cfg=cfg.get('test_cfg'))
    state = torch.load(archive['checkpoint'], map_location='cpu')['state_dict']
    for key in ('tse._attr_features', 'tse._attr_flag'):
        state.pop(key, None)
    load_state_dict(model, state, strict=True)
    del state
    model.cuda().eval()
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0, dist=False,
                              shuffle=False, persistent_workers=False)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    meta = dict(gpu=torch.cuda.get_device_name(), cpu=cpu_model(), torch=torch.__version__,
                checkpoint=archive['checkpoint'], checkpoint_sha256=archive['checkpoint_sha256'],
                params=archive['params'], sigma_d=archive['sigma_d'], batch_size=1,
                image=args.image, repeats=args.repeats, warmup_runs=3, cpu_threads=1,
                scope='Preprocessed input to native mask, includes device transfer and CRF feature construction; no disk I/O or metrics.')

    rows = []
    with (args.output / 'per_image.csv').open('x', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(('image', 'repeat', 'forward_s', 'argmax_s', 'rgb_crf_s', 'rgbd_extra_s'))
        count = len(names) * args.repeats
        for i, (name, batch) in enumerate(zip(names, loader)):
            rgb = read_image(DATA / 'JPEGImages' / (name + '.jpg'), rgb=True)
            depth = read_image(Path(archive['depth_dir']) / (name + '.png'))
            inputs = (model, batch, rgb, depth, archive['params'], archive['sigma_d'])
            if i == 0:
                meta['width_px'], meta['height_px'] = rgb.shape[1], rgb.shape[0]
                for _ in range(meta['warmup_runs']):
                    measure(*inputs)
            archived = [read_image(archive_dir / method / (name + '.png')) for method in METHODS]
            for repeat in range(1, args.repeats + 1):
                masks, timings = measure(*inputs)
                for method, mask, reference in zip(METHODS, masks, archived):
                    if not np.array_equal(mask, reference):
                        raise RuntimeError(f'Manuscript output mismatch: {method}, {name}')
                rows.append(timings)
                writer.writerow((name, repeat, *timings))
                output.flush()
                if len(rows) <= 3 or len(rows) % 20 == 0 or len(rows) == count:
                    snapshot(args.output, rows, count, meta)
    if len(rows) != count:
        raise RuntimeError('Incomplete validation pass')


if __name__ == '__main__':
    main()
