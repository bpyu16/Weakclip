"""Fixed or multiscale box-prompted views supervised by SAM pseudo masks."""
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from mmcv.parallel import DataContainer
from mmcv.runner import HOOKS, Hook
from mmseg.datasets.builder import PIPELINES
from mmseg.datasets.pipelines import Compose


@PIPELINES.register_module()
class BoxGuidedRandomScaleCrop:
    def __init__(self, prompt_file, ordinary_pipeline, local_probability=.5,
                 scales=(1, 1.5, 2, 3, 4), contexts=(1, 1.5), output_size=512,
                 supervision_size=64, pad_bgr=(71, 59, 60), fixed_scale=None):
        self.prompt_file = str(prompt_file)
        records = json.loads(Path(prompt_file).read_text())
        self.prompts = {r['id']: r for r in records}
        if len(self.prompts) != len(records):
            raise ValueError('Duplicate box-prompt image IDs')
        self.ordinary = Compose(ordinary_pipeline)
        self.local_probability = local_probability
        self.scales, self.contexts = tuple(scales), tuple(contexts)
        self.fixed_scale = None if fixed_scale is None else float(fixed_scale)
        self.output_size, self.supervision_size = output_size, supervision_size
        self.pad_bgr = np.array(pad_bgr, dtype=np.uint8)
        if not 0 <= local_probability <= 1 or min(self.scales) <= 0 or min(self.contexts) < 1:
            raise ValueError('Invalid crop sampler configuration')
        if self.fixed_scale is not None and not min(self.scales) <= self.fixed_scale <= max(self.scales):
            raise ValueError('Fixed scale must be within the reference scale range')

    def __call__(self, results):
        if np.random.random() >= self.local_probability:
            return self._ordinary(results, 'ordinary')
        image, mask = results['img'], results['gt_semantic_seg']
        h, w = image.shape[:2]
        name = Path(results['filename']).stem
        record = self.prompts[name]
        if (record['width'], record['height']) != (w, h) or mask.shape != (h, w):
            raise ValueError('Box crop must precede geometric image/label transforms')
        if image.dtype != np.uint8 or image.shape[2] != 3:
            raise ValueError('Expected native BGR image')
        choices = {}
        for item in record['boxes']:
            c = int(item['class_id'])
            x1, y1, x2, y2 = map(int, item['box'])
            if c not in range(1, 16) or not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError('Invalid class box')
            # Exclude boxes whose class was removed by the SAM merge, not by GT.
            if np.any(mask[y1:y2, x1:x2] == c):
                choices.setdefault(c, []).append((x1, y1, x2, y2))
        if not choices:
            return self._ordinary(results, 'no_visible_sam_region')
        class_id = int(np.random.choice(sorted(choices)))
        boxes = choices[class_id]
        box = boxes[int(np.random.randint(len(boxes)))]
        x1, y1, x2, y2 = box
        yy, xx = np.nonzero(mask[y1:y2, x1:x2] == class_id)
        index = int(np.random.randint(len(xx)))
        center_x, center_y = float(x1 + xx[index]), float(y1 + yy[index])
        requested_scale = float(np.random.choice(self.scales))
        if self.fixed_scale is not None:
            # Consume the original draw so context and later augmentation still use the same RNG stream.
            requested_scale = self.fixed_scale
        context = float(np.random.choice(self.contexts))
        side = max(1, int(round(self.output_size * context / requested_scale)))
        bw, bh = x2 - x1, y2 - y1
        compact = max(bw, bh) <= 256 and max(bw, bh) / min(bw, bh) <= 3
        if compact:
            side = max(side, int(np.ceil(1.5 * max(bw, bh))))
            # Compact small regions stay entirely visible, with margins on every side.
            lo_x, hi_x = x2 + .25 * bw - side, x1 - .25 * bw
            lo_y, hi_y = y2 + .25 * bh - side, y1 - .25 * bh
            left = int(np.floor(np.clip(center_x - side / 2, lo_x, hi_x)))
            top = int(np.floor(np.clip(center_y - side / 2, lo_y, hi_y)))
        else:
            # Long structures are represented by local fragments, not distorted boxes.
            left, top = int(np.floor(center_x - side / 2)), int(np.floor(center_y - side / 2))
        right, bottom = left + side, top + side
        src_x1, src_y1, src_x2, src_y2 = max(0, left), max(0, top), min(w, right), min(h, bottom)
        dst_x1, dst_y1 = src_x1 - left, src_y1 - top
        crop_image = np.empty((side, side, 3), dtype=np.uint8)
        crop_image[:] = self.pad_bgr
        crop_image[dst_y1:dst_y1 + src_y2-src_y1, dst_x1:dst_x1 + src_x2-src_x1] = image[src_y1:src_y2, src_x1:src_x2]
        size = (self.output_size, self.output_size)
        results['img'] = cv2.resize(crop_image, size, interpolation=cv2.INTER_LINEAR)
        for field in results.get('seg_fields', ['gt_semantic_seg']):
            source = results[field]
            target = np.full((side, side), 255, dtype=source.dtype)
            target[dst_y1:dst_y1 + src_y2-src_y1, dst_x1:dst_x1 + src_x2-src_x1] = source[src_y1:src_y2, src_x1:src_x2]
            results[field] = cv2.resize(target, size, interpolation=cv2.INTER_NEAREST)
        scale = self.output_size / side
        results.update(img_shape=results['img'].shape, pad_shape=results['img'].shape,
                       scale_factor=np.array([scale] * 4, dtype=np.float32),
                       scale=(self.output_size, self.output_size), scale_idx=0, keep_ratio=True)
        target = results['gt_semantic_seg'] == class_id
        grid = cv2.resize(results['gt_semantic_seg'], (self.supervision_size, self.supervision_size), interpolation=cv2.INTER_NEAREST)
        results['box_crop_debug'] = {'branch': 'local', 'class_id': class_id,
            'requested_scale': requested_scale, 'context': context, 'actual_scale': scale,
            'source_window_xyxy': [left, top, right, bottom], 'source_box_xyxy': list(box),
            'compact_preserved': compact, 'target_pixels': int(target.sum()),
            'target_grid_pixels': int((grid == class_id).sum()),
            'valid_fraction': float((results['gt_semantic_seg'] != 255).mean())}
        return results

    def _ordinary(self, results, reason):
        results = self.ordinary(results)
        results['box_crop_debug'] = {'branch': 'ordinary', 'reason': reason}
        return results


def flatten_metadata(value):
    if isinstance(value, DataContainer):
        yield from flatten_metadata(value.data)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten_metadata(item)
    elif isinstance(value, dict):
        yield value


def flatten_masks(value):
    import torch
    if isinstance(value, DataContainer):
        yield from flatten_masks(value.data)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from flatten_masks(item)
    elif isinstance(value, torch.Tensor):
        if value.ndim == 4:
            yield from value
        elif value.ndim == 3:
            yield value
        else:
            raise ValueError('Unexpected training mask dimensions')


@HOOKS.register_module()
class BoxCropStatsHook(Hook):
    def __init__(self, interval=50):
        self.interval = interval
        self.counts = Counter()
        self.classes = Counter()
        self.scales = Counter()
        self.contexts = Counter()
        self.actual_scale_sum = 0.
        self.valid_sum = 0.

    def before_run(self, runner):
        # This mmcv runner keeps data_batch local, so observe the train_step input.
        self._original_train_step = runner.model.train_step
        self._last_metas = []

        def tracked_train_step(data_batch, *args, **kwargs):
            import torch.nn.functional as F
            self._last_metas = list(flatten_metadata(data_batch['img_metas']))
            masks = list(flatten_masks(data_batch['gt_semantic_seg']))
            assert len(masks) == len(self._last_metas)
            for meta, mask in zip(self._last_metas, masks):
                info = meta['box_crop_debug']
                if info['branch'] == 'local':
                    c = info['class_id']
                    grid = F.interpolate(mask.unsqueeze(0).float(), size=(64, 64), mode='nearest')
                    info['target_pixels'] = int((mask == c).sum())
                    info['target_grid_pixels'] = int((grid == c).sum())
            return self._original_train_step(data_batch, *args, **kwargs)

        runner.model.train_step = tracked_train_step

    def after_run(self, runner):
        runner.model.train_step = self._original_train_step

    def after_train_iter(self, runner):
        for meta in self._last_metas:
            info = meta['box_crop_debug']
            branch = info['branch']
            self.counts[branch] += 1
            if branch == 'local':
                self.classes[str(info['class_id'])] += 1
                self.scales[str(info['requested_scale'])] += 1
                self.contexts[str(info['context'])] += 1
                self.counts['grid_survived'] += int(info['target_grid_pixels'] > 0)
                self.counts['compact_preserved'] += int(info['compact_preserved'])
                self.actual_scale_sum += info['actual_scale']
                self.valid_sum += info['valid_fraction']
        if (runner.iter + 1) % self.interval == 0:
            total = self.counts['ordinary'] + self.counts['local']
            local = self.counts['local']
            record = {'iteration': runner.iter + 1, 'samples': total, 'counts': dict(self.counts),
                'local_fraction': local / max(total, 1), 'class_counts': dict(self.classes),
                'requested_scale_counts': dict(self.scales), 'context_counts': dict(self.contexts),
                'mean_actual_scale': self.actual_scale_sum / max(local, 1),
                'mean_local_valid_fraction': self.valid_sum / max(local, 1),
                'local_grid_survival_fraction': self.counts['grid_survived'] / max(local, 1)}
            path = Path(runner.work_dir) / 'crop_stats.json'
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(record, indent=2))
            tmp.replace(path)
            runner.logger.info('BoxCropStats local=%.3f grid_survival=%.3f',
                               record['local_fraction'], record['local_grid_survival_fraction'])
