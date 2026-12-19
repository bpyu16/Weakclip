import random

import numpy as np
from mmseg.datasets.builder import PIPELINES


@PIPELINES.register_module()
class PersonAwareRandomCrop(object):
    """Crop around person pixels when they exist, otherwise random crop.

    This transform is intended for the extra person-only training branch. It
    increases the chance that a 512x512 patch actually contains person pixels.
    """

    def __init__(self,
                 crop_size=(512, 512),
                 person_label=1,
                 ignore_index=255,
                 person_prob=0.9):
        self.crop_size = crop_size
        self.person_label = person_label
        self.ignore_index = ignore_index
        self.person_prob = person_prob

    def get_crop_bbox(self, img, seg):
        crop_h, crop_w = self.crop_size
        img_h, img_w = img.shape[:2]
        margin_h = max(img_h - crop_h, 0)
        margin_w = max(img_w - crop_w, 0)

        use_person = random.random() < self.person_prob
        ys, xs = np.where(seg == self.person_label) if use_person else ([], [])
        if len(ys) > 0:
            idx = random.randrange(len(ys))
            center_y, center_x = int(ys[idx]), int(xs[idx])
            offset_y = random.randint(-crop_h // 4, crop_h // 4)
            offset_x = random.randint(-crop_w // 4, crop_w // 4)
            y1 = center_y - crop_h // 2 + offset_y
            x1 = center_x - crop_w // 2 + offset_x
            y1 = min(max(y1, 0), margin_h)
            x1 = min(max(x1, 0), margin_w)
        else:
            y1 = random.randint(0, margin_h) if margin_h > 0 else 0
            x1 = random.randint(0, margin_w) if margin_w > 0 else 0

        y2 = y1 + crop_h
        x2 = x1 + crop_w
        return y1, y2, x1, x2

    def crop(self, img, crop_bbox):
        y1, y2, x1, x2 = crop_bbox
        return img[y1:y2, x1:x2, ...]

    def __call__(self, results):
        img = results['img']
        seg = results['gt_semantic_seg']
        crop_bbox = self.get_crop_bbox(img, seg)
        results['img'] = self.crop(img, crop_bbox)
        results['img_shape'] = results['img'].shape
        results['gt_semantic_seg'] = self.crop(seg, crop_bbox)
        for key in results.get('seg_fields', []):
            if key != 'gt_semantic_seg':
                results[key] = self.crop(results[key], crop_bbox)
        return results

    def __repr__(self):
        return (self.__class__.__name__ +
                f'(crop_size={self.crop_size}, person_label={self.person_label}, '
                f'person_prob={self.person_prob})')
