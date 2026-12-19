import os.path as osp

import mmcv
import numpy as np
from mmcv.parallel import DataContainer as DC
from mmseg.datasets.builder import PIPELINES
from mmseg.datasets.pipelines.formatting import to_tensor


@PIPELINES.register_module()
class LoadMineDepth(object):
    """Load aligned Mine uint16 depth and keep it synchronized as seg fields."""

    def __init__(self,
                 depth_root='data/Mine/Depth',
                 depth_min=477.0,
                 depth_max=5931.0,
                 imdecode_backend='pillow'):
        if depth_max <= depth_min:
            raise ValueError('depth_max must be larger than depth_min.')
        self.depth_root = depth_root
        self.depth_min = float(depth_min)
        self.depth_max = float(depth_max)
        self.imdecode_backend = imdecode_backend

    def __call__(self, results):
        stem = osp.splitext(results['img_info']['filename'])[0]
        depth_path = osp.join(self.depth_root, stem + '.png')
        if not osp.exists(depth_path):
            raise FileNotFoundError('Depth map is missing: {}'.format(depth_path))

        raw_depth = mmcv.imread(
            depth_path, flag='unchanged', backend=self.imdecode_backend)
        if raw_depth.ndim == 3:
            raw_depth = raw_depth[..., 0]
        if raw_depth.shape[:2] != results['img'].shape[:2]:
            raise ValueError(
                'RGB/depth size mismatch for {}: {} vs {}'.format(
                    results['img_info']['filename'], results['img'].shape[:2],
                    raw_depth.shape[:2]))

        valid = raw_depth > 0
        depth = (raw_depth.astype(np.float32) - self.depth_min) / \
            (self.depth_max - self.depth_min)
        depth = np.clip(depth, 0.0, 1.0)
        depth[~valid] = 0.0

        results['depth'] = depth.astype(np.float32)
        results['depth_valid'] = valid.astype(np.float32)
        # Standard mmseg Resize/RandomCrop/RandomFlip operate on seg_fields,
        # which keeps these two geometric maps pixel aligned with RGB.
        results['seg_fields'].extend(['depth', 'depth_valid'])
        return results


@PIPELINES.register_module()
class DepthFormatBundle(object):
    """Format depth maps after standard image/segmentation transforms."""

    def __init__(self, keys=('depth', 'depth_valid')):
        self.keys = keys

    def __call__(self, results):
        depth = results['depth'].astype(np.float32, copy=False)
        valid = results['depth_valid'].astype(np.float32, copy=False)
        # Standard Pad uses seg_pad_val=255. Convert padded locations back to
        # invalid depth before batching; real normalized depths are in [0, 1].
        padded = valid > 1.0
        if padded.any():
            depth = depth.copy()
            valid = valid.copy()
            depth[padded] = 0.0
            valid[padded] = 0.0
        results['depth'] = DC(to_tensor(np.ascontiguousarray(depth[None, ...])),
                              stack=True)
        results['depth_valid'] = DC(
            to_tensor(np.ascontiguousarray(valid[None, ...])), stack=True)
        return results
