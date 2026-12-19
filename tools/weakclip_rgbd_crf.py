"""RGB-D CRF on the valid-depth subgraph; missing depth uses RGB predictions."""
import numpy as np


def refine_rgbd(rgb, probabilities, depth, rgb_prediction, sigma=0.1, **params):
    import pydensecrf.densecrf as dcrf
    rgb = np.asarray(rgb)
    probs = np.asarray(probabilities, dtype=np.float32)
    depth = np.asarray(depth)
    if depth.ndim != 2 or depth.shape != rgb.shape[:2]:
        raise ValueError('Depth must be a scalar image at native RGB resolution')
    if probs.ndim != 3 or probs.shape[1:] != depth.shape:
        raise ValueError('Unaligned probabilities')
    if np.shape(rgb_prediction) != depth.shape or sigma <= 0:
        raise ValueError('Invalid fallback map or depth bandwidth')
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs.sum(0) <= 0).any():
        raise ValueError('Invalid probabilities')
    valid = np.isfinite(depth) & (depth > 0)
    values = depth[valid].astype(np.float32)
    info = {'valid_pixels': int(valid.sum()), 'pixels': int(depth.size),
            'hole_fraction': float(1-valid.mean()), 'depth_sigma': sigma}
    output = np.array(rgb_prediction, dtype=np.uint8, copy=True)
    if not values.size:
        info['fallback_reason'] = 'all_depth_missing'
        return output, info
    low, high = np.percentile(values, [1, 99])
    info.update(depth_p01=float(low), depth_p99=float(high))
    if high <= low:
        info['fallback_reason'] = 'constant_depth'
        return output, info
    y, x = np.nonzero(valid)
    xy = np.stack([x, y]).astype(np.float32)
    normalized = np.clip((values-low)/(high-low), 0, 1)
    features = np.concatenate([xy/params['bilateral_sxy'],
        rgb[valid].T.astype(np.float32)/params['bilateral_srgb'],
        normalized[None]/sigma], axis=0)
    p = probs[:, valid]
    p = p/p.sum(0, keepdims=True)
    crf = dcrf.DenseCRF(len(values), probs.shape[0])
    crf.setUnaryEnergy(np.array(-np.log(np.clip(p, 1e-8, 1)), dtype=np.float32, order='C'))
    # Coordinates remain native-image coordinates despite dropping missing-depth nodes.
    for feature, weight in [(xy/params['gaussian_sxy'], params['gaussian_weight']),
                            (features, params['bilateral_weight'])]:
        if weight:
            crf.addPairwiseEnergy(np.array(feature, dtype=np.float32, order='C'),
                compat=weight, kernel=dcrf.DIAG_KERNEL, normalization=dcrf.NORMALIZE_SYMMETRIC)
    q = np.asarray(crf.inference(params['iterations']), dtype=np.float32)
    if not np.isfinite(q).all():
        raise ValueError('Non-finite RGB-D CRF result')
    output[valid] = q.argmax(0).astype(np.uint8)
    return output, info
