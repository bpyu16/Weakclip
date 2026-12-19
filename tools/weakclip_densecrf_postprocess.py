"""Optional CPU DenseCRF for CHW probabilities and original uint8 RGB."""
import numpy as np


def refine_probabilities(rgb, probs, iterations=10, gaussian_sxy=3,
                         gaussian_weight=3, bilateral_sxy=83,
                         bilateral_srgb=5, bilateral_weight=3):
    import pydensecrf.densecrf as dcrf

    # Cython's RGB memoryview requires a writable contiguous buffer; PIL-backed
    # np.asarray views can be contiguous but read-only.
    rgb = np.array(rgb, copy=True, order='C')
    probs = np.asarray(probs, dtype=np.float32)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected original HWC uint8 RGB')
    if probs.ndim != 3 or probs.shape[1:] != rgb.shape[:2]:
        raise ValueError('Expected CHW probabilities aligned to original RGB')
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError('Invalid probabilities')
    if iterations < 1 or np.any(probs.sum(axis=0) <= 0):
        raise ValueError('Invalid iteration count or empty distribution')
    probs = probs / probs.sum(axis=0, keepdims=True)
    c, h, w = probs.shape
    crf = dcrf.DenseCRF2D(w, h, c)
    unary = -np.log(np.clip(probs, 1e-8, 1))
    crf.setUnaryEnergy(np.ascontiguousarray(unary.reshape(c, -1)))
    if gaussian_weight:
        crf.addPairwiseGaussian(sxy=gaussian_sxy, compat=gaussian_weight)
    if bilateral_weight:
        crf.addPairwiseBilateral(sxy=bilateral_sxy, srgb=bilateral_srgb,
                                 rgbim=np.ascontiguousarray(rgb), compat=bilateral_weight)
    result = np.asarray(crf.inference(iterations), dtype=np.float32).reshape(c, h, w)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite CRF output')
    return result
