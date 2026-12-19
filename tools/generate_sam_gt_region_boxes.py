"""SAM with GT-derived class boxes; dense labels are used only in evaluation."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/Mine'
BOXES = DATA / 'GTRegionBoxes_train_v1'
OUT = ROOT / 'work_dirs/sam_gt_region_boxes_train_v1'
CLASSES = ['background', 'person', 'cable', 'tube', 'indicator', 'electrical equipment',
           'electronic equipment', 'mining equipment', 'rail area', 'support equipment',
           'door', 'tools and materials', 'rescue equipment', 'container', 'metal fixture',
           'anchoring equipment']
VARIANTS = ['box_only', 'box_clipped']


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def palette():
    result = np.zeros((256, 3), np.uint8)
    for c in range(256):
        value = c
        for bit in range(8):
            for channel in range(3):
                result[c, channel] |= ((value >> channel) & 1) << (7 - bit)
            value >>= 3
    result[255] = [220, 220, 220]
    return result


def prepare_prompts():
    ids = (DATA / 'ImageSets/Segmentation/train.txt').read_text().split()
    assert len(ids) == len(set(ids)) == 1595
    val = set((DATA / 'ImageSets/Segmentation/val.txt').read_text().split())
    assert not set(ids) & val
    prompts = []
    for image_id in ids:
        source = json.loads((BOXES / 'per_image' / f'{image_id}.json').read_text())
        boxes = []
        for b in source['boxes']:
            x1, y1, x2, y2 = b['xyxy']
            assert 0 <= x1 < x2 <= source['width'] and 0 <= y1 < y2 <= source['height']
            assert 1 <= b['category_id'] <= 15
            boxes.append({'class_id': int(b['category_id']), 'box': [x1, y1, x2, y2]})
        prompts.append({'id': image_id, 'image': source['image'], 'width': source['width'],
                        'height': source['height'], 'boxes': boxes})
    path = OUT / 'box_prompts.json'
    if path.exists():
        assert json.loads(path.read_text()) == prompts, 'Prompt inputs changed'
    else:
        atomic(path, prompts)
    return path


@torch.inference_mode()
def generate():
    from transformers import SamModel, SamProcessor
    torch.set_num_threads(4)
    for folder in VARIANTS + [v + '_color' for v in VARIANTS] + ['metadata']:
        (OUT / folder).mkdir(exist_ok=True)
    prompt_path = prepare_prompts()
    prompts = json.loads(prompt_path.read_text())
    config = {'annotation': 'GT-derived semantic connected-component class boxes, not instance boxes',
              'sam_model': 'facebook/sam-vit-huge', 'precision': 'float16', 'input': 'original RGB',
              'prompt': 'boxes only, no points, no DINO, no CAM', 'images': len(prompts),
              'boxes': sum(len(p['boxes']) for p in prompts),
              'prompt_sha256': hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
              'box_coordinates': 'Continuous xyxy, exclusive upper bounds from GT region export',
              'selection': 'Highest SAM predicted IoU among 3 masks for each box',
              'merge': 'Highest raw SAM predicted IoU per pixel; ties keep earlier prompt',
              'uncovered_label': 0, 'ignore_label': 'none in this baseline',
              'gt_policy': 'No dense GT, component area or fill ratio is used during generation',
              'variants': {'box_only': 'Unclipped SAM masks, matching ordinary SAM output policy',
                           'box_clipped': 'Each candidate restricted to its own annotated box before merge'}}
    manifest = OUT / 'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text()) == config
    else:
        atomic(manifest, config)
    processor = SamProcessor.from_pretrained(config['sam_model'], local_files_only=False)
    sam = SamModel.from_pretrained(config['sam_model'], torch_dtype=torch.float16,
                                   local_files_only=False).cuda().eval()
    colors = palette()
    started, processed_boxes = time.time(), 0
    for index, prompt in enumerate(prompts, 1):
        name = prompt['id']
        paths = [OUT / v / f'{name}.png' for v in VARIANTS]
        meta_path = OUT / 'metadata' / f'{name}.json'
        if all(p.exists() for p in paths) and meta_path.exists():
            processed_boxes += len(prompt['boxes'])
            continue
        image = Image.open(prompt['image']).convert('RGB')
        w, h = image.size
        assert (w, h) == (prompt['width'], prompt['height'])
        predictions = [np.zeros((h, w), np.uint8) for _ in VARIANTS]
        confidence = [np.full((h, w), -np.inf, np.float32) for _ in VARIANTS]
        inputs = processor(image, return_tensors='pt').to('cuda')
        embedding = sam.get_image_embeddings(inputs['pixel_values'].half())
        details = []
        for start in range(0, len(prompt['boxes']), 8):
            chunk = prompt['boxes'][start:start + 8]
            inputs = processor(image, input_boxes=[[b['box'] for b in chunk]],
                               return_tensors='pt').to('cuda')
            output = sam(image_embeddings=embedding, input_boxes=inputs['input_boxes'].half())
            quality = output.iou_scores[0].float()
            best = quality.argmax(-1)
            selected = output.pred_masks[0, torch.arange(len(chunk), device='cuda'), best]
            masks = processor.image_processor.post_process_masks(
                selected.unsqueeze(0).unsqueeze(2).float().cpu(), inputs['original_sizes'].cpu(),
                inputs['reshaped_input_sizes'].cpu())[0][:, 0].numpy().astype(bool)
            for i, b in enumerate(chunk):
                score = float(quality[i, best[i]])
                assert np.isfinite(score)
                mask = masks[i]
                x1, y1, x2, y2 = map(int, b['box'])
                clipped = np.zeros_like(mask)
                clipped[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
                for j, candidate in enumerate([mask, clipped]):
                    update = candidate & (score > confidence[j])
                    predictions[j][update] = b['class_id']
                    confidence[j][update] = score
                details.append({'class_id': b['class_id'], 'box': b['box'],
                    'selected_candidate': int(best[i]), 'sam_predicted_iou': score,
                    'candidate_iou_scores': quality[i].cpu().tolist(),
                    'sam_mask_pixels': int(mask.sum()), 'box_clipped_pixels': int(clipped.sum())})
            del output, masks, selected
        del embedding
        for variant, path, prediction in zip(VARIANTS, paths, predictions):
            temp = path.with_suffix('.tmp.png')
            Image.fromarray(prediction).save(temp)
            temp.replace(path)
            Image.fromarray(colors[prediction]).save(OUT / (variant + '_color') / f'{name}.png')
        atomic(meta_path, {'id': name, 'boxes': details})
        processed_boxes += len(prompt['boxes'])
        if index % 10 == 0 or index == len(prompts):
            atomic(OUT / 'generation_status.json', {'status': 'complete' if index == len(prompts) else 'running',
                'processed': index, 'total': len(prompts), 'processed_boxes': processed_boxes,
                'elapsed_seconds_this_run': time.time() - started})
            print(f'GENERATE {index}/{len(prompts)} boxes={processed_boxes} elapsed={time.time()-started:.1f}s', flush=True)


def summarize(matrix):
    tp = np.diag(matrix).astype(float)
    gt, pred = matrix.sum(1), matrix.sum(0)
    def divide(a, b):
        return float(a / b * 100) if b else None
    classes = {name: {'IoU': divide(tp[c], gt[c] + pred[c] - tp[c]),
                      'Precision': divide(tp[c], pred[c]), 'Recall': divide(tp[c], gt[c])}
               for c, name in enumerate(CLASSES)}
    return {'mIoU': float(np.mean([v['IoU'] for v in classes.values() if v['IoU'] is not None])),
            'classes': classes, 'confusion': matrix.tolist()}


def evaluate():
    prompts = json.loads((OUT / 'box_prompts.json').read_text())
    matrices = {v: np.zeros((16, 16), np.int64) for v in VARIANTS}
    for prompt in prompts:
        filename = prompt['id'] + '.png'
        gt = np.asarray(Image.open(DATA / 'SegmentationClass' / filename))
        valid = gt < 16
        for variant in VARIANTS:
            pred = np.asarray(Image.open(OUT / variant / filename))
            assert pred.shape == gt.shape
            matrices[variant] += np.bincount(
                gt[valid].astype(np.int64) * 16 + pred[valid], minlength=256
            ).reshape(16, 16)
    result = {v: summarize(m) for v, m in matrices.items()}
    atomic(OUT / 'evaluation.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['generate', 'evaluate'], required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {'generate': generate, 'evaluate': evaluate}[args.phase]()
