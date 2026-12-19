# MineBAR: box-supervised semantic segmentation in underground mines

This branch contains the MUSeg experiments with box-prompted SAM masks,
WeakCLIP training, and measured-depth RGB-D DenseCRF refinement. It does
not distribute images, annotations, predictions, logs, or model weights.

## Setup

Clone this branch only, then run the commands below from the repository root:

    git clone --single-branch --branch minebar-v49 https://github.com/bpyu16/Weakclip.git minebar
    cd minebar
    export PYTHONPATH="$PWD/tools:$PWD"

Use separate environments for mask generation and segmentation. These are the
versions used for the experiments, not a lockfile for all platforms.

* **SAM:** Python 3.10, PyTorch 2.5.1 and torchvision 0.20.1 (CUDA 12.1).
  Install the matching PyTorch build, then run
  `python -m pip install -r requirements-sam.txt`. The generator loads
  `facebook/sam-vit-huge` from Hugging Face.
* **WeakCLIP:** Python 3.7, PyTorch 1.8.1 and torchvision 0.9.1 (CUDA 11.1).
  Install the matching PyTorch build and mmcv-full 1.3.17 first, then run
  `python -m pip install -r requirements.txt`. Install
  [pydensecrf](https://github.com/lucasb-eyer/pydensecrf) in this environment
  with its compiled extension. Place OpenAI CLIP ViT-B/16 at
  `pretrained/ViT-B-16.pt`. Training and model inference require CUDA.

## Data and supervision

Use the full [MUSeg](https://doi.org/10.6084/m9.figshare.28749098) split.
Each split file lists image IDs without extensions, one per line.

    data/Mine/
      JPEGImages/<id>.jpg
      SegmentationClass/<id>.png
      Depth/<id>.png
      ImageSets/Segmentation/train.txt   (1595 images)
      ImageSets/Segmentation/val.txt     (1576 images)

Labels are indexed PNGs: 0 for background, 1 through 15 for foreground and
255 for ignore. Depth is a single-channel measured map registered to RGB.
It is used for refinement, not as input to the segmentation network.

In the SAM environment, derive class-labelled boxes from connected components
of the training annotations to simulate box supervision. SAM receives RGB and
boxes. All training variants use the same box-clipped pseudo masks.

    python tools/generate_gt_region_boxes.py --root data/Mine --out data/Mine/GTRegionBoxes_train_v1
    python tools/generate_sam_gt_region_boxes.py --phase generate

Outputs are under `work_dirs/sam_gt_region_boxes_train_v1/`. Optionally compare
raw and clipped pseudo masks against training annotations using
`python tools/generate_sam_gt_region_boxes.py --phase evaluate`. Validation
inference takes no box prompts.

## Training and ablations

Switch to the WeakCLIP environment and set PYTHONPATH as above. Example:

    cfg=configs/multiscale_cb0999.py
    python tools/run_experiment.py "$cfg" --dry-run
    python tools/run_experiment.py "$cfg"

The launcher runs one GPU and continues the optimizer across 20k, 25k and
30k iteration milestones. It expects a fresh output directory for each run.
The dry run loads the configuration without training.

| Config stem | Loss | Sampling |
| --- | --- | --- |
| baseline | Original | Ordinary |
| ordinary_cb090, ordinary_cb098, ordinary_cb099, ordinary_cb0999 | Class-balanced, beta 0.90, 0.98, 0.99, 0.999 respectively | Ordinary |
| original_fixed_scale | Original | Box-guided local views at a fixed requested scale of 2.25 |
| multiscale | Original | Box-guided multiscale |
| multiscale_cb099, multiscale_cb0999 | Class-balanced, beta 0.99, 0.999 respectively | Box-guided multiscale |

## Validation and diagnostics

For the example above, run the following after training:

    ckpt=$(ls work_dirs/minebar/multiscale_cb0999/best_mIoU_iter_*.pth)
    python tools/evaluate.py "$cfg" "$ckpt" outputs/joint --workers 2

The evaluator compares raw argmax, RGB DenseCRF and RGB-D DenseCRF using
the same network probabilities. The RGB-D branch uses valid depth nodes
and keeps RGB CRF labels elsewhere. Inspect `summary.json` for region
metrics and `boundary_summary.json` for boundary metrics. Test the boundary
counter independently with `python tools/boundaries.py`.

Example Seg-Grad-CAM for class 11 and a single-image latency benchmark:

    image=03-01-01-0226-240526102542-10-99
    python tools/seg_grad_cam.py "$cfg" "$ckpt" "$image" 11 outputs/tools-cam
    python tools/benchmark_latency.py outputs/joint outputs/timing --image "$image" --repeats 10

## Acknowledgments

Built on [WeakCLIP](https://doi.org/10.1007/s11263-024-02224-2),
[OpenAI CLIP](https://github.com/openai/CLIP), MMSegmentation, SAM and
pydensecrf. See LICENSE for the repository license. External code, dataset
and pretrained models are subject to their respective terms.
