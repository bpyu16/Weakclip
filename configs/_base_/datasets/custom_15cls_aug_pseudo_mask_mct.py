_base_ = './custom_15cls_aug.py'
# dataset settings
data = dict(
    train=dict(
        ann_dir=['SegmentationClassAugPseudoMaskMCT', 'SegmentationClassAugPseudoMaskMCT'],
))
