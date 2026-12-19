from os.path import abspath
norm_cfg = dict(type='SyncBN', requires_grad=True)
model = dict(
    type='WeakCLIP',
    pretrained='pretrained/ViT-B-16.pt',
    context_length=5,
    text_head=False,
    if_dgcn=True,
    tse=dict(
        enabled=False,
        descriptor_json='attributes_text/descriptors_mining_15cls.json',
        attr_bank_path=
        'attributes_text/mining_15cls_cluster_64_embedding_bank.pth',
        num_fg_classes=15,
        bg_index=0,
        num_attr_clusters=64,
        topk_keep_ratio=0.9,
        fuse_weight=1.0),
    text_dim=512,
    score_concat_index=2,
    norm_eval=True,
    if_pyramid_queried_feature=True,
    if_decouple=True,
    backbone=dict(
        type='CLIPVisionTransformer',
        patch_size=16,
        width=768,
        output_dim=512,
        get_embeddings=True,
        drop_path_rate=0.1,
        layers=12,
        input_resolution=512,
        style='pytorch'),
    text_encoder=dict(
        type='CLIPTextContextEncoder',
        context_length=13,
        embed_dim=512,
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=12,
        style='pytorch'),
    context_decoder=dict(
        type='ContextDecoder',
        context_length=16,
        transformer_width=256,
        transformer_heads=4,
        transformer_layers=3,
        visual_dim=512,
        dropout=0.1,
        if_decouple=True,
        outdim=512,
        style='pytorch'),
    neck=dict(
        type='FPN',
        in_channels=[784, 784, 784, 784],
        out_channels=256,
        num_outs=4),
    decode_head=dict(
        type='FPNHeadDGCN',
        in_channels=[256, 256, 256, 256],
        in_index=[0, 1, 2, 3],
        feature_strides=[4, 8, 16, 32],
        channels=256,
        dropout_ratio=0.1,
        num_classes=16,
        norm_cfg=dict(type='SyncBN', requires_grad=True),
        align_corners=False,
        if_dgcn=True,
        feature_size=[64, 64],
        if_dgcn_lite=True,
        dgcn_method='none',
        seeding_loss_weight=1.0,
        boundary_loss_weight=1.0,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        seeding_class_weight=[
            0.1984228051751038, 2.475635741867336, 0.23577381840540332,
            0.3319515556940088, 0.3308623950047519, 1.0572455320313172,
            0.4491211783793007, 0.47674035195548914, 0.7879152355621574,
            1.1145395143119992, 1.6775146122643565, 1.1012313365045538,
            2.903301852364326, 2.1335424040718736, 0.24946131445253408,
            0.47674035195548914
        ],
        tversky_loss_weight=0.0,
        skeleton_recall_loss_weight=0.0,
        seeding_reduction='bg_fg_weighted'),
    identity_head=dict(
        type='IdentityHead',
        in_channels=1,
        channels=1,
        num_classes=1,
        dropout_ratio=0.1,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            loss_weight=0.4,
            class_weight=[
                0.1984228051751038, 2.475635741867336, 0.23577381840540332,
                0.3319515556940088, 0.3308623950047519, 1.0572455320313172,
                0.4491211783793007, 0.47674035195548914, 0.7879152355621574,
                1.1145395143119992, 1.6775146122643565, 1.1012313365045538,
                2.903301852364326, 2.1335424040718736, 0.24946131445253408,
                0.47674035195548914
            ])),
    train_cfg=dict(),
    test_cfg=dict(mode='slide', crop_size=(512, 512), stride=(341, 341)))
dataset_type = 'Custom15Dataset'
data_root = 'data/Mine'
img_norm_cfg = dict(
    mean=[60.34816, 59.127566, 71.514825],
    std=[53.194867, 56.770474, 57.64889],
    to_rgb=True)
crop_size = (512, 512)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(
        type='BoxGuidedRandomScaleCrop',
        prompt_file=
        abspath('work_dirs/sam_gt_region_boxes_train_v1/box_prompts.json'),
        ordinary_pipeline=[
            dict(type='Resize', img_scale=(2048, 512), ratio_range=(0.5, 2.0)),
            dict(type='RandomCrop', crop_size=(512, 512), cat_max_ratio=0.75)
        ],
        local_probability=0.5,
        scales=(1, 1.5, 2, 3, 4),
        contexts=(1, 1.5),
        output_size=512,
        supervision_size=64,
        pad_bgr=(71, 59, 60)),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(
        type='Normalize',
        mean=[60.34816, 59.127566, 71.514825],
        std=[53.194867, 56.770474, 57.64889],
        to_rgb=True),
    dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
    dict(type='DefaultFormatBundle'),
    dict(
        type='Collect',
        keys=['img', 'gt_semantic_seg'],
        meta_keys=('filename', 'ori_filename', 'ori_shape', 'img_shape',
                   'pad_shape', 'scale_factor', 'flip', 'flip_direction',
                   'img_norm_cfg', 'box_crop_debug'))
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(2048, 512),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(
                type='Normalize',
                mean=[60.34816, 59.127566, 71.514825],
                std=[53.194867, 56.770474, 57.64889],
                to_rgb=True),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'])
        ])
]
data = dict(
    samples_per_gpu=5,
    workers_per_gpu=5,
    train=dict(
        type='Custom15Dataset',
        data_root='data/Mine',
        img_dir='JPEGImages',
        ann_dir=
        abspath('work_dirs/sam_gt_region_boxes_train_v1/box_clipped'),
        split='ImageSets/Segmentation/train.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotations'),
            dict(
                type='BoxGuidedRandomScaleCrop',
                prompt_file=
                abspath('work_dirs/sam_gt_region_boxes_train_v1/box_prompts.json'),
                ordinary_pipeline=[
                    dict(
                        type='Resize',
                        img_scale=(2048, 512),
                        ratio_range=(0.5, 2.0)),
                    dict(
                        type='RandomCrop',
                        crop_size=(512, 512),
                        cat_max_ratio=0.75)
                ],
                local_probability=0.5,
                scales=(1, 1.5, 2, 3, 4),
                contexts=(1, 1.5),
                output_size=512,
                supervision_size=64,
                pad_bgr=(71, 59, 60)),
            dict(type='RandomFlip', prob=0.5),
            dict(type='PhotoMetricDistortion'),
            dict(
                type='Normalize',
                mean=[60.34816, 59.127566, 71.514825],
                std=[53.194867, 56.770474, 57.64889],
                to_rgb=True),
            dict(type='Pad', size=(512, 512), pad_val=0, seg_pad_val=255),
            dict(type='DefaultFormatBundle'),
            dict(
                type='Collect',
                keys=['img', 'gt_semantic_seg'],
                meta_keys=('filename', 'ori_filename', 'ori_shape',
                           'img_shape', 'pad_shape', 'scale_factor', 'flip',
                           'flip_direction', 'img_norm_cfg', 'box_crop_debug'))
        ]),
    val=dict(
        type='Custom15Dataset',
        data_root='data/Mine',
        img_dir='JPEGImages',
        ann_dir='SegmentationClass',
        split='ImageSets/Segmentation/val.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(2048, 512),
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[60.34816, 59.127566, 71.514825],
                        std=[53.194867, 56.770474, 57.64889],
                        to_rgb=True),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ]),
    test=dict(
        type='Custom15Dataset',
        data_root='data/Mine',
        img_dir='JPEGImages',
        ann_dir='SegmentationClass',
        split='ImageSets/Segmentation/val.txt',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(2048, 512),
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[60.34816, 59.127566, 71.514825],
                        std=[53.194867, 56.770474, 57.64889],
                        to_rgb=True),
                    dict(type='ImageToTensor', keys=['img']),
                    dict(type='Collect', keys=['img'])
                ])
        ]))
log_config = dict(
    interval=50, hooks=[dict(type='TextLoggerHook', by_epoch=False)])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]
cudnn_benchmark = True
find_unused_parameters = True
optimizer = dict(
    type='AdamW',
    lr=0.0001,
    weight_decay=3e-05,
    paramwise_cfg=dict(
        custom_keys=dict(
            backbone=dict(lr_mult=0.0), text_encoder=dict(lr_mult=0.0))))
optimizer_config = dict()
lr_config = dict(
    policy='CosineAnnealing',
    min_lr=1e-06,
    by_epoch=False,
    warmup='linear',
    warmup_iters=1500,
    warmup_ratio=1e-06)
runner = dict(type='IterBasedRunner', max_iters=20000)
checkpoint_config = dict(
    by_epoch=False, interval=500, max_keep_ckpts=1, save_last=True)
evaluation = dict(
    interval=500,
    metric='mIoU',
    pre_eval=True,
    save_best='mIoU',
    rule='greater')
work_dir = 'work_dirs/minebar/multiscale_cb0999'
seed = 504
custom_imports = dict(
    imports=['box_guided_scale_crop', 'best_weights_only_hook'],
    allow_failed_imports=False)
custom_hooks = [
    dict(type='BoxCropStatsHook', interval=50, priority='LOW'),
    dict(type='BestWeightsOnlyHook', priority='HIGH')
]
gpu_ids = range(0, 1)

del abspath
