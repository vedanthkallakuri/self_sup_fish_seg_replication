_base_ = './solov2_r50_fpn_1x_coco.py'

# load_from = 'solov2_fish/epoch_64.pth'
custom_imports = dict(
    imports=['mmdet.datasets.transforms.grayscale', 'mmdet.datasets.transforms.rgb_to_bgr', 'mmdet.datasets.transforms.resize_shorter_side', 'mmdet.datasets.transforms.debug'], 
    allow_failed_imports=False
)

# Dataset Type & Classes
dataset_type = 'CocoDataset'
classes = ('fish',)
data_root = 'datasets/Combined/'

# model settings
model = dict(
    mask_head=dict(
        stacked_convs=2,
        feat_channels=256,
        scale_ranges=((1, 56), (28, 112), (56, 224), (112, 448), (224, 896)),
        mask_feature_head=dict(out_channels=128)))

# dataset settings
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='RGB_TO_BGR'),
    dict(type='Grayscale', prob=0.1),
    # dict(type='RandomFlip', prob=0.5),
    dict(
      type='RandomChoiceResize',
      scales=[(1333, 640), (1333,672), (1333, 704), (1333, 736), (1333, 768), (1333, 800)],
      keep_ratio=True
    ),
    dict(type="ResizeShorterSide", shorter_side=256),
    dict(type='RandomCrop', crop_size=(256, 256), allow_negative_crop=False),
    dict(type='PackDetInputs'),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
    dict(type='RGB_TO_BGR'),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]


# ----------------------------------------------------------------------------
# DataLoaders with explicit data_root
# ----------------------------------------------------------------------------
train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=dict(classes=classes),
        # ann_file='train/annotations_mva_train.json',
        # data_prefix=dict(img='train/images/'),
        ann_file='train/annotations_png.json',
        data_prefix=dict(img='train/all_images/'),
        filter_cfg=dict(filter_empty_gt=True),
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        metainfo=dict(classes=classes),
        ann_file='test/annotations_deepfish.json',
        data_prefix=dict(img='test/images/deepfish/'),
        test_mode=True,
        pipeline=test_pipeline,
    ),
)

test_dataloader = val_dataloader

# ----------------------------------------------------------------------------
# Evaluators pointing to correct data_root
# ----------------------------------------------------------------------------
val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'test/annotations_deepfish.json',
    metric='segm'
)
test_evaluator = val_evaluator

# ----------------------------------------------------------------------------
# Training Schedule & Runtime
# ----------------------------------------------------------------------------
max_epochs = 300
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=1,
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1/3, by_epoch=False, begin=0, end=500),
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True, milestones=[27, 33], gamma=0.1),
]

work_dir = 'solov2_fish'
