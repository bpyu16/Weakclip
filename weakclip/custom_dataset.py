from mmseg.datasets.builder import DATASETS
from mmseg.datasets.custom import CustomDataset


@DATASETS.register_module()
class Custom15Dataset(CustomDataset):
    """Custom dataset with 15 foreground classes + 1 background.

    Replace the class names below with your dataset's exact labels.
    """

    CLASSES = (
        'background',
        'person',
        'cable',
        'tube',
        'indicator',
        'electrical equipment',
        'electronic equipment',
        'mining equipment',
        'rail area',
        'support equipment',
        'door',
        'tools and materials',
        'rescue equipment',
        'container',
        'metal fixture',
        'anchoring equipment',
    )

    # 16 distinct colors (RGB) for visualization
    PALETTE = [
        [0, 0, 0],
        [128, 0, 0],
        [0, 128, 0],
        [128, 128, 0],
        [0, 0, 128],
        [128, 0, 128],
        [0, 128, 128],
        [128, 128, 128],
        [64, 0, 0],
        [192, 0, 0],
        [64, 128, 0],
        [192, 128, 0],
        [64, 0, 128],
        [192, 0, 128],
        [64, 128, 128],
        [192, 128, 128],
    ]

    def __init__(self, **kwargs):
        super(Custom15Dataset, self).__init__(
            img_suffix='.jpg',
            seg_map_suffix='.png',
            reduce_zero_label=False,
            **kwargs)
