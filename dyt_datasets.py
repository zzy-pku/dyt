# Copyright (c) Meta Platforms, Inc. and affiliates.

# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import os
from torchvision import datasets, transforms

from timm.data.constants import \
    IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, IMAGENET_INCEPTION_MEAN, IMAGENET_INCEPTION_STD
from timm.data import create_transform

from datasets import load_dataset, load_from_disk
from torch.utils.data import Dataset
from PIL import Image
from io import BytesIO


def _default_hf_cache_dir():
    return os.environ.get("HF_DATASETS_CACHE", os.path.join("data", "hf_cache", "datasets"))


def _load_hf_local_dataset(data_dir, split=None, cache_dir=None):
    if not os.path.exists(data_dir):
        return load_dataset(data_dir, split=split, cache_dir=cache_dir or _default_hf_cache_dir())

    if split is None:
        return load_from_disk(data_dir)

    try:
        dataset_or_dict = load_from_disk(data_dir)
    except FileNotFoundError:
        dataset_or_dict = load_dataset("parquet", data_dir=data_dir, cache_dir=cache_dir or _default_hf_cache_dir())

    if hasattr(dataset_or_dict, "keys"):
        return dataset_or_dict[split]

    if split not in (None, "train", "all"):
        raise ValueError(f"Dataset at {data_dir} has no split '{split}'.")
    return dataset_or_dict


def _decode_image(img_obj):
    if isinstance(img_obj, dict):
        if img_obj.get("bytes") is not None:
            return Image.open(BytesIO(img_obj["bytes"])).convert("RGB")
        return Image.open(img_obj["path"]).convert("RGB")
    return img_obj.convert("RGB")


def _normalize_filter_values(values):
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    normalized = []
    for value in values:
        normalized.extend(part.strip() for part in str(value).split(",") if part.strip())
    return normalized or None


class HFParquetDataset(Dataset):
    def __init__(self, data_dir, split, transform=None):
        self.ds = load_dataset("parquet", data_dir=data_dir, cache_dir=_default_hf_cache_dir())[split]
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]
        img_obj = sample["image"]
        image = _decode_image(img_obj)

        target = int(sample["label"])

        if self.transform is not None:
            image = self.transform(image)

        return image, target


class HFDataset(Dataset):
    def __init__(self, data_dir, split=None, transform=None, image_key="image",
                 label_key="label", cache_dir=None, corruption_name=None,
                 corruption_level=None):
        self.ds = _load_hf_local_dataset(data_dir, split=split, cache_dir=cache_dir)
        corruption_names = _normalize_filter_values(corruption_name)
        if corruption_names is not None and "corruption_name" in self.ds.column_names:
            corruption_names = set(corruption_names)
            self.ds = self.ds.filter(lambda x: x in corruption_names, input_columns="corruption_name")
        corruption_levels = _normalize_filter_values(corruption_level)
        if corruption_levels is not None and "corruption_level" in self.ds.column_names:
            corruption_levels = {int(level) for level in corruption_levels}
            self.ds = self.ds.filter(lambda x: int(x) in corruption_levels, input_columns="corruption_level")
        self.transform = transform
        self.image_key = image_key
        self.label_key = label_key

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]
        image = _decode_image(sample[self.image_key])
        target = int(sample[self.label_key])
        if self.transform is not None:
            image = self.transform(image)
        return image, target


def build_dataset(is_train, args, split=None):
    transform = build_transform(is_train, args)

    print("Transform = ")
    if isinstance(transform, tuple):
        for trans in transform:
            print(" - - - - - - - - - - ")
            for t in trans.transforms:
                print(t)
    else:
        for t in transform.transforms:
            print(t)
    print("---------------------------")

    split = split or ("train" if is_train else "id")

    if args.data_set == 'CIFAR':
        dataset = datasets.CIFAR100(args.data_path, train=is_train, transform=transform, download=True)
        nb_classes = 100
    elif args.data_set == 'IMNET':
        print("reading from datapath", args.data_path)
        root = os.path.join(args.data_path, 'train' if is_train else 'val')
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = 1000
    elif args.data_set == "image_folder":
        root = args.data_path if is_train else args.eval_data_path
        dataset = datasets.ImageFolder(root, transform=transform)
        nb_classes = args.nb_classes
        assert len(dataset.class_to_idx) == nb_classes
    elif args.data_set == "hf_parquet":
        split = "train" if is_train else "validation"
        dataset = HFParquetDataset(
            data_dir=args.data_path,
            split=split,
            transform=transform
        )
        nb_classes = args.nb_classes
    elif args.data_set == "hf_cifar10_c":
        if split == "train":
            dataset = HFDataset(
                data_dir=args.data_path,
                split=args.train_split,
                transform=transform,
                image_key=args.train_image_key,
                label_key=args.label_key,
                cache_dir=args.hf_cache_dir,
            )
        elif split == "id":
            dataset = HFDataset(
                data_dir=args.id_data_path or args.data_path,
                split=args.id_split,
                transform=transform,
                image_key=args.id_image_key,
                label_key=args.label_key,
                cache_dir=args.hf_cache_dir,
            )
        elif split == "ood":
            dataset = HFDataset(
                data_dir=args.ood_data_path,
                split=args.ood_split,
                transform=transform,
                image_key=args.ood_image_key,
                label_key=args.label_key,
                cache_dir=args.hf_cache_dir,
                corruption_name=args.ood_corruption_name,
                corruption_level=args.ood_corruption_level,
            )
        else:
            raise ValueError(f"Unknown split for hf_cifar10_c: {split}")
        nb_classes = 10
    else:
        raise NotImplementedError()
    print("Number of the class = %d" % nb_classes)

    return dataset, nb_classes


def build_transform(is_train, args):
    resize_im = args.input_size > 32
    imagenet_default_mean_and_std = args.imagenet_default_mean_and_std
    mean = IMAGENET_INCEPTION_MEAN if not imagenet_default_mean_and_std else IMAGENET_DEFAULT_MEAN
    std = IMAGENET_INCEPTION_STD if not imagenet_default_mean_and_std else IMAGENET_DEFAULT_STD

    if is_train:
        # this should always dispatch to transforms_imagenet_train
        transform = create_transform(
            input_size=args.input_size,
            is_training=True,
            color_jitter=args.color_jitter,
            auto_augment=args.aa,
            interpolation=args.train_interpolation,
            re_prob=args.reprob,
            re_mode=args.remode,
            re_count=args.recount,
            mean=mean,
            std=std,
        )
        if not resize_im:
            transform.transforms[0] = transforms.RandomCrop(
                args.input_size, padding=4)
        return transform

    t = []
    if resize_im:
        # warping (no cropping) when evaluated at 384 or larger
        if args.input_size >= 384:  
            t.append(
            transforms.Resize((args.input_size, args.input_size), 
                            interpolation=transforms.InterpolationMode.BICUBIC), 
        )
            print(f"Warping {args.input_size} size input images...")
        else:
            if args.crop_pct is None:
                args.crop_pct = 224 / 256
            size = int(args.input_size / args.crop_pct)
            t.append(
                # to maintain same ratio w.r.t. 224 images
                transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),  
            )
            t.append(transforms.CenterCrop(args.input_size))

    t.append(transforms.ToTensor())
    t.append(transforms.Normalize(mean, std))
    return transforms.Compose(t)
