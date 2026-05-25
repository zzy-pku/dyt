import os
from io import BytesIO
from datasets import load_dataset
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

SRC_DIR = "/workspace/DyT/DyT/hf_tiny_imagenet"
OUT_ROOT = "/workspace/DyT/DyT/tiny_imagenet_imagefolder"
NUM_WORKERS = 32

def save_one(args):
    split, i, sample = args
    target_split = "val" if split in ["valid", "validation", "val"] else "train"
    label = str(sample["label"])
    out_dir = os.path.join(OUT_ROOT, target_split, label)
    os.makedirs(out_dir, exist_ok=True)

    out_path = os.path.join(out_dir, f"{i:07d}.jpg")
    if os.path.exists(out_path):
        return

    img_obj = sample["image"]

    if isinstance(img_obj, dict) and img_obj.get("bytes") is not None:
        with open(out_path, "wb") as f:
            f.write(img_obj["bytes"])
        return

def main():
    ds = load_dataset("parquet", data_dir=SRC_DIR)

    for split in ds.keys():
        tasks = ((split, i, sample) for i, sample in enumerate(ds[split]))

        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
            list(tqdm(ex.map(save_one, tasks, chunksize=128), total=len(ds[split]), desc=split))

    print("done:", OUT_ROOT)

if __name__ == "__main__":
    main()