"""Expand the test split from 100 to 1000 images consistently.

Updates ALL of:
  - data/processed/test/images/        (copies 900 new images)
  - data/processed/test/metadata.json  (appends 900 records)
  - data/processed/test/captions.json  (appends 900 images + their annotations)
  - data/processed/splits/test_ids.json (appends the 900 new IDs)

Idempotent: if test already has 1000 images, it does nothing.
"""

import json
import random
import shutil
from pathlib import Path

ANNOTATIONS = Path("data/raw/annotations/annotations/captions_val2017.json")
SOURCE = Path("data/raw/images/val2017")
TEST = Path("data/processed/test")
IMAGES = TEST / "images"
METADATA = TEST / "metadata.json"
CAPTIONS = TEST / "captions.json"
SPLIT_IDS = Path("data/processed/splits/test_ids.json")
BACKUP_META = TEST / "metadata_before_expansion.json"
BACKUP_CAPS = TEST / "captions_before_expansion.json"
BACKUP_IDS = Path("data/processed/splits/test_ids_before_1000.json")

TARGET = 1000
SEED = 42


def main():
    with open(ANNOTATIONS) as f:
        coco = json.load(f)

    with open(METADATA) as f:
        old_metadata = json.load(f)

    with open(CAPTIONS) as f:
        old_captions = json.load(f)

    with open(SPLIT_IDS) as f:
        old_ids = json.load(f)

    old_id_set = {int(x) for x in old_ids}

    if len(old_metadata) >= TARGET:
        print(f"Test split already has {len(old_metadata)} records (target {TARGET}). Nothing to do.")
        return

    needed = TARGET - len(old_metadata)
    print(f"Expanding test: current={len(old_metadata)}, target={TARGET}, adding={needed}")

    available = [img for img in coco["images"] if int(img["id"]) not in old_id_set]
    random.Random(SEED).shuffle(available)
    selected = available[:needed]

    captions_by_id = {}
    for ann in coco["annotations"]:
        captions_by_id.setdefault(int(ann["image_id"]), []).append(ann)

    new_metadata = []
    new_caption_images = []
    new_caption_annotations = []
    new_ids = []

    for img in selected:
        image_id = int(img["id"])
        filename = img["file_name"]
        src = SOURCE / filename
        dst = IMAGES / filename
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, dst)

        new_metadata.append({
            "image_id": image_id,
            "file_name": filename,
            "width": img["width"],
            "height": img["height"],
            "aspect_ratio": round(img["width"] / img["height"], 3),
            "captions": [a["caption"] for a in captions_by_id.get(image_id, [])],
            "num_captions": len(captions_by_id.get(image_id, [])),
        })

        new_caption_images.append(img)
        for a in captions_by_id.get(image_id, []):
            new_caption_annotations.append(a)
        new_ids.append(image_id)

    # --- Backups (only first time) ---
    if not BACKUP_META.exists():
        shutil.copy2(METADATA, BACKUP_META)
    if not BACKUP_CAPS.exists():
        shutil.copy2(CAPTIONS, BACKUP_CAPS)
    if not BACKUP_IDS.exists():
        shutil.copy2(SPLIT_IDS, BACKUP_IDS)

    # --- Write all four outputs ---
    with open(METADATA, "w") as f:
        json.dump(old_metadata + new_metadata, f, indent=2)

    merged_captions = {
        "images": old_captions["images"] + new_caption_images,
        "annotations": old_captions["annotations"] + new_caption_annotations,
        "info": old_captions.get("info", {}),
        "licenses": old_captions.get("licenses", []),
    }
    with open(CAPTIONS, "w") as f:
        json.dump(merged_captions, f, indent=2)

    with open(SPLIT_IDS, "w") as f:
        json.dump(old_ids + new_ids, f, indent=4)

    print(f"Old test: {len(old_metadata)} images")
    print(f"New test: {len(old_metadata) + len(new_metadata)} images")
    print(f"test_ids.json: {len(old_ids) + len(new_ids)} IDs")
    print(f"captions.json: {len(merged_captions['images'])} images, "
          f"{len(merged_captions['annotations'])} annotations")


if __name__ == "__main__":
    main()