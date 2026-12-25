import json
from pathlib import Path
from collections import Counter

BASE = Path("professor_phase1")

def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def get_ids(records):
    return [record["image_id"] for record in records]

def check_duplicates(ids):
    return [x for x, count in Counter(ids).items() if count > 1]

def check_captions(records):
    missing = []
    incorrect = []

    for record in records:
        captions = record.get("caption_raw", [])

        if not captions:
            missing.append(record["image_id"])
        elif len(captions) != 5:
            incorrect.append(record["image_id"])

    return missing, incorrect

def main():
    print("=" * 65)
    print("PHASE 2 - DATASET INTEGRITY AUDIT")
    print("=" * 65)

    kb = load_json(BASE / "processed/kb_master.json")
    kb_captions = load_json(BASE / "processed/kb_captions.json")
    test = load_json(BASE / "processed/test_1000_references.json")

    train_ids = load_json(BASE / "splits/kb_train_ids.json")
    val_ids = load_json(BASE / "splits/val_ids.json")
    test_ids = load_json(BASE / "splits/test_ids_1000.json")

    # 1. Dataset sizes
    print("\n1. DATASET SIZES")
    print("Knowledge base:", len(kb))
    print("KB captions:", len(kb_captions))
    print("Validation:", len(val_ids))
    print("Test references:", len(test))
    print("Test IDs:", len(test_ids))

    # 2. Duplicate IDs
    print("\n2. DUPLICATE IMAGE IDs")

    datasets = {
        "Knowledge base": get_ids(kb),
        "KB captions": get_ids(kb_captions),
        "Test references": get_ids(test),
        "Training split": train_ids,
        "Validation split": val_ids,
        "Test split": test_ids
    }

    for name, ids in datasets.items():
        duplicates = check_duplicates(ids)
        print(f"{name}: {len(duplicates)} duplicates")

        if duplicates:
            print("  Examples:", duplicates[:10])

    # 3. Caption validation
    print("\n3. CAPTION VALIDATION")

    for name, records in [
        ("Knowledge base", kb),
        ("KB captions", kb_captions),
        ("Test references", test)
    ]:
        missing, incorrect = check_captions(records)
        print(f"{name}:")
        print("  Missing captions:", len(missing))
        print("  Not exactly five captions:", len(incorrect))

    # 4. KB and caption-file consistency
    print("\n4. KNOWLEDGE BASE CONSISTENCY")

    kb_map = {r["image_id"]: r for r in kb}
    caption_map = {r["image_id"]: r for r in kb_captions}

    kb_set = set(kb_map)
    caption_set = set(caption_map)

    print("IDs missing from caption file:", len(kb_set - caption_set))
    print("Extra IDs in caption file:", len(caption_set - kb_set))

    mismatches = []
    for image_id in kb_set & caption_set:
        if kb_map[image_id].get("caption_raw") != \
           caption_map[image_id].get("caption_raw"):
            mismatches.append(image_id)

    print("Caption mismatches:", len(mismatches))

    # 5. Split overlap
    print("\n5. DATA LEAKAGE CHECK")

    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    print("Train / Validation overlap:", len(train_set & val_set))
    print("Train / Test overlap:", len(train_set & test_set))
    print("Validation / Test overlap:", len(val_set & test_set))

    print("KB / Test overlap:", len(kb_set & test_set))

    # 6. Test reference consistency
    print("\n6. TEST REFERENCE CONSISTENCY")

    reference_ids = set(get_ids(test))

    print("Test IDs missing from references:",
          len(test_set - reference_ids))
    print("Extra reference IDs:",
          len(reference_ids - test_set))

    # 7. Final summary
    print("\n" + "=" * 65)
    print("AUDIT COMPLETED")
    print("=" * 65)

    print("No files were modified.")

if __name__ == "__main__":
    main()
