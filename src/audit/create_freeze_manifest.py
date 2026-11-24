"""Create a freeze manifest for the final dataset splits.

Records the frozen identity of every split so any change is detectable:
  - ID file name + count + SHA-256
  - Image count + size + SHA-256 of the sorted filename list
  - SHA-256 of captions.json and metadata.json
  - Global metadata: seed, source partitions, selected configuration,
    SHA-256 of the split-generation scripts

Outputs:
  data/processed/splits/FREEZE_MANIFEST.json
  data/processed/splits/FREEZE_MANIFEST.md

Reads existing files only. No re-embedding, no re-indexing.
Runtime: ~2-5 minutes (hash of image files dominated by disk I/O).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS_DIR = DATA_DIR / "splits"
REPORTS_DIR = PROJECT_ROOT / "reports"

SPLITS = {
    "knowledge_base": {
        "ids_file": SPLITS_DIR / "knowledge_base_ids.json",
        "images_dir": DATA_DIR / "knowledge_base" / "images",
        "captions": DATA_DIR / "knowledge_base" / "captions.json",
        "metadata": DATA_DIR / "knowledge_base" / "metadata.json",
        "source": "train2017",
    },
    "validation": {
        "ids_file": SPLITS_DIR / "validation_ids.json",
        "images_dir": DATA_DIR / "validation" / "images",
        "captions": DATA_DIR / "validation" / "captions.json",
        "metadata": DATA_DIR / "validation" / "metadata.json",
        "source": "train2017",
    },
    "test": {
        "ids_file": SPLITS_DIR / "test_ids.json",
        "images_dir": DATA_DIR / "test" / "images",
        "captions": DATA_DIR / "test" / "captions.json",
        "metadata": DATA_DIR / "test" / "metadata.json",
        "source": "val2017",
    },
}

SCRIPTS = [
    "src/audit/create_splits.py",
    "src/audit/prepare_dataset.py",
    "src/audit/verify_dataset.py",
    "src/preprocessing/expand_test_split.py",
    "src/preprocessing/extract_metadata.py",
    "src/preprocessing/extract_objects.py",
    "src/preprocessing/extract_attributes_relationships_context.py",
    "src/preprocessing/select_validation_config.py",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_filenames(dir_path: Path) -> tuple[str, int, int]:
    """SHA-256 of the sorted file-name list, plus file count and total bytes."""
    if not dir_path.exists():
        return "", 0, 0
    names = sorted(p.name for p in dir_path.iterdir() if p.is_file())
    digest = hashlib.sha256()
    total_bytes = 0
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update(b"\n")
        try:
            total_bytes += (dir_path / name).stat().st_size
        except OSError:
            pass
    return digest.hexdigest(), len(names), total_bytes


def describe_split(name: str, cfg: dict) -> dict:
    ids_file = cfg["ids_file"]
    ids_count = 0
    ids_sha = ""
    if ids_file.exists():
        ids = json.load(open(ids_file, "r"))
        ids_count = len(ids)
        ids_sha = sha256_file(ids_file)

    images_sha, images_count, images_bytes = sha256_filenames(cfg["images_dir"])

    caps_sha = sha256_file(cfg["captions"]) if cfg["captions"].exists() else ""
    meta_sha = sha256_file(cfg["metadata"]) if cfg["metadata"].exists() else ""

    return {
        "split": name,
        "source": cfg["source"],
        "ids_file": ids_file.name,
        "ids_count": ids_count,
        "ids_sha256": ids_sha,
        "images_dir": str(cfg["images_dir"].relative_to(PROJECT_ROOT)),
        "images_count": images_count,
        "images_size_bytes": images_bytes,
        "images_sha256_of_sorted_filenames": images_sha,
        "captions_json_sha256": caps_sha,
        "metadata_json_sha256": meta_sha,
    }


def script_hashes() -> dict:
    out = {}
    for rel in SCRIPTS:
        path = PROJECT_ROOT / rel
        out[rel] = sha256_file(path) if path.exists() else ""
    return out


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Building freeze manifest...")
    splits_info = {}
    total_images = 0
    total_captions = 0

    for name, cfg in SPLITS.items():
        print(f"  hashing split '{name}'...")
        info = describe_split(name, cfg)
        splits_info[name] = info
        total_images += info["images_count"]
        if cfg["captions"].exists():
            payload = json.load(open(cfg["captions"], "r"))
            total_captions += len(payload.get("annotations", []))

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "final_freeze": True,
        "seed": 42,
        "sources": {
            "knowledge_base": "COCO train2017",
            "validation": "COCO train2017",
            "test": "COCO val2017",
        },
        "selected_configuration": "D_full_enrichment",
        "configuration_reference": "reports/validation_config_selection.md",
        "totals": {
            "images": total_images,
            "captions": total_captions,
        },
        "splits": splits_info,
        "scripts_sha256": script_hashes(),
    }

    json_path = SPLITS_DIR / "FREEZE_MANIFEST.json"
    json_path.write_text(json.dumps(manifest, indent=2))
    print(f"\nWrote {json_path}")

    # ---- Markdown ----
    lines = ["# Dataset Freeze Manifest\n"]
    lines.append(f"**Created:** {manifest['created_at']}  ")
    lines.append(f"**Seed:** {manifest['seed']}  ")
    lines.append(f"**Selected configuration:** {manifest['selected_configuration']}  ")
    lines.append(f"**Total images:** {total_images}  ")
    lines.append(f"**Total captions:** {total_captions}\n")

    lines.append("## Split identity\n")
    lines.append("| Split | Source | IDs file | IDs | Images | Captions SHA-256 (first 16) |")
    lines.append("|---|---|---|---:|---:|---|")
    for name, info in splits_info.items():
        cap_sha_short = (info["captions_json_sha256"] or "")[:16]
        lines.append(
            f"| {name} | {info['source']} | `{info['ids_file']}` | "
            f"{info['ids_count']} | {info['images_count']} | `{cap_sha_short}` |"
        )
    lines.append("")

    lines.append("## File checksums\n")
    lines.append("| Split | IDs SHA-256 | Images names SHA-256 | Captions SHA-256 | Metadata SHA-256 |")
    lines.append("|---|---|---|---|---|")
    for name, info in splits_info.items():
        lines.append(
            f"| {name} | `{info['ids_sha256'][:16]}...` | "
            f"`{info['images_sha256_of_sorted_filenames'][:16]}...` | "
            f"`{info['captions_json_sha256'][:16]}...` | "
            f"`{info['metadata_json_sha256'][:16]}...` |"
        )
    lines.append("")

    lines.append("## Reproducibility scripts\n")
    lines.append("| Script | SHA-256 (first 16) |")
    lines.append("|---|---|")
    for rel, h in manifest["scripts_sha256"].items():
        lines.append(f"| `{rel}` | `{(h or '')[:16]}...` |")
    lines.append("")

    lines.append("## How to verify the freeze\n")
    lines.append("Re-run `python -m src.audit.create_freeze_manifest` and compare the "
                 "`created_at`, per-split `*_sha256` fields, and `scripts_sha256` map "
                 "with the values here. Any change to the frozen data or scripts "
                 "will alter at least one checksum.\n")

    md_path = SPLITS_DIR / "FREEZE_MANIFEST.md"
    md_path.write_text("\n".join(lines))
    print(f"Wrote {md_path}")

    # ---- Console summary ----
    print("\n=== Freeze summary ===")
    print(f"Total images   : {total_images}")
    print(f"Total captions : {total_captions}")
    for name, info in splits_info.items():
        print(f"  {name:15s}: {info['images_count']:>5} images, "
              f"{info['ids_count']:>5} IDs, "
              f"captions SHA {info['captions_json_sha256'][:12]}...")


if __name__ == "__main__":
    main()

