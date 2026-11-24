"""Independent semantic verification of the CLIP embeddings.

Two independent sanity tests (no reuse of quality_control.py):

Test 1 — standard CLIP direction test:
    For each sampled image i, take its own caption vector c_i.
    Compare:
        s_own  = cos(img_i, c_i)              (matched pair)
        s_other = cos(img_i, c_j), j != i     (different image's caption)
    The matched pair should be closer in a large majority of cases.
    We also report the mean of s_own and s_other to make the gap explicit.

Test 2 — caption -> image top-K:
    For each sampled image i, take c_i and search the image embeddings.
    Does image i appear in the brute-force top-K of cos(., c_i)?

Both tests use only existing artifacts (.npy + .jsonl).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

EMB_DIR = Path("artifacts/embeddings")
META_DIR = Path("artifacts/metadata")
REPORT = Path("reports/verify_embeddings.json")

SPLIT = "knowledge_base"
SEED = 42
SAMPLE = 500
TOP_K = 10


def load_split(split: str):
    img_emb = np.load(EMB_DIR / f"{split}_images.npy").astype("float32")
    cap_emb = np.load(EMB_DIR / f"{split}_captions.npy").astype("float32")
    img_meta = [json.loads(l) for l in open(META_DIR / f"{split}_images.jsonl", encoding="utf-8")]
    cap_meta = [json.loads(l) for l in open(META_DIR / f"{split}_captions.jsonl", encoding="utf-8")]
    return img_emb, cap_emb, img_meta, cap_meta


def main():
    img_emb, cap_emb, img_meta, cap_meta = load_split(SPLIT)
    n_img, n_cap = len(img_meta), len(cap_meta)
    print(f"[{SPLIT}] images={n_img}  captions={n_cap}  dim={img_emb.shape[1]}")

    # Map image_id -> list of caption row indices
    captions_by_image: dict[int, list[int]] = {}
    for k, c in enumerate(cap_meta):
        captions_by_image.setdefault(int(c["image_id"]), []).append(k)

    rng = random.Random(SEED)
    sample_img = rng.sample(range(n_img), min(SAMPLE, n_img))

    # ---------- Test 1: matched caption vs. a different image's caption ----------
    matched_wins = 0
    valid = 0
    own_scores: list[float] = []
    other_scores: list[float] = []

    for i in sample_img:
        image_id = int(img_meta[i]["image_id"])
        cap_ids = captions_by_image.get(image_id, [])
        if not cap_ids:
            continue

        # pick one caption for this image
        cap_id = cap_ids[0]
        own_cos = float(img_emb[i] @ cap_emb[cap_id])

        # pick a *caption of a different image* (not just a different image)
        other_img = rng.randrange(n_img)
        while other_img == i or not captions_by_image.get(int(img_meta[other_img]["image_id"])):
            other_img = rng.randrange(n_img)
        other_cap_id = captions_by_image[int(img_meta[other_img]["image_id"])][0]
        other_cos = float(img_emb[i] @ cap_emb[other_cap_id])

        own_scores.append(own_cos)
        other_scores.append(other_cos)
        if own_cos > other_cos:
            matched_wins += 1
        valid += 1

    acc1 = matched_wins / max(1, valid)
    mean_own = float(np.mean(own_scores)) if own_scores else 0.0
    mean_other = float(np.mean(other_scores)) if other_scores else 0.0

    # ---------- Test 2: caption -> image top-K ----------
    topk_hit = 0
    valid2 = 0
    for i in sample_img:
        image_id = int(img_meta[i]["image_id"])
        cap_ids = captions_by_image.get(image_id, [])
        if not cap_ids:
            continue
        scores = img_emb @ cap_emb[cap_ids[0]]
        top = np.argsort(-scores)[:TOP_K]
        if i in top:
            topk_hit += 1
        valid2 += 1

    recall_k = topk_hit / max(1, valid2)

    report = {
        "split": SPLIT,
        "samples": valid,
        "images": n_img,
        "captions": n_cap,
        "dimension": int(img_emb.shape[1]),
        "test_1_matched_caption_beats_other_image_caption": round(acc1, 4),
        "test_1_mean_cos_matched": round(mean_own, 4),
        "test_1_mean_cos_other_caption": round(mean_other, 4),
        "test_1_mean_gap": round(mean_own - mean_other, 4),
        "test_1_threshold": 0.80,
        "test_1_pass": acc1 > 0.80,
        "test_2_self_caption_topk_hit_rate": round(recall_k, 4),
        "test_2_k": TOP_K,
        "test_2_threshold": 0.50,
        "test_2_pass": recall_k > 0.50,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print(f"\nSaved -> {REPORT}")

    if not report["test_1_pass"]:
        print("❌ Test 1 FAILED: matched caption is not closer than other captions.")
    if not report["test_2_pass"]:
        print("❌ Test 2 FAILED: caption->image retrieval is weak.")
    if report["test_1_pass"] and report["test_2_pass"]:
        print("✅ Embeddings are independently verified.")


if __name__ == "__main__":
    main()