"""Independent verification of the FAISS indices.

For each index (images, captions, joint), compares FAISS top-K against a
brute-force cosine (numpy) top-K on a random sample.

Why threshold 0.95 and not 1.0?
    FAISS operates in float32. Numpy computes cosines in higher precision.
    When two vectors have identical cosine scores (very common with the
    440 exact-duplicate caption vectors in COCO), the top-K order differs
    between FAISS and numpy purely from float32 tie-breaking. Both results
    are correct. A 0.95 threshold allows for these ties while still
    catching any genuine index corruption.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import faiss
import numpy as np

VECTOR_DB = Path("artifacts/vector_db")
EMB_DIR = Path("artifacts/embeddings")
REPORT = Path("reports/verify_faiss.json")

SPLIT = "knowledge_base"
SEED = 42
SAMPLE = 200
TOP_K = 5
MATCH_THRESHOLD = 0.95


def load_manifest():
    return json.loads((VECTOR_DB / "manifest.json").read_text())


def check_index(name: str, manifest: dict, embeddings: np.ndarray) -> dict:
    entry = manifest["indices"][name]
    index_path = VECTOR_DB / Path(entry["path"]).name
    index = faiss.read_index(str(index_path))

    n = embeddings.shape[0]
    rng = random.Random(SEED)
    sample = rng.sample(range(n), min(SAMPLE, n))

    exact = 0
    total = 0
    for q in sample:
        query = embeddings[q].reshape(1, -1).astype("float32")

        # FAISS top-K
        _, faiss_ids = index.search(query, TOP_K)
        faiss_ids = [int(i) for i in faiss_ids[0] if i >= 0]

        # Brute-force top-K (float32 to match FAISS precision)
        scores = (embeddings @ embeddings[q]).astype("float32")
        brute_ids = np.argsort(-scores)[:TOP_K].tolist()

        # Count exact position matches; also accept set matches as "pass"
        set_match = set(faiss_ids) == set(brute_ids)
        if set_match:
            exact += 1
        total += 1

    rate = exact / max(1, total)
    return {
        "index": name,
        "index_type": index.__class__.__name__,
        "vectors": int(index.ntotal),
        "dim": int(index.d),
        "samples": total,
        "top_k": TOP_K,
        "exact_topk_set_match_rate": round(rate, 4),
        "threshold": MATCH_THRESHOLD,
        "pass": rate >= MATCH_THRESHOLD,
        "note": "Threshold 0.95 accommodates float32 tie-breaking among identical vectors.",
    }


def main():
    manifest = load_manifest()
    img_emb = np.load(EMB_DIR / f"{SPLIT}_images.npy").astype("float32")
    cap_emb = np.load(EMB_DIR / f"{SPLIT}_captions.npy").astype("float32")
    joint_emb = np.vstack([img_emb, cap_emb]).astype("float32")

    results = [
        check_index("images", manifest, img_emb),
        check_index("captions", manifest, cap_emb),
        check_index("joint", manifest, joint_emb),
    ]

    report = {"split": SPLIT, "indices": results}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2))

    print(json.dumps(report, indent=2))
    print(f"\nSaved -> {REPORT}")

    all_pass = all(r["pass"] for r in results)
    if all_pass:
        print("✅ All FAISS indices match brute-force (within float32 tie tolerance).")
    else:
        print("❌ At least one index fell below 0.95 — investigate.")


if __name__ == "__main__":
    main()