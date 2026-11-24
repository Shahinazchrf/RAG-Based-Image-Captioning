# Quality Control Report - Embeddings & Vector Database

**Generated:** 2026-11-24T19:03:52.382172+00:00  
**Task:** Yahia - Embeddings, Vector Database & Quality Control  
**Overall verdict:** **PASS WITH WARNINGS**

## 1. Configuration

| Parameter | Value |
|---|---|
| Model | openai/clip-vit-base-patch32 |
| Embedding dimension | 512 |
| Similarity metric | cosine (inner product on L2-normalized vectors) |
| Knowledge Base split | knowledge_base |
| Knowledge Base images | 10000 |
| Knowledge Base captions | 50028 |
| Evaluation split | test |
| Evaluation images | 1000 |
| Evaluation captions | 5002 |
| Index type | flat |
| Seed | 42 |

## 2. Embedding integrity

| Vectors | Count | Dim | Finite | Zero | Norm mean | Max norm dev. | Exact dups | Near dups |
|---|---|---|---|---|---|---|---|---|
| images | 10000 | 512 | True | 0 | 1.0 | 0.0 | 0 | 0 |
| captions | 50028 | 512 | True | 0 | 1.0 | 0.0 | 440 | 3 |

Near-duplicate check: cosine threshold 0.999, sample size 2000.

### Caption text statistics

| Metric | Value |
|---|---|
| Empty captions | 0 |
| Words min | 7 |
| Words mean | 10.4652 |
| Words median | 10.0 |
| Words max | 46 |

## 3. Metadata and coverage

| Check | Value |
|---|---|
| Images | 10000 |
| Captions | 50028 |
| Unique image IDs | 10000 |
| Captions referencing unknown images | 0 |
| Images without captions | 0 |
| Average captions per image | 5.0028 |
| Duplicate caption texts | 612 |
| Duplicate caption rate | 0.0122 |
| Missing image files | 0 |
| Git LFS pointer files | 0 |

Captions per image: 5 caption(s): 9972 image(s), 6 caption(s): 28 image(s)

## 4. Vector database integrity

| Index | Type | Vectors | Metadata rows | Dim | Self top-1 | Size |
|---|---|---|---|---|---|---|
| images | IndexFlatIP | 10000 | 10000 | 512 | 1.0 | 20000.0 KB |
| captions | IndexFlatIP | 50028 | 50028 | 512 | 0.98 | 100056.0 KB |
| joint | IndexFlatIP | 60028 | 60028 | 512 | 0.97 | 120056.0 KB |

Self top-1 is the fraction of sampled vectors whose nearest neighbour is the vector itself (sanity check of the index).

## 5. Retrieval quality

### Knowledge Base self-retrieval

| Direction | Queries | R@1 | R@5 | R@10 | MRR | Median rank |
|---|---|---|---|---|---|---|
| Text -> image | 20 | 0.15 | 0.3 | 0.3 | 0.21 | 11.0 |
| Image -> text | 20 | 0.3 | 0.5 | 0.65 | 0.4043 | 6.0 |

### Test-set self-retrieval (encoder sanity check, NOT RAG)

| Direction | Queries | R@1 | R@5 | R@10 | MRR | Median rank |
|---|---|---|---|---|---|---|
| Text -> image | 20 | 0.55 | 0.75 | 0.9 | 0.6551 | 1.0 |
| Image -> text | 20 | 0.85 | 0.95 | 0.95 | 0.885 | 1.0 |

### Held-out RAG retrieval: TEST captions -> KNOWLEDGE BASE

> This is the **real RAG retrieval** measurement: queries are **test** captions and the gallery is the **knowledge_base** caption index. Ground truth is the KB caption with the highest word-overlap (Jaccard) with the query text.

| Direction | Queries | R@1 | R@5 | R@10 | MRR | Median rank |
|---|---|---|---|---|---|---|
| Text -> KB captions | 20 | 0.1 | 0.2 | 0.25 | 0.1458 | 11.0 |

## 6. Performance

_Latency measurement was skipped._

## 7. Verdict

**Overall: PASS WITH WARNINGS**

**Warnings**

- captions: 440 exact duplicate vector(s)
- captions: 3 near-duplicate pair(s) (cosine >= 0.999)
- held-out text->KB Recall@1=0.100 < threshold 0.300

> **Note:** duplicate caption vectors come from duplicate caption texts in COCO (the same sentence is sometimes reused for an image). They are reported for transparency and do not block the pipeline.

## 8. Limitations and recommendations

- CLIP ViT-B/32 is used **zero-shot** (no fine-tuning on COCO). Retrieval scores are therefore a baseline, not a ceiling.
- Recall@K on a small gallery is optimistic: with a 100-image gallery, random chance is already 1%. Compare runs with the same gallery size.
- The repository originally stores processed images as Git LFS pointers. The pipeline downloads the real COCO images from `coco_url` when `--download` is used; this requires an internet connection.
- For production, consider fine-tuning CLIP on COCO captions, using a larger encoder (ViT-L/14) and an approximate index (IVF/HNSW) for hundreds of thousands of vectors.
- Re-run the full Knowledge Base (`--kb-limit 0`) before reporting final numbers to the team.
