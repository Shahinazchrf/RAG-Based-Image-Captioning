# Dataset Freeze Manifest

**Created:** 2026-11-24T20:22:11.502585+00:00  
**Seed:** 42  
**Selected configuration:** D_full_enrichment  
**Total images:** 11100  
**Total captions:** 55530

## Split identity

| Split | Source | IDs file | IDs | Images | Captions SHA-256 (first 16) |
|---|---|---|---:|---:|---|
| knowledge_base | train2017 | `knowledge_base_ids.json` | 10000 | 10000 | `7a05ffe23bbf6129` |
| validation | train2017 | `validation_ids.json` | 100 | 100 | `25736189be9da22c` |
| test | val2017 | `test_ids.json` | 1000 | 1000 | `842ae5970f5e4cc3` |

## File checksums

| Split | IDs SHA-256 | Images names SHA-256 | Captions SHA-256 | Metadata SHA-256 |
|---|---|---|---|---|
| knowledge_base | `3acd55f627f589fd...` | `3683018cb7ed67e5...` | `7a05ffe23bbf6129...` | `7ecf3b68c5dd7d9b...` |
| validation | `52a15d69205267ab...` | `056c5e983d879ea2...` | `25736189be9da22c...` | `f0e66bb7efa86edd...` |
| test | `7db850ebe35cf7b7...` | `4ea8448674bc8d7b...` | `842ae5970f5e4cc3...` | `25c794b6382e3de0...` |

## Reproducibility scripts

| Script | SHA-256 (first 16) |
|---|---|
| `src/audit/create_splits.py` | `dab217c5eba4ad8d...` |
| `src/audit/prepare_dataset.py` | `c0980f44d5a30b58...` |
| `src/audit/verify_dataset.py` | `776a73934431351c...` |
| `src/preprocessing/expand_test_split.py` | `75b0abc9c3c6454f...` |
| `src/preprocessing/extract_metadata.py` | `0f6c5970fde93c32...` |
| `src/preprocessing/extract_objects.py` | `159e61ab0aba065a...` |
| `src/preprocessing/extract_attributes_relationships_context.py` | `4a459ff5ed94b4fd...` |
| `src/preprocessing/select_validation_config.py` | `da3cd9fcbbefa32b...` |

## How to verify the freeze

Re-run `python -m src.audit.create_freeze_manifest` and compare the `created_at`, per-split `*_sha256` fields, and `scripts_sha256` map with the values here. Any change to the frozen data or scripts will alter at least one checksum.
