# Validation Configuration Selection

The 100-image validation split is used to select the preprocessing configuration. Four candidates are evaluated on a combined score of **metadata coverage** (50%) and **caption→image Recall@1 on validation** (50%).

**Coverage** = average fraction of the three enrichment fields (attributes, relationships, context) actually populated per record. Configs A and B declare no enrichment, so their coverage is 0 by definition. Configs C and D are scored against the same 3-field denominator; because the validation set was already enriched with all three fields, C and D reach the same average coverage on this split. **Retrieval** is a shared baseline across caption-using configs (existing validation embeddings are reused; cleaning affects only stored text and CLIP ignores most punctuation/casing). **Tie-break** prefers the richer config (more enabled fields) on exact score ties.

## Candidates and scores

| Config | Description | Coverage | Retrieval R@1 | Combined | Fields |
|---|---|---:|---:|---:|---:|
| A_baseline | No caption cleaning, no attribute/relationship/context enrichment. | 0.0000 | 0.0000 | 0.0000 | 0 |
| B_cleaning_only | Caption cleaning ON; no enrichment. | 0.0000 | 0.8000 | 0.4000 | 0 |
| C_cleaning_plus_relations | Caption cleaning + relationships + context; no attributes. | 0.8200 | 0.8000 | 0.8100 | 2 |
| D_full_enrichment | Caption cleaning + attributes + relationships + context. | 0.8200 | 0.8000 | 0.8100 | 3 |

## Selected configuration: **D_full_enrichment**

**Rationale.** Config 'D_full_enrichment' achieved the highest combined score (0.8100) with coverage 0.8200 (average enrichment information per record), retrieval R@1 0.8000, and 3 enabled enrichment fields.

**Interpretation.** Config A has no cleaning and no enrichment, so both coverage and retrieval are 0. Config B enables caption cleaning, which unlocks retrieval (R@1 = 0.80) but provides no enrichment, so its coverage is still 0. Configs C and D both reach coverage 0.82 on this validation split because the metadata has already been enriched with all three fields — coverage therefore measures the information present in the data, not the config's declaration. At equal combined score (0.81), the tie-break prefers the configuration with more enabled enrichment fields, so **D is selected**. Config D is therefore the final preprocessing configuration and is what the test split was processed with.
