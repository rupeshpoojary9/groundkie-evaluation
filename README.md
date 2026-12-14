# GroundKIE evaluation artifact

This package contains the frozen v2 scorer for grounded key information extraction and paired DocILE validation outcomes for GroundKIE and the original matched generator. The evaluation code scores both header decisions and line items. The released per-query table covers present header fields.

## Run the scorer

With Python 3.12, install the tested NumPy and SciPy versions and run these commands in this directory.

```sh
python -m pip install -r requirements.txt
python score.py fixtures/documents.jsonl fixtures/predictions.json
python verify.py
```

The invented document prints “12.30” twice. The prediction selects the subtotal as the gross amount and correctly leaves the discount absent. Header value-only accuracy is 1.0 and grounded accuracy is 0.5. Swapping the amounts on its two synthetic line items gives cell F1 of 0.5 and whole-row F1 of 0.0. Both JSON files can be used as input examples.

The adapted input is one document per JSONL line. A document lists its ordered source words, header fields with gold states and annotated occurrences, and line-item rows and columns. A prediction file maps document IDs to header records and predicted line-item rows. For a valid present header the selected words must serialize to the reported text. Header value comparison uses Unicode NFKC, case folding and whitespace deletion. The selected IDs and the words from one matching annotated occurrence each need at least 80% overlap with the other set. Missing, duplicate and invalid records contribute zero. Ordinary line-item columns use the frozen `void_all` cross-row reuse rule. The scoring module is the evaluated GroundKIE scorer; the official DocILE KILE AP and LIR metrics use the separate DocILE evaluator.

## Paired outcomes

The cohort comprises 411 validation documents with 31 requested headers per document. Of the 12,741 queries per model and training seed, 3,932 have an annotated value and 8,809 are absent. These same 3,932 present queries appear once at each of seeds 17, 29 and 43, producing 11,796 paired rows.

| Field in `data/docile_present_header_hits.csv` | Meaning |
|---|---|
| `seed` | Training seed for the pair of models. |
| `query` | Opaque ID for one document–field pair. The same ID links that query across seeds. |
| `layout_group` | Integer index for paired resampling by layout cluster. |
| `both_returned_same_correct_value` | One when both systems returned the same normalized, annotated value before grounding. This conditional population can differ by seed. |
| `groundkie_hit` | One when GroundKIE passed the frozen word-grounded header scorer. |
| `generator_hit` | The corresponding hit for the original matched generator after alignment. |
| `generator_replay_hit` | The generator’s hit after the citation-alignment replay. |

`data/docile_header_totals.csv` gives present, absent and combined denominators and hit counts per system and seed. Absent-query outcomes are available here only as aggregate counts. The paired rows can reproduce present-field and shared-correct comparisons. Aggregate counts alone cannot reproduce paired all-query confidence intervals. Official benchmark inference and line-item query records are outside the row-level coverage of this release.

`verify.py` compares each paired table with the archived counts and 95% intervals in `data/check_values.json`. For each training seed, it resamples whole layout groups with replacement 10,000 times using NumPy generator seed 7919, pools the fields for each draw and takes the 2.5th and 97.5th percentiles. The difference is GroundKIE minus generator in percentage points. Query IDs have no public mapping to documents or field names. Document text, images, coordinates, selected word IDs, model weights and inference code are excluded.
