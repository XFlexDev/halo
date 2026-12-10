# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-9B
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: nebius, modal
- Team lead: @XFlexDev
- Branch of the public fork that holds the final code: work

## What changed and why

Kilogram is a detector for machine-generated media. This submission adds a text detector recipe for Qwen/Qwen3.5-9B, a dataset builder that combines MAGE with fresh text generated through Nebius Token Factory, and an evaluator that reports generalization by held-out generator and domain. It also adds a unified Kilogram interface in which text uses the post-trained classifier, images use the existing Kilogram image detector, and videos are scored frame by frame through the image detector. The text detector is measured on a 3,908-row test split with in-distribution, public, held-out-domain, held-out-generator, fresh open-model and held-out frontier-model slices.

## Result

Mean AUROC across three evaluation seeds is 0.9873151136532702 for the trained adapter and 0.4694133671545904 for the untrained base model. At the fixed 0.5 machine threshold, the trained adapter reaches accuracy 0.9303991811668372, balanced accuracy 0.9428061331962413, machine-class F1 0.9454909819639279, MCC 0.8561020786453754 and false-positive rate 0.015349194167306216 at 90% machine recall.

## How to reproduce

```bash
bash scripts/competition/compare_ai_text_models.sh KreatixLabs/kilogram-text-qwen3.5-9b-halo 20261209 /tmp/kilogram-ai-text-eval.json
```

Training used one Modal H200. The trainer elapsed 1 hour 48 minutes 50 seconds for 2,000 steps. The evaluation command takes about eight minutes on one H200 when the base model is already cached.

## What it builds on

MAGE (`yaful/MAGE`), Qwen/Qwen3.5-9B, the existing Kilogram Photo v5 image detector (`KreatixLabs/kilogram`) and the CC BY 4.0 Model Personality Analysis Corpus.

## Limits

The text detector is English-heavy with a small Finnish slice. The video aggregation rule is not validated, and a detector score is not proof of authorship.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @XFlexDev, 2026-12-09
