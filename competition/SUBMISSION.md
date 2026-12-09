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

Kilogram is a detector for machine-generated media. This submission adds a text detector recipe for Qwen/Qwen3.5-9B, a dataset builder that combines MAGE with fresh text generated through Nebius Token Factory, and an evaluator that reports generalization by held-out generator and domain. It also adds a unified Kilogram interface in which text uses the post-trained classifier, images use the existing Kilogram image detector, and videos are scored frame by frame through the image detector. The result is not measured yet.

## Result

No measured result yet.

## How to reproduce

```bash
# not set yet
```

The training hardware and runtime are not measured yet.

## What it builds on

MAGE (`yaful/MAGE`), Qwen/Qwen3.5-9B and the existing Kilogram Photo v5 image detector (`KreatixLabs/kilogram`).

## Limits

The text detector is English-heavy with a small Finnish slice. The video aggregation rule is not validated, and a detector score is not proof of authorship.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @XFlexDev, 2026-12-09
