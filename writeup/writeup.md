# Kilogram detection across text, images and video

Kilogram post-trains Qwen/Qwen3.5-9B with Halo into a machine-text classifier and connects that classifier with the existing Kilogram image detector. Video is scored frame by frame through the image detector. The text result is measured on a 3,908-row test split that separates public MAGE data, unseen MAGE generators, unseen human domains, in-distribution text, fresh held-out open-model generations and held-out latest closed-frontier samples.

The trained adapter reached mean AUROC 0.9873 across three evaluation seeds on the 3,908-row test split. The untrained base model reached mean AUROC 0.4694 on the same rows. At the fixed 0.5 machine threshold, the adapter reached accuracy 0.9304, balanced accuracy 0.9428, machine-class F1 0.9455, MCC 0.8561 and false-positive rate 0.0153 at 90% machine recall. The three trained runs were identical because trained-model inference is deterministic; the base-model spread comes from its untrained classification head, whose initialization follows the evaluation seed.

| test slice | rows | accuracy | balanced accuracy | AUROC | false-positive rate at 90% machine recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| in-distribution | 750 | 0.9667 | 0.9740 | 0.9973 | 0.0000 |
| MAGE public | 750 | 0.9667 | 0.9720 | 0.9921 | 0.0040 |
| MAGE held-out domain | 750 | 0.9293 | 0.9280 | 0.9780 | 0.0360 |
| MAGE held-out generator | 750 | 0.7853 | 0.8380 | 0.9763 | 0.0520 |
| Nebius held-out generator | 678 | 0.9882 | 0.9889 | 0.9997 | 0.0000 |
| frontier held-out generator | 230 | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

The held-out MAGE generator slice has the lowest thresholded accuracy even though its AUROC is 0.9763. The fixed threshold is conservative there; lowering it would recover more machine text at the cost of more human false positives.

## What was built

The submission has three inference paths behind one interface:

- text: a LoRA adapter for Qwen/Qwen3.5-9B, trained with Halo for sequence classification;
- image: Kilogram Photo v5 (`KreatixLabs/kilogram`), a DINOv3 ViT-L/16 detector with global image logits and local-edit heatmaps;
- video: uniform frame sampling, with each frame scored by the image detector and frame scores combined by an explicitly unvalidated heuristic.

The competition contribution is the text post-training dataset, recipe, evaluation and integration. The image model is existing published work and is listed under `builds_on`; no image or video weights were trained for this submission.

## Method

MAGE supplied human-written and machine-generated English text. Nebius Token Factory generated 1,040 usable machine-text rows with ten open models. The frontier part of the data uses the CC BY 4.0 Model Personality Analysis Corpus. Its freeflow OPEN and SHORT rows form a held-out eval slice: 153 machine-text rows from GPT-6.2 Astra, GPT-6.2 Sol, Gemini 4 Neon and Claude Fable 5.2, plus 77 human controls from MAGE. Its LONG, MID and VARY freeflow rows and its values rows are training data: 773 unique rows before repetition, repeated four times so the small frontier slice is not lost inside the MAGE-heavy training mix.

Qwen3.8-27B, gpt-oss-120b, Nemotron 3.5 Lightning and DeepSeek V4.1 Flash rows were eligible for training; Gemma 3 27B IT, GLM 5.4, GLM 5.3 Flash, GLM 5.2, Kimi K3.1 Pro and MiniMax M3 rows were reserved for evaluation. The prompt templates are in the generation code; generator, domain, language and content hash are stored in the dataset metadata.

The final dataset has 66,262 training rows, 500 validation rows and 3,908 test rows. The training count includes the repeated frontier rows. Exact duplicates were removed, and 54,765 near-duplicates were dropped with a normalized SimHash check. Gemma, GLM, Kimi and MiniMax generations were kept out of training so the eval can measure generator transfer. MAGE's Flan-T5, T0 and OPT-IML families and the HellaSwag and SciGen human domains were also held out. A deterministic 500-row validation split came from the training pool and was used only for checkpoint selection; no validation row comes from the test split, and all reported numbers use the full test split.

The Halo recipe trains a rank-32 LoRA adapter on all attention and MLP projections of Qwen/Qwen3.5-9B for 2,000 steps. The effective batch is 32 sequences of at most 1,024 tokens, with bf16 training on one H200. Machine-generated text is label 1 and human-written text is label 0.

The recorded training job ran on one Modal H200. The trainer elapsed 1 hour 48 minutes 50 seconds for 2,000 steps and selected checkpoint 2000, which also had the best validation MCC. Evaluation used batch size 16 and maximum sequence length 1,024. The training log and all six evaluation outputs are under `artifacts/`; `artifacts/evals` also keeps the per-row machine scores.

## Reproduce

The public training view is `KreatixLabs/kilogram-halo-ai-text-trainval`; the submitted recipe reads it directly from Hugging Face. Train the adapter:

```bash
python scripts/training/classification.py examples/classification/qwen3_5/clf-qwen3.5-9b-kilogram-text-lora.yaml
```

Score the base model and trained adapter:

```bash
bash scripts/competition/compare_ai_text_models.sh KreatixLabs/kilogram-text-qwen3.5-9b-halo 20261209 /tmp/kilogram-ai-text-eval.json
```

The evaluator writes accuracy, balanced accuracy, machine-class F1, MCC, AUROC and false-positive rate at 90% machine recall, overall and by eval group and generator family.

## Third-party materials

- `yaful/MAGE`: public AI-text detection data, used for human and machine text.
- `Qwen/Qwen3.5-9B`: base model for the Halo post-training recipe.
- `KreatixLabs/kilogram`: existing Kilogram Photo v5 image detector, reused without retraining.
- Nebius Token Factory open models listed above: generated fresh machine-text rows.
- Model Personality Analysis Corpus: CC BY 4.0 GPT-6.2, Gemini 4 Neon and Claude Fable 5.2 samples, generated through OpenRouter-pinned providers.
- White Circle Halo 1.3.1: training framework and runtime image.

## Platforms used

Nebius Token Factory generated the fresh open-model text. The generation runs produced 1,040 usable rows across ten models; 465 of those rows landed in the final test split, most of them in eval-only generator families. OpenRouter appears only as the generation route recorded by the public Model Personality Analysis Corpus; this submission did not use an OpenRouter account or credits.

Modal ran the Halo jobs on H200 GPUs. The final training sandbox used 1.81 H200-hours of trainer time and included one embedded trained-model evaluation. Five final evaluation sandboxes then ran the remaining base and trained seeds, each in under five minutes with the base model cached in the Modal volume. Modal also ran shorter smoke and earlier iteration jobs during development.

Hugging Face hosts the public model and dataset artifacts for the final submission.

## Limits

The video aggregation rule is a heuristic and was not trained or calibrated. The runtime smoke test verified that images and decoded video frames produce scores; it did not measure video detection quality.

The frontier slice is small and comes from one public corpus. Its perfect score shows transfer across held-out prompt conditions inside that corpus, not guaranteed accuracy on every future closed-model output.

The text detector is English-heavy with a small Finnish slice. It can be wrong on edited, very short, heavily formatted or out-of-domain text, and a detector score is not proof of authorship. SynthID was considered but not used because it detects only compatible watermark-generated text rather than machine text in general.

Team lead: @XFlexDev
