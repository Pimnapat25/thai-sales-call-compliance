# Thai Sales-Call Compliance from Audio

SCBX Audio Understanding Hackathon (Super AI Engineer Season 5), organized by SCB X and AIAT, May 2025. Team project, **2nd Runner-up**.
My part: audio clean-up, ASR inference (Pathumma Whisper and my CTranslate2 conversions of it) and Whisper fine-tuning with added noise. The LLM label extraction and classifier experiments below also come from my folder; teammates' notebooks are not included.

## Highlights

- Audio to labels in one pipeline: noise reduction and band-pass clean-up, Thai ASR (Pathumma Whisper, plus my CTranslate2 conversions for faster inference), then **6** compliance labels per call.
- Three labelling routes compared: zero-shot LLMs (Qwen3 transcript repair, Gemma 3 JSON extraction), frozen WangchanBERTa embeddings with **9** classical classifiers, and a multi-task encoder with per-label class weights and tuned thresholds.
- Whisper fine-tuning with ESC-50 background noise mixed at 5-20 dB SNR: CER **8.53** on the public FLEURS Thai test set.
- Majority-vote ensemble across approaches.
- Fixes over the original notebooks: checkpoint selection on validation instead of test, a Thai Unicode key mismatch, and an oversampling bug.

## Question

A sales representative calls a customer about their investments. From the recording alone, can we tell whether the representative followed a six-item opening checklist?

1. Greeted the customer.
2. Introduced themselves with first and last name.
3. Stated their licence type and a valid licence number.
4. Stated the purpose of the meeting.
5. Stated what the customer gains from the meeting.
6. Stated how long the meeting will take.

Each item is a yes/no label. The competition metric is F-beta with beta = 2, macro-averaged over the six labels, so a missed "yes" costs more than a false alarm.

## Data and split

- **100** labelled training calls and **300** test calls, Thai speech, one WAV file per call. Provided by the organizers on Kaggle; not redistributable and not in this repo. `data/README.md` lists the expected layout and the column schema.
- The label CSVs also hold the representative's first and last name. This code never reads those columns.
- There are no reference transcripts. All text comes from our own ASR.
- Local validation is a single random holdout of the 100 calls with seed 42: 10 % for the frozen-embedding classifiers, 20 % for the fine-tuned encoder. The official score came from the hidden test labels on the Kaggle leaderboard.
- Some team runs trained on an augmented training set built by the team (1,037 rows). How it was built is not recorded in the notebooks, so the configs here use only the 100 labelled calls.
- Whisper fine-tuning used public data instead: FLEURS Thai (`google/fleurs`, `th_th`) for speech, and ESC-50 for background noise.

## Baseline

No organizer baseline is recorded in the source notebooks. The team's first reference point was a logistic regression on frozen WangchanBERTa CLS embeddings of the Pathumma transcripts (the first entry of the classical leaderboard below). Its leaderboard score was not kept.

For the Whisper fine-tuning runs, the natural baseline is the off-the-shelf checkpoint on the same FLEURS split; that number was not logged.

## Method

```
call.wav -> clean-up -> Whisper ASR -> transcript -> label model(s) -> 6 booleans -> majority vote
                                          |
                                          +-> (optional) LLM rewrite of the transcript
```

*1. Audio clean-up* (`src/call_compliance/audio.py`). The recordings are phone-quality with background noise. Two chains were tried before ASR:
- `enhance`: non-stationary noise reduction (`noisereduce`), 60 Hz to 3 kHz band-pass, spectral gate at -40 dB, a de-esser built from band-stop copies, median smoothing of the magnitude spectrogram, a vocal EQ over 150 to 4,500 Hz, peak normalisation and a gain boost.
- `dynamic_denoise`: gain boost, light de-esser mix, then noise reduction whose strength depends on an SNR estimate taken from the quietest one-second window.

*2. ASR* (`src/call_compliance/asr.py`, `configs/asr_pathumma.yaml`). Main model: `nectec/Pathumma-whisper-th-large-v3` through the transformers pipeline, 30 s chunks with 2 s overlap. After decoding: drop a word once it repeats more than twice in a row (Whisper loops on noise), then fix a few recurring confusions with literal replacements. Also tried: `openai/whisper-large-v3-turbo`, `nectec/Pathumma-whisper-th-medium`, PyThaiNLP spell correction, and WhisperX / faster-whisper on CTranslate2 conversions I made and published: [Faster-Pathumma-whisper-th-large-v3-ct2](https://huggingface.co/PogusTheWhisper/Faster-Pathumma-whisper-th-large-v3-ct2) and [Faster-Pathumma-whisper-th-medium-ct2](https://huggingface.co/PogusTheWhisper/Faster-Pathumma-whisper-th-medium-ct2). The repo keeps the faster-whisper path as an option (`asr.backend: faster_whisper`); the WhisperX path is not ported.

*3. Whisper fine-tuning on noisy Thai speech* (`src/call_compliance/whisper_finetune.py`). The call audio has no transcripts, so fine-tuning used FLEURS Thai. For each training utterance, a random ESC-50 clip from seven noise categories (white and pink noise, rain, wind, sea waves, engine, airplane) is cut to 25 to 100 % of the utterance length, placed at a random offset and scaled to a random SNR between 5 and 20 dB. Two runs were logged:
- `openai/whisper-large-v3`, noisy FLEURS train, lr 1e-5, 500 warm-up steps, 1,000 steps, batch 16 (`configs/whisper_large_v3_fleurs_noise.yaml`).
- `scb10x/monsoon-whisper-medium-gigaspeech2`, clean FLEURS train, same settings with up to 5,000 steps (`configs/whisper_monsoon_medium_fleurs.yaml`).

The source does not show a fine-tuned checkpoint being used for the competition transcripts; those came from the off-the-shelf Pathumma model.

*4. From transcript to labels.* Three families were tried.
- *Zero-shot LLMs* (`src/call_compliance/llm.py`, `configs/llm_*.yaml`). Qwen3-4B with thinking on rewrites the raw transcript into grammatical, sentence-split Thai (only the text after `</think>` is kept). Gemma 3 (4B and 12B, both 4-bit) reads the transcript with a system prompt that spells out the organizer's do / don't rubric for each item and answers in JSON; a second prompt asked for `key: true/false` lines. No labelled data is needed for this route.
- *Frozen encoder + classical models* (`src/call_compliance/classical.py`, `configs/embed_classical.yaml`). Each transcript becomes one CLS vector from frozen `airesearch/wangchanberta-base-att-spm-uncased`; `MultiOutputClassifier` fits one model per label. Compared: logistic regression, random forest, gradient boosting, decision tree, Gaussian naive Bayes, linear SVM, XGBoost, CatBoost, LightGBM, plus a small grid search for random forest and logistic regression. Other feature sets tried: `KoichiYasuoka/roberta-base-thai-spm` CLS vectors and mean thai2fit word vectors. Treating the labels as regression targets (ridge, lasso, elastic net and others, scored by R2) was also tried. At prediction time the greeting label could be overridden by a keyword rule (`สวัสดี` in the text).
- *Fine-tuned encoders* (`src/call_compliance/multitask.py`, `configs/multitask_wangchanberta.yaml`). One shared encoder (WangchanBERTa, also `FacebookAI/xlm-roberta-large`) with a separate two-layer MLP head per item, run with the encoder frozen and unfrozen. The loss sums six `BCEWithLogitsLoss` terms, each with `pos_weight = negatives / positives` from the training split, because label balance differs a lot between items. Afterwards each label gets its own threshold, searched over 0.10 to 0.89 on the validation split to maximise F2. A per-label variant with `lst-nectec/HoogBERTa` (AttaCut pre-tokenisation; only parameters named `classifier`, `dense` or `out_proj` trained; threshold search per label) was also run; it is not ported here.

*5. Majority vote* (`src/call_compliance/vote.py`, `scripts/vote.py`). Submissions from different routes were combined per call and per label by majority vote.

*Differences from the original notebooks*
- Whisper runs here pick checkpoints on the FLEURS validation split. The original runs used the FLEURS test split both for checkpoint selection and for the CER logs reported below.
- The Gemma prompt spelled one key with a decomposed Thai vowel (`ํา`, U+0E4D U+0E32), while the CSV column uses `ำ` (U+0E33). The parser here NFKC-normalises keys so both match. The prompt here also drops the `id`, `first_name` and `last_name` fields the original asked the model to fill.
- The oversampling step in one notebook resampled positive rows and then called `drop_duplicates()`, which removed the duplicates again. This repo does not oversample and relies on `pos_weight`.
- Noise mixing works on copies; the original added noise to the FLEURS arrays in place.
- LLM inference uses plain transformers; the team loaded Gemma through Unsloth.

## Results

| metric | test set | baseline | mine |
|---|---|---|---|
| CER % | FLEURS `th_th` test (public, not competition data) | not logged | **8.53** after 1,000 steps (**10.43** at step 100); whisper-large-v3 + ESC-50 noise |
| CER % | FLEURS `th_th` test (public, not competition data) | not logged | **7.60** at step 3,000 (**7.87** at step 1,000); monsoon-whisper-medium, clean FLEURS |

Final placement: **2nd Runner-up**. The CER values are per-step logs from the training notebooks. Because the same FLEURS test split also drove checkpoint selection in those runs, read them as training curves, not as clean held-out results. In the whisper-large-v3 run the eval loss rose from **0.200** (step 300) to **0.232** (step 1,000) while CER kept falling, and the training loss reached **0.0017**, so the model was fitting FLEURS closely.

No local F2 is reported. The local holdouts hold 10 or 20 of the 100 calls, and the higher local scores came from the augmented set of undocumented origin (see below).

## What didn't work

- *LoRA fine-tuning of Gemma 3 12B (4-bit, Unsloth).* The attempts crashed: the quantised model did not fit in GPU memory ("Some modules are dispatched on the CPU or the disk"), a retry failed because the model already had LoRA adapters attached, and another stopped on a padding shape mismatch in the collator. The same notebook also holds one finished LoRA run on a 1,800-example dataset saved under an unrelated name: it is leftover code from the team's crime-charges hackathon (Thai legal prompts, 1,800 training stories), not this task; its inference cell crashed. The LLM route that produced labels was zero-shot. No LoRA code is included.
- *`BertForSequenceClassification` multi-label fine-tuning.* It logged an eval F2 of 1.0 from the first epoch. The validation split held about 10 calls, so the number says nothing about the model; this route was dropped.
- *Local scores on the augmented set.* Classical models trained on the augmented set gave high holdout F2, but the holdout was a random 10 % of rows of a set whose construction is not documented. If the augmentation made several rows from one call, copies of the same call can sit on both sides of the split. Those scores are left out.
- *Noisy fine-tuning of monsoon-whisper-medium.* The notebook stopped with an undefined dataset variable before training; only the clean-data run has logs.
- *Threshold tuning on 20 validation calls.* Per-label thresholds chosen on the same small split they are scored on overstate the gain. `scripts/evaluate.py` reports F2 at 0.5 next to the tuned value for this reason.

## Next steps

- Replace the single holdout with repeated multilabel-stratified K-fold on the 100 calls, so model choices rest on more than 10 to 20 calls.
- Score the zero-shot Gemma extraction per label on the 100 training calls; it needs no training data, so all 100 calls can be used as a test set.
- Transcribe a few calls by hand to measure ASR error on the real call audio, then check whether the FLEURS fine-tuned checkpoints help on it.
- Write down how the augmented set was built, or rebuild it with a split by call id.

## How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.11
pip install -r requirements-dev.txt && pip install -e .
pip install -r requirements-gpu.txt                      # 4-bit Gemma, faster-whisper (GPU)
```

Put the competition files under `data/raw/` as in `data/README.md`, then:

```bash
python scripts/transcribe.py --config configs/asr_pathumma.yaml      # point data.* at train, then test
python scripts/llm_labels.py --config configs/llm_qwen3_correct.yaml  # optional transcript rewrite
python scripts/llm_labels.py --config configs/llm_gemma3_extract.yaml

python scripts/train.py    --config configs/embed_classical.yaml
python scripts/evaluate.py --config configs/embed_classical.yaml
python scripts/train.py    --config configs/multitask_wangchanberta.yaml
python scripts/evaluate.py --config configs/multitask_wangchanberta.yaml
python scripts/vote.py     --config configs/vote.yaml

python scripts/train.py    --config configs/whisper_large_v3_fleurs_noise.yaml   # GPU
python scripts/evaluate.py --config configs/whisper_large_v3_fleurs_noise.yaml
```

FLEURS loads with the pinned `datasets` version (checked with `load_dataset_builder("google/fleurs", "th_th")`).

Every script takes `--dry-run`, which swaps in synthetic Thai-like text or tones and tiny random models (BERT, Whisper and a decoder LM built from config, no downloads) and runs on CPU:

```bash
python scripts/evaluate.py --config configs/multitask_wangchanberta.yaml --dry-run
pytest -q
```

## Based on

- Robust Speech Recognition via Large-Scale Weak Supervision (Radford et al., 2022) - https://arxiv.org/abs/2212.04356
- WangchanBERTa: Pretraining transformer-based Thai Language Models (Lowphansirikul et al., 2021) - https://arxiv.org/abs/2101.09635
- Unsupervised Cross-lingual Representation Learning at Scale (Conneau et al., 2019) - https://arxiv.org/abs/1911.02116
- Qwen3 Technical Report (Qwen Team, 2025) - https://arxiv.org/abs/2505.09388
- Gemma 3 Technical Report (Gemma Team, 2025) - https://arxiv.org/abs/2503.19786
- FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech (Conneau et al., 2022) - https://arxiv.org/abs/2205.12446
- ESC: Dataset for Environmental Sound Classification (Piczak, 2015) - https://github.com/karolpiczak/ESC-50
- HoogBERTa model card (NECTEC LST) - https://huggingface.co/lst-nectec/HoogBERTa
- Pathumma-whisper-th-large-v3 model card (NECTEC) - https://huggingface.co/nectec/Pathumma-whisper-th-large-v3
- monsoon-whisper-medium-gigaspeech2 model card (SCB 10X) - https://huggingface.co/scb10x/monsoon-whisper-medium-gigaspeech2
