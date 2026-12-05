# Data

The competition data (call recordings and label tables) was provided by the organizers of the
SCBX Audio Understanding Hackathon (SCB X and AIAT, Super AI Engineer Season 5) through a Kaggle
competition. It is not redistributable and is not in this repository.

## Expected layout

```
data/
  raw/
    train.csv
    test.csv
    speechs/
      train/<id>.wav      # one recording per call
      test/<id>.wav
  ESC-50/                 # only for Whisper fine-tuning with noise:
                          # git clone https://github.com/karolpiczak/ESC-50
```

FLEURS (`google/fleurs`, config `th_th`) is downloaded by `datasets` at training time.

## `train.csv` (100 rows) and `test.csv` (300 rows)

| column | type | meaning |
|---|---|---|
| `id` | string (UUID) | call id; the audio file is `speechs/<split>/<id>.wav` |
| `first_name` | string | first name of the sales representative (personal data; not used by this code) |
| `last_name` | string | last name of the sales representative (personal data; not used by this code) |
| `กล่าวสวัสดี` | bool | the representative greeted the customer |
| `แนะนำชื่อและนามสกุล` | bool | the representative gave both first and last name |
| `บอกประเภทใบอนุญาตและเลขที่ใบอนุญาตที่ยังไม่หมดอายุ` | bool | stated the licence type and a valid licence number |
| `บอกวัตถุประสงค์ของการเข้าพบครั้งนี้` | bool | stated the purpose of the meeting |
| `เน้นประโยชน์ว่าลูกค้าได้ประโยชน์อะไรจากการเข้าพบครั้งนี้` | bool | stated what the customer gains from the meeting |
| `บอกระยะเวลาที่ใช้ในการเข้าพบ` | bool | stated how long the meeting will take |

In `test.csv` the six label columns are almost all blank (the test labels are hidden); the
submission file had the same columns with the labels filled in.

## Files this code writes (under `outputs/`, git-ignored)

| file | columns |
|---|---|
| transcripts CSV (`scripts/transcribe.py`) | `id`, `text` |
| LLM extraction CSV (`scripts/llm_labels.py`, `step: extract`) | `id`, the six label columns, `parsed_ok` |
| test predictions (`scripts/evaluate.py`, `scripts/vote.py`) | `id`, the six label columns |

## Augmented training set (not used by the configs here)

Some team runs trained on `ver_cleaned.csv`, an augmented training set built by the team.
How it was built is not recorded. It has 1,037 rows with the columns `id`, `first_name`, `last_name`,
`gender`, the six label columns and `transcript`. Its origin is not documented in the source
notebooks, so the configs in this repo train on the 100 labelled competition calls only.
