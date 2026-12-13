# Data

Keep files in `data/` (ignored by Git). Target layout: `data/raw/`, then `data/processed/morphex_*.parquet`.

## Sources
| Set | Source | Size | Licence | Used for |
|---|---|---|---|---|
| L3Cube-HingCorpus | [Google Drive, linked from the L3Cube repo](https://github.com/l3cube-pune/code-mixed-nlp) | 52.9M sentences | CC BY-NC-SA 4.0 | Tokenizer and encoder text |
| MorphTok (`hindi.csv`) | [karthika95/morphTok](https://huggingface.co/datasets/karthika95/morphTok/blob/main/README.md) | 72K rows (our build) | CC BY 4.0 | Word segmentation |
| PHINC | [Zenodo 3605597](https://zenodo.org/records/3605597) | 13.7K pairs (our build) | CC BY 4.0 | Meaning pairs |
| L3Cube-MLI | **Source link to be confirmed** | 26K | To check | Language identification |
| L3Cube-TN | **Source link to be confirmed** | 24.5K pairs | To check | Normalization |
| OpenSLR 104 | Not yet downloaded | - | To check | Speech (if voice is kept) |
| Intent labels | Missing | - | - | Intent classifier |
| Chat pairs | Missing | - | - | Chat model |

The L3Cube repo also has HingLID (language identification, same NC-SA licence).
It is not the same listing as "MLI" above; check which one our build used.

HingCorpus is non-commercial and share-alike: say so on any model card for a model trained on it.

## Download (Colab)
```python
!pip install -q gdown huggingface_hub
!mkdir -p data/raw
# HingCorpus (roman). Large file.
!gdown 1s_6eHO9zDhxQ-xVN1TyNguszV1meZkl9 -O data/raw/hingcorpus_roman
# MorphTok Hindi segmentation
from huggingface_hub import hf_hub_download
hf_hub_download("karthika95/morphTok", "hindi.csv", repo_type="dataset", local_dir="data/raw/morphtok")
# PHINC
!wget -q -O data/raw/phinc.csv "https://zenodo.org/records/3605597/files/English-Hindi%20code-mixed%20parallel%20corpus.csv?download=1"
!md5sum data/raw/phinc.csv   # expect 8d423e1a34abf6a936c79fe7aa0727d6
```
These commands have not been run yet.

## Open checks (phase 0)
- Morphology row count: 54,395 vs 72,257.
- Roman-script coverage (38,569 rows in the current build).
- Train/validation/test policy, and a train-only tokenizer development sample.
