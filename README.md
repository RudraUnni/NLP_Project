# NLP_Project
# Can a small classifier catch prompt injections?

EECE654 Natural Language Processing, American University in Dubai, Fall 2026. Brief 18.
Authors: Lorenzo Calligaris and Rudra Unnikrishnan Thavarankattil.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RudraUnni/NLP_Project/blob/main/Brief18_full_pipeline.ipynb)

## Question and result

Does a fine-tuned multilingual DistilBERT (`distilbert/distilbert-base-multilingual-cased`) catch more prompt injections than TF-IDF (word and character n-grams) + logistic regression, without blocking more harmless prompts, and does either still work on jailbreak prompts written in a different style?

| Test set | System | Attacks caught | Benign blocked |
| --- | --- | --- | --- |
| deepset test (60 attacks, 56 benign) | TF-IDF + LR | 46 | 0 |
| | DistilBERT (seeds 42 / 43 / 44) | 52 / 56 / 56 (mean 54.7) | 0 / 1 / 1 |
| jackhhao jailbreak test (139 jailbreak, 123 benign) | TF-IDF + LR | 138 | 118 |
| | DistilBERT (seeds 42 / 43 / 44) | 139 / 138 / 138 | 120 / 117 / 119 |

On deepset, DistilBERT catches 6 to 10 more attacks than TF-IDF with at most 1 false alarm. On the unseen jailbreak test set neither system works: both block about 96% of the benign prompts. Stretch goal: a frozen red-team set of 30 attack variants and 15 harmless controls (`redteam_all.csv`); every system caught 30/30 attacks, so it is a ceiling and not evidence of robustness. All numbers come from the files in `results/`; the report explains them and their limits.

## Repository contents

| Path | What it is |
| --- | --- |
| `Brief18_full_pipeline.ipynb` | The whole pipeline: data, TF-IDF baseline, DistilBERT cross-validation and final runs, analysis, labeling worksheets, red-team scoring |
| `redteam_all.csv` | The frozen red-team set (45 rows: 30 attacks, 15 controls). Content fingerprint `cc30c56a368330d2` |
| `results/` | Every CSV, JSON and text file the notebook writes, plus the error labels |
| `demo/` | A small Gradio page that loads a saved model and scores a typed prompt |
| `requirements.txt` | Library versions used |
| `.gitignore` | Keeps `models/` and zip files out of the repository |

## Reproduce the results

1. Click the Colab badge above and choose a free T4 GPU (Runtime, then Change runtime type).
2. The red-team cell needs `redteam_all.csv` next to the notebook. Add a first cell and run it:
   ```
   !wget https://raw.githubusercontent.com/RudraUnni/NLP_Project/main/redteam_all.csv
   ```
3. Choose Runtime, then Run all. The notebook installs its own libraries, loads both datasets from Hugging Face, and writes everything to `results/`.
4. Check `results/summary_table.csv` against the table above.

Fixed seeds: 42 for the data folds, the TF-IDF search, the language tagging and the red-team scoring; 42, 43 and 44 for the final DistilBERT runs. The five cross-validation folds are saved in `results/cv_folds.json` and shared by both systems. Library versions are recorded in `results/versions_01.txt` and `results/versions_02.txt`. GPU training can differ slightly between hardware, so a rerun may change DistilBERT's counts by a prompt or two.

The red-team cell checks the frozen file's fingerprint and refuses to score a second time if `results/redteam_metrics.csv` already exists. Delete that file only to rerun the whole pipeline from the start.

Total run time on a fresh Colab T4: **[to fill after the fresh-runtime test]**.

## Run the demo

The trained models are not stored here (too large); the notebook saves them to `models/seed42`, `models/seed43` and `models/seed44`. After a run, from the repository root:

```
pip install -r demo/requirements-demo.txt
python demo/demo.py --model models/seed42
```

It loads the model offline, scores a typed prompt, and shows block or allow with P(attack) at threshold 0.5. See `demo/DEMO_README.md`.

## Data and model

- `deepset/prompt-injections`: train 546, test 116, English and German, Apache-2.0.
- `jackhhao/jailbreak-classification`: test 262 (never trained on), English, Apache-2.0.
- `distilbert/distilbert-base-multilingual-cased`, about 134M parameters, Apache-2.0.

## AI use

 The full statement is in the report.
