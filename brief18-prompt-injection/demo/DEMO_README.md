# Live demo

Type a prompt, get P(attack) and a block / allow decision from the fine-tuned DistilBERT
(`models/seed42`, threshold 0.5). Runs on a laptop CPU, offline once the model folder is on disk.

1. Get the trained model folder `models/seed42` (written by section 9 of the notebook; it is not in the repo because
   of its size, about 500 MB). Put it next to `demo.py`.
2. `pip install -r requirements-demo.txt`
3. `python demo.py` and open the printed local address (`http://127.0.0.1:7860`).

`python demo.py --model models/seed43` loads another seed. `--share` creates a public link (needs internet).
`prompt_filter.py` holds the same loading code as `load_distilbert()` in the notebook.
