# High-mode spectral writes recreation

Full write-up and evaluation tables: [`results.md`](results.md).

## What was claimed

- **Author claims** ([`danveloper/high-mode-spectral-writes`](https://github.com/danveloper/high-mode-spectral-writes), commit `ef60817`): models separate internal directions into selective "ability bands" (such as a "recall band"), and protecting those bands while writing new facts lets you edit model knowledge without hurting other skills.

## What we ran

All three scripts ran on **Qwen3.5-2B-Base** on an Apple-silicon MacBook Pro (48 GB):
1. `run_bands.py` — searched for the 5 ability bands (layers 6–21 and 4–22) vs standard PCA, 3 random bands, and 3 shuffled-label controls.
2. `run_writes.py` — wrote 64 made-up facts about "Alex Rivera" into 15 MLP output matrices, comparing protecting the found bands, protecting random directions, key-lock only, plain training, recall-band-only, and LoRA.
3. `run_people.py` — follow-up adding counter-examples (Ben and Carla with different answers, plus eight "[not recorded]" people) and checking 60 held-out reworded questions for each person and 4 unseen people.

## What held up (and limits)

- **Half held up (we ran):** the 5 ability bands are real on Qwen3.5-2B (**5/5 hits**, selectivity **10.52** test / **6.66** fresh wording vs **0–2/5** random and shuffled controls).
- **Did not help for writing facts (we ran):** protecting the bands tied with protecting random directions or key-lock only (**75.0%** vs **73.4%** vs **75.0%** exact recall). The useful piece was the **key lock**, which reduced disturbance on unrelated text (`0.326 → 0.125`).
- **Facts leaked across people (we ran):** asking about "Priya Nolan" returned Alex's answer **73.3%** of the time. With three people + "[not recorded]" counter-examples, all three people got their own answer on the same question only **10.0–15.0%** of the time, and unseen people still received Alex's answer **19–35%** of the time.
- **Not tested:** the author's 27B and 30B runs or exact 6-ability width-128 recipe.
- **Limits:** one small model, one fact set, mostly one seed per version (1 fact ≈ 1.6 pts); LoRA was only lightly tuned; author's fit/test probes had near-duplicate templates (fresh wording is the fairer column); corrected a trailing-period tokenizer bug in `run_people.py` and reran all 9 variants.

## What it cost

**$0.** Ran locally on the MacBook Pro.

## Files & how to rerun

- `run_bands.py`, `run_writes.py`, `run_people.py` — the three experiment scripts.
- `results.md` — full tables, corrections, and limits.

Large or local-only files not stored in git: raw per-run JSON logs (`bands.json`, `writes.json`, `people.json`), two fitted-band `.pt` files (`basis_rotation_{json,script}_layers.pt`, 7.9 MB each, recreated by `run_bands.py`), the third-party clone, and the public `Qwen3.5-2B-Base` weights (4.5 GB).
