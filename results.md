# Testing "High-Mode Spectral Writes" on Qwen3.5-2B-Base (30 Dec 2026)

Source: github.com/danveloper/high-mode-spectral-writes, commit ef60817. Run on the MacBook Pro (M5 Pro, 48 GB), free. No edited model was saved.
Scripts: `run_bands.py`, `run_writes.py`, `run_people.py` (this folder). Raw output: see the last section.

## Short version
1. **The five "ability bands" are real on this model.** Reproduced, and controls do not show them.
2. **The bands did not help with writing facts.** Protecting random directions, or none, worked equally well. The useful part was the "key lock".
3. **The facts attached to the sentence, not the person.** Ask the same question about somebody else and the model mostly gives the same answer.
4. **Adding counter-examples (other people, other answers) only partly fixed that**, and cost recall. See section 3.
5. Not tested: the author's 27B and 30B results.

## 1. Finding the bands
A band is a group of 96 of the model's 2,048 internal directions. "Selectivity" is the damage to a band's own ability when it is switched off, divided by the average damage to the others (negative damage counted as zero, which matches the author's JSON).

| Run | Hits, test | Selectivity, test | Hits, fresh wording | Selectivity, fresh |
|---|---|---|---|---|
| Author, published | 5/5 | 11.80 | 5/5 | 9.37 |
| Ours, layers 6-21 (as in the author's JSON) | 5/5 | 10.52 | 5/5 | 6.66 |
| Ours, layers 4-22 (released script's default) | 5/5 | 8.20 | 5/5 | 6.86 |
| Standard PCA (author: 1/5, 0.46 on test) | 1/5 | 1.05 | 1/5 | 0.98 |
| Random bands, 3 runs | 0-2/5 | 0.52-1.48 | 1/5 | 0.74-0.96 |
| Shuffled ability labels, 3 runs | 0-1/5 | 0.84-1.43 | 0-1/5 | 0.79-1.77 |

- Bootstrap (rotation held fixed): test 5/5 throughout the 95% range, selectivity 6.7-15.7. Fresh wording: 3-5 hits, selectivity 2.5-9.7. It has only 8 questions per ability.
- The probe file's docstring says fit and test use disjoint templates. They do not: 11/20 reasoning, 10/20 recall and 9/20 lexical test prompts are near copies (similarity above 0.7) of fitting prompts, e.g. "The capital city of Japan is" / "...France is". Fresh wording is the fairer column.
- Recall band off: recall margin falls 68% (test) and 60% (fresh), but accuracy only 100% -> 80%, and 75% -> 75%. Switching off the semantic or lexical band also cuts the recall margin by 33-47%. Recall is concentrated there, not confined there.

## 2. Writing 64 made-up facts about "Alex Rivera"
Same facts, layers (15 MLP output matrices), optimiser and stop rule (training loss 0.15, at most 30 steps per batch of 16) for all. Learning rate 1e-4 unless stated; it was the better of two for nearly every full-matrix version.
- **Exact**: the right answer is the model's top choice on a reworded question.
- **Two-choice**: right answer beats one wrong answer. This is the author's measure; guessing gives about 50%.
- **Disturbance**: change in next-word predictions on unrelated text (KL, lower is better).
- **Wrong person**: gives Alex's answer when asked about "Priya Nolan" (60 of the questions).

| Version | Exact | Two-choice | Disturbance, plain text | Disturbance, clinical text | Wrong person |
|---|---|---|---|---|---|
| Before writing | 15.6% | 59.4% | 0 | 0 | 13.3% |
| Repo's method (bands protected + key lock) | 75.0% | 96.9% | 0.149 | 0.193 | 73.3% |
| Random directions protected + key lock | 73.4% | 95.3% | 0.125 | 0.168 | 75.0% |
| Key lock only | 75.0% | 96.9% | 0.125 | 0.158 | 76.7% |
| Bands protected, no key lock | 62.5% | 96.9% | 0.367 | 0.335 | 63.3% |
| Plain training, neither | 65.6% | 95.3% | 0.326 | 0.317 | 66.7% |
| Write inside the recall band only | 65.6% | 90.6% | 0.302 | 0.378 | 60.0% |
| LoRA rank 16, lr 5e-4 | 25.0% | 85.9% | 0.711 | 0.574 | 26.7% |
| LoRA rank 16, lr 2e-3 | 28.1% | 92.2% | 0.669 | 0.658 | 35.0% |

At lr 3.5e-4 (the repo's default) all full-matrix versions except recall-only disturbed the model several times more, for no better exact recall. There the band-protected version kept slightly more probe accuracy (93 vs 89 random and 88 key lock only on test; all 95 on fresh wording): weak evidence for a small benefit. LoRA at 5e-3 broke the model.

The key lock blocks changes along the input patterns ordinary text uses most, plus those of earlier fact batches.

"0.00000 protected drift" is guaranteed by the arithmetic before rounding and is not evidence that behaviour is unchanged. After rounding to the stored bf16 weights the drift here was 0.084, out of a total change of 6.27 (1.3%).

## Limits
- One small model, one fact set, one seed for LoRA and random bands. One fact is 1.6 points, so 75.0 vs 73.4 is a tie, and 75 vs 65.6 is only 6 facts.
- Fitting takes 3-7 updates per batch in most versions, so small differences in disturbance may just reflect one extra update.
- Not the author's exact recipe (6 abilities, width 128, 8 fixed steps, 27B/30B). No benefit from the bands at 2B does not rule one out there.
- LoRA was lightly tuned (three learning rates, our own simple version). Do not read this as "LoRA is bad".
- "Wrong person" was measured with no counter-examples in training, for any method. The questions also contain cues beyond the name.

## 3. Follow-up: do facts stay with the right person? (30-31 Dec 2026)
Script `run_people.py`. Same model, key lock on, learning rate 1e-4 unless noted. Training text = Alex's 64 facts plus counter-examples: Ben and Carla with their own different answers, and/or eight other people with "[not recorded]". Then 60 held-out reworded questions are asked about each person. "Unseen" = four names never used in training.

| Trained on | Alex gets own answer | Ben own | Carla own | All three right on the same question | Unseen people given Alex's answer | Unseen people told "[not recorded]" | Disturbance, plain text |
|---|---|---|---|---|---|---|---|
| Nothing (base) | 17% | 5% | 0% | 0% | 15% | 0% | 0 |
| Alex only | 77% | 0% | 0% | 0% | 75% | 0% | 0.123 |
| Alex + unrelated facts | 72% | 0% | 0% | 0% | 71% | 0% | 0.189 |
| Alex + Ben | 53% | 52% | 0% | 0% | 40% | 0% | 0.332 |
| Alex + Ben + Carla | 45% | 35% | 42% | 11.7% | 25% | 0% | 0.398 |
| Alex + "not recorded" people | 50% | - | - | - | 35% | 51% | 0.329 |
| All of these | 40% | 33% | 33% | 10.0% | 19% | 22% | 0.492 |
| All, found bands protected | 47% | 35% | 35% | 15.0% | 19% | 25% | 0.459 |
| All, plain training (no key lock) | 20% | 13% | 23% | 1.7% | 9% | 40% | 0.808 |
| All, LoRA rank 16, lr 5e-4 | 5% | 7% | 3% | 0% | 5% | 50% | 1.084 |

- **Some binding, not reliable.** With three people trained, each person's own answer scores highest of the three on 48-55% of questions; guessing gives 33%.
- **Counter-examples cost recall.** With "not recorded" examples Alex's own answers fall from 77% to 50%, and he is wrongly "not recorded" on 35%. Unseen people still get his answer 35% of the time.
- **More data alone does nothing.** Unrelated facts left the leak at 71%.
- **Bands still not shown to help:** 15.0% vs 10.0% all-three-right is 9 questions vs 6.
- **Limits:** one seed per version, one question = 1.7 points. Each "not recorded" person was trained on about 1 in 8 of the questions. Some swapped sentences keep Alex's other details. LoRA hit the step limit in two of four batches and was not tuned here.
- **Correction made during the run:** scoring first looked for " [not recorded]" while the training text ended "[not recorded]." and the tokenizer merges the last two characters, so correct answers could not count. Fixed (one line) and all 9 versions rerun; the table is from the rerun.

## Practical takeaway
Do not store person-specific facts directly in model weights this way: even with counter-examples, facts reach the wrong person far too often. Keep dynamic per-person facts in context or an external store, while remembering the key lock as a cheap way to reduce side effects on unrelated text.

## Files and what was left out
Left out of git: raw per-run JSON logs (`bands.json`, `writes.json`, `people.json`), two fitted-band files `basis_rotation_{json,script}_layers.pt` (7.9 MB each, `run_bands.py` recreates them), the Python environment, the third-party clone (public on GitHub), and the public `Qwen3.5-2B-Base` weights (4.5 GB, Hugging Face cache).
