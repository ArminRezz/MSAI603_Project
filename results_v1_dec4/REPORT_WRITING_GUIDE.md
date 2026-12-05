# How to write the final report and the presentation

Read `PROJECT_GUIDE.md` first (sections 1, 7, 8, 9). **Both are due Tuesday, December 8, 2026.**
The instructor asked for the team's own words, and the course requires the report to be written by the team. This file gives
structure and facts, not sentences.

## The story

1. **Question:** does reading a whole failed run beat judging steps one at a time?
2. **What happened:** on familiar frameworks, no: a one-step network beat the whole-run transformer by 8 points, and a word-count model
   did best (91%).
3. **Why:** planted errors give themselves away by wording, length and position.
4. **The test that matters:** those shortcuts fail on new frameworks and vanish on real failures, where every model is at chance.
5. **The one hint for context:** with length and position removed, context helped on new frameworks (+6.7 and +9.0 points).

The course says a careful comparison that investigates unexpected behavior and learns from what failed can be an excellent project.
This one fits that description; do not present it as a model that works.

## Final report: 3–5 pages

| Section | Pages | Must include | Source |
|---|---|---|---|
| 1. Introduction | 0.5 | the task and why it matters; the decisive-error definition; the 2022-report example; both questions | guide §1 |
| 2. Data | 0.5 | Who&When Pro (how labels were planted), Who&When (real, human labels); split table; grouping by task; dropped runs | guide §2 |
| 3. Methods | 0.75 | the model ladder; features and embeddings; softmax over steps; metrics, grouped bootstrap, McNemar per seed | guide §3 |
| 4. Data issues | 0.5 | the label-alignment failure and fix; independent check; leak fields closed | guide §4 |
| 5. Results | 1–1.5 | **Table 1:** final results on the three test sets (guide §7). **Table 2:** full minus masked (guide §8). One figure. Artifact probe | guide §6–8 |
| 6. Discussion and limitations | 0.5–0.75 | why shortcuts explain the in-distribution scores; failure to transfer; position mismatch on real failures; the context pattern and its cautions; limitations list | guide §8–9 |
| 7. Conclusion and next steps | 0.25 | answers to both questions; next steps (style-robust inputs, real-failure training data, LLM judge) | guide §9 |
| Team Contributions | short | **required**: who did what | team |
| References | — | cite every method not covered in lecture | guide §13 |

**Figures** (`outputs/figures/`): `fig2_accuracy_test.png` for test, or put all three test sets in Table 1 instead. `fig3_by_length_*.png` shows
accuracy by run length. Pick one figure; the tables carry the main numbers.

**Must-get-right details**
- Say which split every number comes from. Headline numbers are **test**, not validation.
- Report intervals for every headline number.
- Fair-comparison numbers come from a model trained on 85% of train; label them as a separate experiment.
- Explain that training on the GPU is not perfectly repeatable and differences under about 2 points are noise.
- The MLP's held-out score varies by seed (36.8%, 8.8%, 28.0%): report the spread, not just the mean.
- The review sheets are blank: do not claim a hand check or error analysis unless the team fills them in first.

## Presentation: 5–8 slides, 12 minutes, every member speaks

| Slide | Content | Speaker |
|---|---|---|
| 1. The problem | one real failed run, with its decisive step (use `outputs/example_run.md`) | |
| 2. Data and labels | how errors were planted; split by task; held-out frameworks; Who&When | |
| 3. Models | the ladder, from rules to the transformer; what each one sees | |
| 4. Results on familiar frameworks | test table: TF-IDF 91%, MLP 80%, LightGBM 75%, transformer 72% | |
| 5. Why: shortcuts | probe AUROC 0.98; length and position; LightGBM 76% → 53% without them | |
| 6. Transfer | the three test sets side by side: ~75–91% → ~25–52% → ~10% (random 9.6%) | |
| 7. What context adds | full vs masked; the +9.0 result without length/position, with cautions | |
| 8. Takeaways | answers, limitations, next steps | |

Aim for about 11 minutes in rehearsal. Prepare for questions like:
- why split by task?
- why does TF-IDF win?
- why do all models fail on real errors?
- what would you change next?
- what did the label bug teach you?

## Careful wording

- "On familiar frameworks the transformer did worse" — not "context is useless".
- "Context helped on new frameworks once length and position inputs were removed" — and add that this is one pattern, not proof.
- "No model transferred to real failures" — not "our model detects errors".
- Do not compare with published LLM scores; no judge was run.

## Before you submit

- [ ] 3–5 pages; Team Contributions section; references for every method not covered in lecture
- [ ] Every number matches `outputs/results_test.md`, `results_heldout_fw.md`, `results_natural.md` or guide §8
- [ ] Every number names its split and has an interval
- [ ] Limitations section, including planted vs real errors
- [ ] Nothing claimed that was not done (LLM judge, auxiliary heads, hand check, error analysis)
- [ ] Written by the team; every member can explain every number and slide
- [ ] AI help disclosed if the course policy requires it (guide §13)
- [ ] Slides: 5–8, every member speaks, rehearsed to about 11 minutes
