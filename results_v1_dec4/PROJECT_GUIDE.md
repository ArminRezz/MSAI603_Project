# Project guide: finding the decisive error step in failed AI-agent runs

MSAI 603, Fall 2026. This guide explains the whole project folder and its **final results** to someone who has not seen it before,
so they can write the **final report (3–5 pages) and the presentation (5–8 slides), both due Tuesday, December 8, 2026**.
You do not need to run any code.

**Short on time?** Read sections 1, 7, 8 and 9. To plan the writing, follow `REPORT_WRITING_GUIDE.md`.

---

## 1. The project in one minute

Teams of LLM "agents" work on a task step by step, and every step is logged. When the run fails, someone has to read the
log and find the step that caused the failure. We train models to find it automatically.

- **Input:** one failed run, which is a list of steps.
- **Output:** a score for each step. The highest-scored step is the model's guess.
- **Correct answer:** the *decisive error step*, the earliest step whose correction would have made the run succeed.

**Main question:** does a model that reads each step *in the context of the whole run* find the decisive step better than
models that judge each step *on its own*?
**Second question:** does a model trained on planted errors work on agent frameworks it never saw, and on real (natural) failures?

Example (made up): the planner asks for 2023 and 2024 reports, and the searcher fetches 2024 and then **2022**. The 2022 fetch
looks normal alone, and is wrong only compared with the earlier request. That is why context might help.

**The answers, in short**
1. **Context did not help on our main test set.** The whole-run transformer was 8 points *below* a one-step neural network (MLP).
2. **The planted errors give themselves away** by wording, length and position, so models score 75–91% on familiar frameworks.
3. **That skill does not transfer.** On unseen frameworks scores roughly halve, and on 181 real failures every model is at chance.

---

## 2. The data

**Who&When Pro, text split** (Hugging Face `Leoxx/whowhen_pro`, CC BY 4.0): 6,257 failed runs, 8 agent frameworks, 16 benchmarks.
The dataset authors took runs that succeeded, replayed each one to a chosen step, replaced that step with one planted mistake and
let the agents continue. If the run then failed, it was kept, so the planted step is the decisive error by construction.

**Who&When** (Hugging Face `Kevin355/Who_and_When`): 184 real failures labeled by people, in two subsets (58 hand-crafted systems,
126 automatically generated systems). Used **only as a final test**, never for training or tuning.

| Fact | Value |
|---|---|
| Runs kept | 6,051 of 6,257 (37,814 steps); Who&When 181 of 184 (3,985 steps) |
| Steps per run | median 4, mean 6.2, maximum 31; Who&When median 10 (algorithm) and 36 (hand-crafted), maximum 129 |
| Where the decisive step falls (0 = first, 1 = last) | median 0.83 overall (0.88 in training); **Who&When 0.33** |
| Error types | 14 in this split |
| Dropped | 206 runs whose label blames several agents at once (204 debate, 2 dylan); 3 Who&When runs whose label points past the end of the log |
| Two accepted answers | 109 macnet runs list two correct steps; either counts |

| Split | Runs | Contents |
|---|---|---|
| Train | 3,532 | smolagents, mathchat, alfagent, macnet, dylan, metagpt |
| Validation | 721 | same frameworks; used to choose models |
| Test | 746 | same frameworks; scored once at the end |
| Held-out frameworks | 1,052 | magentic-one (811) and debate (241); never seen in training |
| Natural failures | 181 | Who&When; never seen in training |

Splits are made **by task**: one successful run produces several failed variants with the same early steps, so a random split would put
near-copies in both train and test. Identical and near-identical tasks always stay together. No Who&When task appears in train, val or
test (34 resemble held-out-framework tasks).

Examples: `outputs/example_run.md`; statistics: `outputs/data_stats.md`; figure: `outputs/figures/fig1_data.png`.

---

## 3. The models

| Model | What it sees | How it works |
|---|---|---|
| Random, first step, last step, first tool error, positional prior | position or error flags | fixed rules; the prior is the relative position most often labeled in training |
| Logistic regression | 12 hand-built features of one step, plus agent and step type | weighted sum |
| LightGBM LambdaRank | same features | boosted trees that rank the steps of a run |
| TF-IDF | the words of one step | logistic regression on word counts; also the *artifact probe* |
| Per-step MLP | one step's sentence embedding, the task and the features | small neural network, one step at a time |
| **Hierarchical transformer** | the same inputs for every step at once | 2-layer transformer; every step attends to every other step |

- Features: relative position, step index, run length, is-first, is-last, step length, error field, error words, is-final-answer,
  has-code, agent handoff, word overlap with the task.
- Embeddings: frozen `all-MiniLM-L6-v2`, 384 numbers per step.
- Neural training: softmax over a run's steps (exactly one correct step), AdamW, early stopping on validation, 3 seeds. Main settings were
  fixed in advance: 2 layers, width 256, 4 heads, dropout 0.1, learning rate 3e-4.
- **Metrics.** *Top-1*: the first guess is right (main metric). *Top-3*, *within-1* (at most one step off), *MRR* (average of 1/rank).
  Intervals: 95% bootstrap that resamples whole task groups. Paired tests: bootstrap difference, and McNemar for each seed.

---

## 4. What was done, in order

1. **First run** finished without errors, but its label-alignment table showed the labels were badly matched.
2. **The problem:** each framework writes labels differently (`step`, `round` + `position`, `stage`, `"7.1"`, a list of agents). The first
   builder guessed one generic numbering rule and matched **0%** of labels in six of eight frameworks, silently dropping 2,670 runs (43%).
   In smolagents it counted the user's prompt as a step, putting 826 labels one entry off.
3. **The fix:** an explicit rule per framework, and an independent script (`src/check_build.py`) that re-derives every label from the raw
   file. All 6,051 labels match; where the dataset flags the planted step, the flags agree.
4. **Leaks closed:** raw fields such as `is_injected`, `phase` and `injection_via` reveal the answer; models only see an approved list of
   text fields. magentic-one's `ledger` was also excluded (it marked every planted final step). A leak table checks every agent and step-type
   value: none is the labeled step 90% of the time or more.
5. **Main models** trained and evaluated on validation; repeated from a clean copy with the same results.
6. **Follow-ups on validation:** equal-text TF-IDF, style normalization, LightGBM without length/position, and a **fair comparison** of three
   networks with equal tuning (section 8).
7. **Who&When prepared:** step numbering confirmed by agent match (97.6% and 94.5% of usable runs at the labeled step; no other offset
   above 29%).
8. **Final scoring, once,** after the December 3 freeze: test, held-out frameworks and Who&When (December 4).

---

## 5. Validation results (721 runs; used to choose models)

| Model | Top-1 [95% interval] |
|---|---|
| TF-IDF | 90.8% [88.0, 93.6] |
| Per-step MLP | 83.9% [80.7, 87.2] |
| LightGBM | 78.8% [75.4, 82.2] |
| Hierarchical transformer | 75.0% [70.8, 79.1] |
| Logistic regression | 52.7% [45.4, 59.1] |
| Last step | 46.3% [39.2, 52.0] |
| Random | 26.2% [23.2, 28.5] |

Full tables: `outputs/results_val.md`. Validation was also used for early stopping, so these are slightly optimistic. **Use the test numbers
(section 7) as the headline.**

---

## 6. Two findings from validation that shape everything else

**Planted steps give themselves away.** The TF-IDF probe sees one step's words and nothing else, yet separates planted from normal steps
with **AUROC 0.984** (test 0.981). Our plan set 0.95 as the danger line. Simple style normalization barely helped (0.983 → 0.971).

**Length and position carry much of the signal.** LightGBM falls from 75.9% to 61.7% without step length, to 67.7% without position and to
52.5% without both (fair-comparison setup). In 4-step mathchat runs, the last step's median length is 486 characters when it is planted and
1,304 when it is not.

---

## 7. Final results (scored once, December 4, 2026)

Files: `outputs/results_test.md`, `results_heldout_fw.md`, `results_natural.md`.

| Model | Test (746 runs) | Held-out frameworks (1,052) | Who&When natural (181) |
|---|---|---|---|
| Random step | 26.2% [24.9, 27.6] | 20.9% [20.1, 21.8] | 9.6% [9.0, 10.4] |
| First step | 5.5% [3.4, 7.7] | 12.6% [10.3, 14.9] | 11.6% [7.0, 16.2] |
| Last step | 48.0% [44.0, 52.3] | 43.2% [39.7, 46.6] | 3.9% [1.1, 6.7] |
| First tool error | 39.9% [35.8, 44.4] | 41.1% [37.5, 44.5] | 11.6% [7.7, 16.2] |
| Positional prior | 47.8% [43.8, 52.0] | 42.8% [39.3, 46.5] | 3.0% [1.1, 5.3] |
| Logistic regression | 54.6% [51.0, 58.6] | 37.0% [33.5, 40.6] | 5.5% [2.3, 9.2] |
| LightGBM | 74.5% [70.9, 78.5] | 39.9% [36.7, 42.8] | 9.9% [6.0, 14.2] |
| **TF-IDF** | **90.8%** [87.9, 93.4] | **51.6%** [48.3, 54.8] | 1.7% [0.0, 3.8] |
| Per-step MLP | 80.1% [76.2, 83.8] | 24.6% [22.5, 26.7] | 11.0% [7.8, 14.5] |
| Hierarchical transformer | 72.1% [68.6, 75.5] | 43.2% [40.0, 46.6] | 10.1% [7.3, 13.4] |

### Test: same picture as validation
- Ranking unchanged: TF-IDF > MLP > LightGBM ≥ transformer. Test and validation agree, so model choice did not overfit validation.
- **Transformer vs MLP: −8.0 points [−11.1, −5.0]**, McNemar p < 0.0001 for all three seeds.
- Transformer vs LightGBM: −2.5 [−6.4, +1.4], p = 0.021, 0.327, 0.615 by seed: **not settled**.
- Probe AUROC 0.981.

### Held-out frameworks: the learned shortcuts break
- Every learned model drops sharply. TF-IDF stays best at 51.6%; the probe's AUROC falls from 0.98 to **0.71**, so the wording cues are
  specific to the training frameworks.
- The transformer (43.2%) only equals the "last step" rule (43.2%). On magentic-one, the **positional prior (55.6%) beats every learned model**.
- **The MLP collapses and is unstable:** 36.8%, 8.8% and 28.0% for its three seeds (mean 24.6%, near random 20.9%). The transformer is
  stable (41.3–44.4%) and beats the MLP by 18.6 points [16.3, 21.4]. So the one-step MLP's advantage did not survive a new framework.
- By framework: debate — TF-IDF 68.5%, transformer 26.6%, MLP 7.7%; magentic-one — prior 55.6%, transformer 48.1%, TF-IDF 46.6%.

### Natural failures: nothing transfers
- **Every model is at chance.** Random is 9.6%; the best is 11.6% (first step, first tool error), the MLP 11.0%, the transformer 10.1%.
  The intervals overlap random (181 runs, so about ±4 points).
- **TF-IDF scores 1.7%, below random**: the words it learned point away from real errors.
- Real errors come **early** (median relative position 0.33) while planted ones came late (0.88), so position-based rules fail
  (last step 3.9%, prior 3.0%).
- Hand-crafted runs are long (median 36 steps) and all models are near 4% there. Positions beyond 30 steps had to reuse the last trained
  position, which may also hurt.

---

## 8. Fair comparison: what does context itself add?

The main transformer and MLP differ in more than context (how they receive the task, the network shape). So we compared three networks
with **identical inputs, equal tuning (6 settings each) and 3 seeds**, trained on 85% of train with the other 15% for early stopping:
the **full transformer**, a **masked transformer** (the same network, but each step sees only itself and the task) and the **MLP**.
*Full minus masked* is the cleanest measure of what context adds. Five input versions: short text, long text, style-normalized text, and the
last two without length/position inputs ("no struct").

**Full minus masked, in points [95% interval]**

| Input | Validation | Test | Held-out frameworks | Who&When |
|---|---|---|---|---|
| Short text | −1.9 [−3.6, −0.2] | −3.8 [−6.1, −1.6] | −7.8 [−10.4, −5.2] | +3.5 [+0.9, +6.4] |
| Long text | −0.5 [−2.2, +1.2] | +0.8 [−1.0, +2.4] | −8.3 [−10.7, −5.9] | −0.7 [−3.6, +1.9] |
| Style-normalized | +0.8 [−1.0, +2.8] | −0.6 [−2.4, +1.2] | −1.2 [−3.8, +1.2] | +0.4 [−2.1, +2.8] |
| Long text, no struct | +1.7 [+0.2, +3.2] | +2.2 [+0.7, +3.8] | **+9.0 [+6.8, +11.1]** | −5.3 [−8.5, −2.3] |
| Style-normalized, no struct | +1.1 [−0.2, +2.6] | +0.6 [−0.8, +2.0] | +6.7 [+4.2, +9.0] | −2.8 [−5.6, +0.2] |

**Top-1 of each network, test / held-out**

| Input | Full | Masked | MLP |
|---|---|---|---|
| Short text | 72.5 / 26.8 | 76.4 / 34.6 | 79.3 / 31.9 |
| Long text | 77.2 / 28.2 | 76.5 / 36.5 | 80.7 / 35.9 |
| Style-normalized | 75.9 / 25.5 | 76.5 / 26.7 | 82.2 / 26.1 |
| Long text, no struct | 78.2 / 46.1 | 76.0 / 37.0 | 77.4 / 45.4 |
| Style-normalized, no struct | 79.7 / 33.0 | 79.0 / 26.4 | 80.9 / 33.0 |

LightGBM in this setup: 73.1% test, 36.1% held-out. TF-IDF (long text): 91.0% test, 51.2% held-out.

**What it shows**
- **On familiar frameworks, context changes accuracy by a few points either way**, about the size of retraining noise.
- **The one consistent pattern:** with length and position inputs removed (long text, no struct), context helps in validation, test and,
  most clearly, held-out frameworks (+9.0). With those inputs present, context *hurts* on held-out frameworks (−7.8, −8.3). One reading:
  without easy shortcuts, the transformer uses relations between steps, and that transfers better. This is a pattern worth reporting,
  not proof. In that setting the MLP is level with the full transformer (45.4% vs 46.1% on held-out).
- **On real failures, no version works**, so context cannot help there.

**Cautions**
- Many comparisons, no multiple-testing correction; intervals reflect which tasks were sampled, not seed-to-seed variation.
- Training is not perfectly repeatable on the Mac GPU: retraining moved transformer validation scores by up to 1.9 points (MLP and
  TF-IDF repeated exactly). Treat differences under about 2 points as noise. These are the numbers from the final run (`x03`), the
  only run with test predictions; an earlier run (`x01`) gave somewhat different validation numbers, so do not quote it.
- Every network chose the largest learning rate and dropout tried, so better settings may exist.
- Even without length/position inputs, the full transformer can count how many steps a run has.

---

## 9. What the final report can and cannot say

**Supported**
- A verified pipeline; a serious label-alignment error found and fixed, with what we learned (check alignment tables, verify independently).
- On familiar frameworks, the whole-run transformer is **worse** than a one-step MLP (test −8.0 points) and not clearly different from
  LightGBM.
- Planted errors are recognizable from one step's wording (AUROC 0.98), length and position. High in-distribution accuracy therefore does
  not mean a model understands failures.
- Those cues are framework-specific (AUROC 0.71 on new frameworks) and **do not transfer to real failures**, where every model is at chance.
- Context helped on new frameworks only when length and position inputs were removed (+6.7 and +9.0 points), and hurt otherwise.

**Do not say**

| Avoid | Why |
|---|---|
| "Context helps" or "context doesn't help", without qualification | it depends on the inputs and the test set (section 8) |
| "Our model can find real errors" | all models are at chance on Who&When |
| "We beat frontier LLMs (about 70%)" | different data; no LLM judge was run |
| "Runs are dozens of steps" / "random is a few percent" | median 4 steps; random 26% on test |
| "18 error types" | this split has 14 |
| "Splits were frozen before modeling" | they were rebuilt once after the first run, before any test scoring |
| "We hand-checked labels" or "error analysis showed…" | the review sheets are still blank |
| Any number from `backup_run1/`, or from `outputs/experiments/results.csv`, `paired.csv` or `val_preds.pkl` (an earlier x01 run) | wrong labels; superseded by the final run. The code that wrote those x01 files has been removed |

**Limitations to state**
- Planted errors differ from real ones; this is the central limitation and also our main finding.
- Small groups: metagpt (13 test runs), dylan (20); Who&When 181 runs (about ±4 points).
- smolagents is 73% of test, so test mostly reflects one framework.
- Neural models saw at most 350 characters per field in the main setup; positions past 30 steps were never trained.
- Limited tuning; GPU training not perfectly repeatable.
- smolagents and alfagent labels rest on the numbering rule plus a wording test; the dataset has no flag for them.

**Not done:** LLM judge and cost comparison, auxiliary agent/error-type heads, an in-model style "shift guard", contradiction feature,
learning curve, calibration, most component ablations, hand check and error analysis.

---

## 10. Work still waiting for people

| File | Task | Use in the report |
|---|---|---|
| `outputs/review/hand_check_30.csv` | Read 30 runs: is the labeled step really the error? does it look unnatural? | label-quality evidence |
| `outputs/review/error_analysis_50.csv` | Sort 50 wrong transformer guesses (validation) into categories | the planned error analysis |

Both open in Excel or Google Sheets; judgment columns are blank on purpose. If they are not filled in, list them as not done.

---

## 11. Folder map

| Path | What it is |
|---|---|
| `PROJECT_GUIDE.md`, `REPORT_WRITING_GUIDE.md`, `README.md` | this guide; how to write the report and slides; technical instructions |
| `run_all.sh`, `requirements.txt`, `requirements-lock.txt` | run everything; packages; exact versions used |
| `src/common.py` | shared parsing and metrics |
| `src/s01_download.py` → `s02_build.py` → `check_build.py` | download; build steps, labels and splits; independent check |
| `src/s03_baselines.py`, `s04_embed.py`, `s05_neural.py` | rules and feature models; sentence embeddings; MLP and transformer |
| `src/s06_report.py` | results tables, tests and figures for one split |
| `src/s07_natural.py` | Who&When: build and predict |
| `src/x00_…`, `x01_…`, `x03_…` | fair comparison (`x03` produced the final numbers) |
| `src/x02_review_sheets.py` | review sheets |
| `outputs/results_val.md`, `results_test.md`, `results_heldout_fw.md`, `results_natural.md` | **results**; each includes the fair comparison |
| `outputs/results_fair_*.csv`, `results_*.csv` | the same tables as data |
| `outputs/figures/` | fig1 data; fig2 accuracy, fig3 by run length (one per split); fig4 training curves |
| `outputs/log_02_build.txt`, `log_02b_check.txt`, `leak_check_values.csv` | label alignment; checks; leak table |
| `outputs/review/` | sheets to fill in |
| `data/` | raw and processed data and saved models (can be rebuilt) |
| `backup_run1/` | the first, wrong run. Do not cite |

---

## 12. Running it (optional)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt      # exact versions (Python 3.14, Apple silicon)
brew install libomp
bash run_all.sh                           # main pipeline, about 8 minutes
bash run_all.sh --smoke                   # quick test on fake data, in a temporary copy
```

The final splits have been scored. Do not rescore them after changing models: that would turn the test sets into tuning data.

---

## 13. Sources to cite

- Liu et al. (2026), *Who&When Pro: Can LLMs Really Attribute Failures in AI Agents?* arXiv:2607.09996
- Zhang et al. (2025), *Which Agent Causes Task Failures and When?* ICML 2025, arXiv:2505.00212 (task and Who&When)
- Ke et al. (2017), LightGBM, NeurIPS 30
- Burges (2010), From RankNet to LambdaRank to LambdaMART, MSR-TR-2010-82
- Vaswani et al. (2017), *Attention Is All You Need*, NeurIPS 30
- Reimers and Gurevych (2019), Sentence-BERT, EMNLP-IJCNLP (the MiniLM encoder comes from this library)
- Pappagari et al. (2019), *Hierarchical Transformers for Long Document Classification*, IEEE ASRU

From the team's notes; verify each before submitting. TF-IDF, logistic regression, bootstrap and McNemar may need citations if they were not
covered in lecture.

**AI assistance:** Claude (an AI assistant) found and fixed the label problem, wrote the checking, follow-up and Who&When scripts, ran the
experiments and wrote these guides. Check the course policy and disclose as required. The report must be written by the team.
