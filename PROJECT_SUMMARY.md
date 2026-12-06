# Finding the step that broke the run

A group of AI agents tries a task, writes a log, and fails. **Which single step caused the failure?**

Each model scores every step. The guess is the step with the highest score. It counts only if it is the step the dataset marks. One log, one guess.

> **The result in one line.** On planted logs, reading the words finds the marked step on **90.3%** of the test logs. On 181 logs a person marked, every trained model is **under 8%**, and picking the first step does better.

```mermaid
flowchart LR
  log[A failed log] --> score[Score every step]
  score --> guess[Keep the highest score]
  guess --> mark{Does it match the marked step?}
  mark -->|yes| hit[Count it]
  mark -->|no| miss[Miss]
```

---

## Two datasets, two kinds of mistake

| | Planted logs | Human-marked logs |
|---|---|---|
| Name | Who&When Pro | Who&When |
| Where | Hugging Face `Leoxx/whowhen_pro`, file `data/text.jsonl` | Hugging Face `Kevin355/Who_and_When` |
| Who marked the step | The mistake was inserted into the log | A person marked it after a real failure |
| Size we used | 5,810 logs, 36,368 steps | 181 logs |
| Where the mark sits | Near the end. Middle of the marks is **0.90** | Early. Middle of the marks is **0.29** |
| What we did with it | Train, choose settings, and test | Score only. No retraining |

```mermaid
flowchart TB
  download[Download 6,257 planted logs] --> drop[Drop 447 logs]
  drop --> kept[Keep 5,810 logs and 7 systems]
  kept --> train[Train 3,951]
  kept --> val[Validation 721]
  kept --> test[Test 746]
  kept --> held[Held-out magentic-one 392]
  train --> fit[Fit the models]
  val --> tune[Choose the settings]
  fit --> scoretest[Score the test set]
  tune --> scoretest
  fit --> scoreheld[Score held-out tasks]
  fit --> scorehuman[Score 181 human-marked logs]
```

### What was dropped

| Dropped | How many | Why |
|---|---:|---|
| Debate logs | 445 | The label names a group of agents, so there is no single step |
| Dylan logs | 2 | Several agents are jointly at fault |

Download 6,257. Drop 447. Keep 5,810.

### The seven systems that remain

| System | Logs | Train | Validation | Test | Held out |
|---|---:|---:|---:|---:|---:|
| smolagents | 3,276 | 2,280 | 448 | 548 | 0 |
| mathchat | 920 | 690 | 136 | 94 | 0 |
| magentic-one | 811 | 419 | 0 | 0 | 392 |
| alfagent | 311 | 212 | 65 | 34 | 0 |
| macnet | 261 | 181 | 43 | 37 | 0 |
| dylan | 150 | 113 | 17 | 20 | 0 |
| metagpt | 81 | 56 | 12 | 13 | 0 |
| **Total** | **5,810** | **3,951** | **721** | **746** | **392** |

A typical planted log is **4 steps**. The average is 6.3. The longest is 31. The logs cover 16 benchmarks.

Smolagents is most of the test set: **548 of 746** logs. A random step on that test set would be right about **25.5%** of the time, because the logs are short.

Every kept system is stored as the same kind of table: one row per log, one row per step, in the order the step happened. The columns match. The wording and the speakers still differ from system to system.

### How the split was made

Logs are split by **task**, so near-copies of the same question stay in the same pile. There are 2,302 task groups.

- Six systems are split about **70% train, 15% validation, 15% test**.
- Magentic-one is cut in half by task. **419** logs are in train. **392** are held out. None of it is in validation or test.
- The held-out half shares no task with training. The models have seen this system. They have not seen these tasks.
- Validation chooses the settings. Test labels are never used to fit a model or to pick a setting.
- On 109 planted logs more than one step would count. We score the one stored label, the same way for every model.

### The human-marked logs

| Slice | Logs | Typical length |
|---|---:|---|
| Written by an algorithm | 126 | 10 steps |
| Written by hand | 55 | 36 steps, longest 129 |
| **Total** | **181** | Mark is the first step in 11.6% of logs, and the last step in 3.9% |

Seventeen of these logs share a task with the training split. Seventeen share a task with the held-out magentic-one slice. That overlap was left in. The models still failed.

---

## What each model is allowed to see

```mermaid
flowchart LR
  step[One step]
  step --> rules[Five rules]
  step --> numbers[52 numbers, no words]
  step --> words[The words in the step]
  numbers --> logreg[Logistic regression]
  numbers --> trees[LightGBM ranking]
  words --> tfidf[TF-IDF]
```

| Model | Reads the words? | What it uses | How the setting was chosen |
|---|---|---|---|
| Random step | No | Picks any step | None |
| First step | No | The start of the log | None |
| Last step | No | The end of the log | None |
| First tool error | No | The first step that looks like a tool failure | None |
| Positional prior | No | Where marks usually sit in the training logs, which is near the end | Fit on train |
| Logistic regression | No | 52 numbers about the step | Validation tried C = 0.01, 0.1, 1, and 10. Kept **C = 1**, at 51.5% |
| LightGBM | No | The same 52 numbers. Ranks the steps inside one log | Validation tried 15, 31, and 63 leaves. Kept **15 leaves**, 209 rounds, at 78.1% |
| TF-IDF | Yes | Words and word pairs. A word must appear in at least 3 training steps | **C = 1**, fixed. Not tuned |

The 52 numbers are: where the step sits, how long the log is, whether it is first or last, how long the text is, whether it looks like an error, whether it is a final answer, whether it contains code, whether the speaker changes, how much the text overlaps the question, and yes/no columns for the 30 speakers and 10 step types that show up most often in training. That list comes from training only.

LightGBM is the ranking version from Ke et al. (2017), using LambdaRank (Burges, 2010). It is trained to put the marked step above the other steps in the same log. TF-IDF follows Salton and Buckley (1988): the word list is built on the training logs only.

An earlier version also trained neural nets. They are not in the finished project. The presentation notes say they took too long, and that 181 human-marked logs are too few to train one properly.

---

## How to read a score

**Top-1** is the share of logs whose guessed step is the marked step. The range after a number is a **95% interval** from resampling whole task groups, so two logs of the same question are not treated as independent.

The pipeline also records three extra checks. They are not the number to quote.

| Extra check | What it means |
|---|---|
| Top-3 | The marked step is among the three highest scores |
| Within 1 | The guess is next to the marked step, or is the marked step |
| MRR | A rank score. Higher means the marked step was closer to the top |

When two models are compared on the same logs, the test is **McNemar (1947)**. It counts the logs where only one of the two was right.

---

## The number to quote: planted test set

**746 logs. The mistake is still planted. These logs were not used to fit or to choose a setting.**

| Model | Top-1 | Against the last-step rule |
|---|---:|---|
| Random step | 26.2% (24.9 to 27.6) | Below it |
| First step | 5.5% (3.4 to 7.7) | Far below it |
| Last step | **48.0%** (44.0 to 52.3) | The simple bar |
| First tool error | 39.9% (35.8 to 44.4) | Below it |
| Positional prior | 47.8% (43.8 to 52.0) | About the same |
| Logistic regression | 53.8% (50.0 to 57.7) | A small step above |
| LightGBM | 73.7% (69.9 to 77.8) | Clearly above |
| TF-IDF | **90.3%** (87.3 to 93.1) | The best |

Paired counts on these same 746 logs:

| Comparison | Gap | Logs only the first got right | Logs only the second got right |
|---|---:|---:|---:|
| LightGBM vs logistic regression | +20.0 points | 191 | 42 |
| TF-IDF vs logistic regression | +36.6 points | 283 | 10 |

Both gaps are far past chance (McNemar p < 0.0001).

The test set is not an even mix of systems.

| System | Test logs | TF-IDF |
|---|---:|---:|
| smolagents | 548 | 91.1% |
| mathchat | 94 | 94.7% |
| macnet | 37 | 83.8% |
| alfagent | 34 | 100% |
| dylan | 20 | 70.0% |
| metagpt | 13 | 53.8% |

Shorter logs are easier for the word model.

| Length | Test logs | TF-IDF |
|---|---:|---:|
| 1–5 steps | 516 | 95.2% |
| 6–10 | 159 | 78.6% |
| 11–20 | 37 | 64.9% |
| 21–40 | 34 | 100% |

Validation, where the settings were chosen, landed in the same order. It is not the number to quote. Last step 46.3%. Logistic regression 51.5%. LightGBM 78.1%. TF-IDF 90.8%.

---

## Held-out magentic-one

**392 logs. Same weights. These tasks were never used to fit or to choose a setting.** The other 419 magentic-one logs were in training, so the system is familiar and the tasks are not. The mistake is still planted. The marked step is the last step in **60.7%** of these logs, against 48.0% on the test set.

| Model | Top-1 |
|---|---:|
| Random step | 22.6% (20.9 to 24.4) |
| First step | 11.7% (9.1 to 14.4) |
| Last step | **60.7%** (55.2 to 66.7) |
| First tool error | 56.4% (50.4 to 63.4) |
| Positional prior | 59.9% (54.3 to 65.9) |
| Logistic regression | 55.4% (49.6 to 61.6) |
| LightGBM | 70.7% (64.8 to 77.3) |
| TF-IDF | **80.1%** (75.8 to 84.9) |

Words still help. The 52 counts do not beat the simple rule: logistic regression, at 55.4%, is below picking the last step.

---

## Logs a person marked

**181 logs. Same planted-log weights. No retraining.**

| Model | Top-1 |
|---|---:|
| First step | **11.6%** (7.0 to 16.2) |
| First tool error | 11.6% (7.7 to 16.2) |
| Random step | 9.6% (9.0 to 10.4) |
| LightGBM | 7.2% (3.9 to 10.9) |
| Logistic regression | 5.5% (2.3 to 9.2) |
| TF-IDF | 4.4% (1.7 to 7.6) |
| Last step | 3.9% (1.1 to 6.7) |
| Positional prior | 3.0% (1.1 to 5.3) |

Every trained model is under 8%, and all three are below a random step. TF-IDF, the best model on the planted logs, is one of the worst here.

The 11.6% for the first step is the share of these logs whose human mark really is step 1. The interval runs from 7.0% to 16.2%, so it is a noisy number. The gaps among the three trained models are small and could be chance.

When the positional prior misses, it lands **after** the human mark 97% of the time. It is still looking for a late planted step.

---

## Why 90% is weaker than it looks

On the validation logs, the words most tied to a planted step include **boxed**, **confident**, and **am confident**.

| Check | What it asks | Score |
|---|---|---:|
| Same kind of step | Can the words tell a planted step from a normal step of the same kind? | 0.992 |
| MetaGPT only | The same check on one small system | 0.64 |

A score near 1 means the wording alone separates the planted step from the others. The word model is mostly reading how the insertion was written.

```mermaid
flowchart LR
  planted[Planted logs] --> late[The mark is near the end]
  planted --> phrase[The insertion has telltale words]
  late --> easy[Last step alone is already 48%]
  phrase --> high[Words reach 90.3%]
  human[Human marks] --> early[The mark is early]
  early --> fail[Those same habits point the wrong way]
```

---

## What to conclude

On planted logs we can point at the marked step. Most of that score comes from two habits of this dataset: the marked step sits near the end, and the insertion has a recognizable wording. Picking the last step is already 48.0% on the test set. The words reach 90.3%.

The same models do not find a mistake a person marked. On those 181 logs the first step, at 11.6%, beats every model we trained.

## Limits

- Debate was dropped, so the result is not about every system in the download.
- On 109 planted logs more than one step would count, and we score only the stored label.
- The test number is mostly smolagents.
- The human-labeled set is small.
- Seventeen human-marked logs overlap the training tasks, and seventeen overlap the held-out magentic-one tasks. Removing them was not done. The models still failed.
- The held-out slice is unseen tasks of a system the models already saw.

## What to try next

1. Train on marks a person made, once there are more than 181 of them. This set is too small to both fit and test.
2. Strip the planted phrases, including “boxed” and “confident,” and rescore the test set. If the 90% falls apart, the word model was reading the insertion.

## Sources

| What | Cite |
|---|---|
| Both datasets | Zhang et al. (2025). *Which Agent Causes Task Failures and When?* |
| Planted logs | Hugging Face `Leoxx/whowhen_pro` |
| Human-marked logs | Hugging Face `Kevin355/Who_and_When` |
| LightGBM | Ke, Meng, Finley, Wang, Chen, Ma, Ye, and Liu (2017) |
| LambdaRank | Burges (2010). Microsoft Research MSR-TR-2010-82 |
| TF-IDF | Salton and Buckley (1988) |
| Paired comparison | McNemar (1947) |

Logistic regression and a train, validation, and test split are ordinary course material.
