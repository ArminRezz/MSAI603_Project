#set document(
  title: "Finding the step that broke the run",
  author: "MSAI 603",
)

#set text(font: "Charter", size: 10.5pt, lang: "en", hyphenate: true)
#set par(justify: true, leading: 0.55em, spacing: 0.5em, first-line-indent: 1em)
#set heading(numbering: "1.")

#set page(
  paper: "us-letter",
  margin: (top: 0.85in, bottom: 0.72in, x: 1in),
  header: context {
    if counter(page).get().first() > 1 {
      set text(font: "Avenir Next", size: 8pt, fill: luma(100))
      grid(
        columns: (1fr, auto),
        [Finding the step that broke the run],
        [MSAI 603],
      )
      v(-0.45em)
      line(length: 100%, stroke: 0.4pt + luma(180))
    }
  },
  footer: context {
    set text(font: "Avenir Next", size: 8.5pt, fill: luma(100))
    align(center, counter(page).display("1"))
  },
)

#show heading.where(level: 1): it => {
  set text(font: "Avenir Next", size: 11.5pt, weight: "bold", fill: rgb("#1a1a1a"))
  set block(above: 1.05em, below: 0.4em)
  it
}

#show figure.caption: it => {
  set align(left)
  set par(justify: false, first-line-indent: 0pt, leading: 0.4em)
  set text(font: "Avenir Next", size: 8pt, fill: luma(80))
  block(width: 100%, above: 0.3em, below: 0.15em, it)
}

#let scores(rows, caption) = figure(
  {
    set text(font: "Avenir Next", size: 9pt, features: ("tnum",))
    set par(justify: false, first-line-indent: 0pt)
    table(
      columns: (1fr, auto),
      align: (left, right),
      stroke: none,
      inset: (x: 0pt, y: 3.6pt),
      table.hline(stroke: 0.8pt + luma(30)),
      table.header(
        table.cell(inset: (y: 4pt))[*Model*],
        table.cell(inset: (y: 4pt))[*Top-1*],
      ),
      table.hline(stroke: 0.3pt + luma(30)),
      ..rows,
      table.hline(stroke: 0.8pt + luma(30)),
    )
  },
  caption: caption,
)

#v(0.15em)
#align(center)[
  #text(font: "Charter", size: 17.5pt, weight: "bold")[Finding the step that broke the run]
  #v(0.45em)
  #line(length: 1.8in, stroke: 0.7pt + luma(30))
  #v(0.4em)
  #text(font: "Avenir Next", size: 8.5pt, fill: luma(90), tracking: 0.08em)[
    MSAI 603 #h(0.65em) · #h(0.65em) DECEMBER 8, 2026
  ]
]

#v(0.7em)
#block(inset: (left: 9pt, y: 1pt), stroke: (left: 1.6pt + luma(50)))[
  #set par(first-line-indent: 0pt, justify: true, leading: 0.5em)
  #set text(size: 10pt)
  An agent system fails a task and leaves a log. One step is why. Each model scores every step, and the guess is the step with the highest score. On planted Who\&When Pro logs, words find that step on 90.3% of the test logs. On 181 logs where a person marked the step, every trained model is under 8%, and the first step does better.
]

= The question

A team of agents tries a task, writes a log, and fails. We wanted to know if we could point at the step that caused the failure.

The guess counts only if it is the step the dataset marks. One log, one guess. The tables also record whether the marked step was among the three highest scores, or next to the guess.

= The data

The training logs are Who\&When Pro, file `data/text.jsonl` from Hugging Face (Leoxx/whowhen\_pro). The mistake in these logs was planted. We downloaded 6,257 logs and kept 5,810, which is 36,368 steps. We dropped 445 debate logs, because that label names a group of agents rather than one step, and two Dylan logs where several agents are jointly at fault.

Seven agent systems remain: smolagents (3,276), mathchat (920), magentic-one (811), alfagent (311), macnet (261), dylan (150), and metagpt (81). A typical log is 4 steps. The mean is 6.3 and the longest is 31. The marked step usually sits near the end. If 0 is the start of the log and 1 is the end, the median mark is at 0.90.

We split by task, so near-copy questions stay together. Six systems are divided about 70% train, 15% validation, and 15% test. Smolagents is most of the data, so it is 548 of the 746 test logs. Magentic-one is handled separately: 419 of its logs are in train, and 392 are marked held out. None of magentic-one is in validation or test. Train has 3,951 logs, validation 721, and test 746. On the test set a uniform random step would be right about 25.5% of the time. 109 logs accept more than one step. We score the stored label, the same way for every model.

= How a number should be read

Top-1 is the share of logs whose guessed step is the marked step. The range after a number is a 95% interval from resampling whole task groups, so two logs of the same question are not treated as independent. Validation chooses the setting. The test labels are not used to fit or to choose.

= What we compared

Five rules, with no training: a random step, the first step, the last step, the first tool error, and a positional prior. The prior guesses from where marks usually sit in the training logs.

Logistic regression and LightGBM use the same 52 counts for a step: who spoke, what kind of step it is, how long it is, how much the text overlaps the question, and how far along the log it is. They do not read the words. Logistic regression chooses its strength on validation. Two settings tied at 51.5% there. LightGBM chooses how bushy the trees are on validation. The setting we kept reached 78.1% on validation. It is the ranking version from Ke et al. (2017), using LambdaRank (Burges, 2010), trained to put the marked step above the other steps in the same log.

TF-IDF uses the words and word pairs in the step. The word list is fit on the training logs only (Salton and Buckley, 1988).

= Results on the planted test set

This is the number to quote. 746 logs. The mistake is still planted, and these logs were not used to fit or to choose a setting.

#scores(
  (
    [Random step], [26.2 (24.9 to 27.6)],
    [First step], [5.5 (3.4 to 7.7)],
    [Last step], [48.0 (44.0 to 52.3)],
    [First tool error], [39.9 (35.8 to 44.4)],
    [Positional prior], [47.8 (43.8 to 52.0)],
    [Logistic regression], [53.8 (50.0 to 57.7)],
    [LightGBM], [73.7 (69.9 to 77.8)],
    [TF-IDF], [90.3 (87.3 to 93.1)],
  ),
  [Planted test set, 746 logs. The range is a 95% interval from resampling task groups.],
)

TF-IDF is the best. It beats logistic regression by 36.6 points. On 283 test logs only TF-IDF is right, and on 10 only logistic regression is. LightGBM beats logistic regression by 20.0 points (191 logs to 42). Both comparisons use McNemar (1947): we count logs only one of the two models got right. The test set is not an even mix of systems. Smolagents alone is 548 logs, and TF-IDF is 91.1% there. Mathchat, 94 logs, is 94.7%. MetaGPT, 13 logs, is 53.8%.

= Why 90 percent is not as good as it looks

On the validation logs, the words most tied to a planted step include boxed, confident, and am confident. TF-IDF can tell a planted step from a normal step of the same kind almost perfectly. The area under the curve for that check is 0.992. It is not the same on every agent system. On MetaGPT the same check is 0.64. The word model is mostly reading the way the insertion was written.

= Held-out magentic-one

Magentic-one tasks were cut in half. The 392 logs here were never used to fit or to choose a setting. The other 419 were in training, so the models have seen this system, but not these tasks. The mistake is still planted. The marked step is the last step in 60.7% of these logs, against 48.0% on the test set.

#scores(
  (
    [Random step], [22.6 (20.9 to 24.4)],
    [First step], [11.7 (9.1 to 14.4)],
    [Last step], [60.7 (55.2 to 66.7)],
    [First tool error], [56.4 (50.4 to 63.4)],
    [Positional prior], [59.9 (54.3 to 65.9)],
    [Logistic regression], [55.4 (49.6 to 61.6)],
    [LightGBM], [70.7 (64.8 to 77.3)],
    [TF-IDF], [80.1 (75.8 to 84.9)],
  ),
  [Held-out magentic-one, 392 logs. Same weights as the planted test.],
)

Words still help: TF-IDF is 80.1%. Logistic regression, at 55.4%, is worse than picking the last step. The counts that separate steps in a smolagents log do not beat that simple rule here.

= Logs a person marked

Who\&When is a second dataset (Kevin355/Who\_and\_When; Zhang et al., 2025). A person marked the decisive step after a real failure. We did not retrain. We scored the planted-log weights on 181 logs: 126 algorithm-generated and 55 handwritten. The algorithm logs have a median of 10 steps. The handwritten ones have a median of 36 and go up to 129.

The human mark sits early. The median position is 0.29, not 0.90. It is the first step in 11.6% of these logs and the last step in 3.9%.

#scores(
  (
    [Random step], [9.6 (9.0 to 10.4)],
    [First step], [11.6 (7.0 to 16.2)],
    [Last step], [3.9 (1.1 to 6.7)],
    [First tool error], [11.6 (7.7 to 16.2)],
    [Positional prior], [3.0 (1.1 to 5.3)],
    [Logistic regression], [5.5 (2.3 to 9.2)],
    [LightGBM], [7.2 (3.9 to 10.9)],
    [TF-IDF], [4.4 (1.7 to 7.6)],
  ),
  [Human-labeled Who\&When, 181 logs. The weights were not retrained.],
)

Every model we trained is under 8%, and all three are worse than picking a step at random. TF-IDF, which was best on the planted logs, is one of the worst here, at 4.4%. The first step ties the first tool error at 11.6%, and both beat every trained model. That first-step number is not a clever rule. It is the share of these logs whose human mark is step 1. When the positional prior misses, it lands after the human mark 97% of the time. It is still looking for a late planted step.

= What we conclude

On planted logs we can point at the marked step. Most of that score comes from how the insertion is written, and from how late it sits. Picking the last step is already 48.0% on the test set, and the words reach 90.3%.

We have not shown that the same models can find a mistake a person marked. On those 181 logs the first step, at 11.6%, beats every model we trained. Take away the planted wording and the late position, and the models that looked strong are worse than a simple rule.

= Limitations

We dropped the debate logs, so the result is not about every agent system in the download. 109 planted logs accept more than one step, and we score only the stored label. The test number is mostly smolagents. The human-labeled set is small. The first-step interval there runs from 7.0% to 16.2%, so 11.6% is a noisy number. Seventeen of those logs share a task with our training split, and seventeen share a task with the held-out magentic-one slice. We did not remove that overlap. It did not save the models. They still failed.

= What we would do next

Train on marks a person made, once there are more than 181 of them. We did not, because that set is too small to both fit and test. The other check is to strip the planted phrases, including boxed and confident, and rescore the test set. If the 90% falls apart, that is direct evidence the word model was reading the insertion.

#pagebreak(weak: true)
#heading(level: 1, numbering: none)[Team contributions]

Fill this in before you turn the report in. Use real names and say what each person actually did. These lines are blank on purpose.

#let nameline() = block(above: 0.55em, below: 0.02em)[
  #set text(font: "Avenir Next", size: 9pt, fill: luma(90))
  #grid(
    columns: (36pt, 1fr),
    column-gutter: 8pt,
    align(left + horizon)[Name],
    box(width: 100%, height: 0.95em, stroke: (bottom: 0.4pt + luma(150))),
  )
]

#nameline()
#nameline()
#nameline()
#nameline()

#heading(level: 1, numbering: none)[References]

#set par(hanging-indent: 1em, spacing: 0.32em, first-line-indent: 0pt, justify: false)
#set text(size: 9.5pt)

Zhang et al. (2025). Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems. The human-labeled logs are Kevin355/Who\_and\_When. The planted logs are Leoxx/whowhen\_pro.

Ke, Meng, Finley, Wang, Chen, Ma, Ye, and Liu (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems.

Burges (2010). From RankNet to LambdaRank to LambdaMART: An Overview. Microsoft Research technical report MSR-TR-2010-82.

Salton and Buckley (1988). Term-weighting approaches in automatic text retrieval. Information Processing and Management.

McNemar (1947). Note on the sampling error of the difference between correlated proportions. Psychometrika. This is the paired test in the result tables.
