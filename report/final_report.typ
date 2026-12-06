#set document(
  title: "Finding the step that broke the run",
  author: "MSAI 603",
)

#set text(font: "Charter", size: 10.5pt, lang: "en")
#set par(
  justify: true,
  leading: 0.55em,
  spacing: 0.48em,
  first-line-indent: 1em,
)

#set page(
  paper: "us-letter",
  margin: (top: 0.85in, bottom: 0.7in, x: 1in),
  header: context {
    if counter(page).get().first() > 1 {
      set text(font: "Avenir Next", size: 8pt, fill: luma(90))
      grid(
        columns: (1fr, auto),
        align(left)[Finding the step that broke the run],
        align(right)[MSAI 603],
      )
      v(-0.55em)
      line(length: 100%, stroke: 0.4pt + luma(170))
    }
  },
  footer: context {
    set text(font: "Avenir Next", size: 8.5pt, fill: luma(90))
    align(center, counter(page).display())
  },
)

#show heading.where(level: 1): it => {
  set text(font: "Avenir Next", size: 12pt, weight: "bold", fill: rgb("#1c1c1c"))
  set block(above: 1.05em, below: 0.38em)
  it
}

#show figure.caption: it => {
  set align(left)
  set par(justify: false, first-line-indent: 0pt, leading: 0.42em)
  set text(font: "Avenir Next", size: 8.5pt, fill: luma(70))
  block(width: 100%, above: 0.35em, it)
}

#let scores(rows, caption) = figure(
  {
    set text(font: "Avenir Next", size: 9.5pt, features: ("tnum",))
    set par(justify: false, first-line-indent: 0pt)
    table(
      columns: (1fr, auto),
      align: (left, right),
      stroke: none,
      inset: (x: 0pt, y: 4.4pt),
      table.hline(stroke: 0.7pt + luma(40)),
      table.header(
        table.cell(inset: (bottom: 5pt))[*Model*],
        table.cell(inset: (bottom: 5pt))[*Top-1*],
      ),
      table.hline(stroke: 0.35pt + luma(40)),
      ..rows,
      table.hline(stroke: 0.7pt + luma(40)),
    )
  },
  caption: caption,
)

#v(0.2em)
#align(center)[
  #text(font: "Charter", size: 18pt, weight: "bold", tracking: -0.01em)[
    Finding the step that broke the run
  ]
  #v(0.55em)
  #line(length: 2.4in, stroke: 0.6pt + luma(40))
  #v(0.5em)
  #text(font: "Avenir Next", size: 9pt, fill: luma(80), tracking: 0.06em)[
    MSAI 603 #h(0.7em) · #h(0.7em) December 8, 2026
  ]
]
#v(0.85em)

= The question

A team of agents tries a task, writes a log, and fails. One step in that log is why. We wanted to know if we could point at that step.

Each model gives every step a score. Our guess is the step with the highest score. The guess counts only if that step is the one the dataset marks. One log, one guess. We do not get partial credit for being close, though the tables also record whether the marked step was among the top three scores or next to our guess.

= The data

The main logs are Who&When Pro, the text file from Hugging Face (Leoxx/whowhen\_pro). In these logs the mistake was planted on purpose. We downloaded 6,257 logs and kept 5,810, which is 36,368 steps. We dropped 445 debate logs, because the label there is a group of agents rather than one step, and two Dylan logs where several agents are jointly at fault.

Seven agent systems remain: smolagents (3,276), mathchat (920), magentic-one (811), alfagent (311), macnet (261), dylan (150), and metagpt (81). A typical log is 4 steps. The mean is 6.3 and the longest is 31. The marked step usually sits near the end. If 0 is the start of the log and 1 is the end, the median mark is at 0.90.

We split by task, so near-copy questions stay in the same split. Train has 3,951 logs, validation has 721, and test has 746. Half of the magentic-one tasks were held out. That slice is 392 logs, and it was never used to fit a model or to pick a setting. On the test set, picking a step at random would be right about 25.5 percent of the time. 109 logs accept more than one step. We score the stored label, the same way for every model.

= How a number should be read

Top-1 is the share of logs whose guessed step is the marked step. The bracket after a number is a 95 percent interval from resampling whole task groups, so two logs of the same question do not pretend to be independent. For the networks we also give the spread across three seeds. Validation is only for choosing a setting. The test labels are not used to fit or to pick.

= What we compared

Rules, with no training. A random step, the first step, the last step, the first tool error, and a positional prior. The prior guesses from where marks usually sit in the training logs. It is the honest version of the idea that the mistake is near the end.

Logistic regression and LightGBM. Both use counts we write down for a step: who spoke, what kind of step it is, how long it is, how much the text overlaps the question, and how far along the log it is. They do not read the words. Logistic regression picks its strength on validation. Two settings tied at 51.5 percent there. LightGBM picks how bushy the trees are on validation. The setting we kept reached 78.1 percent on validation. LightGBM is the ranking version from Ke et al. (2017), using the LambdaRank idea from Burges (2010). It is trained to put the marked step above the other steps in the same log.

TF-IDF uses the words and word pairs in the step. The word list is fit on the training logs only (Salton and Buckley, 1988).

Two networks share one frozen sentence encoder, all-MiniLM-L6-v2 (Reimers and Gurevych, 2019; Wang et al., 2020). It turns the step and the question into vectors, and we do not update those vectors while training. The per-step network sees one step. The hierarchical transformer sees the whole log, so a step can look at the steps around it (Vaswani et al., 2017). We train three seeds and stop when validation top-1 stops improving. At test time we average the three seeds.

= Results on the planted test set

This is the number to quote. 746 logs. The mistake is still planted, but these logs were not used to fit or to pick a setting.

#scores(
  (
    [Random step], [26.2 (24.9 to 27.6)],
    [First step], [5.5 (3.4 to 7.7)],
    [Last step], [48.0 (44.0 to 52.3)],
    [First tool error], [39.9 (35.8 to 44.4)],
    [Positional prior], [47.8 (43.8 to 52.0)],
    [Logistic regression], [53.8 (50.0 to 57.7)],
    [LightGBM], [73.7 (69.9 to 77.8)],
    [Per-step network], [80.1 (76.3 to 83.7)],
    [Whole-log transformer], [73.6 (70.0 to 77.4)],
    [TF-IDF, the words], [90.3 (87.3 to 93.1)],
  ),
  [Planted test set, 746 logs. The range in parentheses is a 95 percent interval. The per-step network seed spread is 0.9 points. The whole-log transformer seed spread is 0.3 points.],
)

The word model is the best. The network that sees one step beats the network that reads the whole log by 6.4 points. The grouped interval on that gap runs from about −9.2 to −4.0, and the gap shows up on all three seeds. The transformer and LightGBM are tied. Their difference is about zero, and the interval crosses zero. The paired tests use McNemar (1947): we count logs that only one of the two models got right.

= Why 90 percent is not as good as it looks

On the validation logs, the words most tied to a planted step include boxed, confident, and am confident. TF-IDF can tell a planted step from a normal step of the same kind almost perfectly. The area under the curve for that check is 0.992. It is not the same on every agent system. On MetaGPT the same check is 0.64. The word model is mostly reading the way the insertion was written. Seeing the rest of the log did not undo that shortcut, because the one-step network still beats the transformer.

= A new agent system, still planted

Half of magentic-one, 392 logs, was never used to train. The mistake is still planted. This is a check on an agent system the models did not practice on.

#scores(
  (
    [Last step], [60.7],
    [Positional prior], [59.9],
    [Logistic regression], [55.4],
    [LightGBM], [70.7],
    [Per-step network], [62.3],
    [Whole-log transformer], [59.9],
    [TF-IDF, the words], [80.1],
  ),
  [Held-out magentic-one, 392 logs. Same weights as the planted test. Nothing here was used to fit or to pick a setting.],
)

Logistic regression, at 55.4 percent, is worse than just picking the last step. The one-step network and the transformer land about where the last-step rule does. Words still help, because the insertion style is still there. The networks do not carry over as well as the word model or the trees.

= Logs a person marked

Who&When is a second dataset (Kevin355/Who\_and\_When; Zhang et al., 2025). A person marked the decisive step after a real failure. We did not retrain. We loaded the weights from the planted logs and scored them on 181 logs: 126 algorithm-generated and 55 handwritten. The algorithm logs are about 10 steps long. The handwritten ones have a median of 36 steps and go up to 129.

The human mark sits early. The median position is 0.29, not 0.90. It is the first step in 11.6 percent of these logs and the last step in 3.9 percent.

#scores(
  (
    [Random step], [9.6],
    [First step], [11.6 (7.0 to 16.2)],
    [First tool error], [11.6],
    [Last step], [3.9],
    [Positional prior], [3.0],
    [Logistic regression], [5.5],
    [LightGBM], [7.2],
    [TF-IDF, the words], [4.4],
    [Per-step network], [7.9 (4.7 to 11.4)],
    [Whole-log transformer], [7.4 (5.0 to 9.7)],
  ),
  [Human-labeled Who&When, 181 logs. Weights were not retrained. A range is shown only where we computed a 95 percent interval.],
)

Every model we trained is under 8 percent, and most of them are worse than picking a step at random. The word model, which was best on the planted logs, is one of the worst here. The first step ties the first tool error, and both beat every trained model. That first-step number is not a clever rule. It is the share of these logs whose human mark is step 1. When the positional prior misses, it lands after the human mark 97 percent of the time. It is still looking for a late step that sounds planted.

= What we conclude

On planted logs we can point at the marked step. Most of that score comes from how the insertion is written, and from how late it sits. Always picking the last step is already 48 percent on the test set, and the words reach 90 percent. A network that sees one step beats a transformer that reads the whole log.

We have not shown that the same models can find a mistake a person marked. On those 181 logs the first step, at 11.6 percent, beats every model we trained. Take away the planted wording and the late position, and the models that looked strong are worse than a simple rule.

= Limitations

The sentence encoder was frozen, so the networks could not learn new meanings for words. We used three seeds, not a wide search over model designs. We dropped the debate logs, so the result is not about every agent system in the download. 109 planted logs accept more than one step, and we score only the stored label. The human-labeled set is small. The first-step interval there runs from about 7 percent to 16 percent, so 11.6 percent is a noisy number. Seventeen of those logs share a task with our training split, and seventeen share a task with the held-out magentic-one slice. We did not remove that overlap. It did not save the models. They still failed.

= What we would do next

Train on marks a person made, once there are more than 181 of them. We did not, because that set is too small to both fit and test. The other check is to strip the planted phrases, including boxed and confident, and rescore the test set. If the 90 percent falls apart, that is direct evidence the word model was reading the insertion.

= Team contributions

Fill this in before you turn the report in. Use real names and say what each person actually did. These lines are blank on purpose.

#let nameline() = block(above: 0.55em, below: 0.05em)[
  #set text(font: "Avenir Next", size: 9.5pt, fill: luma(80))
  #grid(
    columns: (38pt, 1fr),
    column-gutter: 8pt,
    align(left + horizon)[Name],
    box(width: 100%, height: 1.05em, stroke: (bottom: 0.45pt + luma(140))),
  )
]

#nameline()
#nameline()
#nameline()
#nameline()

= References

These are the methods we used that were not developed in lecture.

#set par(hanging-indent: 1.1em, spacing: 0.28em, first-line-indent: 0pt, justify: false)
#set text(size: 9.5pt)

Zhang et al. (2025). Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems. The human-labeled logs are Kevin355/Who\_and\_When. The planted logs are Leoxx/whowhen\_pro.

Ke, Meng, Finley, Wang, Chen, Ma, Ye, and Liu (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems.

Burges (2010). From RankNet to LambdaRank to LambdaMART: An Overview. Microsoft Research technical report MSR-TR-2010-82.

Salton and Buckley (1988). Term-weighting approaches in automatic text retrieval. Information Processing and Management.

Reimers and Gurevych (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. Empirical Methods in Natural Language Processing.

Wang, Wei, Dong, Bao, Yang, and Zhou (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. Advances in Neural Information Processing Systems. The encoder we used is sentence-transformers/all-MiniLM-L6-v2.

Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, and Polosukhin (2017). Attention Is All You Need. Advances in Neural Information Processing Systems.

McNemar (1947). Note on the sampling error of the difference between correlated proportions. Psychometrika. This is the paired test in the result tables.
