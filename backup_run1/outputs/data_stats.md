# Dataset statistics (Who&When Pro, text split)

- Raw rows: 6,257; usable runs: 3,587; steps: 27,544
- Runs dropped because the labelled step was not found: 2670
- Frameworks (2): smolagents (3276), alfagent (311)
- Benchmarks: 7
- Error modes: 10 distinct codes
- Steps per run: median 5, mean 7.7, 90th pct 14, max 30
- Decisive step relative position: median 0.75
- Task groups: 1,530; runs per group: median 2, max 9 (groups with >1 run: 61%) -> why the split is grouped
- Held-out frameworks: []; 0% of their runs share a task with training
- Split sizes (runs): train 2,508, test 590, val 489
- Expected accuracy of a uniform random guess (test): 0.197

## Label alignment per framework

| framework    | scheme    |   runs |   label_valid |   agent_match |
|:-------------|:----------|-------:|--------------:|--------------:|
| alfagent     | A_stepnum |    311 |             1 |           nan |
| debate       | A_stepnum |    445 |             0 |           nan |
| dylan        | A_stepnum |    152 |             0 |           nan |
| macnet       | A_stepnum |    261 |             0 |           nan |
| magentic-one | A_stepnum |    811 |             0 |           nan |
| mathchat     | A_stepnum |    920 |             0 |           nan |
| metagpt      | A_stepnum |     81 |             0 |           nan |
| smolagents   | B_all0    |   3276 |             1 |           nan |

## Runs by framework and split

| framework   |   test |   train |   val |
|:------------|-------:|--------:|------:|
| alfagent    |     37 |     232 |    42 |
| smolagents  |    553 |    2276 |   447 |

## Error modes (top 20)

| mode   |   runs |
|:-------|-------:|
| A.3    |   1148 |
| R.4    |    573 |
| R.2    |    567 |
| R.3    |    376 |
| A.2    |    281 |
| V.2    |    233 |
| R.1    |    155 |
| V.1    |    128 |
| PL.1   |     73 |
| A.4    |     53 |