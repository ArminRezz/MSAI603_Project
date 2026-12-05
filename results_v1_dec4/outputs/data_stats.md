# Dataset statistics (Who&When Pro, text split)

- Raw rows: 6,257; usable runs: 6,051; steps: 37,814
- Runs dropped: 206 {'debate: several agents jointly at fault': 204, 'dylan: several agents jointly at fault': 2}
- Runs where the dataset accepts more than one step: 109
- Frameworks (8): smolagents (3276), mathchat (920), magentic-one (811), alfagent (311), macnet (261), debate (241), dylan (150), metagpt (81)
- Benchmarks: 16
- Error modes: 14 distinct codes
- Steps per run: median 4, mean 6.2, 90th pct 11, max 31
- Decisive step relative position: median 0.83
- Task groups: 2,408; runs per group: median 2, max 41 (groups with >1 run: 67%) -> why the split is grouped
- Held-out frameworks: ['magentic-one', 'debate']; 5% of their runs share a task with training
- Split sizes (runs): train 3,532, heldout_fw 1,052, test 746, val 721
- Expected accuracy of a uniform random guess (test): 0.255

## Label alignment per framework

| framework    |   raw_runs |   joint_fault |   label_valid |   agent_match |   agent_checked |
|:-------------|-----------:|--------------:|--------------:|--------------:|----------------:|
| alfagent     |        311 |             0 |             1 |           nan |               0 |
| debate       |        445 |           204 |             1 |             1 |             241 |
| dylan        |        152 |             2 |             1 |             1 |             150 |
| macnet       |        261 |             0 |             1 |             1 |             261 |
| magentic-one |        811 |             0 |             1 |             1 |             811 |
| mathchat     |        920 |             0 |             1 |             1 |             920 |
| metagpt      |         81 |             0 |             1 |             1 |              81 |
| smolagents   |       3276 |             0 |             1 |           nan |               0 |

## Runs by framework and split

| framework    |   heldout_fw |   test |   train |   val |
|:-------------|-------------:|-------:|--------:|------:|
| alfagent     |            0 |     34 |     212 |    65 |
| debate       |          241 |      0 |       0 |     0 |
| dylan        |            0 |     20 |     113 |    17 |
| macnet       |            0 |     37 |     181 |    43 |
| magentic-one |          811 |      0 |       0 |     0 |
| mathchat     |            0 |     94 |     690 |   136 |
| metagpt      |            0 |     13 |      56 |    12 |
| smolagents   |            0 |    548 |    2280 |   448 |

## Error modes (top 20)

| mode   |   runs |
|:-------|-------:|
| A.3    |   1207 |
| R.4    |   1120 |
| R.2    |   1089 |
| R.3    |    739 |
| R.1    |    621 |
| V.2    |    486 |
| A.2    |    287 |
| C.3    |    140 |
| V.1    |    128 |
| PL.1   |     90 |
| A.4    |     53 |
| C.2    |     33 |
| A.1    |     31 |
| C.1    |     27 |