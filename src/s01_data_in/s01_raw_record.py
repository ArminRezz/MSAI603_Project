"""One Raw row of Who&When Pro. Not a Native row.

File: Hugging Face data/text.jsonl. task, trajectory, and ground_truth are JSON stored as text.
s03_build_steps.py turns this into Native runs.pkl and steps.pkl.

id              run id. alfworld_alfagent_0001
framework       the agent system that wrote the log. Same thing as "agent system". alfagent, smolagents, magentic-one, ...
benchmark       where the task came from. alfworld
task            {"query": "..."} the question
trajectory      the log. The first entry is often kind "user", the question again.
ground_truth    the label. {"agent": null, "step": 6, "mode": "A.4"}
extras          unused. often {}
"""

COLUMNS = ["id", "framework", "benchmark", "task", "trajectory", "ground_truth", "extras"]
