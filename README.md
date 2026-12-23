# AutoSRE: An Autonomous Agent for Incident Diagnosis and Pull Request Based Remediation

Agentic AI course project, MS Computer Science, FAST-NUCES Karachi.
Supervisor: Dr. Jawwad A. Shamsi

## Group members

| Name | Roll number |
|---|---|
| Syed Muhammad Yaseen | 25K-7814 |
| Usama Saleem | 25K-7803 |

## Video

2-minute demo (unlisted): VIDEO_URL_HERE

## Contents

| Item | Location |
|---|---|
| Final report | [`report/AutoSRE_Final_Report.pdf`](report/AutoSRE_Final_Report.pdf) (Section 13: Contribution from Each Member) |
| Presentation | [`presentation/AutoSRE_Final_Presentation.pptx`](presentation/AutoSRE_Final_Presentation.pptx) ([PDF](presentation/AutoSRE_Final_Presentation.pdf)) |
| Code | [`autosre/`](autosre/) (Python and NumPy only) |
| Dataset | [`data/`](data/): `autosre.db` (SQLite, 280 simulated runs) and the same data as CSV |
| Trained model | [`models/classifier.json`](models/classifier.json) (weights, normalisation, loss curve) |
| Training and evaluation results | [`results/`](results/): `training.json`, `summary.md` and the CSV result tables |
| Sample incident emails | [`samples/emails/`](samples/emails/) |
| Tests | [`tests/`](tests/) |

## About the project

AutoSRE watches a simulated web service (gateway, orders service, database). When an alert or a
user email arrives, it collects metrics and logs, diagnoses the fault with a logistic regression
classifier written in NumPy, writes the fix on a Git branch, opens a pull request, validates it,
tests it on a staging copy of production, merges it (asking a person first for risky fixes),
verifies that the service has recovered, and reverts the change if it has not. No LLM is used.

Key results (from `results/summary.md`): 60 of 60 end-to-end fault runs diagnosed and resolved,
zero wrong fixes merged, and mean recovery time reduced from an assumed 38 minutes to about 6.

## Contribution from each member

- **Syed Muhammad Yaseen (25K-7814):** simulator and fault injection, dataset generation and
  features, NumPy classifier and rule baseline, evaluation and results; report sections on data,
  model and evaluation.
- **Usama Saleem (25K-7803):** architecture, agent loop and tool harness, alert monitor and email
  triggers, playbooks and Git pull request delivery with staging, approval and rollback, web demo
  and tests; report sections on the agent and delivery, presentation and video.
- **Together:** proposal, integration testing, introduction, discussion and conclusion, proofreading.

## How to run

Requires Python 3.9+ and Git.

```bash
pip install -r requirements.txt      # numpy and pytest
python3 -m pytest -q                 # run the tests
python3 -m autosre web               # web demo at http://localhost:8000
python3 -m autosre --help            # all commands
```
