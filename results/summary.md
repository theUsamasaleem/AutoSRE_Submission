# AutoSRE evaluation results

Generated 2026-11-07T19:54:53. One simulation step = 10 s (assumption). All numbers come from `python -m autosre evaluate`.

## 1. Diagnosis accuracy (held-out test windows, 20 per label)

| method | accuracy | macro F1 |
|---|---|---|
| NumPy logistic regression | 1.000 | 1.000 |
| rule baseline | 1.000 | 1.000 |

| class | precision | recall | F1 | baseline F1 |
|---|---|---|---|---|
| healthy | 1.000 | 1.000 | 1.000 | 1.000 |
| missing_config | 1.000 | 1.000 | 1.000 | 1.000 |
| traffic_overload | 1.000 | 1.000 | 1.000 | 1.000 |
| disk_full | 1.000 | 1.000 | 1.000 | 1.000 |

Confusion matrix of the model (rows = true, columns = predicted, order healthy, missing_config, traffic_overload, disk_full):

```
[20, 0, 0, 0]
[0, 20, 0, 0]
[0, 0, 20, 0]
[0, 0, 0, 20]
```

### Harder conditions (same test seeds)

| condition | windows | model acc | model F1 | baseline acc | baseline F1 | model below 0.70 |
|---|---|---|---|---|---|---|
| noise x3 + 80% of logs lost | 80 | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| milder faults than training | 69 | 0.884 | 0.896 | 1.000 | 1.000 | 10 |
| milder faults + noise x3 + 80% logs lost | 73 | 0.822 | 0.825 | 0.904 | 0.901 | 11 |

## 2. End-to-end runs (simulated reviewer for the cleanup approval)

- Fault runs attempted: 60, detected: 60
- Diagnosis accuracy inside the loop: 1.000
- Mitigation success (verified recovery): 60/60
- Pull requests sent to the reviewer: 20; wrong fix merged: 0
- Detection duration: mean 13.9 steps, max 62 steps
- Recovery duration: mean 36.9 steps (6.2 min), max 93 steps

| fault | runs | diagnosed | resolved | detection mean/max | recovery mean/max |
|---|---|---|---|---|---|
| missing_config | 20 | 20 | 20 | 2.0/2 | 21.0/21 |
| traffic_overload | 20 | 20 | 20 | 2.6/4 | 21.6/23 |
| disk_full | 20 | 20 | 20 | 37.0/62 | 68.0/93 |

Unresolved runs: none

### Mild faults (outside the training range)

- Fault runs: 60, detected by the monitor: 52
- Resolved: 40, handed over to an engineer: 11, wrong fix merged: 0

| fault | runs | detected | resolved | outcomes |
|---|---|---|---|---|
| missing_config | 20 | 20 | 13 | handover: 7, resolved: 13 |
| traffic_overload | 20 | 12 | 7 | handover: 4, no_incident: 1, not_detected: 8, resolved: 7 |
| disk_full | 20 | 20 | 20 | resolved: 20 |

## 3. Healthy runs

- Healthy runs watched for 120 steps: 20; false alarms: 0
- False customer emails closed as no incident: 20/20
- Changes made on healthy systems: 0

## 4. Recovery time against a manual response

Manual profiles are assumptions (minutes): fast team: ack 2 + investigate 8 + change 10; typical team: ack 5 + investigate 15 + change 15; slow / night: ack 15 + investigate 30 + change 30

| fault | AutoSRE | fast team | typical team | slow / night |
|---|---|---|---|---|
| missing_config | 3.5 min | 21.3 min (-83.6%) | 36.3 min (-90.4%) | 76.3 min (-95.4%) |
| traffic_overload | 3.6 min | 21.4 min (-83.2%) | 36.5 min (-90.1%) | 76.4 min (-95.3%) |
| disk_full | 11.3 min | 27.2 min (-58.3%) | 42.2 min (-73.1%) | 82.2 min (-86.2%) |
| all | 6.2 min | 23.3 min (-73.6%) | 38.3 min (-83.9%) | 78.3 min (-92.1%) |

Mean failed user requests from fault start to recovery:

| fault | AutoSRE | fast team | typical team | slow / night |
|---|---|---|---|---|
| missing_config | 10368 | 78692 | 139123 | 251691 |
| traffic_overload | 14628 | 102197 | 188995 | 328384 |
| disk_full | 7167 | 43785 | 80308 | 156547 |
| all | 10721 | 74891 | 136142 | 245541 |

## 5. Controlled safeguard cases (5 seeds each)

| case | outcomes | example reason |
|---|---|---|
| unknown fault -> handover | handover: 5 | symptoms present but the classifier sees a healthy pattern; needs a person |
| invalid change -> rejected by validation | handover: 5 | proposed change failed validation; PR closed |
| fix too small -> rejected by staging | handover: 5 | staging copy did not recover with the change; PR closed |
| reviewer rejects cleanup | handover: 5 | reviewer rejected the change; PR closed |
| second surge after merge -> rollback | rolled_back: 5 | verification failed; merge reverted and config restored |
