# Emotion-guided co-manipulation

River Adkins and Juan Alvarez · MIT · Spring 2026

When two robots carry a table, how closely should the autonomous partner mirror a human operator? We explored whether cues from facial expressions could change how the second robot follows and steadies the table in MuJoCo.

I integrated expression scores with the teleoperation loop, worked on mode switching and added paired analysis of trust and workload. Juan contributed to Hume integration, logging, operator prompts and controller tests. The experiment and system design were collaborative.

## Controller

The research prototype read Hume expression scores and used weighted averages to choose a gain set. The follower mirrors lateral motion, corrects position and velocity error, and adjusts wrist pitch and roll from table orientation. A five-second cooldown delays a return to calm after hesitant or stressed modes.

```mermaid
flowchart LR
    S[Synthetic scores] --> M[Weighted mode selection]
    M --> G[Follow and wrist gains]
    T[Leader motion and table tilt] --> C[Feedback controller]
    G --> C
    C --> A[Bounded follower commands]
```

## Run the offline example

From this directory with Python 3.9–3.12, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The example uses NumPy and a synthetic state in place of MuJoCo. It never opens a camera, starts a network connection or reads study files. It creates a fresh controller for each case.

| Synthetic cue | Mode | Follower y command |
|---|---|---:|
| Input disabled | Baseline | −0.122 |
| Calmness | Calm | −0.126 |
| Confusion | Hesitant | −0.118 |
| Distress | Stressed | −0.114 |

With a leader position and command of 0.1, a level table and zero velocities, the stressed setting produces the smallest correction to the mirrored command of −0.1. The script checks mode selection and the resulting command. It does not test switching over time or the full dynamics.

## Study boundaries

The original study compared trust and workload across paired conditions. This code-only example contains no study results, recordings, participant records, capture pipeline or robot assets. The mode labels are heuristic control inputs. Expression scores cannot establish a person's internal state, and this demo provides no evidence of improved trust or reduced workload.
