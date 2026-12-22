# Robotic Cookie Packing

A MuJoCo robot uses visual feedback and a placement record to pack cookies. When the robot lifts a replacement grasp, should it check again before moving? This project tests that question with a live desktop agent, three scripted alternatives and a paired set of disturbances.

[Watch the 56-second comparison](media/briefing.mp4) · [Inspect all 48 trials](skydive/analysis/trials.csv) · [Check the evidence](#reproduce-the-results) · [Run the controller](#run-the-controller)

![Wrist-camera comparison for seed 20201. The same five top-edge readings accompany two different grasp decisions.](media/diagnosis.png)

## The experiment

On seed **20201**, the three scripted methods each packed nine of ten cookies. Skydive sent the replacement back, checked again and finished with ten cookies and no spill. It used **301 more control steps** than the RGB rule. On seed 20215, RGB succeeded while Skydive failed before reaching the replacement disturbance.

| Inspection policy | Initial fault only | Second fault scheduled | Successful challenge seed |
| --- | ---: | ---: | --- |
| Fixed retries | 6/6 | 0/6 | — |
| Inspect once | 6/6 | 0/6 | — |
| Repeated RGB threshold | 6/6 | 1/6 | 20215 |
| Repeated Skydive inspection | 6/6 | 1/6 | 20201 |

Six layouts × two conditions × four policies give 48 assignments. All assignments count, including the early failure. All four policies reached the second disturbance on five layouts. The two repeated visual checks tied overall. The filmed case shows one recovery mechanism. These data cannot establish overall superiority or identify the internal cue used by Skydive.

The detector measured the same five top edges in both wrist images. Changing its threshold alone cannot separate these two inputs. [Inspect the protocol](skydive_live/secondary-protocol.md) or [run the detector](verify_wrist.py).

## How the system works

```mermaid
flowchart LR
    A[MuJoCo cameras] --> B[Perception and placement memory]
    B --> C[Controller lifts cookies]
    C --> D{Inspection}
    D -->|Carry| E[Deliver to target]
    D -->|Return| F[Return and regrasp]
    F -->|Observe again| A
    E -->|Next group| A
```

- **Autonomous control.** The [policy](policy/rim_pick.py) combines [RGB scene estimates](src/aiagentproject/vision/), the included slot CNN, tactile checks and [placement memory](policy/ledger.py). It controls the arm without a desktop agent.
- **Interactive recovery.** The [Skydive console](skydive_live/) pauses at decision points. The operator sees current simulated camera views and chooses an action. The controller executes the motion. [Diagnostic state](skydive_live/simulation.py) is recorded separately.
- **Between-run search.** A separate [S2 study](auto_research/) tested six rounds of parameter proposals on a privileged-state policy. On 46 matched cases the agent, random search and historical policies achieved 37, 39 and 41 successes. These cases include the screening conditions.

## Reproduce the results

The offline audit requires only **Python 3.12** and the standard library. It works without a GPU, the simulator or any private account.

```bash
git clone https://github.com/JustinFan7777777/robotic-cookie-packing.git
cd robotic-cookie-packing
python3 -B verify_results.py
```

Expect **PASS**. The audit recomputes the benchmark counts, ablations and search comparisons. It checks 48 traces, 1,523 JPEGs and 12 groups of four policies. These checks use archived data. See [the reproduction guide](REPRODUCE.md) for fresh runs, experimental boundaries and file provenance.

For the RGB check and 23 offline tests, use a Python 3.12 environment with Pillow.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install Pillow==12.3.0
python -B verify_wrist.py
python -B -m unittest discover -s skydive_live -q
```

## Run the controller

The reference setup used Linux x86-64, an NVIDIA EGL driver, Bash, uv and Python 3.12. The initial dependency installation includes PyTorch. The [upstream simulator](https://github.com/Eter0109/a3_dual_arm_sim/tree/2c36be484fe4f3eb5abc1c73c03597a887ef68fd) is pinned as a Git submodule.

```bash
git submodule update --init --depth 1
uv sync --locked --extra train
bash run.sh check
bash run.sh smoke
```

The original smoke run scored **10/10 in 425 steps** on the basic 2×5 task, seed 20000. It is a single simulator episode. The command below runs the complete seed-0 schedule with four workers.

```bash
bash run.sh full 0 4
```

| Schedule | Strict successes | Interpretation |
| --- | ---: | --- |
| Seed 0 | 131/140 | Frozen rehearsal, 111/120 base and 20/20 bonus |
| Seed 20000 | 140/140 | Development |
| Seed 21000 | 140/140 | Confirmation, consulted during development |

An exact replay of the seed-0 rehearsal includes nine timeouts. A match counts agreement with a recorded outcome, including failures. These schedules are separate from the injected-fault study.

## Credits and scope

This is the public research release of a three-person robotics project. It includes the team's control and search code, the trained checkpoint, visual recovery tools and measured outcomes. Third-party simulation code and robot assets are provided by the upstream [A3 simulator](https://github.com/Eter0109/a3_dual_arm_sim) under its [license](https://github.com/Eter0109/a3_dual_arm_sim/blob/2c36be484fe4f3eb5abc1c73c03597a887ef68fd/LICENSE) and [asset terms](https://github.com/Eter0109/a3_dual_arm_sim/blob/2c36be484fe4f3eb5abc1c73c03597a887ef68fd/assets/a3/PROVENANCE.md). Skydive is an external desktop capability. This repository contains the integration and recorded decisions. All physical results here are simulated.
