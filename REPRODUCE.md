# Reproduction guide

## What the release contains

| Directory | What to inspect |
| --- | --- |
| [policy](policy/) and [src](src/aiagentproject/) | Controller, perception, CNN training utilities, evaluation and action logic |
| [reference](reference/) | Full 140-episode rehearsal report and two paired schedules |
| [evidence/controller](evidence/controller/) | Paired controller comparisons, CNN evaluation and recorded package checks |
| [auto_research](auto_research/) and [evidence/search](evidence/search/) | S2 code, study specification, decisions, screening and matched comparison records |
| [skydive](skydive/) and [skydive_live](skydive_live/) | Trial-level outcomes, camera images, event logs, injection code, replay tools and tests |
| [Earlier studies](evidence/earlier-studies/) | Paired controls, generalization and ablation tables. Some studies reuse the same runs. |

Run commands from the checkout root. Python assertions must be enabled for the trace verifier. Do not use `-O`.

## Offline checks

```bash
python3 -B verify_results.py
python3 -B skydive_live/verify_secondary.py skydive --records-only
```

The second command runs the detailed grasp audit separately. It checks actual action sequences, state matches, terminal metrics and assigned conditions. The operator log is a record of decisions. Replaying the evidence does not reproduce the original desktop agent's reasoning.

The [control](evidence/skydive/single.jpg) and [second fault](evidence/skydive/double.jpg) images both yield `[109, 95, 95, 90, 109]`. Their maximum deviation is 14 pixels against a cutoff of 16. The recorded choices were Carry and Return. The two decisions led to distinct trajectories.

## Autonomous benchmark

Follow the [installation steps](README.md#run-the-controller) first. The dependency lock uses the original package indexes. The first installation needs access to those indexes or a populated cache. The robot policy runs CNN inference on CPU and uses NVIDIA EGL for rendering. If necessary, select a usable EGL device with `MUJOCO_EGL_DEVICE_ID`.

```bash
bash run.sh one 2x5 advanced 21007
bash run.sh full 0 4
bash run.sh full 20000 6
bash run.sh full 21000 6
```

Each full command runs 140 episodes. The last number is the worker count. The reference seed-0 run took about 3 hours 37 minutes with four workers. Inspect the new output path printed by the script. A complete report has `status=complete`, `is_standard_assessment=true` and `total.completed=140`. The verifier checks success, score and steps. Cross-machine differences can affect step counts.

The checkpoint is [course-final.pt](course-final.pt). The release retains the evaluated policy and recorded outcomes. Host paths, launcher settings, packaging and checksum manifests were adapted for distribution. Historical hashes in the evidence describe the original experiment. The public runtime has its own [checksums](runtime.sha256). Checkpoint training data and third-party learning checkpoints are outside this release.

## Collect a new visual study

This optional workflow requires an interactive desktop with Skydive access and an authorized Linux simulation host. The autonomous evaluation and offline checks work independently.

1. Install the same public checkout on the host, initialize the simulator submodule and run the autonomous smoke test. Make `uv` available to the noninteractive shell. Set `A3_PROJECT_ROOT` there to the absolute checkout path.
2. Configure the desktop's SSH alias `a3-simulator` for that host. The transport uses noninteractive SSH and exposes the console only on loopback. Keep credentials outside the repository.
3. Use the local Python environment with Pillow. For a single exploratory episode, run `python -B skydive_live/server.py --open`. To collect the scheduled experiment instead, use a fresh output directory and the commands below.

```bash
(cd skydive_live && python -B -c 'from secondary import freeze; freeze(check=False)')
python -B skydive_live/run_secondary.py --method skydive
```

Open the console at `http://127.0.0.1:8886/?skydive`. Use the [recorded operator instruction](skydive/operator-prompt.txt) and follow the scheduled trials. End the live session before running the controls sequentially.

```bash
python -B skydive_live/run_secondary.py --method always
python -B skydive_live/run_secondary.py --method once
python -B skydive_live/run_secondary.py --method foreground
python -B skydive_live/score_secondary.py
```

The schedule is frozen once per new study. Preserve existing output directories. Recollecting decisions can produce different actions. The published data include decision frames and a comparison film. Rendering new movies from scratch also needs the corresponding full camera streams, Node.js, the canvas dependency and FFmpeg. Continuous capture streams are kept separately.

## Search study

The [comparison function](auto_research/compare_arms.py) recomputes all three arms from the included outcomes. The main offline audit calls it and checks proposal links and early stopping. The 46 cases include seven screening conditions. The 21 paired early-stop comparisons saved 94,793 of 145,705 steps while preserving strict labels in those pairs.

The historical search driver checks exact Git objects, historical controller snapshots and an external worker setup. Those private histories and live agent sessions are excluded. The driver documents the original procedure. Use the included evaluation data for a portable recount. The archived decision text and original operator prompt retain their collection language.
