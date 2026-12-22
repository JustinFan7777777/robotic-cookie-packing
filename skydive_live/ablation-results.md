# When should the arm put a grasp back?

**Research extension · A3 MuJoCo · 17 December 2026**

Skydive acted as a live visual supervisor at explicit decision points. On four selected D-start layouts it accepted all four normal first grasps, rejected all four severe ones, and accepted all four mild ones. Skydive completed all four normal and all four severe trials. It failed on all four mild trials. Blind retries rescued those mild cases too, at the cost of extra motion on normal grasps.

The defensible contribution is a working visual feedback loop with a measurable boundary. It can reject a grasp that passes the robot's contact check and change the subsequent physical trajectory. This study establishes no general performance advantage over simple recovery policies.

## Main comparison

All methods used the same four initial layouts at each severity. Each success requires a full and stable target under the course evaluator. An extra containment check requires the expected source count and no cookie outside both trays. A method can recover by filling the target with other groups.

| Method | Normal | Mild | Severe | Severe + contained | All matched |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB 16 px | 4/4 (100.0%) | 0/4 (0.0%) | 0/4 (0.0%) | 0/4 (0.0%) | 4/12 (33.3%) |
| RGB 20 px | 4/4 (100.0%) | 0/4 (0.0%) | 0/4 (0.0%) | 0/4 (0.0%) | 4/12 (33.3%) |
| Always Retry Twice | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 3/4 (75.0%) | 12/12 (100.0%) |
| Foreground RGB | 4/4 (100.0%) | 0/4 (0.0%) | 4/4 (100.0%) | 3/4 (75.0%) | 8/12 (66.7%) |
| Skydive | 4/4 (100.0%) | 0/4 (0.0%) | 4/4 (100.0%) | 3/4 (75.0%) | 8/12 (66.7%) |

First-lift return requests and the mean number of simulator steps answer different questions. Each fraction below counts episodes where the operator requested a return on the first lift. Cost includes all control steps in the episode, including unsuccessful attempts.

| Method | Return on normal | Return on mild | Return on severe | Steps normal | Steps mild | Steps severe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RGB 16 px | 0/4 (0.0%) | 0/4 (0.0%) | 0/4 (0.0%) | 467.00 | 528.50 | 536.50 |
| RGB 20 px | 0/4 (0.0%) | 0/4 (0.0%) | 0/4 (0.0%) | 467.00 | 528.50 | 536.50 |
| Always Retry Twice | 4/4 (100.0%) | 4/4 (100.0%) | 4/4 (100.0%) | 798.25 | 799.75 | 807.50 |
| Foreground RGB | 0/4 (0.0%) | 0/4 (0.0%) | 4/4 (100.0%) | 467.00 | 528.50 | 985.25 |
| Skydive | 0/4 (0.0%) | 0/4 (0.0%) | 4/4 (100.0%) | 467.00 | 528.50 | 807.50 |

- **Normal.** Skydive averaged 467.00 steps. Always Retry Twice averaged 798.25. Avoiding two unnecessary returns saved 331.25 steps per normal trial, or 41.5% of the fixed policy's steps.
- **Severe.** Skydive and Always Retry Twice issued the same complete sequence of commands in 4/4 trials. All original five objects stayed out of the credited target in these four Skydive runs. Each run succeeded by switching to other groups. On 20101, cookie 62 ended outside both trays. Skydive, fixed retries and Foreground RGB each achieved 3/4 contained successes.
- **Mild.** Skydive's scores were 7, 9, 9 and 9 on 20101, 20106, 20104 and 20114. On every run the outside count was zero and the expected 50 cookies remained at the source. Incomplete credit can occur without a spill. Foreground RGB made the same first choices. Fixed retries succeeded on all four.
- **Matched outcomes.** The live operator’s paired comparisons across the 12 matched conditions were RGB 16 px (4 wins, 0 losses), RGB 20 px (4 wins, 0 losses), Always Retry Twice (0 wins, 4 losses), Foreground RGB (0 wins, 0 losses). Foreground RGB agreed with the live first choice 12/12 times and issued the same full action sequence 10/12 times. Skydive used 711 fewer control steps than Foreground RGB across these 12 conditions (601.00 versus 660.25 on average). Its mean elapsed time was higher (101.94 s versus 95.78 s). The runs shared a remote server, so wall time reflects variable load as well as UI latency.

### Each matched case

Numbers give the cookies credited to the target out of ten. An asterisk means at least one object ended outside both trays. The final two columns give live actions and live control steps.

| Seed | Condition | 16 px | 20 px | Fixed retries | Foreground | Skydive | Live actions | Steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20101 | clean | 10 | 10 | 10 | 10 | 10 | D carry B carry | 459 |
| 20101 | mild | 7 | 7 | 10 | 7 | 7 | D carry B carry | 519 |
| 20101 | severe | 9\* | 9\* | 10\* | 10\* | 10\* | D return D return C carry B carry | 796 |
| 20106 | clean | 10 | 10 | 10 | 10 | 10 | D carry A carry | 468 |
| 20106 | mild | 9 | 9 | 10 | 9 | 9 | D carry A carry | 531 |
| 20106 | severe | 9\* | 9\* | 10 | 10 | 10 | D return D return B carry A carry | 788 |
| 20104 | clean | 10 | 10 | 10 | 10 | 10 | D carry B carry | 464 |
| 20104 | mild | 9 | 9 | 10 | 9 | 9 | D carry B carry | 526 |
| 20104 | severe | 9\* | 9\* | 10 | 10 | 10 | D return D return C carry B carry | 835 |
| 20114 | clean | 10 | 10 | 10 | 10 | 10 | D carry A carry | 477 |
| 20114 | mild | 9 | 9 | 10 | 9 | 9 | D carry A carry | 538 |
| 20114 | severe | 9 | 9 | 10 | 10 | 10 | D return D return C carry A carry | 811 |

## Original ten scenarios with two additional controls

Reuse the original eight severe trials and two other clean controls for the old methods, and run the two new policies on the same scenarios. The four new live severe repeats matched the original live actions, first physics hashes, steps, scores and containment on all four D-start layouts. They remain in the primary view. The analysis below retains the original live outcomes.

| Method | Severe | Severe + contained | Clean | All ten | Severe, all scored |
| --- | ---: | ---: | ---: | ---: | ---: |
| RGB 16 px | 4/8 (50.0%) | 4/8 (50.0%) | 2/2 (100.0%) | 6/10 (60.0%) | 3/7 (42.9%) |
| RGB 20 px | 2/8 (25.0%) | 2/8 (25.0%) | 2/2 (100.0%) | 4/10 (40.0%) | 2/7 (28.6%) |
| Always Retry Twice | 8/8 (100.0%) | 7/8 (87.5%) | 2/2 (100.0%) | 10/10 (100.0%) | 7/7 (100.0%) |
| Foreground RGB | 8/8 (100.0%) | 7/8 (87.5%) | 2/2 (100.0%) | 10/10 (100.0%) | 7/7 (100.0%) |
| Skydive | 8/8 (100.0%) | 7/8 (87.5%) | 2/2 (100.0%) | 10/10 (100.0%) | 7/7 (100.0%) |

The 20 px rule exhausted its 14 decisions on 20120. The scheduled-attempt analysis counts this as unsuccessful and leaves the course score blank. The all-scored view removes the entire 20120 case for every method. No diagnostic replay replaces a scheduled trial.

On the eight original severe cases, Skydive issued the same full sequence as Always Retry Twice 8/8 times and as Foreground RGB 6/8 times. Against fixed retries there were 0 wins and 0 losses. Against Foreground RGB there were 0 wins and 0 losses. A win means the live operator alone succeeded in the pair. Case selection and low sample size limit generalization.


## Experimental boundaries


- The [frozen protocol](ablation-protocol.md) specifies the arms, schedule and first-lift perturbations. Mild means one third of the rotation and translation on the same cookie. It gives no guarantee that carrying the grasp is safe. Seed, layout and disturbance type vary together. The four D-start layouts were selected after seeing the two original thresholds fail. The foreground rule was developed after inspecting earlier evidence. These are descriptive challenge sets.
- The native V1 motion and contact controller stays active. The desktop application sees live simulation cameras and page controls, and chooses a column or an inspection action through the UI. Each selection and lift pauses for a decision. The operator instruction provides a qualitative visual criterion and a retry and switch policy. That policy is human-specified. The simulation state, injected pose, identities, contacts and scores are used for audit. The script baselines receive available column identities. This is a system comparison with different observation interfaces.
- For the 12 fresh live trials the server recorded 32 lift decisions with median gate-to-acceptance time 1.391 s and range 0.853–25.140 s. These include desktop and transport overhead. Simulation steps quantify motion. The films compress motion and waits. None of these quantities measure model-only latency.
- There are 60 new physical trials and 34 retained records. The primary view contains 12 new live runs, 24 new controls, 12 new threshold runs and 12 historical threshold records. The historical view contains the original 30 and 20 new controls. Sixteen scripted records occur in both views. Use assignments to identify them. Never pool 110 entries as independent runs.
- All 88/88 panel comparisons match the first plan, object IDs, initial inspection step, controller history, simulator version, adapter and physics hash. The displayed central wrist crop was pixel-identical for 67/88 pairs. The maximum mean absolute pixel difference across center crops was 0.00346 on a 0–255 scale. The five scanned strips matched exactly in 88/88 pairs. All three RGB votes agreed on the two images in 88/88 pairs. These counts describe the first lift.
- The four seed groups each have one pre-injection pose among the perturbed runs, one first plan, one initial object set and one phase history. At common recorded steps before injection there are no differences in the logged phase, column and tool position. Individual films and traces are in the full gallery. The original stream hashes and source versions are in the manifest. No new run was excluded.
