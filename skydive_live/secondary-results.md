# Can live inspection rescue a second faulty grasp?

**One verified rescue in five matched challenges.** On seed 20201, three separate scripted policies score 9/10 and Skydive scores 10/10 without a spill. Skydive and Foreground RGB each succeed on one of the six assigned challenges, on different seeds. The evidence supports a specific recovery mechanism. The overall rates do not establish an advantage over the stronger rule.

Start with the 56-second presentation cut, results and case review. All 48 independent MuJoCo episodes received official scores. There were no transport exclusions or budget stops. The conditional exploratory extension was unnecessary and was never run.

## Primary outcomes

| Operator | Initial tilt only | Second fault scheduled | Actually exposed | Requested / completed return on lift 3 | Mean challenge steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed retries | 6/6 | 0/6 | 6/6 | 0 / 0 | 859.3 |
| One look | 6/6 | 0/6 | 6/6 | 0 / 0 | 859.3 |
| Foreground RGB | 6/6 | 1/6 | 6/6 | 2 / 2 | 936.7 |
| Skydive | 6/6 | 1/6 | 5/6 | 3 / 2 | 898.8 |

All official successes also pass the containment check. The two reactive operators split their head-to-head comparison with one win each and four joint failures in the assigned challenges. In the five challenges with the same physical second fault across operators, Skydive succeeds on one and each alternative on zero. This is a conditional diagnostic, since reaching the branch depends on prior choices. The assigned denominator remains six. Fixed retries and One look ran separately. The first rule fired in all twelve One look episodes, producing identical decisions, scores and step counts to Fixed retries.

## The strongest paired example

Use the four-way comparison, the same seed without the second disturbance and the wrist views. All eight runs start the same way, rejecting column D twice and switching to C. They share the same pre-injection motion and object IDs. All four controls score 10/10.

| Comparison time | Observed event in the second-fault trials |
| --- | --- |
| 13.1 s | Step 495. Contact reports five cookies and V1 would carry. Only Skydive chooses to put the load back. The return completes at step 560. |
| 20.8 s | Step 665. The same five IDs 40–44 are lifted again. The maximum tilt decreases from 40.01° to 0.16°, but ID 41 remains about 31 mm off the other four in X. Skydive requests another return, completed at 728. |
| 27.0 and 32.2 s | Skydive approves two different A batches. They contain IDs 0–4 and 10–14. The original group remains in the source. |
| 35.2 s | Each comparator spills ID 41 and scores 9/10 in 872 steps. Skydive fills the target without a spill in 1,173 steps. Recovery costs 301 extra control steps in this example. |

The final tray contains ten cookies from A and the source retains the expected 50 cookies. Two cookies in the source, IDs 41 and 61, still exceed the disturbance tolerance. Zero spills does not mean a pristine source tray.

At the C inspection the five RGB edge readings are identical between the control and disturbed trials, [109, 95, 95, 90, 109]. The median is 95 and the largest deviation is 14 px. Any fixed threshold applied to this deviation gives the same decision in both cases. The live operator carries the control and rejects the disturbed grasp. For the disturbed C lift the Skydive and Foreground RGB runs have byte-identical wrist JPEGs. All four methods match on physical state. Other visual features or a different rule might also distinguish the two scenes. We cannot infer exactly what visual cue the operator used or whether a single C retry would have sufficed.

## What the comparison isolates

All four operators act through the same V1 controller. The simulated time pauses at the inspection gates. Only Skydive clicks the live page after seeing the new views. It receives the visual criteria and the retry and column instructions. It has no access through the page to the assigned seed, injected pose, ground-truth geometry, other results or added captions. It decides at discrete gates. V1 remains responsible for motion, contact checks and scoring.

- Fixed retries returns the first two grasps, then carries.
- One look runs the foreground RGB check at the first lift only. A rejection commits it to the fixed sequence. This is a scripted ablation. It does not invoke Skydive.
- Foreground RGB examines each wrist image, identifies five leading edges and returns on a missing edge or a deviation of at least 16 px from their median.
- Skydive receives the same written visual and retry instructions across trials. It can recheck and request another return on the new column.

Each method has one independent run per assignment. The paired control retains the initial tilt. The challenge adds a physical perturbation at lift three only after two completed returns to the original column and a switch to another column. Every assignment counts even if the policy skips that branch. Success requires the official full, stable target. Containment additionally requires the expected source count and no spills.

For a unique rescue, all four runs must match on the initial condition, pre-intervention history, grasp plan, IDs, and positions and velocities before injection and at inspection. The closed loop must reject a V1-approved lift, complete the return and receive official success while all three alternatives receive official failures. The stronger check adds successful controls with the same pre-intervention history. Identity checks use logged hashes of MuJoCo qpos and qvel. Comparing pixels, contact or a point increase alone cannot establish a rescue.

## Counterexamples and limits

- Reverse tilt on 20208 and its control. Pause at 13.1 s. V1 reports five held cookies and would transfer. The RGB edge deviation is 7 px, below 16 px. Only Skydive requests a return at step 489. At 20.7 s it lifts IDs 20–24 again at step 660. The largest measured tilt drops from 50° to 0.05°. The other methods also receive all five points for these cookies. The later A batch receives one point under Skydive and zero under the others. No run fills the target.
- Sideways slip on 20229. All three alternatives carry and lose ID 42 outside the trays. Skydive requests a return at step 494. The arm enters return_low at 495 and reaches skill.return_low_timeout at 915. The official score is zero. This is an execution failure following a visual decision.
- Off-center shift on 20215. Foreground RGB rejects twice on B and fills the target using A. Skydive accepts its first D grasp, skips the planned second fault, spills ID 61 and scores nine. This is a valid end-to-end loss. It cannot isolate the response to a matched second fault.
- Outer tilt on 20220. All methods accept the replacement and score nine. Their controls all score ten.

All movies use recorded MuJoCo camera streams and actual logged actions. Individual films accelerate the motion and compress waits. Comparisons align controller steps and insert pauses for reading. Angles, labels, timestamps and scores are added after the run. These are camera recordings with event overlays. They do not show a recording of the desktop or a continuous real-time motor policy.

## Reproducibility and interpretation

The pre-run design fixes the schedule, fault poses and endpoint. The operator instruction fixes the retry logic. Trials, cases, control pairs and rates preserve the denominators. The full archive also includes timestamps, motion and camera evidence, source digests, exact poses, verification code and all recordings.

The six primary seeds use six different secondary poses. Each combination has a single run per method. Layout, disturbance and possible operator variability remain confounded. A layout with no alternative column might prevent the successful substitution seen here. The first-look baseline uses a scripted first inspection. The experiment cannot isolate the value of repeated Skydive calls over a single Skydive call. The comparison concerns these exact policies in a paused simulation. It cannot establish performance in continuous control or on hardware.
