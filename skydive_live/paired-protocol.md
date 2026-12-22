# Paired visual recovery study

## Objective and frozen choices

Test whether visual inspection can recover a complete task when the same frozen V1 contact checks would permit transporting an unstable group. The unit of analysis is one complete simulator episode. Use the benchmark's final success flag for success rate. Stable count out of ten, controller steps, retries, matched wins and losses are separate metrics. A score of nine fails.

The calibration set consists only of 20000 and 20001. It includes approximate open-loop physics screens, full scripted direct and retry runs, and a scripted replan check. Exclude them all from evaluation.

Freeze the +50° local-Y rotation and −18 mm world-X displacement of one middle cookie on the first lift. No vertical change. Use one intervention before the first contact sample, then normal dynamics. This is a deliberately constructed stress test. It was selected after observing recurring lateral misalignment on the second grasp. The Mac sends no ground truth to the operator. Log hashes of pre-action qpos and qvel, JPG files, estimator status, chosen branch, object IDs and endpoint metrics.

Use four further seeds with three intact columns and a missing outer column. Specify two layouts to vary proximity to a source wall. Do not replace a seed after seeing scores. Include a separate undisturbed check on the same seed as one disturbed case. Never pool the check with the stress-test denominator.

| Order | Seed | Available columns | Perturbed approach |
| --- | --- | --- | --- |
| 1 | 20020 | B C D | 1 |
| 2 | 20014 | A B C | 1 |
| 3 | 20020 | B C D | none |
| 4 | 20034 | B C D | 1 |
| 5 | 20017 | A B C | 1 |

## Comparison

- Direct. Choose the leftmost then rightmost eligible column, always request Carry and keep all V1 checks. The source order is specified from the known layout. V1 retains low-level grasping and target placement for every method.
- RGB rule. Use five 5-pixel-wide strips centered at 107, 117, 128, 138 and 148 in the 256 px left wrist JPEG. Find the first row from 90 to 175 where R minus B is at least 70 and G exceeds B. A missing edge takes row 176. Compute each strip median. Return if any differs by at least 16 px from the group median. Use the same fixed eligible columns as Direct. Re-pick the same column after one return and switch after two. The rule cannot read angles or IDs. Background colors and camera pose can confound it.
- Skydive. Give a visual inspection instruction with the same re-pick and switch options. Use visible columns and current cameras. Compare count, alignment and protrusion. Tolerate minor offsets below approximately one fifth of a visible cookie length. No step-specific answers, order hints, ground truth or recorded images. Allow focus reminders without decisions. The agent has access to multiple cameras, while the RGB rule inspects the wrist alone.
- Compare the cases by seed, perturbation, actual first plan, physics fingerprint and images. Report divergences. Count a rescued task only for Direct failure and live success after a validated operator veto. Track whether the original objects were delivered or a different group was used. Preserve unexpected actions and incomplete outcomes. Restrict claims to these selected simulated cases.
