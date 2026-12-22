# Fixed visual generalization protocol

## Question

Can the live desktop operator recover an entire missing-columns episode that a fixed wrist rule fails? The primary comparator is the 20 px rule. Run the 16 px rule independently as well. Compare with each using paired wins, losses and ties. A rescue requires a matched pre-action physics state and first plan, a rule failure, an operator success and a verified executed return of a contact-approved first grasp. Report whether the same objects were delivered, a substitute group was used, or the arm recovered without an override. Count each episode once per comparator. Keep all outcomes including unexpected actions. Inspect disagreement in the original JPEGs and recheck the wrist center crop.

## Design fixed before the new trials

The previous seeds are excluded. A calibration probe on 20001 showed that the fixed RGB test can stop at row 90 in the background on the right side of the tray. This is an intentional stress test for this weakness. Use two rightmost columns, C and D. Unlike the preceding experiment the first pick is the rightmost eligible column for all methods. After one return retry that column. After two consecutive returns switch to the rightmost remaining eligible alternative. After the first delivery use the leftmost eligible column. Keep V1 contact checks and retry limits active. The scripted methods receive the eligible columns from the initial layout. Skydive sees the page, including the source crop, front and wrist views. Use one inspection prompt covering count, visible tilt and slip, with tolerance for a small offset below about one fifth of a cookie length. Allow page-focus reminders only. No ground truth, fault names, condition order or per-step suggestions.

Each disturbance is applied once to the indicated member of five lifted cookies ordered by increasing world Y. Use degrees about local Y and millimeters in world X and Z. Enable ordinary physics for three controller ticks before the decision. The intervention simulates a pose error. The robot and renderer are unchanged. Hold both thresholds and the original scan strips fixed throughout. Contact checks can still override a carry request. Both scripts execute fresh physical episodes.

| Order | Seed | Eligible columns in search order | Condition | Member (1–5) | Angle | X | Z |
|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 20101 | DCB | reverse | 3 | −40 | +22 | +6 |
| 2 | 20102 | CBA | slide | 3 | 0 | −22 | −5 |
| 3 | 20100 | DCA | clean | – | – | – | – |
| 4 | 20108 | CBA | reference | 3 | +50 | −18 | 0 |
| 5 | 20106 | DBA | offset | 2 | +40 | −16 | −6 |
| 6 | 20120 | CBA | reverse | 3 | −40 | +22 | +6 |
| 7 | 20104 | DCB | slide | 3 | 0 | −22 | −5 |
| 8 | 20123 | CBA | clean | – | – | – | – |
| 9 | 20114 | DCA | reference | 3 | +50 | −18 | 0 |
| 10 | 20151 | CBA | offset | 2 | +40 | −16 | −6 |

Primary outcome is course-v1 success on the eight disturbed cases. Also report success with zero final outside cookies and expected source count, final score, steps, returns, actual time and first decision. Both clean controls are separate. Results on these selected cases cannot estimate general reliability. Compare interventions across seeds within a method only descriptively. One observation per seed and method. Do not tune thresholds on these trials.
