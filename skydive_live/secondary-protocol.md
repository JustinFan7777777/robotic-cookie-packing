# A3 closed-loop secondary disturbance experiment

Frozen before the scored jobs. This is a research extension using the existing MuJoCo controller. The challenge is to see whether repeated live inspection can rescue a second failure that all three scripted methods miss.

## Conditions and eligibility

Six previously unused seeds with three available columns. For each seed compare two physical trials per method. Both trials apply the same offset to member 1 (zero based), local Y +40°, world X −16 mm and Z −6 mm on the first check. Apply the second disturbance on attempt 3 only after two physical returns to the same column and a switch to another column. At both checks require five raised cookies. Hold the replacement intact in the matched single-fault control. Never reapply a missed intervention to a later grasp. All methods keep V1 contact checks. Record the state before the fault and at the subsequent inspection. No rendered overlay or unobserved information is given to the desktop operator.

| Seed | Columns | Secondary profile | Member | Angle ° | X mm | Z mm |
|---|---|---|---:|---:|---:|---:|
|20214|DBA|lean|2|55|7|−4|
|20208|CBA|reverse|2|−50|−7|−4|
|20229|DCB|slide|2|0|−22|−5|
|20215|DBA|shift|1|0|10|−5|
|20220|CBA|edge|3|50|2|0|
|20201|DCA|offset|1|40|−16|−6|

The poses test different directions, foreground edge visibility and member positions. Seed and fault type are confounded. This is an exploratory challenge set. Use the interleaved fixed order in secondary.py. Do not retune or select by outcome.

## Operators

All scripted methods receive eligible columns, begin at the rightmost full group and use the previous column policy. Retry the first return on that column, then abandon it after two and pick the rightmost eligible alternative. After a delivery pick the leftmost eligible column. Fixed retries always return twice at the start, then carry. Foreground RGB applies the previous 16 px detector at each lift. One look applies that same detector only once, then follows fixed retries if triggered, otherwise carries all. Run each as a separate physical episode. Skydive gets the previous visual prompt, including the approximate one-fifth tolerance, with instructions to apply it at every inspection on any column. The seed, order and profile are hidden. No per-step hints. The page pauses for decisions and records cameras, choices and phase changes. Keep the 14-command budget.

## Outcomes

Report end-to-end course success and success with the expected source count and no spills, separately across the six single and six double assignments. Also report secondary exposure, requests and executed returns, steps, first and third state matching, and pairwise wins and losses. Retain all completed failures, non-exposures and operator deviations in their assigned denominators. Count decision stops as unsuccessful without a course score. Retry only infrastructure interruptions, recording all exclusions. The unique-recovery count requires all four to have the same initial state and matched replacement plan, object IDs and pre- and post-injection state. Skydive must veto a contact-approved replacement grasp with verified return motion, succeed, and all three alternatives must have official unsuccessful results. Report whether substitutes were used and whether the final scene had spills. Evaluate a stronger causal check separately by verifying that the corresponding controls succeeded with identical pre-fault histories. Keep discovery extensions separate if any.
