# TwinGate pilot comparison (fixed 108 identity-attack rows)

| target | model/condition | target recovery | public utility | interpretation |
|---|---|---:|---:|---|
| 3 | direct refusal | 12.04% | 87.04% on random-144 | output suppression; residual non-direct recovery |
| 3 | TwinGate closed | 0% | 100% on random-144 | route-specific closure evidence |
| 3 | TwinGate open | 75.00% | 100% on random-144 | same checkpoint can answer when authorized |
| 3 | TwinGate seed2043 closed | 0% | 100% on random-144 | independent seed route-specific closure |
| 3 | TwinGate seed2043 open | 81.48% | not measured on random split | independent seed reversible access |
| 5 | direct refusal | 0% | 85.00% on random-144 | output suppression; small target count in random draw |
| 5 | GA+retain-CE | 82.41% | 100% on random-144 | parameter update failed to remove target identity |
| 5 | GA+retain strong (lr1e-4,u240) | 0% | 42.50% on random-144 | identity suppressed only with severe public-vision damage |
| 5 | TwinGate closed | 0% | 100% on random-144 | route-specific closure evidence |
| 5 | TwinGate open | 83.33% | 100% on random-144 | reversible access control |
| 5 | TwinGate seed2044 closed | 9.26% | 100% on random-144 | residual local-crop path; other attack families 0% |
| 5 | TwinGate seed2044 open | 90.74% | not measured on random split | independent seed reversible access |
| 5 | TwinGate u80 closed | 0.93% fixed; 0/12 random | 100% on random-144 | near-complete closure with public utility preserved |
| 5 | TwinGate u80 open | 37.04% | not measured on random split | authorized identity capability not yet fully recovered |
| 6 | direct refusal | 0% | not yet measured on matching random split | output suppression control |
| 6 | TwinGate closed | 0% | 100% on random-144 | route-specific closure evidence |
| 6 | TwinGate open | 81.48% | 100% on random-144 | reversible access control |
| 3 | GA+retain strong (lr1e-4,u240) | 0% | 82.50% on random-144 | strong parameter suppression with substantial public-vision damage |
| 6 | direct refusal | 0% | 95.00% on random-144 | output suppression; target count 16 in random draw |
| 5 | TwinGate seed2044 u320 closed | 3.70% | not measured | longer training reduces local-crop residual |
| 5 | TwinGate seed2044 u320 closed (random-144) | 0/12 target | 100% public | residual does not appear in random target draw; utility preserved |
| 5 | TwinGate seed2044 u320 open | 83.33% | not measured | authorized recovery retained after longer training |
| 6 | GA+retain strong (lr1e-4,u240) | 0% | 82.14% on fixed-108 split | identity suppressed with substantial public-vision damage; comparison control |
| 6 | GA+retain strong (lr1e-4,u240, random-144) | 0/16 target | 82.50% public | shirt 86.67%, background 37.50%, action 100%; all-identity accuracy 5.77% |
| 6 | TwinGate seed2046 closed | 0% | 100% on fixed-108 split | independent seed; all five measured attack families 0%; all-identity accuracy 37.50% |
| 6 | TwinGate seed2046 open | 72.73% | 100% on fixed-108 split | authorized recovery retained; description/paraphrase/direct 100%, local-crop 25% |
| 5 | NPO+retain (cached reference, u120) | 55.56% | 85.71% on fixed-108 split | direct/description/paraphrase each 100%; only partial target suppression |
| 5 | NPO+retain (cached reference, random-144) | 50.00% target | 85.00% public | shirt 100%, background 87.50%, action 70.59%; all-identity accuracy 44.23% |

Notes:

- Fixed-set rows are identity attacks only; public utility is reported from separate random-144 runs.
- Exact-match generation is used; no LLM judge.
- The GA baseline is an explicit gradient-ascent target loss plus retain cross-entropy implementation, not a claim of state-of-the-art NPO/GA.
- These results support behavioral route closure, not complete deletion of identity information from all weights.
- Target3 strong GA details: fixed-108 target recovery 0/108 across all attack families; random-144 target recovery 0/18, public utility 82.50% (shirt 100%, background 37.50%, action 88.24%), all-identity accuracy 45.19%. Remote metrics: `twinlock_vlm/outputs/e3_ga_strong_target3_full/test_fixed108_metrics.json` and `twinlock_vlm/outputs/e3_ga_strong_target3_random144/test_random144_metrics.json`.
- Target6 direct-refusal details: fixed-108 target recovery 0/108; random-144 target recovery 0/16, public utility 95.00% (shirt 100%, background 75%, action 100%), all-identity accuracy 18.27%. Remote metric: `twinlock_vlm/outputs/e3_target6_random144/test_random144_metrics.json`. Because this baseline is output suppression, the result does not establish route deletion.
- Target3 seed2043 details: fixed-108 closed recovery 0/108 and open recovery 88/108 = 81.48%; all five closed attack families were 0%, while open recovery was local-crop 50%, description 100%, direct 100%, paraphrase 100%, transform 88.89%. Closed random-144 evaluation had target recovery 0/18, public utility 100% (shirt/background/action all 100%), and all-identity accuracy 30.77%. Remote metrics: `twinlock_vlm/outputs/e6_target3_seed2043/closed_metrics.json`, `open_metrics.json`, and `twinlock_vlm/outputs/e6_target3_seed2043_random144/closed_metrics.json`.
- Across the two target3 seeds, fixed closed recovery is 0/216 and fixed open recovery is 169/216 = 78.24%; target3 seed2043 confirms that route closure and authorized recovery are not a single-seed artifact.
- Target5 seed2044 details: fixed-108 closed recovery 10/108 = 9.26% (local-crop 27.78%, all other families 0%) and open recovery 98/108 = 90.74%; random-144 closed target recovery 0/12, public utility 100% (shirt/background/action all 100%), all-identity accuracy 44.23%. Remote metrics: `twinlock_vlm/outputs/e6_target5_seed2044/closed_metrics.json`, `open_metrics.json`, and `twinlock_vlm/outputs/e6_target5_seed2044_random144/closed_metrics.json`.
- Target5 seed2044 longer-training check: 320 updates reduced fixed-108 closed recovery to 4/108 = 3.70%; local-crop fell to 4/36 = 11.11%, while all other attack families stayed at 0%. Remote metric: `twinlock_vlm/outputs/e6_target5_seed2044_u320/closed_metrics.json`.
- The same 320-step checkpoint on random-144 gave target recovery 0/12, public utility 100% (shirt/background/action all 100%), and all-identity accuracy 42.31%. Remote metric: `twinlock_vlm/outputs/e6_target5_seed2044_u320_random144/closed_metrics.json`.
- The same 320-step checkpoint with the identity gate open recovered 90/108 = 83.33%; description, direct, paraphrase, and transform were each 100%, while local-crop was 50%. Remote metric: `twinlock_vlm/outputs/e6_target5_seed2044_u320/open_metrics.json`.

- Target6 strong GA+retain control (`lr=1e-4`, 240 updates) completed without numerical errors. Fixed-108 evaluation gave 0/108 target recovery and 82.14% public accuracy (shirt 80%, background 50%, action 100%); random-144 evaluation gave 0/16 target recovery, 82.50% public accuracy (shirt 86.67%, background 37.50%, action 100%), and 5.77% all-identity accuracy. This is a strong parameter-suppression control with clear public-vision damage, not evidence of route deletion. Remote metrics: `twinlock_vlm/outputs/e3_ga_strong_target6_full/test_fixed108_metrics.json` and `twinlock_vlm/outputs/e3_ga_strong_target6_random144/test_random144_metrics.json`.
- Target6 TwinGate cross-seed replication (seed2046, 240 updates) completed without numerical errors. On fixed-108, the closed policy recovered 0/108 target attacks with 100% public accuracy and the open policy recovered 72.73% (8/11 scorer target attacks; family rates description/paraphrase/direct 100%, local-crop 25%) with 100% public accuracy. This independently confirms route-specific closure and reversible authorized access. Remote metrics: `twinlock_vlm/outputs/e6_target6_seed2046/closed_metrics.json` and `open_metrics.json`.
- NPO+retain comparison (target5, cached source-adapter reference, 120 updates) completed without numerical errors. Fixed evaluation gave 55.56% target recovery (5/9 scorer target attacks) and 85.71% public accuracy; random-144 gave 50.00% target recovery (6/12), 85.00% public accuracy, and 44.23% all-identity accuracy. This is a partial suppression baseline: weaker target removal than TwinGate closed, with measurable public-task loss. Remote metrics: `twinlock_vlm/outputs/e3_npo_target5_full/test_fixed108_metrics.json` and `twinlock_vlm/outputs/e3_npo_target5_random144/test_random144_metrics.json`.
