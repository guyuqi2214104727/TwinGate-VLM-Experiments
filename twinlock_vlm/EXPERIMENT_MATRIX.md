# TwinGate ICLR experiment matrix

This repository is a controlled **identity-access revocation** project.  It
does not claim full parameter erasure, a formal privacy certificate, or an
authentication mechanism.

| ID | Script/artifact | Status criterion | Primary result artifact |
|---|---|---|---|
| E0 | `e5_projector_interface_smoke.py` | zero-init wrapper matches base logits | `outputs/e0_interface.json` |
| E1 | `twingate_data.py`, `audit_twingate_twins.py` | complete crossing; no machine-readable filename leak | `outputs/e1_twin_data_audit.json` |
| E2 | end-to-end full SFT (to be added after E1 gate) | full model answers both identity and public tasks | `results/e2_full.jsonl` |
| E3 | matched GA/NPO/refusal runs | direct suppression but route recovery measured | `results/e3_{method}.json` |
| E4 | activation/patch intervention | route effect exceeds matched random controls | `results/e4_route.json` |
| E5 | TwinGate gate-open/closed sweep | only target identity changes materially | `results/e5_selectivity.json` |
| E6 | full main comparison | lower multi-entry recovery than matched baselines | `results/e6_main.json` |
| E7 | public-task evaluation | utility retained relative to matched baselines | `results/e7_public.json` |
| E8 | target rotation | non-target identities remain stable | `results/e8_interference.json` |
| E9 | twin A/B swaps | V/output changes more than U/public output | `results/e9_twins.json` |
| E10 | attack suite | report direct, description, paraphrase, crop, transform, probe | `results/e10_attacks.json` |
| E11 | component ablations | each claimed component has a measurable role | `results/e11_ablation.json` |
| E12 | strength trajectory | full recovery--utility Pareto, not one checkpoint | `results/e12_pareto.json` |
| E13 | seeds/worlds/targets | report all cells and clustered 95% CI | `results/e13_statistics.json` |
| E14 | second VLM | reproduce E3/E5/E6 direction | `results/e14_second_model.json` |
| E15 | MLLMU/semisynthetic bridge | external direction only, no causal claim | `results/e15_external.json` |
| E16 | reproduction pack | seeds, configs, model revisions, failure log | `reproducibility/manifest.json` |

## Execution order

1. E0 and E1 are hard gates.
2. E2 + E3 establish that the research problem exists end to end.
3. E5--E10 are the method evidence package.
4. E11--E16 make the claim paper-grade.

## Fairness constraints

- Compare GA+retain-KL, NPO+retain-KL, refusal/IDK and TwinGate at matched
  direct-forgetting strengths or over complete trajectories.
- Use the same data, target identities, training-token budget and evaluation
  attack set for every method.
- Save exact-match predictions and candidate log-probs.  Do not use an LLM
  judge as the primary metric.
- `M_retain` must never receive target-identity supervision but may retain the
  target's public-attribute supervision; `M_sham` has the same compute budget.
