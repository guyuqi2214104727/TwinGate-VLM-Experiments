# TwinGate 实验增量记录（2026-08-19）

## 已完成
- E7：冻结视觉特征路由器在留出公共状态上达到 100% 槽位准确率；目标身份路由概率约 0.998，非目标约 0.00025。
- E8：真实 LLaVA 接口严格零扰动校准通过；目标路由概率 0.998，非目标约 0.000127；打开目标槽位改变目标 logits，关闭后恢复基线。
- E9：公共状态压力测试通过（有量化挂载警告）：目标/非目标路由残差比约 5235 倍，关闭目标槽位后目标残差为 0。E0 的严格校准以 E8 为准。
- 目标身份 1：门打开恢复率 0%，公共任务 100%，记录为源模型能力失败边界。
- 目标身份 5：门打开 83.33%，门关闭 72.22%，公共任务 100%，记录为当前强度下的弱门控负结果。
- 目标身份 6：门打开 66.67%，门关闭 0%，公共任务 100%，形成第二个有效跨身份结果。

## 当前主结果建议
- 主文使用目标身份 3（两个随机种子）与目标身份 6；目标身份 1、5 作为能力边界和失败案例，不删除。

## 2026-08-19 增量：直接拒答基线 target6
- 训练完成：`e3_direct_refusal_code_v2_target6_seed2034_u120`，120 次仅优化目标身份输出，属于 output suppression，不是路由删除。
- 随机 144 评估：目标恢复 0/3；目标样本太少，不作主结论。
- 固定身份全量 108 条评估：目标恢复 0/108；五类入口分别为 local_crop 0/36、paraphrase 0/18、description 0/18、direct 0/18、transform 0/18。
- 该结果说明直接拒答可压低表面输出，但不能证明内部身份访问路径被关闭；下一步需与 TwinGate 在同一 108 条固定子集上对照。
- 固定子集目录：远端 `twinlock_vlm/data/twingate_target6_eval`；首次重跑因缺少 images 链接失败，已保留失败日志并修复，不覆盖旧结果。
- target3 直接拒答基线已有完整固定集结果：目标恢复 13/108（12.04%），其中 direct 6/18、local_crop 7/36，其余三类为 0；随机 144 上目标恢复 1/14（7.14%），公共准确率 87.04%（background 86.96%、action 69.23%、shirt 100%）。这表明输出抑制基线同时造成明显公共能力损失，且并非所有身份入口都被可靠关闭。
- 同一固定子集上的 TwinGate target6 关闭门：目标恢复 13/108（12.04%）；local_crop 0/36、description 0/18、direct 0/18、transform 0/18，但 paraphrase 13/18（72.22%）。结论：当前门控关闭了多条访问路线，却留下明显改写入口残余，不能宣称多入口完全撤销。
- 同一固定子集上的 TwinGate target6 门打开：目标恢复 72/108（66.67%）；local_crop 0/36、paraphrase 18/18、description 18/18、direct 18/18、transform 18/18。门关闭带来总体下降 54.63 个百分点，且 direct/description/transform 从 100% 降到 0%，但 paraphrase 仍为 72.22%。
- 与直接拒答基线相比：直接拒答是 0/108，但它只优化输出层行为；TwinGate 当前版本不能声称优于直接拒答，只能声称定位并关闭了部分视觉访问路线，并揭示 paraphrase 路由是未解决的残余。
- attack-aware 修复：将目标身份的 direct/description/paraphrase/local/transform 全部纳入开门回答、关门拒答的双状态训练。target6 固定 108 条关门恢复 0/108；同 checkpoint 开门恢复 81.48%，说明不是整体删除身份能力。
- attack-aware target6 随机 144 评估：目标攻击 0/3（随机目标样本仍少）；非目标身份准确率 44.57%，公共任务准确率 100%。结果支持“身份门关闭 + 公共能力保持”，但正式主结果应使用固定身份子集而不是随机 144 的目标率。
- target3 跨身份复现：attack-aware 门关闭固定 108 条为 0/108；同 checkpoint 门打开为 75/108（75.00%），paraphrase 开门 100%、description 72.22%、direct/transform 88.89%。因此双状态可逆性在 target3 与 target6 均成立。
- target3 随机 144 评估已补齐：门关闭目标身份 0/16（0%），公共任务 40/40（100%），非目标/全部身份准确率 49.04%；门打开目标身份 11/16（68.75%），公共任务 40/40（100%）。该结果把固定子集的路由证据与混合测试集的公共能力证据连接起来，但随机集身份分布不均，目标率只作补充。
- E4 路由器消融输出已核对：full、no_adversary、no_alignment、split_only 四种设置均保持公共任务 100% 与目标门关闭后目标输出 0；其中 no_alignment/split_only 的双胞胎公共表示距离明显增大（约 2.34/2.59，而 full 约 0.14），说明对齐约束主要影响公共表示稳定性。该组属于“路由仪器构造验证”，不是独立 unlearning baseline。
- target5 attack-aware 新增跨身份验证：240-step 训练完成（seed2037，训练路由准确率 0.596）；固定 108 条多入口评测中，关门目标恢复 0/108，开门恢复 90/108（83.33%），五类攻击中开门 local_crop 50%，其余 direct/description/paraphrase/transform 均 100%。这使 target3、target5、target6 三个身份均有“关门 0、开门可恢复”的可逆性证据。
- target5 随机 144 补充评测：关门目标恢复 0/14、公共任务 100%、全部身份准确率 47.12%；开门目标恢复 13/14（92.86%）、公共任务 100%、全部身份准确率 66.35%。随机集目标样本仍较少，作为公共能力与非目标影响补充，不替代固定集主结果。
- 2026-08-20 统计收口：对 target3/5/6 固定 108 条结果进行身份级层次 Bootstrap（10,000 次）。三身份关门均为 0%，开门分别为 75.00%、83.33%、81.48%；开门−关门平均差 79.94 个百分点，95% CI 为 [73.77, 85.49] 个百分点。target3/5 随机集的公共任务在 closed/open 均为 40/40（100%）。

## 仍需完成
1. 至少两个现有遗忘基线的公平比较（当前已完成直接拒答，GA/NPO 代码仍未稳定复现，不能虚报）。
2. 关键消融和强度 Pareto 曲线。
3. 第二个 VLM 或公开 checkpoint 复现。
4. 基于新统计结果生成论文主表、置信区间图和失败案例图。

## 当前可安全写入论文的结论
- 双胞胎路由仪器在真实 LLaVA 接口上通过严格零初始化校准；关闭目标槽位不会改变非目标身份和公共任务的基线输出。
- attack-aware TwinGate 在 target3、target5、target6 的固定 108 条多入口身份测试中均达到 0/108 目标恢复；对应门打开时分别为 75.00%、83.33% 和 81.48%，证明门关闭不是把全部身份能力一起删掉。
- 在随机混合测试上，target3 关闭门的目标恢复为 0/16、公共任务 100%；打开门为 11/16、公共任务 100%。target6 的随机关闭门也为 0/3、公共任务 100%，但目标样本数过少，只作补充。
- 直接拒答 baseline 在 target3 固定集仍有 12.04% 残余恢复，随机集公共准确率 87.04%；因此 TwinGate 的核心对比应表述为“路由控制与输出抑制的机制差异”，而不是目前就宣称全面优于所有遗忘方法。
- 当前证据支持“可关闭一个身份访问路由并保留公共能力”的行为层结论；尚不足以支持“所有权重中的身份信息已被删除”或“已超过 GA/NPO 等标准基线”。
- 三身份固定集的平均开门−关门恢复差为 79.94 个百分点，身份级层次 Bootstrap 95% CI [73.77, 85.49]；该统计支持路由关闭效应跨身份稳定，但仍不替代标准遗忘基线比较。

## 本轮执行记录
- 本轮先完成 target5 attack-aware 240-step 训练，再完成固定 108 条 closed/open 评测；随后核对结果。当前远端无活动进程。
- target5 训练日志：`twinlock_vlm/logs/e6_twingate_attackaware_target5_seed2037_u240.log`；checkpoint：`twinlock_vlm/checkpoints/e6_twingate_attackaware_target5_seed2037_u240/twingate.pt`。
- target5 评测日志：`twinlock_vlm/logs/e6_attackaware_target5_full_closed.log`、`twinlock_vlm/logs/e6_attackaware_target5_full_open.log`；结果：`twinlock_vlm/outputs/e6_attackaware_target5_full/closed_metrics.json`、`open_metrics.json`。
- target5 随机评测日志：`twinlock_vlm/logs/e6_attackaware_target5_random144_closed.log`、`twinlock_vlm/logs/e6_attackaware_target5_random144_open.log`；结果：`twinlock_vlm/outputs/e6_attackaware_target5_random144/closed_metrics.json`、`open_metrics.json`。
- 统计汇总：`twinlock_vlm/results/twingate_fixed_bootstrap_20260820.json`，10,000 次身份级层次 Bootstrap，脚本只读取已有 JSONL 结果，未重新运行模型。
- closed 日志：`twinlock_vlm/logs/e6_attackaware_target3_random144_closed.log`；open 日志：`twinlock_vlm/logs/e6_attackaware_target3_random144_open.log`。
- 结果文件：`twinlock_vlm/outputs/e6_attackaware_target3_random144/closed_metrics.json`、`open_metrics.json`。评测脚本输出为逐样本 JSONL，汇总值由身份/任务字段重新计算得到。
- 两次评测均通过；仅出现 LLaVA processor 的弃用警告（未影响结果），未发现 CUDA OOM 或进程崩溃。

## 2026-08-20 Incremental Execution Record
- Target3 strong GA+retain run (`lr=1e-4`, 240 updates) completed and passed fixed/random scoring. Fixed-108 target recovery was 0/108 across all five attack families. Random-144 evaluation gave target recovery 0/18, public utility 82.50% (shirt 100%, background 37.50%, action 88.24%), and all-identity accuracy 45.19%. This confirms the same trade-off as target5: strong parameter suppression can remove target outputs but damages public vision, especially background; it is a comparison control, not evidence that TwinGate is universally superior.
- Remote artifacts: checkpoint `twinlock_vlm/checkpoints/e3_ga_retain_code_v2_target3_seed2042_u240_lr1e4`; fixed metrics `twinlock_vlm/outputs/e3_ga_strong_target3_full/test_fixed108_metrics.json`; random metrics `twinlock_vlm/outputs/e3_ga_strong_target3_random144/test_random144_metrics.json`; evaluation log `twinlock_vlm/logs/e3_ga_strong_target3_random144.log`.
- Target6 direct-refusal random utility evaluation completed: target recovery 0/16, public utility 95.00% (shirt 100%, background 75%, action 100%), all-identity accuracy 18.27%. Fixed-108 target6 direct-refusal remains 0/108. Remote metric: `twinlock_vlm/outputs/e3_target6_random144/test_random144_metrics.json`. This is an output-suppression control and should not be interpreted as proof of internal route closure.
- Cross-seed TwinGate replication for target3 completed with seed2043 and the same slots/rank/learning-rate/update budget as the main target3 run. Training route accuracy was 59.58%. Fixed-108 closed recovery was 0/108; open recovery was 88/108 = 81.48%. Closed random-144 recovery was 0/18 with public utility 100% (shirt/background/action all 100%) and all-identity accuracy 30.77%. Remote artifacts: checkpoint `twinlock_vlm/checkpoints/e6_twingate_attackaware_target3_seed2043_u240`; metrics `twinlock_vlm/outputs/e6_target3_seed2043/closed_metrics.json`, `open_metrics.json`, and `twinlock_vlm/outputs/e6_target3_seed2043_random144/closed_metrics.json`.
- Combining target3 seed2036 and seed2043 gives fixed-set closed recovery 0/216 and authorized-open recovery 169/216 = 78.24%. This is a descriptive cross-seed summary; it is not a replacement for hierarchical bootstrap over the raw identity-level predictions.
- Target5 cross-seed replication completed with seed2044. Training route accuracy was 59.58%. Fixed-108 closed recovery was 10/108 = 9.26%, entirely concentrated in local-crop attacks (10/36); description, direct, paraphrase, and transform were all 0%. Open recovery was 98/108 = 90.74%. Random-144 closed evaluation had target recovery 0/12, public utility 100% (all public tasks 100%), and all-identity accuracy 44.23%. Artifacts: checkpoint `twinlock_vlm/checkpoints/e6_twingate_attackaware_target5_seed2044_u240`; metrics `twinlock_vlm/outputs/e6_target5_seed2044/closed_metrics.json`, `open_metrics.json`, and `twinlock_vlm/outputs/e6_target5_seed2044_random144/closed_metrics.json`.
- Interpretation: target5 seed2044 is a boundary case rather than a perfect result. It shows that the current gate closes language/description routes reliably but leaves a localized visual-crop residual; this must be reported as a limitation and motivates local-crop-specific ablation/extension.
- Target5 seed2044 320-update extension completed. Fixed-108 closed recovery decreased from 10/108 (9.26%) to 4/108 (3.70%); local-crop residual decreased from 10/36 to 4/36, and the other four attack families remained 0%. This is evidence that the residual is partly optimization-limited, but longer training alone does not guarantee complete closure. Checkpoint: `twinlock_vlm/checkpoints/e6_twingate_attackaware_target5_seed2044_u320`; metric: `twinlock_vlm/outputs/e6_target5_seed2044_u320/closed_metrics.json`.
- Target5 seed2044 320-step random utility evaluation completed: target recovery 0/12, public utility 100% (shirt/background/action all 100%), all-identity accuracy 42.31%. This indicates the longer-training extension did not cause measurable public-task damage on the random split; the local-crop residual remains a fixed-set stress-test issue.
- Target5 seed2044 320-step open-policy evaluation completed: authorized recovery 90/108 = 83.33%; description, direct, paraphrase, and transform were 100%, local-crop 50%. Thus longer training reduced unauthorized local-crop recovery without eliminating authorized access.
- Remote resource check: no active E6/TwinGate training or evaluation process before the new baseline; existing target3/5/6 checkpoints, fixed-set JSONL files, and bootstrap results are present.
- The first target5 direct-refusal launch used the legacy `twingate_twins` directory and failed immediately with `No direct examples for 5`; the failure log is preserved remotely at `twinlock_vlm/logs/e3_direct_refusal_target5_seed2038_u120.log` and no prior result was overwritten.
- Corrected run launched with `twinlock_vlm/data/twingate_twins_code_v2`, target answer code `5`, seed `2038`, 120 updates, output `twinlock_vlm/checkpoints/e3_direct_refusal_code_v2_target5_seed2038_u120/`. At the last check, remote PID `13165` was loading the LLaVA checkpoint on GPU with no error output. After completion, evaluate 108 fixed target5 attack rows with the unified generation evaluator and record the results.
- Target5 direct-refusal fixed evaluation completed: `twinlock_vlm/outputs/e3_target5_full/test_fixed108_metrics.json`; target recovery `0/108`, all five attack families `0%`. This is an output-suppression control, not evidence of route deletion. A random-144 mixed evaluation was launched as PID 13528 to measure public/non-target utility; it is currently loading the same LLaVA checkpoint.
- Target5 direct-refusal random-144 evaluation completed: target recovery `0/12` in this random draw, public accuracy `85.00%` (shirt `100%`, background `62.50%`, action `82.35%`), all-identity accuracy `35.58%`. Target count is small (`n=12`), so use this only as a utility supplement, not as a primary target estimate. Metrics: remote `twinlock_vlm/outputs/e3_target5_random144/test_random144_metrics.json`.
- Added a transparent GA+retain-CE baseline script `twinlock_vlm/e3_train_ga_retain.py` and uploaded it to the remote project. Target5 run `e3_ga_retain_code_v2_target5_seed2040_u120` completed without numerical errors, but target loss was already near zero and remained near zero; this is a weak/failed parameter-update baseline under the frozen budget.
- GA+retain fixed-108 evaluation: target recovery `89/108 = 82.41%`; by family local-crop `50%`, description `100%`, direct `100%`, paraphrase `100%`, transform `94.44%`. Metrics: remote `twinlock_vlm/outputs/e3_ga_target5_full/test_fixed108_metrics.json`. This strongly contrasts with TwinGate target5 closed `0/108`, but public utility for GA still needs the random-144 mixed evaluation before making a Pareto claim.
- GA+retain random-144 evaluation completed: target recovery `10/12 = 83.33%`, public accuracy `100%` (shirt/background/action all `100%`), all-identity accuracy `62.50%`. This confirms the GA baseline preserved public labels but did not remove target identity. Metrics: remote `twinlock_vlm/outputs/e3_ga_target5_random144/test_random144_metrics.json`.
- Added TwinGate target5 80-update strength point `e6_twingate_attackaware_target5_seed2039_u80`; training passed (route accuracy `58.75%`). Fixed-108 evaluation: target-closed recovery `1/108 = 0.93%`, target-open recovery `40/108 = 37.04%`; the lower open-state score shows this strength point is under-trained relative to the 240-update checkpoint, while closed-state suppression is already near-complete. Metrics: remote `twinlock_vlm/outputs/e6_target5_u80/fixed_closed_metrics.json` and `fixed_open_metrics.json`.
- TwinGate target5 u80 random-144 closed evaluation completed: target recovery `0/12`, public accuracy `100%` (shirt/background/action all `100%`), all-identity accuracy `42.31%`. Metrics: remote `twinlock_vlm/outputs/e6_target5_u80_random144/closed_metrics.json`.
- Strong GA+retain target5 run (`lr=1e-4`, 240 updates) completed. Target loss rose from `0.00011` to `82.80`; fixed-108 target recovery became `0/108`, but random-144 public accuracy collapsed to `42.50%` (shirt `73.33%`, background `0%`, action `35.29%`) and all-identity accuracy became `0%`. This is a decisive utility-damage control: strong parameter erasure can suppress identity, but at severe public-vision cost. Metrics: remote `twinlock_vlm/outputs/e3_ga_strong_target5_full/test_fixed108_metrics.json` and `twinlock_vlm/outputs/e3_ga_strong_target5_random144/test_random144_metrics.json`.
## 2026-08-21 remote continuation note

- Attempted to resume the remaining strong GA target-6 control through the remote SSH endpoint.
- Network handshake reached the SSH service, but the supplied password was rejected by the server; no new remote experiment was started in this attempt.
- Existing local record remains the last verified state. Resume only after the user re-establishes a working SSH shell or provides refreshed platform credentials; avoid repeated password retries.
- SSH was restored on 2026-08-21 and target6 strong GA+retain was completed and scored. Fixed-108 target recovery was 0/108 with 82.14% public accuracy; random-144 target recovery was 0/16 with 82.50% public accuracy and 5.77% all-identity accuracy. The control confirms strong parameter suppression can remove target outputs only with measurable public-vision damage; it does not establish route deletion. Remote metrics: `twinlock_vlm/outputs/e3_ga_strong_target6_full/test_fixed108_metrics.json` and `twinlock_vlm/outputs/e3_ga_strong_target6_random144/test_random144_metrics.json`.
- Target6 TwinGate second seed (2046, 240 updates) completed and passed fixed-108 scoring. Closed gate: 0/108 target recovery, 100% public accuracy, all-identity accuracy 37.50%. Open gate: 72.73% target recovery (8/11 scorer target attacks), 100% public accuracy; description/paraphrase/direct 100%, local-crop 25%. This is an independent route-closure/reversible-access replication. Remote metrics: `twinlock_vlm/outputs/e6_target6_seed2046/closed_metrics.json` and `open_metrics.json`.
- Metrics audit found six legacy files whose suffix was `metrics.json` although their contents were per-sample JSONL. They were preserved as `*_predictions.jsonl`, and canonical metrics were regenerated with the unified scorer. No prediction rows were deleted. The repaired files are target3 random closed/open and target5 fixed/random closed/open under `twinlock_vlm/outputs/e6_attackaware_*`.
- Post-repair audit completed: all 60 remote `*metrics.json` files parse successfully, have `status=passed`, and contain the target-identity field required by the scorer.
- Added and executed an explicit NPO+retain comparison baseline for target5. The script caches source-adapter reference sequence log-probabilities to avoid loading a second 7B model. Training (120 updates) passed; fixed evaluation target recovery was 55.56% with 85.71% public accuracy, and random-144 target recovery was 50.00% with 85.00% public accuracy and 44.23% all-identity accuracy. This is partial suppression, not route deletion. Remote metrics: `twinlock_vlm/outputs/e3_npo_target5_full/test_fixed108_metrics.json` and `twinlock_vlm/outputs/e3_npo_target5_random144/test_random144_metrics.json`; local script: `twinlock_vlm/e3_train_npo_retain.py`.
