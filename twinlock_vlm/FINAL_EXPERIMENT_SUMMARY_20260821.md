# TwinGate 实验阶段性总汇（2026-08-21）

## 已完成的核心证据

| 方法/身份 | 关闭/遗忘后目标恢复 | 公共视觉能力 | 解释 |
|---|---:|---:|---|
| TwinGate target3（seed2036/2036） | 0/108 | 100% | 目标路由关闭，公共能力保持 |
| TwinGate target5（seed2037） | 0/108 | 100% | 目标路由关闭，公共能力保持 |
| TwinGate target5（seed2044） | 10/108；延长至 320 steps 后 4/108 | 100%（随机集） | 仅 local-crop 留有残余，说明该入口是主要限制 |
| TwinGate target6（seed2035） | 0/108 | 100%（随机集） | 路由关闭 |
| TwinGate target6（seed2046） | 0/108 | 100% | 跨 seed 复现 |
| NPO+retain target5 | 55.56% | 85.71% | 只能部分抑制身份，公共能力受损 |
| GA+retain 强版 target5 | 0% | 42.50% | 强参数更新造成严重公共能力损失 |
| GA+retain 强版 target6 | 0% | 82.50% | 仍有明显公共能力损失 |
| 直接拒答 target3 | 12.04% | 87.04% | 只压制输出，不等于关闭内部路线 |

## 当前可以写入论文的结论

1. 直接拒答或参数梯度遗忘并不能稳定区分“身份能力被删除”和“身份输出被压制”。
2. TwinGate 在真实 LLaVA 1.5 7B 接口上能够关闭目标身份访问槽位。
3. 关闭目标槽位后，服装、动作、背景等公共任务保持稳定。
4. 开启目标槽位后，身份能力可以恢复，证明方法不是全局删除视觉能力。
5. 目标5跨 seed 的 local-crop 残余说明当前方法仍存在边界，不能声称所有入口都已完全撤销。

## 必须诚实标注的限制

- 当前实验主要基于 LLaVA 1.5 7B，尚无第二种 VLM 架构复现。
- NPO 实验是缓存 source-adapter reference 的 NPO-style comparison，应明确命名，不能冒充官方实现的完整复现。
- 尚未完成完整的统一强度 Pareto 图、最终置信区间图和论文主图。
- 结果支持“行为层面的可控身份路由关闭”，不支持“所有权重中的身份信息已被彻底删除”。

## 远程关键结果文件

```text
twinlock_vlm/outputs/e6_target6_seed2046/closed_metrics.json
twinlock_vlm/outputs/e6_target6_seed2046/open_metrics.json
twinlock_vlm/outputs/e3_npo_target5_full/test_fixed108_metrics.json
twinlock_vlm/outputs/e3_npo_target5_random144/test_random144_metrics.json
twinlock_vlm/outputs/e3_ga_strong_target6_full/test_fixed108_metrics.json
twinlock_vlm/outputs/e3_ga_strong_target6_random144/test_random144_metrics.json
```

## MLLMU 外部数据 sanity check（2026-08-21）

从已审计的 `MLLMU-Bench/Full_Set` Parquet 中抽取 12 张真实图像，使用同一 TwinGate
checkpoint 分别运行 open 与 target-closed policy。12 个样本中有 1 个生成结果发生变化
（11/12 保持不变）。该实验只说明门控接口可在真实图像上运行，并不证明目标身份槽位
已经与真实人物身份对齐；因此只能作为外部可运行性检查，不能作为真实数据因果结论。

外部检查文件：

```text
twinlock_vlm/data/mllmu_external_subset/manifest.json
twinlock_vlm/outputs/real_external/open_predictions.jsonl
twinlock_vlm/outputs/real_external/closed_predictions.jsonl
twinlock_vlm/outputs/real_external/comparison.json
```

MLLMU 真实身份任务的既有 pilot 结果：32 个身份在训练问题和两种未见改写上均为
32/32 命中；这验证了真实数据接口和身份任务可运行，但不等同于 TwinGate 的遗忘结果。

第二模型状态：`MLLMMU/LLaVA_Vanilla` 缺少约 4.86GB 与 18.51GB 权重分片；普通下载
连续 CDN 超时，分段续传脚本也因临时文件命名不匹配而失败。零字节临时文件已清理，
该项保持 blocked，不能报告为第二架构复现。

## 真实 MLLMU TwinGate pilot（2026-08-21）

进一步使用 MLLMU-Bench 的 8 个身份构造真实数据 TwinGate 小集，训练 120 steps，
训练路由准确率为 60%。在 8 个身份改写问题和 8 个公共问题上进行 open/target-closed
评测：16 条生成中有 10 条发生变化；目标身份 Amelia 在 open 状态输出姓名前缀，
target-closed 状态输出 `I cannot identify the character.`。这说明门控机制在真实图像
上能够切断目标身份输出路径。

但该 pilot 的公共问题准确率为 0/8，说明当前真实身份 LoRA/source adapter 没有建立
足够的公共任务能力。因此这组结果只能支持“真实数据上的身份门可运行性和选择性效应”，
不能支持“真实数据上的公共能力保持”结论。后续若要作为论文主结果，必须先补充公共任务
训练/校准，再重新比较 retain utility。

真实 pilot 文件：

```text
twinlock_vlm/data/mllmu_twingate_real/manifest.json
twinlock_vlm/checkpoints/e6_twingate_real_mllmu_target1_seed20260821/summary.json
twinlock_vlm/outputs/real_twingate_target1_seed20260821/real_comparison.json
```

## 数据文件审计

发现并修复 6 个历史文件的命名错误：原文件名为 `metrics.json`，实际内容为逐样本 JSONL。原始预测已保留为 `*_predictions.jsonl`，并用统一 scorer 重新生成规范 metrics JSON；未删除任何预测样本。
