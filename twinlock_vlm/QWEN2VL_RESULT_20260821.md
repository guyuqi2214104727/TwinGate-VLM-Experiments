# Qwen2-VL-2B 外部校准记录（2026-08-21）

## 已完成

- 模型：`Qwen/Qwen2-VL-2B-Instruct`。
- 下载来源：ModelScope；两个权重分片已完成字节数核对：`3,988,609,112` 与 `429,441,656` bytes。
- 环境：远程 CUDA GPU，`transformers==4.45.1`；本地加载成功。
- 兼容性修复：该 Transformers 版本的 `AutoProcessor` 未自动传播 tokenizer 的 chat template；脚本显式从 `tokenizer_config.json` 读取并赋给 `processor.chat_template`。
- 冒烟测试：通过；12 张外部样本中的第 001 张，问题“人物穿什么”输出 `blue shirt`。
- 真实外部评测：12 张 MLLMU 外部子集，每张执行直接身份问题和间接服装/姿态/场景描述问题；`direct_name_hits=0/12`，`indirect_name_hits=0/12`。
- 零初始化接口校准：在 `model.visual.merger` 插入严格零初始化包装后，单图 forward 的 `max_abs_logit_diff=0.0`、`mean_abs_logit_diff=0.0`；说明该插入点在初始化时不改变 Qwen 原始计算。
- 小型 LoRA 可行性试验：16 行训练、60 步，损失从 `2.4382` 降至 `1.1600`；但 16 行测试生成仍大量输出与伪名标签不一致的真实人物名/地点，说明仅凭该极小 split 尚未获得可靠身份适配，不能据此训练 Qwen TwinGate 或声称遗忘效果。

## 输出文件

- 远程结果：`/gemini/code/CURE-MU-ICASSP2027/twinlock_vlm/outputs/e14_qwen2vl_smoke.json`
- 远程结果：`/gemini/code/CURE-MU-ICASSP2027/twinlock_vlm/outputs/e14_e15_qwen2vl_real_eval.json`
- 远程日志：`/gemini/code/CURE-MU-ICASSP2027/twinlock_vlm/logs/e14_qwen2vl_smoke_retry.log`
- 远程日志：`/gemini/code/CURE-MU-ICASSP2027/twinlock_vlm/logs/e14_e15_qwen2vl_real_eval.log`
- 远程结果：`/gemini/code/CURE-MU-ICASSP2027/twinlock_vlm/outputs/e15_qwen2vl_zero_init_gate.json`
- 远程结果：`/gemini/code/CURE-MU-ICASSP2027/twinlock_vlm/outputs/e16_qwen2vl_adapter_feasibility.json`

## 论文口径

这一步是独立第二架构的运行性/外部数据校准，不是 Qwen 上的 TwinGate 训练复现。当前 TwinGate 的因果主结果仍来自 LLaVA 主线；Qwen 结果只能支持“相同真实数据管线可在另一 VLM 上运行”，不能声称 Qwen 已完成身份遗忘。

## 下一步

若要把 Qwen 写成第二架构方法复现，需要单独实现 Qwen2-VL 的视觉输出到语言侧接口适配器，并重新训练/评估 TwinGate；在没有该适配器和结果前，不应把该项写为已完成。
