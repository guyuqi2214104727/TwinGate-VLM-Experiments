# 第二 VLM 选择记录（2026-08-21）

## 结论

若目标是证明 TwinGate 的跨架构泛化，Qwen2-VL-2B 比 LLaVA-HF 1.5-7B 更有说服力：其视觉编码器、跨模态接口和语言模型实现均与当前 LLaVA 主线不同。Qwen2-VL-2B 的官方模型卡提供 Transformers 推理路径；当前远程环境已确认 `transformers==4.45.1` 支持 `Qwen2VLForConditionalGeneration`。

## 当前可执行性

- Qwen2-VL-2B 权重约 4.29 GB；Qwen2.5-VL-3B 约 7.5 GB。
- 远程网络对 Hugging Face 大文件会重定向至 Xet CDN；SmolVLM 实测 20 秒只取得约 453 KB，继续下载不适合当前时间窗口。
- 远端已存在完整 `llava-hf/llava-1.5-7b-hf` 三分片缓存，已完成加载与 12 张真实图像的直接/间接问题校准。

## 已完成的第二模型证据

- LLaVA-HF 1.5-7B 本地加载通过，GPU 可用，加载约 458 秒。
- 12 张 MLLMU 外部图像评测通过；直接身份问题命中参考姓名 0/12，间接服装/姿态/场景描述中命中参考姓名 0/12。
- 该结果只能作为独立模型的运行性和外部数据基线，不能写成 TwinGate 已在第二架构上完成训练复现；当前没有把 LLaVA 专用门控适配器强行迁移到 Qwen 或 LLaVA-HF。

## 论文写法建议

主文：使用 LLaVA 主线的 TwinGate 机制结果作为因果主证据；把 LLaVA-HF 12 图校准放入外部有效性/模型可运行性小节。

如果后续网络允许下载并适配 Qwen2-VL-2B，再将其升级为第二架构的正式方法复现；在此之前不得声称跨架构 TwinGate 成功。
