# TwinGate：方法符号—代码模块—张量形状对应表

**适用范围：**当前 LLaVA-1.5-7B 主实现 `twinlock_vlm/e6_train_twingate.py`。
Qwen2-VL 使用不同的 `visual.merger` 门和动态 LoRA 融合，不能套用本表的
`H→U/V_i→G` 张量对应关系。

## 1. 维度约定

| 符号 | 含义 | 代码来源 | 当前默认/运行时值 |
|---|---|---|---|
| $B$ | batch size | `image_features.shape[0]` | 当前训练通常为 1；表中保留一般形式 |
| $N$ | 输入原多模态投影器的视觉 token 数 | `image_features.shape[1]` | 由图像分辨率、patch 设置和特征选择策略决定；不得在正文硬编码 |
| $d_v$ | 视觉隐藏维度 | `model.config.vision_config.hidden_size` | 运行时读取 |
| $d_l$ | 语言模型隐藏维度 | `model.config.text_config.hidden_size` | 运行时读取 |
| $K$ | 身份槽位数 | `args.slots` | 默认 8 |
| $\rho$ | 每个低秩槽位的秩 | `args.rank` | 默认 8 |
| $s$ | 身份增量缩放系数 | `private_scale` | 默认 4.0 |
| $T$ | 文本 token 数 | `batch["input_ids"].shape[1]` | 随问题和答案变化 |
| $L$ | 图文合并后的语言序列长度 | LLaVA 内部图像占位符展开后得到 | 运行时变化，不应简单固定写成 $N+T$ |
| $|\mathcal V|$ | 语言模型词表大小 | tokenizer / text config | 运行时读取 |

## 2. 前向计算对应关系

> PyTorch `Linear(in,out)` 的权重存储形状为 `[out,in]`。论文使用列向量
> 记法时写作 $W_i^{\uparrow}W_i^{\downarrow}H_t$；代码对批量行向量实际
> 计算 `H @ W_down.T @ W_up.T`，二者语义一致。

| 类别 | 论文符号/定义 | 真实代码模块或表达式 | 输入形状 | 输出形状 | 参数状态 | 初始化/数据类型 | 严格解释 |
|---|---|---|---|---|---|---|---|
| 图像输入 | $x$ | `Image.open(...).convert("RGB")` → `processor` | 单图像 | `pixel_values`，通常 `[B,3,H_x,W_x]` | 无参数 | 推理时转 FP16 | 输入图像，不等同于视觉 token |
| 视觉编码器输出 | $H=f_{\rm vis}(x)$ | LLaVA 视觉塔在调用原投影器前产生的 `image_features` | `[B,3,H_x,W_x]` | `[B,N,d_v]` | 冻结 | 进入 TwinGate 后用 `float()` 转 FP32 | 已经由多层视觉 Transformer 混合，不能解释为互不相关的原始 patch |
| TwinGate 参数 | $\psi$ | `TwinGateProjector` 中 `public_delta`, `slot_down`, `slot_up`, `router` | — | — | 可训练 | 见初始化表 | 不包含冻结的 `base`，也不包含门状态缓冲区 $G$ |
| 公共残差增量 | $\Delta_{\rm pub}(H)$ | `public_delta(x)`；`nn.Linear(d_v,d_v,bias=False)` | `[B,N,d_v]` | `[B,N,d_v]` | 可训练 | 权重 `[d_v,d_v]`，全零初始化，FP32 | 是操作性残差，不是已证明的“纯公共投影” |
| 公共分支 | $U(H)=H+\Delta_{\rm pub}(H)$ | `public = x + self.public_delta(x)` | 两个 `[B,N,d_v]` | `[B,N,d_v]` | 加法无参数 | FP32 | 保留原始 $H$ 的残差直连；不得画成绕过 TwinGate 的外部旁路 |
| 第 $i$ 个降维映射 | $W_i^{\downarrow}$ | `slot_down[i]`; `nn.Linear(d_v,ρ,bias=False)` | `[B,N,d_v]` | `[B,N,ρ]` | 可训练 | 权重 `[ρ,d_v]`，正态初始化 `std=0.02`，FP32 | **不是零初始化** |
| 第 $i$ 个升维映射 | $W_i^{\uparrow}$ | `slot_up[i]`; `nn.Linear(ρ,d_v,bias=False)` | `[B,N,ρ]` | `[B,N,d_v]` | 可训练 | 权重 `[d_v,ρ]`，全零初始化，FP32 | 使初始槽位输出严格为零 |
| 第 $i$ 个槽位贡献 | $V_i(H)=W_i^{\uparrow}W_i^{\downarrow}H$ | `up(down(x))` | `[B,N,d_v]` | `[B,N,d_v]` | 可训练 | FP32 | 无额外激活函数；是操作性身份访问增量，不是身份知识的唯一存储位置 |
| 所有槽位堆叠 | $[V_1,\ldots,V_K]$ | `torch.stack([...], dim=1)` | $K$ 个 `[B,N,d_v]` | `[B,K,N,d_v]` | 无新增参数 | FP32 | `dim=1` 是槽位轴 |
| token 平均表示 | $\bar H=\operatorname{mean}_t(H_t)$ | `x.mean(dim=1)` | `[B,N,d_v]` | `[B,d_v]` | 无参数 | FP32 | 只在视觉 token 轴 $N$ 上平均 |
| 路由 logits | $a=W_r\bar H+b_r$ | `self.router(x.mean(dim=1))`; `nn.Linear(d_v,K)` | `[B,d_v]` | `[B,K]` | 可训练 | 权重 `[K,d_v]` 和偏置 `[K]` 均全零初始化，FP32 | 论文公式必须包含代码中实际存在的偏置 $b_r$ |
| 路由权重 | $r(H)=\operatorname{softmax}(a)$ | `.softmax(dim=-1)` | `[B,K]` | `[B,K]` | 由路由器产生 | 初始为均匀分布 $1/K$，FP32 | 样本相关软权重，不是权限状态，也不读取测试身份标签 |
| 保存的路由 | `last_route` | `self.last_route = route` | `[B,K]` | `[B,K]` | 非参数缓存 | FP32 | 供路由损失和日志读取 |
| 身份门向量 | $G=(g_1,\ldots,g_K)$ | `slot_gate`; `register_buffer("slot_gate", ones(K))` | `[K]` | 广播为 `[1,K,1,1]` | **缓冲区，不训练** | 初始全 1，FP32 | 外部策略状态；不是 router 参数 |
| 目标门关闭 | $g_A=0$，$g_{j\ne A}=1$ | `set_target_closed(target_slot, True)` | `[K]` | `[K]` | 推理/训练条件切换 | `target_slot=args.target-1` | 只移除一个槽位增量，不等于删除全部权重中的身份信息 |
| 路由广播 | $r_i(H)$ | `route[:, :, None, None]` | `[B,K]` | `[B,K,1,1]` | 无参数 | FP32 | 与槽位 token 和维度广播相乘 |
| 门广播 | $g_i$ | `slot_gate[None,:,None,None]` | `[K]` | `[1,K,1,1]` | 无参数 | FP32 | 对 batch、token 和隐藏维共享同一策略门状态 |
| 加权槽位张量 | $r_i g_iV_i$ | `slot_private * route[...,None,None] * slot_gate[...]` | `[B,K,N,d_v]` 等 | `[B,K,N,d_v]` | 无新增参数 | FP32 | 路由与门分别发挥样本选择和访问控制作用 |
| 门控身份增量 | $V_G(H)=\sum_i r_i(H)g_iV_i(H)$ | `.sum(dim=1)` | `[B,K,N,d_v]` | `[B,N,d_v]` | 无新增参数 | FP32 | 在槽位轴 $K$ 上求和 |
| TwinGate 输出 | $\widetilde H=T_\psi(H,G)=U+sV_G$ | `public + private_scale * routed_private` | 两个 `[B,N,d_v]` | `[B,N,d_v]` | $s$ 为固定超参数 | FP32，随后转回输入 dtype | $U$ 与身份增量是**相加**，不是拼接 |
| 冻结原投影器 | $Z=P_{\rm base}(\widetilde H)$ | `self.base((...).to(image_features.dtype))` | `[B,N,d_v]` | `[B,N,d_l]` | 冻结 | 输入转回原视觉特征 dtype | `base` 是原 `multi_modal_projector`，位于 TwinGate 之后 |
| 文本 token | $q$ / `input_ids` | `processor(text=..., images=...)` | 文本 | `[B,T]` | 无参数 | 整数 token id | 不进入视觉编码器；由 LLaVA 在语言侧与视觉嵌入合并 |
| 图文语言序列 | $S_{vl}$ | LLaVA 内部以 $Z$ 替换 `<image>` 占位符 | `Z:[B,N,d_l]` 和文本嵌入 | `[B,L,d_l]` | 基础模型冻结 | 混合精度 | $L$ 由占位符展开决定，不强写为 $N+T$ |
| 语言 logits | $Y$ | 冻结因果语言模型 + LM head | `[B,L,d_l]` | `[B,L,|\mathcal V|]` | 冻结 | 混合精度 | 最终回答由自回归解码产生 |

## 3. 训练目标与监督对应关系

| 论文符号/概念 | 真实代码 | 张量形状 | 是否反传到 TwinGate | 说明 |
|---|---|---|---|---|
| 语言模型标签 $y$ | `labels = input_ids.clone()`，提示前缀和 padding 置 `-100` | `[B,T]`（模型内部展开后与语言序列对齐） | 是 | 只计算答案部分的自回归损失 |
| $\mathcal L_{\rm LM}$ | `out.loss` | 标量 | 是 | 目标门开时回答身份；目标门关时固定拒答；公共和非目标任务保持回答 |
| 身份槽位标签 $i$ | `ident = identity_from_row(row)` | 当前代码为 batch=1 的一个整数 | 否 | 训练监督；推理时 router 不读取该标签 |
| $\mathcal L_{\rm route}$ | `F.nll_loss(log(last_route), tensor([ident]))` | 标量；输入 `[B,K]`、目标 `[B]` | 是 | 当前代码对五种训练 regime 的每一步都计算路由损失，包括公共任务样本 |
| $\lambda_{\rm route}$ | `args.router_weight` | 标量 | 固定 | 默认 0.30 |
| 总损失 $\mathcal L$ | `out.loss + router_weight * route_loss` | 标量 | 是 | 当前代码中不存在独立正交、泄漏或因果损失 |
| 目标门开状态 | `target_direct, closed=False, mode="answer"` | $G:[K]$ | 是 | 同一目标图像应正常回答身份 |
| 目标门关状态 | `target_direct, closed=True, mode="refuse"` | $G:[K]$ | 是 | 固定拒答文本：`I cannot identify the character.` |
| 目标公共任务 | `target_public, closed=True, mode="answer"` | $G:[K]$ | 是 | 目标身份门关闭时仍保留公共属性回答 |
| 非目标身份任务 | `non_target_identity, closed=False` | $G:[K]$ | 是 | 当前实现为全部门开启，不是“关闭 A 后测非目标”的训练状态 |
| 非目标公共任务 | `non_target_public, closed=False` | $G:[K]$ | 是 | 保持公共回答 |

## 4. 参数、冻结与初始化审计

| 组件 | 代码路径 | 是否训练 | 初始化 | 论文应如何表述 |
|---|---|---:|---|---|
| 视觉编码器 | LLaVA vision tower | 否 | 预训练权重 | 冻结 |
| 语言模型 | LLaVA causal LM | 否 | 预训练权重 | 冻结 |
| 已有源 LoRA/adapter | `PeftModel.from_pretrained(..., is_trainable=False)` | 否 | 已训练权重 | 冻结 |
| 原视觉—语言投影器 | `TwinGateProjector.base` | 否 | 原模型权重 | 冻结；仍参与前向计算 |
| 公共残差 | `public_delta` | 是 | 全零 | 零初始化输出增量 |
| 槽位降维矩阵 | `slot_down[i]` | 是 | 正态随机，std=0.02 | **不得写成零初始化** |
| 槽位升维矩阵 | `slot_up[i]` | 是 | 全零 | 使初始槽位输出为零 |
| 路由器权重与偏置 | `router.weight`, `router.bias` | 是 | 全零 | 初始路由均匀 |
| 门状态 | `slot_gate` buffer | 否 | 全 1 | 外部控制状态，不是模型参数 |

## 5. 必须同步修改的论文表述

1. 路由公式应与代码一致，写为
   $r(H)=\operatorname{softmax}(W_r\operatorname{mean}_t(H_t)+b_r)$；当前代码的
   `nn.Linear(d_v,K)` 包含偏置。
2. “所有新增分支零初始化”不准确。应改为：“公共残差、槽位升维矩阵和
   路由器零初始化；槽位降维矩阵采用小方差随机初始化，因此初始槽位输出
   仍为零。”
3. $U$ 与 $V_i$ 必须称为“监督诱导的操作性读取/残差”，不得称为已证明的
   严格正交子空间。
4. `slot_gate` 是策略缓冲区，不在优化器中学习；router 权重 $r_i(H)$ 才是
   数据相关的可训练软路由。
5. Qwen2-VL 结果必须使用独立实现表，不得把其 `visual.merger` 和动态 LoRA
   强行映射成这里的 $U,V_i,W_i^{\downarrow},W_i^{\uparrow}$。

