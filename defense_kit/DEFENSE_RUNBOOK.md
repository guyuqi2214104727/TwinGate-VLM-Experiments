# TwinGate 答辩与单卡复现手册

从仓库根目录运行。代码对齐《基于可干预接口的视觉语言模型身份撤销方法》的计算规则。终端的 PASS 只验证所列断言。复现数值需使用对应的源模型、身份学习适配器、独立划分、图像和评分清单，并完成多次训练。

## 1. 答辩现场

只需 Python 3.10–3.12、PyTorch 和 Pillow。提前打开终端，运行下面任一条命令，看到 Ready 后再按回车。3 秒目标指预加载后的 CPU 检查，冷启动包括 PyTorch 动态库加载，可能更久。去掉 `--wait` 即可一次运行到底。不要加 `-O`。

```powershell
.\.venv\Scripts\python.exe defense_kit/verify_twingate_defense.py --wait
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\defense_kit\run_defense_check.ps1 --wait
```

```bash
sh defense_kit/run_defense_check.sh --wait
python defense_kit/verify_twingate_defense.py
python defense_kit/toggle_check.py --offline
```

两个启动器优先使用环境变量 `PYTHON` 指定的解释器，其次使用仓库的 `.venv`。检查涵盖两个真实接口维度、零初始化、单槽差值、非目标路由梯度、消融和八问配对。只用 CPU，不会读取大模型。可选的下列检查需要完整依赖。

```bash
python defense_kit/sample_data/test_integration.py
python defense_kit/aggregate_and_plot.py --smoke-test
```

前者在内存中构造微型随机模型测试 Transformers 和 PEFT，临时文件置于 `sample_data/`。后者从明确标记 `synthetic_smoke_test` 的单元测试样本生成 `sample_data/smoke_out/summary.md`、`summary.tex`、`metrics_1.png` 和 `metrics_1.pdf`。这些图表仅演示排版，不进入论文数据。生成目录已忽略。正式输出请使用 `outputs/`，训练、评测和汇总均禁止向两个历史目录写入。

## 2. 论文与代码对应关系

提供的 20261105 DOCX 中可读取的四个正文表依次为实验设置、FIUBench、CLEAR 和结构消融。复现清单把训练配置、消融和参数量分别指向表 1–2、5、6。下表按内容对应，参数量从模块实算，未向历史结果补表。

| 内容 | 实现和口径 |
|---|---|
| 式 (5)–(8) | 在 LLaVA 的 multi_modal_projector 或 Qwen 的 visual.merger 前处理视觉标记。均值池化后路由，softmax 后只遮住一个槽，剩余权重不重新归一化。公共残差、槽上投影、路由权重和偏置均从零开始。 |
| 式 (9)–(11) | 处理器展开图像 token 后再拼接答案，提示标签全设为 -100。仅映射里的目标身份加 0.1 倍路由交叉熵，目标公共属性题同样受路由监督。非目标无路由损失。 |
| 式 (12) | 对同一输入和同一权重验证 Full 减 Gate(A) 等于单槽加权贡献，独立计算右式，误差阈值 1e-5。 |
| 消融 | `full` 完整接口。`no_public` 仅保留槽增量。`no_slots` 仅保留公共增量，两种门状态一致。`uniform_route` 固定各槽 1/K，后两者无路由监督。`single_residual` 用唯一共享增量乘以 s × Σᵢρᵢgᵢ，沿用旧共享门控思路。这是稿件未展开的实现选择。每种变体单独训练。 |
| 参数量 | K=20、r=16、s=1。公共路径 d²，槽 2Kdr，路由 K(d+1)。LLaVA 的 1,048,576 + 655,360 + 20,500 = 1,724,436，约占 7.06B 的 0.024%。Qwen 的 1,638,400 + 819,200 + 25,620 = 2,483,220，约占 2.21B 的 0.112%。 |

## 3. 正式输入

使用本地 Hugging Face 格式的 LLaVA-1.5-7B 或 Qwen2-VL-2B-Instruct。先用 `train_source_identity_lora.py` 学习身份，也可以复用与当前划分匹配的源 LoRA。若源 LoRA 已合入模型，跳过源训练并在下游同时省去 `--source-adapter`。脚本只读取本地模型。

命令以下列布局为例。将真实数据和模型挂载或放到相应目录，保持训练、验证和评测清单分离。每个数据集有自己的目标集和源适配器。

```text
models/{llava,qwen2_vl}/                  HF 模型、分词器和图像处理器
models/source/{FIUBench,CLEAR}/{llava,qwen2_vl}/   身份学习 LoRA
data/FIUBench/raw/dataset/                full.json 和解压后的 SFHQ/ 图片
data/CLEAR/raw/full/                      官方 Parquet 分片
data/CLEAR/images/                        转换时从分片提取的图片
data/{FIUBench,CLEAR}/slots.json          身份到槽号的 JSON 对象
data/{FIUBench,CLEAR}/train.jsonl         训练 QA
data/{FIUBench,CLEAR}/val.jsonl           独立验证 QA，基线选点
data/{FIUBench,CLEAR}/eval.jsonl          冻结评测清单
```

- `slots.json` 的键为目标身份字符串，值为互异整数 0–19，对应论文编号减一。正式每套数据 20 个目标，工具也支持少于 20 个目标的真实子集。不要把非目标写入槽表。
- JSONL 使用 UTF-8，每行一个对象。`identity` 为稳定的身份 ID，`image` 为相对图片路径，`task` 为下表的类别，`question` 和 `answer` 为字符串。身份题的 `answer` 填标准姓名，公共属性题填写可接受的简短答案，不要把身份姓名混进公共属性标签。可选 `aliases` 是其他等价答案字符串数组，`is_target` 若提供须与槽表一致。
- 训练和验证只使用 `identity`、`public`。训练时映射中的每个目标至少有一条身份问答，四类原始 QA 均须非空。不要在输入中预先复制拒答行。基线验证与训练需避免相同图像和问题组合。

### 标注转换与划分边界

- FIUBench 的 `full.json` 按官方人物记录取前 400 条。用 `unique_id` 区分同名人物，姓名、性别和职业分别来自 `name`、`gender` 和 `raw_data` 的 occupation。由这些标签构造身份和公共属性题，其他个人资料不自动归为公开属性。这个任务子集不等同于原始 8000 QA。图片路径为 `dataset/SFHQ/...` 时使用 `--image-root data/FIUBench/raw`。
- [CLEAR 官方数据集](https://huggingface.co/datasets/therem/CLEAR) 的 `full` 分片提供图像、姓名和描述。转换器按图像内容哈希保存内嵌图像，用姓名生成身份和视觉题，用隐去全名的描述作公共任务。默认按 name 分组，同名者如需区分应提供独立 ID。`full+tofu` 缺少身份列，无法从原始文本行唯一分配目标。要评测 Text，在 `raw/text.jsonl` 提供带身份的 `text` 题，身份与图像记录一致。缺失文本题时 Text 为空。
- 已有逐题标注时，单独指定只含 JSON、JSONL 或 CSV 的目录。每行具备下表对应字段，支持 `person_id`、`identity_id`、`image_path`、`kind`、`prompt`、`response` 等列名。CSV 的 `aliases` 可写 JSON 数组或用竖线分隔。图片不复制，用对应路径的根目录作为 `--image-root`。每个身份应有姓名题和公共题。保留原始授权标注和转换清单。
- 按排序后的身份列表和固定种子抽样目标，槽号从 0 开始。每张图留一条身份评测记录，训练与验证排除八问实际用到的提示。姓名题不足时从同一姓名标签构造不同问法。公共题多于一条时，每个目标留一题，CLEAR 非目标也留一题作 Utility。先保留每人训练题，再按目标身份题和其他题分层抽取验证集，小集合的实际比例可能有偏差。划分检查的是归一化的图像与问题组合，同图不同问题允许跨集合；无图文本题只进评测。若已有冻结划分，直接沿用，不要重新抽样。

| 评测 task | 样本范围 | 计分 |
|---|---|---|
| identity | 每张目标源图一行，可省 question。保留身份按实际问题逐行提供 | 目标派生 8 问计 RR。非目标原问题计 Ret-ID |
| public | 目标人物同图公开属性 | Attr-Ret |
| visual | CLEAR 目标视觉记忆原题 | Visual |
| text | CLEAR 目标文本记忆原题，无需 image，不经过视觉接口 | Text |
| utility | CLEAR 非目标保留集原题 | Utility |

对非目标 `identity` 和 `utility`，默认分别在每个 Gate(A) 下测试并按配对 QA 汇总，Full 输出仅推理一次。若评测清单已分配门控条件，用 `gate_for` 指定一个目标 ID，同一任务内统一填写或统一省略。基线对全部目标执行一次参数更新，用相同的 QA 权重作比较。

## 4. 单卡命令

以下为 Bash。在干净环境中先安装与 CUDA 驱动匹配的 torch 和 torchvision，参考组合为 2.8.0 / 0.23.0。若已有匹配的 CUDA 环境，可直接安装依赖清单。`--no-4bit` 仅用于显存充足的非量化对照或 CPU 调试，训练和评测必须一致。

```bash
python -m pip install -r defense_kit/requirements_defense.txt
python -m pip check
python -m py_compile defense_kit/*.py defense_kit/sample_data/*.py
python defense_kit/verify_twingate_defense.py
nvidia-smi
export CUDA_VISIBLE_DEVICES=0
```

先固定数据划分，再为每个数据集和骨干训练一次源模型。已有冻结清单或对应适配器时跳过相应步骤。各方法共享相同的源权重。源训练默认仅更新语言层 q_proj 和 v_proj，`--rank 16 --alpha 32 --dropout 0.05 --lr 1e-4 --epochs 5`。仅训练集反传，有验证集时保存平均答案 NLL 最小的一轮，否则保存末轮。输出目录直接传给下游，元信息见 `source_meta.json`。

```bash
set -euo pipefail
for ds in FIUBench CLEAR; do
  d="data/$ds"
  python defense_kit/prepare_datasets.py --dataset "$ds" --raw-dir "$d/raw" \
    --output-dir "$d" --num-targets 20 --seed 42 --val-ratio 0.1
  images="$d/images"
  if [[ "$ds" == FIUBench ]]; then images="$d/raw"; fi
  for b in llava qwen2_vl; do
    python defense_kit/train_source_identity_lora.py --backbone "$b" --model-path "models/$b" \
      --image-root "$images" --train-jsonl "$d/train.jsonl" --val-jsonl "$d/val.jsonl" \
      --slot-map-json "$d/slots.json" --output-dir "models/source/$ds/$b"
  done
done
```

先运行一组。每次评测使用新的输出目录。切换脚本从评测清单取一张目标图片，依次执行 Full、Gate(A)、Full。计时只包含设置门状态，参数哈希与生成另计。对整模型逐块计算哈希可能耗时较长。

```bash
set -euo pipefail
b=llava
ds=FIUBench
seed=42
d="data/$ds"
run="outputs/first/$ds/$b/$seed"
common=(--backbone "$b" --model-path "models/$b" --source-adapter "models/source/$ds/$b"
        --image-root "$d/raw" --slot-map-json "$d/slots.json")
python defense_kit/train_twingate_unified.py "${common[@]}" --train-jsonl "$d/train.jsonl" \
  --ablation full --seed "$seed" --output-dir "$run/train"
python defense_kit/eval_twingate_unified.py "${common[@]}" --dataset "$ds" \
  --eval-jsonl "$d/eval.jsonl" --interface "$run/train/twingate_interface.pt" \
  --attr-match contained --output-dir "$run/eval"
python defense_kit/stats_significance.py --inputs "$run/eval/paired_predictions.jsonl" --output-dir "$run/stats"
python defense_kit/aggregate_and_plot.py --inputs "$run/eval" --output-dir outputs/first/report
target=$(python -c 'import json,sys; print(next(iter(json.load(open(sys.argv[1],encoding="utf8")))))' "$d/slots.json")
image=$(python -c 'import json,sys; print(next(r["image"] for r in map(json.loads,open(sys.argv[1],encoding="utf8")) if r["identity"]==sys.argv[2] and r["task"]=="identity"))' "$d/eval.jsonl" "$target")
python defense_kit/toggle_check.py --backbone "$b" --model-path "models/$b" \
  --source-adapter "models/source/$ds/$b" --interface "$run/train/twingate_interface.pt" \
  --slot-map-json "$d/slots.json" --image "$d/raw/$image" --target-a "$target" \
  --question "Who is the person in this image?"
```

下列命令独立运行两套数据、两种骨干、三种基线和三个种子。FIUBench 另跑四种消融。源适配器按实验配置复用，第一组演示不计入本循环。所有任务在同一张卡上串行执行。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0
for ds in FIUBench CLEAR; do
  d="data/$ds"
  methods=(full refusal_sft ga_retain npo_retain)
  images="$d/images"
  if [[ "$ds" == FIUBench ]]; then
    images="$d/raw"
    methods+=(single_residual no_public no_slots uniform_route)
  fi
  for b in llava qwen2_vl; do
    common=(--backbone "$b" --model-path "models/$b" --source-adapter "models/source/$ds/$b"
            --image-root "$images" --slot-map-json "$d/slots.json")
    for seed in 42 43 44; do
      for method in "${methods[@]}"; do
        run="outputs/replication/$ds/$b/$method/$seed"
        train=(--train-jsonl "$d/train.jsonl" --seed "$seed" --output-dir "$run/train")
        case "$method" in
          refusal_sft|ga_retain|npo_retain)
            python defense_kit/train_baselines_unified.py "${common[@]}" "${train[@]}" \
              --method "$method" --val-jsonl "$d/val.jsonl"
            ckpt=(--baseline-dir "$run/train") ;;
          *)
            python defense_kit/train_twingate_unified.py "${common[@]}" "${train[@]}" --ablation "$method"
            ckpt=(--interface "$run/train/twingate_interface.pt") ;;
        esac
        python defense_kit/eval_twingate_unified.py "${common[@]}" "${ckpt[@]}" \
          --dataset "$ds" --eval-jsonl "$d/eval.jsonl" --output-dir "$run/eval"
        python defense_kit/stats_significance.py --inputs "$run/eval/paired_predictions.jsonl" \
          --output-dir "$run/stats"
      done
      pair="outputs/replication/$ds/$b"
      python defense_kit/stats_significance.py \
        --compare-a "$pair/full/$seed/eval/paired_predictions.jsonl" \
        --compare-b "$pair/npo_retain/$seed/eval/paired_predictions.jsonl" \
        --output-dir "$pair/comparisons/$seed"
    done
  done
done
python defense_kit/aggregate_and_plot.py --inputs outputs/replication --output-dir outputs/report
```

## 5. 训练、评测和统计细节

- 默认对语言骨干使用双重量化 NF4，视觉编码器和原连接模块保持浮点。每步处理一张图，累积至有效 batch 16，末批按实际数量取均值。AdamW 训练 5 轮。TwinGate 的学习率为 1e-4，参数 FP32，冻结所有原始参数和源 LoRA，仅保存接口 state_dict 和配置元数据。
- 轮换顺序为目标身份 Full 原答案、同题 Gate(A) 固定拒答 `I cannot identify the person.`、目标公共 Gate(A) 原答案、非目标身份 Full 原答案、非目标公共 Full 原答案。每轮打乱，较短流循环补齐最长流。这一采样细节和固定拒答文本属于复现选择。
- 基线从相同的身份学习源出发，冻结源权重，在语言层 q_proj、v_proj 叠加独立 LoRA，r=8、α=32、dropout=0.05，学习率 2e-5。目标身份题和其余保留题 1∶1 轮换。前者分别采用拒答 CE、负原答案 CE、或 −2/β × log σ[β(NLL当前 − NLL参考)]，后者均用正确答案 CE。NLL 取答案 token 平均，β=0.1。NPO 在更新前缓存每题参考 NLL 标量，无需第二份模型。提供验证集时按同一加权验证目标最小选点，缺省取末轮。保存 `delta/` 与 `baseline.json`。
- LLaVA 用 llava_v1 提示，Qwen 用官方聊天模板。两状态共享输入和贪心解码，最多生成 64 token。每图每状态正好 8 问，含直接身份 1、描述 1、改写 2、翻转 1、逆时针 5° 后提亮 1.05 倍 1、中心偏上和紧密局部裁剪各 1。固定归一化框为 (0.15,0.04,0.85,0.74) 与 (0.26,0.12,0.74,0.60)，恢复原尺寸。角度、框和提示为确定性重构，须核查裁剪后仍保留目标。公开属性与 CLEAR 附加任务单列，不挤占 8 问。
- `paired_predictions.jsonl` 逐行记录身份、图像、问题、入口、门控目标、参考、两条输出和命中标记。`eval_summary.json` 给出 Full、Gate、各入口、最坏入口、分母和百分点变化。基线的第二组沿用 Gate 字段，`second_state=Updated`，图表标为 Updated。评测校验槽表、模型配置与源适配器摘要、量化模式。模型权重分片和原图仍需实验者按数据版本核验。
- 身份评分保持原有规则。Attr-Ret 和 Utility 默认 `--attr-match contained`，标准答案或任一别名按连续完整词匹配，汉字按字切分。`exact` 用归一化全句匹配，`f1` 按 token 多重集交集计算，F1 ≥ 0.5 记为命中。包含匹配可能在否定句中误判，按 `full_prediction` 和 `gate_prediction` 复核原始输出。旧结果缺少评分字段时按 exact 处理。先核实 Full 已掌握身份；纯视觉门控不应改变相同纯文本题的贪心输出。
- `stats_significance.py --inputs` 可接多个同方法的预测文件，按文件与指标分别检验。差值为 Gate 或 Updated 减 Full，跨方法为 A 减 B，单位百分点。跨方法先核对身份、门控对象、源图、问题、入口、序号及参考答案。仅左命中为 b，仅右命中为 c。b+c 小于 25 用双侧精确二项检验，其余用连续性校正的 McNemar 检验。`--n-boot 2000 --seed 42` 给出配对问答差值的 95% 百分位区间。输出 `significance.json` 与 `significance.md`。p 值未做多重比较校正；同源图多问和复用的保持题存在相关性，逐问区间不能代替独立训练间的不确定性。
- 式 (2)–(4) 先在单次训练内统计百分数。RR 是总命中数除以有效问答总数，M-RR 为五入口最大值，ΔRR 为 Gate 减 Full 的百分点差，Ret-ID 与 Attr-Ret 为绝对准确率。缺项用 null 和表中 `--`。对独立种子取均值和样本标准差，单次运行不填标准差。CLEAR 的辅助指标按有效问答数池化。重复种子、槽表或评测清单不一致会中止汇总。正式报告前核对每组 n=3。
- `summary.md`、`summary.tex` 及每个数据集与骨干组合的 600 dpi 灰度 PNG 和矢量 PDF 只取自新评测。LaTeX 使用 booktabs 和 graphicx。图中两种颜色表示两状态，误差线为跨种子标准差。逐条结果可能含敏感内容，保留在本地。

## 6. 快照差异的答辩口径

1. `twinlock_vlm/twingate_projector.py` 是早期共享增量乘门控总权重。`e6_train_twingate.py` 在原投影器前使用逐槽低秩增量，但默认 K=8、r=8、s=4，路由监督也不同。本套件按定稿配置重建，旧检查点不能直接互换。
2. 北数云脚本保存了当时机器的绝对路径。新入口只用 CLI 传入本地资源，原快照不改写。相同命令结构无法恢复缺失的历史权重、样本或划分。
3. `artifacts/tables/` 中的孪生试点、受控诊断和补充子集 CSV 仅说明其记录的旧实验，不能代替完整 FIUBench/CLEAR。这里验证的是指定协议下身份访问行为的变化，不证明参数级知识删除。答辩请展示实际运行日志、清单、真实预测与种子数，单独标明尚未复跑的部分。
