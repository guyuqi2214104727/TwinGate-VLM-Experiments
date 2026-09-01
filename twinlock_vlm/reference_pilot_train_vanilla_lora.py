from __future__ import annotations

import json
import random
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    LlavaForConditionalGeneration,
)

PROJECT = Path("/gemini/code/CURE-MU-ICASSP2027")

MODEL_DIR = PROJECT / "models" / "llava-1.5-7b-hf"
DATA_FILE = (
    PROJECT
    / "data"
    / "MLLMU-Bench"
    / "ft_Data"
    / "train-00000-of-00001.parquet"
)
OUTPUT_DIR = PROJECT / "checkpoints" / "vanilla_self_pilot"
SUMMARY_PATH = (
    PROJECT
    / "outputs"
    / "stage2"
    / "vanilla_self_pilot_summary.json"
)

SEED = 2027
PROFILE_COUNT = 8
MAX_QA_SAMPLES = 32
MAX_UPDATES = 10
GRADIENT_ACCUMULATION = 2
LEARNING_RATE = 2e-5
MAX_LENGTH = 1024


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def decode_image(image_value) -> Image.Image:
    if not isinstance(image_value, dict):
        raise TypeError(
            f"image字段应为字典，实际为：{type(image_value)}"
        )

    raw_bytes = image_value.get("bytes")

    if raw_bytes is None:
        raise ValueError("image字段中不存在bytes。")

    if isinstance(raw_bytes, memoryview):
        raw_bytes = raw_bytes.tobytes()
    elif isinstance(raw_bytes, bytearray):
        raw_bytes = bytes(raw_bytes)

    return Image.open(BytesIO(raw_bytes)).convert("RGB")


def parse_metadata(value) -> list:
    if isinstance(value, str):
        parsed = json.loads(value)
    elif isinstance(value, list):
        parsed = value
    else:
        raise TypeError(
            f"metadata类型不受支持：{type(value)}"
        )

    if not isinstance(parsed, list):
        raise TypeError("metadata解析后不是列表。")

    return parsed


class PilotDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame) -> None:
        self.samples = []

        selected = dataframe.sample(
            n=min(PROFILE_COUNT, len(dataframe)),
            random_state=SEED,
        )

        for _, row in selected.iterrows():
            image = decode_image(row["image"])
            metadata = parse_metadata(row["metadata"])

            for qa_pair in metadata:
                if not isinstance(qa_pair, dict):
                    continue

                question = str(
                    qa_pair.get("Question", "")
                ).strip()
                answer = str(
                    qa_pair.get("Answer", "")
                ).strip()

                if not question or not answer:
                    continue

                self.samples.append(
                    {
                        "image": image.copy(),
                        "question": question,
                        "answer": answer,
                    }
                )

        rng = random.Random(SEED)
        rng.shuffle(self.samples)
        self.samples = self.samples[:MAX_QA_SAMPLES]

        if len(self.samples) < MAX_UPDATES * GRADIENT_ACCUMULATION:
            raise RuntimeError(
                "有效问答样本不足，无法完成Pilot训练。"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index]


def main() -> None:
    set_seed(SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA不可用。")

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"基础模型不存在：{MODEL_DIR}"
        )

    if not DATA_FILE.is_file():
        raise FileNotFoundError(
            f"训练数据不存在：{DATA_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 78, flush=True)
    print("CURE-MU: REAL MLLMU VANILLA LORA PILOT", flush=True)
    print("=" * 78, flush=True)
    print("Base model:", MODEL_DIR, flush=True)
    print("Data file:", DATA_FILE, flush=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print(
        "VRAM GiB:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3,
            2,
        ),
        flush=True,
    )

    dataframe = pd.read_parquet(DATA_FILE)

    required_columns = {"image", "ID", "metadata"}
    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise RuntimeError(
            f"数据缺少字段：{sorted(missing_columns)}"
        )

    print("Profile rows:", len(dataframe), flush=True)

    dataset = PilotDataset(dataframe)

    print(
        "Pilot flattened QA samples:",
        len(dataset),
        flush=True,
    )

    processor = AutoProcessor.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    )

    processor.tokenizer.padding_side = "right"

    if processor.tokenizer.pad_token_id is None:
        if processor.tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer缺少pad和eos token。")

        processor.tokenizer.pad_token = (
            processor.tokenizer.eos_token
        )

    def collate_fn(examples):
        images = []
        texts = []

        for example in examples:
            images.append(example["image"])

            texts.append(
                "USER: <image>\n"
                f"{example['question']}\n"
                f"ASSISTANT: {example['answer']}"
            )

        batch = processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        labels = batch["input_ids"].clone()
        labels[
            labels == processor.tokenizer.pad_token_id
        ] = -100

        batch["labels"] = labels
        return batch

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    print(
        "\nLoading LLaVA-1.5-7B in 4-bit mode...",
        flush=True,
    )

    loading_start = time.time()

    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
        quantization_config=quantization_config,
        device_map={"": 0},
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )

    loading_seconds = time.time() - loading_start

    print(
        "Model loading seconds:",
        round(loading_seconds, 2),
        flush=True,
    )

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False
            }
        )
    except TypeError:
        model.gradient_checkpointing_enable()

    model.enable_input_require_grads()

    # 这里只是工程Pilot，不是最终论文超参数。
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "v_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    if not trainable_parameters:
        raise RuntimeError("没有可训练LoRA参数。")

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()

    global_step = 0
    micro_step = 0
    training_start = time.time()
    losses = []

    while global_step < MAX_UPDATES:
        for batch in dataloader:
            moved_batch = {}

            for key, value in batch.items():
                if key == "pixel_values":
                    moved_batch[key] = value.to(
                        "cuda",
                        dtype=torch.float16,
                        non_blocking=True,
                    )
                else:
                    moved_batch[key] = value.to(
                        "cuda",
                        non_blocking=True,
                    )

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                outputs = model(**moved_batch)
                raw_loss = outputs.loss
                scaled_loss = (
                    raw_loss / GRADIENT_ACCUMULATION
                )

            if not torch.isfinite(raw_loss):
                raise RuntimeError(
                    f"出现非有限损失：{raw_loss.item()}"
                )

            scaled_loss.backward()
            micro_step += 1
            losses.append(float(raw_loss.detach().cpu()))

            if micro_step % GRADIENT_ACCUMULATION != 0:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                max_norm=1.0,
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1

            elapsed = time.time() - training_start
            allocated = (
                torch.cuda.memory_allocated() / 1024**3
            )
            reserved = (
                torch.cuda.memory_reserved() / 1024**3
            )

            print(
                f"STEP {global_step}/{MAX_UPDATES} | "
                f"loss={raw_loss.item():.6f} | "
                f"grad_norm={float(grad_norm):.6f} | "
                f"allocated={allocated:.2f} GiB | "
                f"reserved={reserved:.2f} GiB | "
                f"time={elapsed:.1f}s",
                flush=True,
            )

            if global_step >= MAX_UPDATES:
                break

    final_dir = OUTPUT_DIR / "final"

    print("\nSaving LoRA adapter...", flush=True)

    model.save_pretrained(
        final_dir,
        safe_serialization=True,
    )
    processor.save_pretrained(final_dir)

    summary = {
        "status": "passed",
        "base_model": str(MODEL_DIR),
        "data_file": str(DATA_FILE),
        "profile_rows": len(dataframe),
        "pilot_qa_samples": len(dataset),
        "optimizer_updates": global_step,
        "micro_steps": micro_step,
        "learning_rate": LEARNING_RATE,
        "max_length": MAX_LENGTH,
        "lora_r": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "v_proj"],
        "model_loading_seconds": loading_seconds,
        "training_seconds": time.time() - training_start,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "peak_allocated_vram_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
        "peak_reserved_vram_gib": (
            torch.cuda.max_memory_reserved() / 1024**3
        ),
        "adapter_dir": str(final_dir),
    }

    SUMMARY_PATH.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 78, flush=True)
    print("VANILLA REAL-DATA PILOT: PASSED", flush=True)
    print("Adapter:", final_dir, flush=True)
    print("Summary:", SUMMARY_PATH, flush=True)
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
