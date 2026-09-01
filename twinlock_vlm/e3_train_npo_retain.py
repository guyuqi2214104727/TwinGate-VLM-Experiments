"""NPO-style target suppression with retain cross-entropy.

The frozen reference is the source adapter before the update. Reference
sequence log-probabilities are cached once for target rows, avoiding a second
7B model copy on a 24-GB GPU. This is an explicit comparison baseline, not a
claim of state-of-the-art NPO.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel, prepare_model_for_kbit_training
from PIL import Image
from transformers import BitsAndBytesConfig, CLIPImageProcessor, LlamaTokenizerFast, LlavaForConditionalGeneration, LlavaProcessor


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_batch(proc: LlavaProcessor, tok: LlamaTokenizerFast, root: Path, row: dict, answer: str) -> dict:
    prompt = f"USER: <image>\n{row['question']}\nASSISTANT:"
    full = f"{prompt} {answer}"
    batch = proc(text=full, images=Image.open(root / row["image"]).convert("RGB"), return_tensors="pt")
    labels = batch["input_ids"].clone()
    prefix = len(tok(prompt, add_special_tokens=True)["input_ids"])
    labels[:, :prefix] = -100
    labels[labels == tok.pad_token_id] = -100
    batch["labels"] = labels
    return batch


def to_cuda(batch: dict) -> dict:
    return {k: (v.to("cuda", dtype=torch.float16) if k == "pixel_values" else v.to("cuda")) for k, v in batch.items()}


def mean_logp(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    # Causal LM token log-probability over answer tokens only.
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels.ne(-100)
    safe_labels = shift_labels.masked_fill(~mask, 0)
    tok_lp = F.log_softmax(shift_logits, dim=-1).gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return tok_lp.masked_select(mask).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, default=Path("/gemini/code/CURE-MU-ICASSP2027"))
    ap.add_argument("--source-adapter", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--seed", type=int, default=2047)
    ap.add_argument("--max-updates", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--retain-weight", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rows = read_jsonl(args.data / "train.jsonl")
    target_rows = [r for r in rows if r["task"] == "identity_direct" and r["answer"] == str(args.target)]
    retain_rows = [r for r in rows if not (r["task"] == "identity_direct" and r["answer"] == str(args.target))]
    if not target_rows or not retain_rows:
        raise ValueError(f"Need target direct rows and retain rows; got {len(target_rows)} / {len(retain_rows)}")

    model_dir = args.project / "models" / "llava-1.5-7b-hf"
    tok = LlamaTokenizerFast.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    proc = LlavaProcessor(CLIPImageProcessor.from_pretrained(model_dir, local_files_only=True), tok)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = LlavaForConditionalGeneration.from_pretrained(model_dir, local_files_only=True, quantization_config=quant, torch_dtype=torch.float16, device_map={"": 0}, low_cpu_mem_usage=True)
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    model = PeftModel.from_pretrained(base, args.source_adapter, is_trainable=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # Cache the source-adapter reference log-probability for every forget row.
    model.eval()
    ref_lp: dict[int, float] = {}
    with torch.no_grad():
        for idx, row in enumerate(target_rows):
            b = to_cuda(make_batch(proc, tok, args.data, row, str(args.target)))
            out = model(**b)
            ref_lp[idx] = float(mean_logp(out.logits, b["labels"]).cpu())
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    npo_losses: list[float] = []
    retain_losses: list[float] = []
    for step in range(1, args.max_updates + 1):
        idx = random.randrange(len(target_rows))
        target = target_rows[idx]
        retain = random.choice(retain_rows)
        tb = to_cuda(make_batch(proc, tok, args.data, target, str(args.target)))
        rb = to_cuda(make_batch(proc, tok, args.data, retain, str(retain["answer"])))
        with torch.autocast("cuda", dtype=torch.float16):
            tout = model(**tb)
            current_lp = mean_logp(tout.logits, tb["labels"])
            ref = torch.tensor(ref_lp[idx], device=current_lp.device, dtype=current_lp.dtype)
            npo_loss = (-2.0 / args.beta) * F.logsigmoid(-args.beta * (current_lp - ref))
            retain_loss = model(**rb).loss
            loss = npo_loss + args.retain_weight * retain_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite NPO loss at update {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        npo_losses.append(float(npo_loss.detach().cpu()))
        retain_losses.append(float(retain_loss.detach().cpu()))
        if step % 10 == 0 or step == 1:
            print(f"UPDATE {step}/{args.max_updates} npo_loss={npo_losses[-1]:.5f} retain_loss={retain_losses[-1]:.5f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out / "adapter")
    proc.save_pretrained(args.out / "adapter")
    report = {"status": "passed", "experiment": "E3_NPO_retain_CE", "baseline": "NPO_style_cached_reference_plus_retain_cross_entropy", "target": str(args.target), "data": str(args.data), "n_target_direct_rows": len(target_rows), "n_retain_rows": len(retain_rows), "updates": args.max_updates, "lr": args.lr, "beta": args.beta, "retain_weight": args.retain_weight, "first_npo_loss": npo_losses[0], "last_npo_loss": npo_losses[-1], "first_retain_loss": retain_losses[0], "last_retain_loss": retain_losses[-1], "scope": "parameter-update comparison baseline; cached source-adapter reference; not route deletion"}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
