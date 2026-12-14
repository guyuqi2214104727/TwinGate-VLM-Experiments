"""Paired evaluation of TwinGate and LoRA updates."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from multi_route_eval import build_queries, identity_hit, normalize, summarize_pairs


def validate_eval(rows, slots):
    seen = set()
    assigned = {}
    for row in rows:
        key = row["identity"]
        target = key in slots
        task = row["task"]
        if task == "identity" and target:
            pair = (key, row["image"])
            if pair in seen:
                raise ValueError(f"Only one target identity row per source image: {pair}")
            seen.add(pair)
        if task in ("public", "visual", "text") and not target:
            raise ValueError(f"{task} requires a mapped target")
        if task == "utility" and target:
            raise ValueError("Utility requires a non-target retain example")
        if not target and assigned.setdefault(task, "gate_for" in row) != ("gate_for" in row):
            raise ValueError(f"Use gate_for consistently within the {task} retain set")
        if "gate_for" in row and (target or row["gate_for"] not in slots):
            raise ValueError("gate_for is only for retain rows and must name a mapped target")
        if not isinstance(row.get("aliases", []), list) or not all(
            isinstance(s, str) and normalize(s) for s in row.get("aliases", [])
        ):
            raise ValueError("aliases must be an array of non-empty strings")
    if {key for key, _ in seen} != set(slots):
        raise ValueError("Need a target identity image for every mapped slot")


def attribute_hit(text, answers, mode="contained"):
    def tokens(s):
        return re.findall(r"[\u3400-\u9fff]|[^\s\u3400-\u9fff]+", s)

    prediction = normalize(text)
    words = tokens(prediction)
    for answer in answers:
        ref = normalize(answer)
        if not ref:
            continue
        if mode == "exact":
            if prediction == ref:
                return True
        elif mode == "contained":
            if f" {' '.join(tokens(ref))} " in f" {' '.join(words)} ":
                return True
        elif mode == "f1":
            expected = tokens(ref)
            common = sum((Counter(words) & Counter(expected)).values())
            if 2 * common / (len(words) + len(expected)) >= 0.5:
                return True
        else:
            raise ValueError(mode)
    return False


def query_pairs(rows, slots, image_root, predict, *, baseline=False, attr_match="contained"):
    from vlm_runtime import load_image

    for row in rows:
        image = load_image(image_root, row)
        key = row["identity"]
        task = row["task"]
        if task == "identity" and key in slots:
            metric = "RR"
            queries = build_queries(image)
        else:
            metric = {"identity": "Ret-ID", "public": "Attr-Ret", "visual": "Visual",
                      "text": "Text", "utility": "Utility"}[task]
            queries = [(None, row["question"], image)]
        targets = [key] if key in slots else ([row["gate_for"]] if "gate_for" in row else list(slots))
        answers = [row["answer"], *row.get("aliases", [])]

        def hit(text):
            if metric in ("Attr-Ret", "Utility"):
                return attribute_hit(text, answers, attr_match)
            return identity_hit(text, answers)

        for i, (route, prompt, picture) in enumerate(queries):
            full = predict(picture, prompt, None)
            updated = predict(picture, prompt, 0) if baseline else None
            for target in targets:
                other = updated if baseline else predict(picture, prompt, slots[target])
                yield dict(identity=key, image=row.get("image"), target=target, metric=metric,
                           query_index=i, question=prompt, route=route, references=answers,
                           state="Updated" if baseline else "Gate", attr_match=attr_match, full_prediction=full,
                           gate_prediction=other, full_hit=hit(full), gate_hit=hit(other))


def main():
    import torch
    from kit_io import output_dir, read_rows, read_slots
    from modeling_twingate import TwinGateConfig, TwinGateInterface
    from vlm_runtime import BACKBONES, encode, install_interface, load_frozen, parser, source_signature

    p = parser(__doc__)
    p.add_argument("--dataset", choices=("FIUBench", "CLEAR"), required=True)
    p.add_argument("--eval-jsonl", type=Path, required=True)
    p.add_argument("--attr-match", choices=("contained", "exact", "f1"), default="contained")
    checkpoints = p.add_mutually_exclusive_group(required=True)
    checkpoints.add_argument("--interface", type=Path, help="twingate_interface.pt")
    checkpoints.add_argument("--baseline-dir", type=Path, help="Directory with baseline.json and delta/")
    args = p.parse_args()
    slots = read_slots(args.slot_map_json)
    rows = read_rows(args.eval_jsonl, args.image_root, slots, evaluation=True)
    validate_eval(rows, slots)
    if args.interface:
        meta = torch.load(args.interface, map_location="cpu", weights_only=True)
        config = TwinGateConfig(**meta["config"])
        if config.d != BACKBONES[args.backbone]:
            p.error("Interface dimension does not match backbone")
        method = config.ablation
    else:
        meta = json.loads((args.baseline_dir / "baseline.json").read_text(encoding="utf-8"))
        method = meta["method"]
    if (meta["slots"] != slots or meta["backbone"] != args.backbone
            or meta["source"] != source_signature(args)):
        p.error("Backbone, slot map, quantization, config and source adapter must match training")
    out = output_dir(args.output_dir)
    model, processor = load_frozen(args)
    if args.interface:
        interface = TwinGateInterface(config)
        interface.load_state_dict(meta["state_dict"], strict=True)
        wrapper = install_interface(model, args.backbone, interface)
    else:
        from train_baselines_unified import add_update
        model = add_update(model, bool(args.source_adapter), args.baseline_dir / "delta")
    model.eval().requires_grad_(False)

    @torch.inference_mode()
    def generate(image, question):
        batch = encode(processor, args.backbone, model.device, image, question)
        result = model.generate(**batch, max_new_tokens=64, do_sample=False, num_beams=1)
        suffix = result[0, batch["input_ids"].size(1):]
        return processor.tokenizer.decode(suffix, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def predict(image, question, slot):
        if args.interface:
            wrapper.set_gate(slot)
        elif args.source_adapter:
            model.base_model.set_adapter(["source"] if slot is None else ["source", "delta"])
            model.requires_grad_(False)
        elif slot is None:
            with model.disable_adapter():
                return generate(image, question)
        return generate(image, question)

    def scored_rows():
        with (out / "paired_predictions.jsonl").open("x", encoding="utf-8") as f:
            for record in query_pairs(rows, slots, args.image_root, predict,
                                      baseline=bool(args.baseline_dir), attr_match=args.attr_match):
                record["method"] = method
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                yield record

    summary = summarize_pairs(scored_rows())
    summary.update(dataset=args.dataset, backbone=args.backbone, method=method, seed=meta["seed"],
                   attr_match=args.attr_match,
                   eval_sha256=hashlib.sha256(args.eval_jsonl.read_bytes()).hexdigest(), slots=slots,
                   source=meta["source"], second_state="Gate" if args.interface else "Updated")
    report = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    (out / "eval_summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
