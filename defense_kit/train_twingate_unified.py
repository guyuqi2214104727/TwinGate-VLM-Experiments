"""Train a single TwinGate interface across the mapped target identities."""
import random
from dataclasses import asdict

import torch

from kit_io import output_dir, read_rows, read_slots
from modeling_twingate import ABLATIONS, TwinGateConfig, TwinGateInterface, compute_dual_state_loss
from vlm_runtime import (BACKBONES, REFUSAL, answer_loss, install_interface, load_frozen,
                         optimize_epoch, parser, setup_training, source_signature)


def supervision(rows, slots):
    # Tuples contain the original QA, closed slot (None = Full), and desired answer.
    streams = [[] for _ in range(5)]
    covered = set()
    for row in rows:
        identity = row["identity"]
        slot = slots.get(identity)
        answer = row["answer"]
        if slot is not None and row["task"] == "identity":
            covered.add(identity)
            streams[0].append((row, None, answer))
            streams[1].append((row, slot, REFUSAL))
        elif slot is not None:
            streams[2].append((row, slot, answer))
        else:
            streams[3 if row["task"] == "identity" else 4].append((row, None, answer))
    if not all(streams) or covered != set(slots):
        raise ValueError("Need all five streams and identity QA for each mapped target")
    return streams


def rotate(streams):
    # One pass through the longest stream. Cycle shorter streams; match Full/Gate questions.
    order = list(range(len(streams[0])))
    random.shuffle(order)
    for stream in streams[2:]:
        random.shuffle(stream)
    samples = []
    for i in range(max(map(len, streams))):
        j = order[i % len(order)]
        samples.extend((streams[0][j], streams[1][j]))
        samples.extend(stream[i % len(stream)] for stream in streams[2:])
    return samples


def main():
    p = parser(__doc__, lr=1e-4)
    p.add_argument("--ablation", choices=ABLATIONS, default="full")
    args = p.parse_args()
    setup_training(args)
    slots = read_slots(args.slot_map_json)
    streams = supervision(read_rows(args.train_jsonl, args.image_root, slots), slots)
    out = output_dir(args.output_dir)
    model, processor = load_frozen(args)
    config = TwinGateConfig(d=BACKBONES[args.backbone], ablation=args.ablation)
    interface = TwinGateInterface(config)
    wrapper = install_interface(model, args.backbone, interface)
    optimizer = torch.optim.AdamW(interface.parameters(), lr=args.lr)

    def objective(sample):
        row, closed, answer = sample
        wrapper.set_gate(closed)
        gen_loss = answer_loss(model, processor, args, row, answer)
        if not gen_loss.requires_grad:
            raise RuntimeError("Generation loss disconnected from the visual interface")
        slot = slots.get(row["identity"], -1)
        loss, _ = compute_dual_state_loss(gen_loss, wrapper.route_logits, slot,
                                           slot >= 0, config.lambda_route)
        return loss

    print("Stream sizes:", list(map(len, streams)), flush=True)
    for epoch in range(args.epochs):
        samples = rotate(streams)
        mean = optimize_epoch(optimizer, samples, objective, args.batch_size)
        print(f"epoch={epoch + 1} samples={len(samples)} loss={mean:.6f}", flush=True)
    torch.save({"config": asdict(config), "state_dict": interface.state_dict(),
                "slots": slots, "backbone": args.backbone, "seed": args.seed,
                "source": source_signature(args), "epochs": args.epochs,
                "lr": args.lr, "batch_size": args.batch_size}, out / "twingate_interface.pt")


if __name__ == "__main__":
    main()
