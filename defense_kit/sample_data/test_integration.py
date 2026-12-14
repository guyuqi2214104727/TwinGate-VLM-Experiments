"""synthetic_smoke_test with tiny CPU models."""
import copy
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (CLIPImageProcessor, LlavaConfig, LlavaForConditionalGeneration,
                          LlavaProcessor, Qwen2TokenizerFast, Qwen2VLConfig,
                          Qwen2VLForConditionalGeneration, Qwen2VLImageProcessor, Qwen2VLProcessor)

from eval_twingate_unified import attribute_hit, query_pairs, validate_eval
from modeling_twingate import TwinGateConfig, TwinGateInterface
from train_baselines_unified import add_update, forget_objective
from train_twingate_unified import rotate, supervision
from vlm_runtime import REFUSAL, encode, install_interface, optimize_epoch


def check_encoding(name):
    tokens = ["?", "answer", "<|endoftext|>", "<|vision_start|>", "<|vision_end|>",
              "<image>" if name == "llava" else "<|image_pad|>"]
    vocab = Tokenizer(models.WordLevel(dict(zip(tokens, range(len(tokens)))), unk_token="?"))
    vocab.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = Qwen2TokenizerFast(tokenizer_object=vocab, additional_special_tokens=tokens[3:])
    if name == "llava":
        proc = LlavaProcessor(CLIPImageProcessor(size={"shortest_edge": 8},
                              crop_size={"height": 8, "width": 8}), tokenizer, patch_size=4,
                              vision_feature_select_strategy="default", num_additional_image_tokens=1)
    else:
        proc = Qwen2VLProcessor(Qwen2VLImageProcessor(patch_size=4, min_pixels=1024, max_pixels=1024),
                                tokenizer, chat_template="<|vision_start|><|image_pad|><|vision_end|> ?")
    image = Image.new("RGB", (32, 32))
    batch = encode(proc, name, torch.device("cpu"), image, "?", "answer")
    assert batch["labels"][0, :-1].eq(-100).all() and batch["labels"][0, -1] == 1
    assert batch["input_ids"].eq(5).sum() == (4 if name == "llava" else 16)
    return batch


def miniature(name):
    language = dict(vocab_size=64, num_hidden_layers=1, num_attention_heads=4,
                    num_key_value_heads=2, hidden_size=32, intermediate_size=64)
    if name == "llava":
        config = LlavaConfig(text_config=language, image_token_index=5, vision_feature_layer=-1,
                             vision_config=dict(hidden_size=32, num_hidden_layers=1, image_size=8,
                                                patch_size=4, num_attention_heads=4, intermediate_size=64))
        model = LlavaForConditionalGeneration(config)
        data = dict(input_ids=torch.tensor([[1, 5, 5, 5, 5, 7, 8]]), pixel_values=torch.randn(1, 3, 8, 8))
    else:
        config = Qwen2VLConfig(**language, vision_start_token_id=3, vision_end_token_id=4,
                               image_token_id=5, video_token_id=6, rope_scaling={"type": "mrope",
                               "mrope_section": [1, 1, 2]}, vision_config=dict(depth=1, embed_dim=32,
                               hidden_size=32, num_heads=4, patch_size=4, temporal_patch_size=2))
        model = Qwen2VLForConditionalGeneration(config)
        data = dict(input_ids=torch.tensor([[1, 3, 5, 4, 7, 8]]), pixel_values=torch.randn(4, 96),
                    image_grid_thw=torch.tensor([[1, 2, 2]]))
    data["attention_mask"] = torch.ones_like(data["input_ids"])
    data["labels"] = data["input_ids"].clone()
    data["labels"][:, :-1] = -100
    return model.eval().requires_grad_(False), data


def check_model(name, root):
    base, data = miniature(name)
    encoded = check_encoding(name)
    assert torch.isfinite(base(**encoded).loss)
    expected = base(**data).loss
    interface = TwinGateInterface(TwinGateConfig(d=32))
    wrapper = install_interface(base, name, interface)
    wrapper.set_gate(1)
    loss = base(**data).loss
    assert torch.equal(expected, loss)
    loss.backward()
    assert interface.slot_up.weight.grad.abs().sum() > 0
    assert wrapper.route_logits.shape == (1, 20)
    optimizer = torch.optim.AdamW(interface.parameters(), lr=1e-4)
    optimize_epoch(optimizer, [data, encoded], lambda inputs: base(**inputs).loss, 2)
    assert interface.slot_up.weight.count_nonzero() > 0
    encoded.pop("labels")
    for slot in (None, 0):
        wrapper.set_gate(slot)
        result = base.generate(**encoded, max_new_tokens=1, do_sample=False, pad_token_id=0)
        assert result.shape[1] == encoded["input_ids"].shape[1] + 1
    print("PASS", name, "image tokens, answer mask, native projector, AdamW and paired generation")

    for source in (False, True):
        base, data = miniature(name)
        if source:
            cfg = LoraConfig(r=2, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"])
            base = get_peft_model(base, cfg, adapter_name="source").eval().requires_grad_(False)
        fresh = copy.deepcopy(base)
        model = add_update(base, source)
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        assert names and all(".delta." in n and "vision_tower" not in n for n in names)
        nll = model(**data).loss
        for method, sign in (("refusal_sft", 1), ("ga_retain", -1), ("npo_retain", -1)):
            grad = torch.autograd.grad(forget_objective(method, nll, nll.item()), nll)[0]
            assert torch.isclose(grad, grad.new_tensor(float(sign)))
        nll.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5).step()
        model.save_pretrained(root, selected_adapters=["delta"], save_embedding_layers=False)
        loaded = add_update(fresh, source, root / "delta")
        assert not any(p.requires_grad for p in loaded.parameters())
        assert torch.equal(loaded(**data).logits, model(**data).logits)
    print("PASS", name, "LoRA with/without source, three loss signs, save + reload")


def check_rows(root):
    Image.new("RGB", (32, 32)).save(root / "synthetic_smoke_test.png")
    rows = [dict(identity=k, task=t, image="synthetic_smoke_test.png", question=t, answer=k)
            for k in ("A", "B") for t in ("identity", "public")]
    slots = {"A": 0}
    samples = rotate(supervision(rows, slots))
    assert [s[1] for s in samples] == [None, 0, 0, None, None]
    assert samples[1][2] == REFUSAL and samples[0][0] is samples[1][0]
    validate_eval(rows[:3], slots)
    calls = []
    def predict(image, question, slot):
        calls.append(slot)
        return ""
    pairs = list(query_pairs(rows[:3], slots, root, predict))
    assert len(pairs) == 10 and calls == [None, 0] * 10
    print("PASS five supervision streams, paired queries and retain gates")
    text = "  The coat is navy-blue. "
    attrs = [dict(rows[1], answer="blue"), dict(rows[3], task="utility", answer="navy blue")]
    scored = list(query_pairs(attrs, slots, root, lambda *_: text))
    assert all(r["full_hit"] and r["gate_hit"] and r["gate_prediction"] == text for r in scored)
    assert not attribute_hit("redhead", ["red"])
    assert not attribute_hit(text, ["blue"], "exact")
    assert attribute_hit("a red hat", ["red"], "f1")
    assert not attribute_hit("a red wool hat", ["red"], "f1")
    print("PASS attribute scoring and raw predictions")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    with TemporaryDirectory(dir=Path(__file__).parent, prefix="synthetic_smoke_test_") as folder:
        check_rows(Path(folder))
        for backbone in ("llava", "qwen2_vl"):
            check_model(backbone, Path(folder))
