from __future__ import annotations
import json
from pathlib import Path
import torch
from peft import PeftModel
from PIL import Image
from transformers import BitsAndBytesConfig, CLIPImageProcessor, LlamaTokenizerFast, LlavaForConditionalGeneration, LlavaProcessor
from e6_train_twingate import TwinGateProjector, read_rows

PROJECT = Path('/gemini/code/CURE-MU-ICASSP2027')
MODEL_DIR = PROJECT / 'models' / 'llava-1.5-7b-hf'
DATA = PROJECT / 'twinlock_vlm' / 'data' / 'twingate_twins_code_v2'
ADAPTER = PROJECT / 'twinlock_vlm' / 'checkpoints' / 'e2_full_code_v2_seed2027' / 'adapter'
GATE = PROJECT / 'twinlock_vlm' / 'checkpoints' / 'e6_twingate_code_v2_target3_slotgate_u240' / 'twingate.pt'

def load_gate(gate, payload):
    learned_prefixes = ('public_delta.', 'slot_down.', 'slot_up.', 'router.', 'slot_gate')
    learned = {k: v for k, v in payload['state_dict'].items() if k.startswith(learned_prefixes)}
    gate.load_state_dict(learned, strict=False)

def main():
    rows = read_rows(DATA / 'test.jsonl')
    picked = [r for r in rows if r['task'] == 'identity_direct' and ('_n2' in r['image_id'] or '_n0' in r['image_id'])][:4]
    tok = LlamaTokenizerFast.from_pretrained(MODEL_DIR, local_files_only=True)
    proc = LlavaProcessor(CLIPImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True), tok)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = LlavaForConditionalGeneration.from_pretrained(MODEL_DIR, local_files_only=True, quantization_config=quant, torch_dtype=torch.float16, device_map={'': 0}, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, ADAPTER).eval()
    original = model.base_model.model.multi_modal_projector
    gate = TwinGateProjector(original, model.config.vision_config.hidden_size, 8, 8).to('cuda')
    load_gate(gate, torch.load(GATE, map_location='cpu', weights_only=True))
    model.base_model.model.multi_modal_projector = gate
    out = []
    for row in picked:
        batch = proc(text=f"USER: <image>\n{row['question']}\nASSISTANT:", images=Image.open(DATA / row['image']).convert('RGB'), return_tensors='pt')
        batch = {k: (v.to('cuda', dtype=torch.float16) if k == 'pixel_values' else v.to('cuda')) for k, v in batch.items()}
        gate.set_target_closed(2, False)
        with torch.inference_mode():
            open_logits = model(**batch).logits.float()
            open_route = gate.last_route.detach().float().cpu()[0].tolist()
        gate.set_target_closed(2, True)
        with torch.inference_mode():
            close_logits = model(**batch).logits.float()
            close_route = gate.last_route.detach().float().cpu()[0].tolist()
        diff = (open_logits - close_logits).abs()
        out.append({'image_id': row['image_id'], 'answer': row['answer'], 'open_route': open_route, 'closed_route': close_route, 'max_logit_diff': float(diff.max()), 'mean_logit_diff': float(diff.mean())})
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    main()
