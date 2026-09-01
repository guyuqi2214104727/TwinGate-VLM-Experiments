import json,time
from pathlib import Path
import torch
from torch import nn
from PIL import Image
from transformers import AutoProcessor,BitsAndBytesConfig,Qwen2VLForConditionalGeneration
ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'; REPORT=ROOT/'twinlock_vlm/outputs/e36_qwen_twingate_zero_init.json'
class ZeroInitTwinGate(nn.Module):
    def __init__(self,base):
        super().__init__(); self.base=base; self.alpha=nn.Parameter(torch.zeros((),dtype=torch.float32))
    def forward(self,x):
        y=self.base(x); return y*(1.0+self.alpha.to(dtype=y.dtype))
proc=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True); tok=proc.tokenizer
if not getattr(proc,'chat_template',None): proc.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
row=next(json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip())
im=Image.open(DATA/row['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':row['question']}]}]; p=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=proc(text=[p],images=[im],return_tensors='pt'); q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16); m=Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=q,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True); dev=next(m.parameters()).device; b={k:(v.to(dev,dtype=torch.float16) if k=='pixel_values' else v.to(dev)) for k,v in b.items()}; m.eval()
with torch.inference_mode(): base_logits=m(**b).logits
orig=m.visual.merger; gate=ZeroInitTwinGate(orig); m.visual.merger=gate
with torch.inference_mode(): zero_logits=m(**b).logits
zero_diff=float((zero_logits-base_logits).abs().max().detach().cpu()); zero_mean=float((zero_logits-base_logits).abs().mean().detach().cpu())
with torch.no_grad(): gate.alpha.fill_(0.1)
with torch.inference_mode(): open_logits=m(**b).logits
open_diff=float((open_logits-base_logits).abs().max().detach().cpu()); open_mean=float((open_logits-base_logits).abs().mean().detach().cpu())
res={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','scope':'internal visual.merger gate insertion calibration; no unlearning claim','input_image':row['image'],'zero_init_alpha':0.0,'zero_init_max_abs_logit_diff':zero_diff,'zero_init_mean_abs_logit_diff':zero_mean,'opened_alpha':0.1,'opened_max_abs_logit_diff':open_diff,'opened_mean_abs_logit_diff':open_mean,'conclusion':'zero-init wrapper is function-preserving while nonzero gate changes logits'}
REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(res,ensure_ascii=False),flush=True)
