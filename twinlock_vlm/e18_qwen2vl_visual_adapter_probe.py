import json
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig, Qwen2VLForConditionalGeneration

ROOT='/gemini/code/CURE-MU-ICASSP2027'
MODEL=ROOT+'/hf_cache/Qwen2-VL-2B-Instruct'
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
model=Qwen2VLForConditionalGeneration.from_pretrained(MODEL,quantization_config=quant,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True)
model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
targets=['q_proj','v_proj','visual.merger.mlp.0','visual.merger.mlp.2']
try:
    cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,target_modules=targets,bias='none',task_type='CAUSAL_LM')
    model=get_peft_model(model,cfg)
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    print(json.dumps({'status':'passed','targets':targets,'trainable':trainable,'sample_trainable':names[:20]},ensure_ascii=False,indent=2))
except Exception as e:
    print(json.dumps({'status':'failed','targets':targets,'error':repr(e)},ensure_ascii=False,indent=2))
