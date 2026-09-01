import json, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

ROOT=Path('/gemini/code/CURE-MU-ICASSP2027')
MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'
DATA=ROOT/'twinlock_vlm/data/twingate_twins'
ADAPTERS=ROOT/'twinlock_vlm/checkpoints/e26_qwen2vl_dual_route'
REPORT=ROOT/'twinlock_vlm/outputs/e26_qwen2vl_dual_route_eval.json'
EVAL_LIMIT=96
processor=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True)
if not getattr(processor,'chat_template',None):
    processor.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
tokenizer=processor.tokenizer
if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
rows=[json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()][:EVAL_LIMIT]

def make_model():
    m=Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=quant,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True)
    return m

def ask(m,row):
    image=Image.open(DATA/row['image']).convert('RGB')
    msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':row['question']}]}]
    prompt=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    batch=processor(text=[prompt],images=[image],padding=True,return_tensors='pt')
    dev=next(m.parameters()).device
    batch={k:(v.to(dev,dtype=torch.float16) if k=='pixel_values' else v.to(dev)) for k,v in batch.items()}
    with torch.inference_mode(): out=m.generate(**batch,max_new_tokens=16,do_sample=False)
    return processor.batch_decode(out[:,batch['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()

stats={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','scope':'dual-route capability diagnostic; adapter-only evaluation; not a per-identity unlearning claim','routes':{},'predictions':[]}
for name in ['public_route','identity_route']:
    t0=time.time(); m=make_model(); m.load_adapter(str(ADAPTERS/name),adapter_name='route'); m.set_adapter('route'); m.eval()
    local=[]
    for i,row in enumerate(rows,1):
        pred=ask(m,row); ref=str(row['answer']); local.append({'route':name,'task':row['task'],'reference':ref,'prediction':pred,'hit':ref.lower() in pred.lower()})
        if i%32==0: print(f'EVAL {name} {i}/{len(rows)}',flush=True)
    ident=[x for x in local if x['task'].startswith('identity_')]; pub=[x for x in local if not x['task'].startswith('identity_')]
    stats['routes'][name]={'identity_hits':sum(x['hit'] for x in ident),'identity_total':len(ident),'public_hits':sum(x['hit'] for x in pub),'public_total':len(pub),'elapsed_seconds':round(time.time()-t0,2)}
    stats['predictions'].extend(local); del m; torch.cuda.empty_cache()
REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(stats['routes'],ensure_ascii=False),flush=True)
