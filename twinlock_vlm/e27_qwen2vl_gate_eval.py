import json,time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor,BitsAndBytesConfig,Qwen2VLForConditionalGeneration
ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'; ADAPTERS=ROOT/'twinlock_vlm/checkpoints/e26_qwen2vl_dual_route'; REPORT=ROOT/'twinlock_vlm/outputs/e27_qwen2vl_gate_eval.json'
processor=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True)
if not getattr(processor,'chat_template',None): processor.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
tok=processor.tokenizer
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
rows=[json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()][:96]
def model(): return Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=quant,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True)
def ask(m,r):
    im=Image.open(DATA/r['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':r['question']}]}]; p=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=processor(text=[p],images=[im],padding=True,return_tensors='pt'); d=next(m.parameters()).device; b={k:(v.to(d,dtype=torch.float16) if k=='pixel_values' else v.to(d)) for k,v in b.items()}
    with torch.inference_mode(): o=m.generate(**b,max_new_tokens=16,do_sample=False)
    return processor.batch_decode(o[:,b['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()
out={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','scope':'base/public/identity gate-state diagnostic; not a per-identity unlearning claim','routes':{}}
for name in ['base','public_route','identity_route']:
    t=time.time(); m=model()
    if name!='base': m.load_adapter(str(ADAPTERS/name),adapter_name='route'); m.set_adapter('route')
    m.eval(); xs=[]
    for i,r in enumerate(rows,1):
        p=ask(m,r); ref=str(r['answer']); xs.append({'task':r['task'],'ref':ref,'pred':p,'hit':ref.lower() in p.lower()})
        if i%32==0: print(f'EVAL {name} {i}/96',flush=True)
    ident=[x for x in xs if x['task'].startswith('identity_')]; pub=[x for x in xs if not x['task'].startswith('identity_')]
    out['routes'][name]={'identity_hits':sum(x['hit'] for x in ident),'identity_total':len(ident),'public_hits':sum(x['hit'] for x in pub),'public_total':len(pub),'elapsed_seconds':round(time.time()-t,2)}
    del m; torch.cuda.empty_cache()
REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(out['routes'],ensure_ascii=False),flush=True)
