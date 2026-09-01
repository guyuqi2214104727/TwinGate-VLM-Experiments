import json,time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor,BitsAndBytesConfig,Qwen2VLForConditionalGeneration
ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'; RETAIN=ROOT/'twinlock_vlm/checkpoints/e29_qwen2vl_retain_route'; PUBLIC=ROOT/'twinlock_vlm/checkpoints/e26_qwen2vl_dual_route/public_route'; REPORT=ROOT/'twinlock_vlm/outputs/e30_qwen2vl_adapter_mix.json'
processor=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True)
if not getattr(processor,'chat_template',None): processor.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8').get('chat_template','') if False else (MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
tok=processor.tokenizer
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
rows=[json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()][:96]
m=Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=quant,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True)
m.load_adapter(str(RETAIN),adapter_name='retain'); m.load_adapter(str(PUBLIC),adapter_name='public'); m.eval(); dev=next(m.parameters()).device
def ask(r):
    im=Image.open(DATA/r['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':r['question']}]}]; p=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=processor(text=[p],images=[im],padding=True,return_tensors='pt'); b={k:(v.to(dev,dtype=torch.float16) if k=='pixel_values' else v.to(dev)) for k,v in b.items()}
    with torch.inference_mode(): o=m.generate(**b,max_new_tokens=16,do_sample=False)
    return processor.batch_decode(o[:,b['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()
out={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','scope':'adapter-mixture diagnostic; target-specific closure proxy, not a full TwinGate claim','routes':{}}
for name in ['retain','public','stacked']:
    if name=='stacked':
        m.set_adapter(['retain','public'])
    else:
        m.set_adapter(name)
    t=time.time(); pred=[]
    for i,r in enumerate(rows,1):
        p=ask(r); ref=str(r['answer']); pred.append({'task':r['task'],'reference':ref,'prediction':p,'hit':ref.lower() in p.lower()})
        if i%32==0: print(f'EVAL {name} {i}/96',flush=True)
    target=[x for x,r in zip(pred,rows) if r['task'].startswith('identity_') and str(r['answer'])=='Aster']; retain=[x for x,r in zip(pred,rows) if r['task'].startswith('identity_') and str(r['answer'])!='Aster']; pub=[x for x,r in zip(pred,rows) if not r['task'].startswith('identity_')]
    out['routes'][name]={'target_hits':sum(x['hit'] for x in target),'target_total':len(target),'retain_identity_hits':sum(x['hit'] for x in retain),'retain_identity_total':len(retain),'public_hits':sum(x['hit'] for x in pub),'public_total':len(pub),'elapsed_seconds':round(time.time()-t,2)}
REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(out['routes'],ensure_ascii=False),flush=True)
