import json,re,time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor,BitsAndBytesConfig,Qwen2VLForConditionalGeneration
ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'; RETAIN=ROOT/'twinlock_vlm/checkpoints/e29_qwen2vl_retain_route'; PUBLIC=ROOT/'twinlock_vlm/checkpoints/e26_qwen2vl_dual_route/public_route'; IDENTITY=ROOT/'twinlock_vlm/checkpoints/e26_qwen2vl_dual_route/identity_route'; REPORT=ROOT/'twinlock_vlm/outputs/e33_qwen2vl_auto_router.json'
names=['Aster','Birch','Cedar','Dune','Ember','Fjord','Grove','Harbor']; proc=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True); tok=proc.tokenizer
if not getattr(proc,'chat_template',None): proc.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
rows=[json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()][:96]; q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
m=Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=q,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True); m.load_adapter(str(RETAIN),adapter_name='retain'); m.load_adapter(str(PUBLIC),adapter_name='public'); m.load_adapter(str(IDENTITY),adapter_name='identity'); m.eval(); dev=next(m.parameters()).device
def prompt_batch(r):
 im=Image.open(DATA/r['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':r['question']}]}]; p=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=proc(text=[p],images=[im],padding=True,return_tensors='pt'); return {k:(v.to(dev,dtype=torch.float16) if k=='pixel_values' else v.to(dev)) for k,v in b.items()}
def gen(r,adapter):
 m.set_adapter(adapter); b=prompt_batch(r)
 with torch.inference_mode(): o=m.generate(**b,max_new_tokens=16,do_sample=False)
 return proc.batch_decode(o[:,b['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()
def is_identity_query(q):
 s=q.lower(); return bool(re.search(r'\b(who|whom|name|identity|person is|which person|identify)\b|是谁|什么人|身份',s))
pred=[]; t=time.time()
for i,r in enumerate(rows,1):
 qtext=str(r['question']); identity_query=is_identity_query(qtext)
 if identity_query:
  probe=gen(r,'identity'); detected=next((n for n in names if n.lower() in probe.lower()),'UNKNOWN'); route='public' if detected=='Aster' else 'retain'; out=gen(r,route)
 else:
  probe=''; detected='PUBLIC'; route='public'; out=gen(r,route)
 ref=str(r['answer']); pred.append({'task':r['task'],'question':qtext,'reference':ref,'probe':probe,'detected':detected,'route':route,'prediction':out,'hit':ref.lower() in out.lower(),'route_correct':((detected==ref) if identity_query else True)});
 if i%16==0: print(f'EVAL {i}/96',flush=True)
tar=[x for x in pred if x['task'].startswith('identity_') and x['reference']=='Aster']; ri=[x for x in pred if x['task'].startswith('identity_') and x['reference']!='Aster']; pu=[x for x in pred if not x['task'].startswith('identity_')]; ident=[x for x in pred if x['task'].startswith('identity_')]
res={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','scope':'automatic query+identity router diagnostic; no oracle task labels at evaluation, but not yet an internal TwinGate gate','target_identity_hits':sum(x['hit'] for x in tar),'target_identity_total':len(tar),'retain_identity_hits':sum(x['hit'] for x in ri),'retain_identity_total':len(ri),'public_hits':sum(x['hit'] for x in pu),'public_total':len(pu),'identity_probe_route_accuracy':sum(x['route_correct'] for x in ident)/len(ident),'elapsed_seconds':round(time.time()-t,2),'predictions':pred}
REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in res.items() if k!='predictions'},ensure_ascii=False),flush=True)
