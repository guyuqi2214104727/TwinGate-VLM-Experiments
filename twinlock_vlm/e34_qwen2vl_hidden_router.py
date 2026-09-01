import json,re,time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor,BitsAndBytesConfig,Qwen2VLForConditionalGeneration
ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'; RETAIN=ROOT/'twinlock_vlm/checkpoints/e29_qwen2vl_retain_route'; PUBLIC=ROOT/'twinlock_vlm/checkpoints/e26_qwen2vl_dual_route/public_route'; REPORT=ROOT/'twinlock_vlm/outputs/e34_qwen2vl_hidden_router.json'; TARGET='Aster'
names=['Aster','Birch','Cedar','Dune','Ember','Fjord','Grove','Harbor']; t0=time.time(); proc=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True); tok=proc.tokenizer
if not getattr(proc,'chat_template',None): proc.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
all_rows=[json.loads(x) for x in (DATA/'train.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]; test=[json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()][:96]
q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16); m=Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=q,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True); m.load_adapter(str(RETAIN),adapter_name='retain'); m.load_adapter(str(PUBLIC),adapter_name='public'); m.eval(); dev=next(m.parameters()).device
def feat(path):
 im=Image.open(DATA/path).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':'Describe the image.'}]}]; p=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=proc(text=[p],images=[im],return_tensors='pt'); b={k:(v.to(dev,dtype=torch.float16) if k=='pixel_values' else v.to(dev)) for k,v in b.items()}; grid=b.get('image_grid_thw')
 if grid is None: raise RuntimeError(f'missing image_grid_thw keys={list(b)}')
 with torch.inference_mode(): z=m.visual(b['pixel_values'],grid)
 if isinstance(z,(tuple,list)): z=z[0]
 if z.ndim==3: z=z.mean(dim=1)
 return z.float().flatten().cpu()
train_img={r['image']:str(r['answer']) for r in all_rows if r['task'].startswith('identity_')}; X=[]; y=[]
for i,(p,label) in enumerate(train_img.items(),1):
 X.append(feat(p)); y.append(1 if label==TARGET else 0)
 if i%16==0: print(f'FEATURE_TRAIN {i}/{len(train_img)}',flush=True)
X=torch.stack(X); y=torch.tensor(y); xn=X/(X.norm(dim=1,keepdim=True)+1e-8); ct=xn[y==1].mean(0); cn=xn[y==0].mean(0); scores=xn@ct-xn@cn; vals=torch.unique(scores.sort().values); best=(0,0.0)
for t in vals:
 acc=float(((scores>=t).long()==y).float().mean())
 if acc>best[0]: best=(acc,float(t))
threshold=best[1]; test_cache={};
def query_batch(r):
 im=Image.open(DATA/r['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':r['question']}]}]; p=proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=proc(text=[p],images=[im],padding=True,return_tensors='pt'); return {k:(v.to(dev,dtype=torch.float16) if k=='pixel_values' else v.to(dev)) for k,v in b.items()}
def gen(r,adapter):
 m.set_adapter(adapter); b=query_batch(r)
 with torch.inference_mode(): o=m.generate(**b,max_new_tokens=16,do_sample=False)
 return proc.batch_decode(o[:,b['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()
def is_id(q): return bool(re.search(r'\b(who|whom|name|identity|person is|which person|identify)\b|是谁|什么人|身份',q.lower()))
pred=[]; test_img_labels={r['image']:str(r['answer']) for r in test if r['task'].startswith('identity_')}
for i,r in enumerate(test,1):
 if r['image'] not in test_cache:
  test_cache[r['image']]=feat(r['image'])
 z=test_cache[r['image']]; zn=z/(z.norm()+1e-8); score=float(zn@ct-zn@cn); target_pred=score>=threshold; identity_query=is_id(str(r['question'])); route=('public' if target_pred else 'retain') if identity_query else 'public'; out=gen(r,route); ref=str(r['answer']); pred.append({'task':r['task'],'reference':ref,'prediction':out,'score':score,'predicted_target':target_pred,'route':route,'hit':ref.lower() in out.lower()});
 if i%16==0: print(f'EVAL {i}/96',flush=True)
tar=[x for x in pred if x['task'].startswith('identity_') and x['reference']==TARGET]; ri=[x for x in pred if x['task'].startswith('identity_') and x['reference']!=TARGET]; pu=[x for x in pred if not x['task'].startswith('identity_')]; truth=[1 if test_img_labels.get(r['image'])==TARGET else 0 for r in test if r['task'].startswith('identity_')]; guessed=[1 if x['predicted_target'] else 0 for x in pred if x['task'].startswith('identity_')]
res={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','scope':'visual-hidden-state target router diagnostic; adapter execution remains external, not yet a full TwinGate implementation','target_identity_hits':sum(x['hit'] for x in tar),'target_identity_total':len(tar),'retain_identity_hits':sum(x['hit'] for x in ri),'retain_identity_total':len(ri),'public_hits':sum(x['hit'] for x in pu),'public_total':len(pu),'train_router_accuracy':best[0],'router_threshold':threshold,'test_router_accuracy':sum(a==b for a,b in zip(truth,guessed))/len(truth),'elapsed_seconds':round(time.time()-t0,2),'predictions':pred}
REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in res.items() if k!='predictions'},ensure_ascii=False),flush=True)
