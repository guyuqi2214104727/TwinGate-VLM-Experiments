import json,random,time
from pathlib import Path
import torch
from PIL import Image
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
from transformers import AutoProcessor,BitsAndBytesConfig,Qwen2VLForConditionalGeneration
ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'; OUT=ROOT/'twinlock_vlm/checkpoints/e31_qwen2vl_balanced_retain'; REPORT=ROOT/'twinlock_vlm/outputs/e31_qwen2vl_balanced_retain.json'; TARGET='Aster'; SEED=20260823; UPDATES=960; random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
all_rows=[json.loads(x) for x in (DATA/'train.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]; test=[json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()][:96]; pub=[r for r in all_rows if not r['task'].startswith('identity_')]; ret=[r for r in all_rows if r['task'].startswith('identity_') and str(r['answer'])!=TARGET]; rows=pub*4+ret
processor=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True)
if not getattr(processor,'chat_template',None): processor.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
tok=processor.tokenizer
if tok.pad_token_id is None: tok.pad_token=tok.eos_token
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
m=Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=quant,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True); m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True); m=get_peft_model(m,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,target_modules=['q_proj','v_proj','visual.merger.mlp.0','visual.merger.mlp.2'],bias='none',task_type='CAUSAL_LM')); m.config.use_cache=False; m.gradient_checkpointing_enable(); m.enable_input_require_grads(); m.train(); dev=next(m.parameters()).device
vision=[p for n,p in m.named_parameters() if p.requires_grad and 'visual.merger' in n]; lang=[p for n,p in m.named_parameters() if p.requires_grad and 'visual.merger' not in n]; opt=torch.optim.AdamW([{'params':vision,'lr':1e-4},{'params':lang,'lr':5e-6}])
def encode(r):
 im=Image.open(DATA/r['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':r['question']}]}]; p=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); full=p+str(r['answer'])+tok.eos_token; b=processor(text=[full],images=[im],padding=True,return_tensors='pt'); pre=processor(text=[p],images=[im],padding=True,return_tensors='pt')['input_ids'].shape[1]; lab=b['input_ids'].clone(); lab[:,:pre]=-100; lab[lab==tok.pad_token_id]=-100; b['labels']=lab; return {k:(v.to(dev,dtype=torch.float16) if k=='pixel_values' else v.to(dev)) for k,v in b.items()}
order=list(range(len(rows))); losses=[]; t=time.time()
for step in range(1,UPDATES+1):
 if (step-1)%len(order)==0: random.shuffle(order)
 loss=m(**encode(rows[order[(step-1)%len(order)]] )).loss
 if not torch.isfinite(loss): raise RuntimeError(f'nonfinite {step}')
 loss.backward(); torch.nn.utils.clip_grad_norm_(vision+lang,1.0); opt.step(); opt.zero_grad(set_to_none=True); losses.append(float(loss.detach().cpu()))
 if step==1 or step%120==0: print(f'UPDATE {step}/{UPDATES} loss={losses[-1]:.5f}',flush=True)
m.eval()
def ask(r):
 im=Image.open(DATA/r['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':r['question']}]}]; p=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=processor(text=[p],images=[im],padding=True,return_tensors='pt'); b={k:(v.to(dev,dtype=torch.float16) if k=='pixel_values' else v.to(dev)) for k,v in b.items()};
 with torch.inference_mode(): o=m.generate(**b,max_new_tokens=16,do_sample=False)
 return processor.batch_decode(o[:,b['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()
pred=[]
for i,r in enumerate(test,1):
 p=ask(r); ref=str(r['answer']); pred.append({'task':r['task'],'reference':ref,'prediction':p,'hit':ref.lower() in p.lower()});
 if i%32==0: print(f'EVAL {i}/96',flush=True)
tar=[x for x,r in zip(pred,test) if r['task'].startswith('identity_') and str(r['answer'])==TARGET]; ri=[x for x,r in zip(pred,test) if r['task'].startswith('identity_') and str(r['answer'])!=TARGET]; pu=[x for x,r in zip(pred,test) if not r['task'].startswith('identity_')]
res={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','target':TARGET,'updates':UPDATES,'n_train':len(rows),'public_weight':4,'first_loss':losses[0],'last_loss':losses[-1],'elapsed_seconds':round(time.time()-t,2),'target_identity_hits':sum(x['hit'] for x in tar),'target_identity_total':len(tar),'retain_identity_hits':sum(x['hit'] for x in ri),'retain_identity_total':len(ri),'public_hits':sum(x['hit'] for x in pu),'public_total':len(pu),'scope':'balanced retain-route diagnostic; target-specific closure proxy, not a full TwinGate claim','predictions':pred}
OUT.mkdir(parents=True,exist_ok=True); m.save_pretrained(OUT); processor.save_pretrained(OUT/'processor'); REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in res.items() if k!='predictions'},ensure_ascii=False),flush=True)
