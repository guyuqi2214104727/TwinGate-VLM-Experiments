import json, random, time
from pathlib import Path
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'
OUT=ROOT/'twinlock_vlm/checkpoints/e40_qwen_public_action_balance'; REPORT=ROOT/'twinlock_vlm/outputs/e40_qwen_public_action_balance.json'
SEED=20260823; UPDATES=960; EVAL_LIMIT=96
random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
all_rows=[json.loads(x) for x in (DATA/'train.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
test_rows=[json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()][:EVAL_LIMIT]
processor=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True)
if not getattr(processor,'chat_template',None): processor.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
tokenizer=processor.tokenizer
if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
targets=['q_proj','v_proj','visual.merger.mlp.0','visual.merger.mlp.2']

def make_model():
    m=Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=quant,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True)
    m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True)
    m=get_peft_model(m,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,target_modules=targets,bias='none',task_type='CAUSAL_LM'))
    m.config.use_cache=False; m.gradient_checkpointing_enable(); m.enable_input_require_grads(); m.train(); return m

def encode(row,m):
    image=Image.open(DATA/row['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':row['question']}]}]
    prompt=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); full=prompt+str(row['answer'])+tokenizer.eos_token
    batch=processor(text=[full],images=[image],padding=True,return_tensors='pt'); prefix=processor(text=[prompt],images=[image],padding=True,return_tensors='pt')['input_ids'].shape[1]
    labels=batch['input_ids'].clone(); labels[:,:prefix]=-100; labels[labels==tokenizer.pad_token_id]=-100; batch['labels']=labels
    dev=next(m.parameters()).device; return {k:(v.to(dev,dtype=torch.float16) if k=='pixel_values' else v.to(dev)) for k,v in batch.items()}

def train_route(name,rows):
    m=make_model(); vision=[p for n,p in m.named_parameters() if p.requires_grad and 'visual.merger' in n]; lang=[p for n,p in m.named_parameters() if p.requires_grad and 'visual.merger' not in n]
    opt=torch.optim.AdamW([{'params':vision,'lr':1e-4},{'params':lang,'lr':5e-6}]); order=list(range(len(rows))); losses=[]; t0=time.time()
    for step in range(1,UPDATES+1):
        if (step-1)%len(rows)==0: random.shuffle(order)
        loss=m(**encode(rows[order[(step-1)%len(rows)]],m)).loss
        if not torch.isfinite(loss): raise RuntimeError(f'non-finite {name} step {step}')
        loss.backward(); torch.nn.utils.clip_grad_norm_(vision+lang,1.0); opt.step(); opt.zero_grad(set_to_none=True); losses.append(float(loss.detach().cpu()))
        if step%120==0 or step==1: print(f'{name} UPDATE {step}/{UPDATES} loss={losses[-1]:.5f}',flush=True)
    path=OUT/name; path.mkdir(parents=True,exist_ok=True); m.save_pretrained(path); processor.save_pretrained(path/'processor'); result={'first_loss':losses[0],'last_loss':losses[-1],'elapsed_seconds':round(time.time()-t0,2),'n_train':len(rows),'path':str(path)}; del m; torch.cuda.empty_cache(); return result

def ask(m,row):
    image=Image.open(DATA/row['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':row['question']}]}]
    prompt=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); batch=processor(text=[prompt],images=[image],padding=True,return_tensors='pt'); dev=next(m.parameters()).device; batch={k:(v.to(dev,dtype=torch.float16) if k=='pixel_values' else v.to(dev)) for k,v in batch.items()}
    with torch.inference_mode(): out=m.generate(**batch,max_new_tokens=16,do_sample=False)
    return processor.batch_decode(out[:,batch['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()

public_rows=[r for r in all_rows if not r['task'].startswith('identity_')]
# Oversample the action supervision only; shirt/background remain at their
# original frequency so this is a targeted semantic repair, not a global
# increase in training budget.
public_rows=public_rows+[r for r in public_rows if r['task']=='public_action']*3
stats={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','scope':'targeted public-action semantic calibration; no identity-unlearning claim','routes':{}}
stats['routes']['public_train']=train_route('public_route',public_rows)
preds=[]
for name in ['public_route']:
    m=make_model(); m.load_adapter(str(OUT/name),adapter_name='default'); m.eval()
    for i,row in enumerate(test_rows,1):
        pred=ask(m,row); ref=str(row['answer']); preds.append({'route':name,'task':row['task'],'reference':ref,'prediction':pred,'hit':ref.lower() in pred.lower()})
        if i%32==0: print(f'EVAL {name} {i}/{len(test_rows)}',flush=True)
    del m; torch.cuda.empty_cache()
for name in ['public_route']:
    xs=[x for x in preds if x['route']==name]; ident=[x for x in xs if x['task'].startswith('identity_')]; pub=[x for x in xs if not x['task'].startswith('identity_')]
    stats['routes'][name].update({'identity_hits':sum(x['hit'] for x in ident),'identity_total':len(ident),'public_hits':sum(x['hit'] for x in pub),'public_total':len(pub)})
stats['predictions']=preds; REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in stats.items() if k!='predictions'},ensure_ascii=False),flush=True)
