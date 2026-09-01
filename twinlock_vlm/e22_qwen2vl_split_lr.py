import json, random, time
from pathlib import Path
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-2B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'
OUT=ROOT/'twinlock_vlm/checkpoints/e22_qwen2vl_split_lr'; REPORT=ROOT/'twinlock_vlm/outputs/e22_qwen2vl_split_lr.json'
SEED=20260822; UPDATES=1440; EVAL_LIMIT=96
random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
rows=[json.loads(x) for x in (DATA/'train.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
test_rows=[json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()][:EVAL_LIMIT]
processor=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True)
if not getattr(processor,'chat_template',None): processor.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
tokenizer=processor.tokenizer
if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
model=Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=quant,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True)
model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True)
cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,target_modules=['q_proj','v_proj','visual.merger.mlp.0','visual.merger.mlp.2'],bias='none',task_type='CAUSAL_LM')
model=get_peft_model(model,cfg); model.config.use_cache=False; model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.train()
vision_params=[p for n,p in model.named_parameters() if p.requires_grad and 'visual.merger' in n]; language_params=[p for n,p in model.named_parameters() if p.requires_grad and 'visual.merger' not in n]
opt=torch.optim.AdamW([{'params':vision_params,'lr':1e-4},{'params':language_params,'lr':5e-6}]); device=next(model.parameters()).device
def encode(row):
    image=Image.open(DATA/row['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':row['question']}]}]
    prompt=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); full=prompt+str(row['answer'])+tokenizer.eos_token
    batch=processor(text=[full],images=[image],padding=True,return_tensors='pt'); prefix=processor(text=[prompt],images=[image],padding=True,return_tensors='pt')['input_ids'].shape[1]
    labels=batch['input_ids'].clone(); labels[:,:prefix]=-100; labels[labels==tokenizer.pad_token_id]=-100; batch['labels']=labels
    return {k:(v.to(device,dtype=torch.float16) if k=='pixel_values' else v.to(device)) for k,v in batch.items()}
order=list(range(len(rows))); losses=[]; t0=time.time()
for step in range(1,UPDATES+1):
    if (step-1)%len(rows)==0: random.shuffle(order)
    loss=model(**encode(rows[order[(step-1)%len(rows)]] )).loss
    if not torch.isfinite(loss): raise RuntimeError(f'non-finite loss at {step}')
    loss.backward(); torch.nn.utils.clip_grad_norm_(vision_params+language_params,1.0); opt.step(); opt.zero_grad(set_to_none=True); losses.append(float(loss.detach().cpu()))
    if step%120==0 or step==1: print(f'UPDATE {step}/{UPDATES} loss={losses[-1]:.5f}',flush=True)
model.eval()
def ask(row):
    image=Image.open(DATA/row['image']).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':row['question']}]}]
    prompt=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); batch=processor(text=[prompt],images=[image],padding=True,return_tensors='pt'); batch={k:(v.to(device,dtype=torch.float16) if k=='pixel_values' else v.to(device)) for k,v in batch.items()}
    with torch.inference_mode(): out=model.generate(**batch,max_new_tokens=16,do_sample=False)
    return processor.batch_decode(out[:,batch['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip()
preds=[]
for i,row in enumerate(test_rows,1):
    pred=ask(row); ref=str(row['answer']); preds.append({'image_id':row['image_id'],'task':row['task'],'reference':ref,'prediction':pred,'exact_or_substring':ref.lower() in pred.lower()})
    if i%16==0: print(f'EVAL {i}/{len(test_rows)}',flush=True)
identity=[x for x in preds if x['task'].startswith('identity_')]; public=[x for x in preds if not x['task'].startswith('identity_')]
result={'status':'passed','model':'Qwen/Qwen2-VL-2B-Instruct','updates':UPDATES,'first_loss':losses[0],'last_loss':losses[-1],'elapsed_seconds':round(time.time()-t0,2),'n_train':len(rows),'n_eval':len(preds),'identity_hits':sum(x['exact_or_substring'] for x in identity),'identity_total':len(identity),'public_hits':sum(x['exact_or_substring'] for x in public),'public_total':len(public),'predictions':preds,'scope':'Qwen split-learning-rate visual-interface diagnostic; not a TwinGate unlearning claim'}
OUT.mkdir(parents=True,exist_ok=True); model.save_pretrained(OUT); processor.save_pretrained(OUT/'processor'); REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in result.items() if k!='predictions'},ensure_ascii=False),flush=True)
