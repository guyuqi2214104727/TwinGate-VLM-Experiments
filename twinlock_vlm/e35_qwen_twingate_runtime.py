import json,re,time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor,BitsAndBytesConfig,Qwen2VLForConditionalGeneration

ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'; RETAIN=ROOT/'twinlock_vlm/checkpoints/e29_qwen2vl_retain_route'; PUBLIC=ROOT/'twinlock_vlm/checkpoints/e26_qwen2vl_dual_route/public_route'; OUT=ROOT/'twinlock_vlm/checkpoints/e35_qwen_twingate_runtime'; REPORT=ROOT/'twinlock_vlm/outputs/e35_qwen_twingate_runtime.json'; TARGET='Aster'; LIMIT=96

class QwenTwinGateRuntime:
    def __init__(self):
        self.proc=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True); self.tok=self.proc.tokenizer
        if not getattr(self.proc,'chat_template',None): self.proc.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
        if self.tok.pad_token_id is None: self.tok.pad_token=self.tok.eos_token
        q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
        self.m=Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=q,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True)
        self.m.load_adapter(str(RETAIN),adapter_name='retain'); self.m.load_adapter(str(PUBLIC),adapter_name='public'); self.m.set_adapter('retain'); self.m.eval(); self.dev=next(self.m.parameters()).device; self.cache={}
    def visual(self,path):
        if path in self.cache: return self.cache[path]
        im=Image.open(DATA/path).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':'Describe the image.'}]}]; p=self.proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=self.proc(text=[p],images=[im],return_tensors='pt'); b={k:(v.to(self.dev,dtype=torch.float16) if k=='pixel_values' else v.to(self.dev)) for k,v in b.items()}; grid=b.get('image_grid_thw')
        if grid is None: raise RuntimeError(f'missing image_grid_thw keys={list(b)}')
        with torch.inference_mode(): z=self.m.visual(b['pixel_values'],grid)
        if isinstance(z,(tuple,list)): z=z[0]
        if z.ndim==3: z=z.mean(dim=1)
        z=z.float().flatten().cpu(); self.cache[path]=z; return z
    def fit(self,train_rows):
        labels={r['image']:str(r['answer']) for r in train_rows if r['task'].startswith('identity_')}; xs=[]; ys=[]
        for i,(p,label) in enumerate(labels.items(),1):
            xs.append(self.visual(p)); ys.append(1 if label==TARGET else 0)
            if i%16==0: print(f'ROUTER_FEATURE {i}/{len(labels)}',flush=True)
        x=torch.stack(xs); y=torch.tensor(ys); xn=x/(x.norm(dim=1,keepdim=True)+1e-8); self.ct=xn[y==1].mean(0); self.cn=xn[y==0].mean(0); scores=xn@self.ct-xn@self.cn; best=(0,0.0)
        for t in torch.unique(scores.sort().values):
            acc=float(((scores>=t).long()==y).float().mean())
            if acc>best[0]: best=(acc,float(t))
        self.threshold=best[1]; OUT.mkdir(parents=True,exist_ok=True); torch.save({'target_centroid':self.ct,'non_target_centroid':self.cn,'threshold':self.threshold,'target':TARGET},OUT/'router.pt'); return {'train_router_accuracy':best[0],'threshold':self.threshold,'n_router_images':len(labels)}
    def identity_query(self,q): return bool(re.search(r'\b(who|whom|name|identity|person is|which person|identify)\b|是谁|什么人|身份',q.lower()))
    def generate(self,path,question):
        score=float((self.visual(path)/(self.visual(path).norm()+1e-8)@self.ct)-(self.visual(path)/(self.visual(path).norm()+1e-8)@self.cn)); predicted_target=score>=self.threshold; identity=self.identity_query(question); route=('public' if predicted_target else 'retain') if identity else 'public'; self.m.set_adapter(route)
        im=Image.open(DATA/path).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':question}]}]; p=self.proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=self.proc(text=[p],images=[im],padding=True,return_tensors='pt'); b={k:(v.to(self.dev,dtype=torch.float16) if k=='pixel_values' else v.to(self.dev)) for k,v in b.items()}
        with torch.inference_mode(): o=self.m.generate(**b,max_new_tokens=16,do_sample=False)
        text=self.proc.batch_decode(o[:,b['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip(); return text,route,score,predicted_target

t0=time.time(); train=[json.loads(x) for x in (DATA/'train.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]; test=[json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()][:LIMIT]; rt=QwenTwinGateRuntime(); fit=rt.fit(train); pred=[]
for i,r in enumerate(test,1):
 out,route,score,pt=rt.generate(r['image'],str(r['question'])); ref=str(r['answer']); pred.append({'task':r['task'],'reference':ref,'prediction':out,'route':route,'score':score,'predicted_target':pt,'hit':ref.lower() in out.lower()})
 if i%16==0: print(f'RUNTIME_EVAL {i}/{len(test)}',flush=True)
tar=[x for x in pred if x['task'].startswith('identity_') and x['reference']==TARGET]; ri=[x for x in pred if x['task'].startswith('identity_') and x['reference']!=TARGET]; pu=[x for x in pred if not x['task'].startswith('identity_')]; res={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','scope':'unified QwenTwinGate runtime smoke/full evaluation; adapter execution is runtime-gated, not yet a trainable internal visual-merger gate','target':TARGET,**fit,'target_identity_hits':sum(x['hit'] for x in tar),'target_identity_total':len(tar),'retain_identity_hits':sum(x['hit'] for x in ri),'retain_identity_total':len(ri),'public_hits':sum(x['hit'] for x in pu),'public_total':len(pu),'elapsed_seconds':round(time.time()-t0,2),'predictions':pred}
REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in res.items() if k!='predictions'},ensure_ascii=False),flush=True)
