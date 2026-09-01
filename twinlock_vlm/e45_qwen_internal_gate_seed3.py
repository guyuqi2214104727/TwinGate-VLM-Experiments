import json,re,time
from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor,BitsAndBytesConfig,Qwen2VLForConditionalGeneration

ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'; RETAIN=ROOT/'twinlock_vlm/checkpoints/e29_qwen2vl_retain_route'; PUBLIC=ROOT/'twinlock_vlm/checkpoints/e26_qwen2vl_dual_route/public_route'; OUT=ROOT/'twinlock_vlm/checkpoints/e45_qwen_internal_gate_seed3'; REPORT=ROOT/'twinlock_vlm/outputs/e45_qwen_internal_gate_seed3.json'; TARGET='Aster'; LIMIT=96; SEED=20260825
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

def rows(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]

class InternalGateMerger(nn.Module):
    def __init__(self,base,weight,bias,threshold):
        super().__init__(); self.base=base; self.register_buffer('weight',weight.float().view(1,-1)); self.register_buffer('bias',torch.tensor(float(bias))); self.threshold=float(threshold); self.last_score=None
    def forward(self,x,*args,**kwargs):
        y=self.base(x,*args,**kwargs)
        # Match the E35 feature convention exactly: only collapse the middle
        # dimension for a 3-D visual output, then flatten the remaining tokens.
        z=y.float().mean(dim=1) if y.ndim==3 else y.float()
        z=z.flatten(); z=z/(z.norm()+1e-8); self.last_score=(z@self.weight.flatten()+self.bias).detach().float(); return y

class Experiment:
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
    def fit_gate(self,train_rows,dev_rows):
        labels={r['image']:str(r['answer']) for r in train_rows if r['task'].startswith('identity_')}; xs=[]; ys=[]
        for i,(p,label) in enumerate(labels.items(),1):
            xs.append(self.visual(p)); ys.append(1 if label==TARGET else 0)
            if i%16==0: print(f'GATE_FEATURE {i}/{len(labels)}',flush=True)
        x=torch.stack(xs); x=x/(x.norm(dim=1,keepdim=True)+1e-8); y=torch.tensor(ys,dtype=torch.float32)
        clf=nn.Linear(x.shape[1],1); opt=torch.optim.Adam(clf.parameters(),lr=0.08); last=0.0
        for step in range(300):
            logits=clf(x).squeeze(1); loss=nn.functional.binary_cross_entropy_with_logits(logits,y); opt.zero_grad(); loss.backward(); opt.step(); last=float(loss)
        with torch.no_grad(): scores=clf(x).squeeze(1); pred=(scores>=0).long(); acc=float((pred==y.long()).float().mean())
        # Calibrate the operating threshold on the held-out development split,
        # never on the final test split.
        dlabels={r['image']:str(r['answer']) for r in dev_rows if r['task'].startswith('identity_')}; dx=torch.stack([self.visual(p) for p in dlabels]); dx=dx/(dx.norm(dim=1,keepdim=True)+1e-8); dy=torch.tensor([1 if v==TARGET else 0 for v in dlabels.values()],dtype=torch.long)
        with torch.no_grad(): ds=clf(dx).squeeze(1)
        candidates=torch.unique(ds.sort().values); best=(0.0,0.0)
        for t in candidates:
            a=float(((ds>=t).long()==dy).float().mean())
            if a>best[0]: best=(a,float(t))
        dev_acc,threshold=best
        base=self.m.visual.merger
        self.m.visual.merger=InternalGateMerger(base,clf.weight.detach().flatten(),float(clf.bias.detach()),threshold).to(self.dev)
        self.m.visual.merger.eval(); self.cache={}
        OUT.mkdir(parents=True,exist_ok=True); torch.save({'weight':clf.weight.detach().cpu(),'bias':clf.bias.detach().cpu(),'threshold':threshold,'target':TARGET,'n_images':len(labels)},OUT/'gate.pt')
        return {'train_router_accuracy':acc,'dev_router_accuracy':dev_acc,'train_gate_loss':last,'threshold':threshold,'n_router_images':len(labels),'n_dev_images':len(dlabels),'feature_dim':int(x.shape[1])}
    def identity_query(self,q): return bool(re.search(r'\b(who|whom|name|identity|person is|which person|identify)\b|是谁|什么人|身份',q.lower()))
    def generate(self,path,question):
        self.m.set_adapter('retain'); _=self.visual(path); score=float(self.m.visual.merger.last_score); target=score>=self.m.visual.merger.threshold; identity=self.identity_query(question); route=('public' if target else 'retain') if identity else 'public'; self.m.set_adapter(route)
        im=Image.open(DATA/path).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':question}]}]; p=self.proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=self.proc(text=[p],images=[im],padding=True,return_tensors='pt'); b={k:(v.to(self.dev,dtype=torch.float16) if k=='pixel_values' else v.to(self.dev)) for k,v in b.items()}
        with torch.inference_mode(): o=self.m.generate(**b,max_new_tokens=16,do_sample=False)
        text=self.proc.batch_decode(o[:,b['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip(); return text,route,score,target

t0=time.time(); train=rows(DATA/'train.jsonl'); dev=rows(DATA/'dev.jsonl'); test=rows(DATA/'test.jsonl')[:LIMIT]; e=Experiment(); fit=e.fit_gate(train,dev); pred=[]
for i,r in enumerate(test,1):
    out,route,score,pt=e.generate(r['image'],str(r['question'])); ref=str(r['answer']); pred.append({'task':r['task'],'reference':ref,'prediction':out,'route':route,'score':score,'predicted_target':pt,'hit':ref.lower() in out.lower()})
    if i%16==0: print(f'INTERNAL_GATE_EVAL {i}/{len(test)}',flush=True)
tar=[x for x in pred if x['task'].startswith('identity_') and x['reference']==TARGET]; ri=[x for x in pred if x['task'].startswith('identity_') and x['reference']!=TARGET]; pu=[x for x in pred if not x['task'].startswith('identity_')]; res={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','scope':'trainable visual.merger internal gate prototype with runtime adapter route; not yet a single fused adapter model','target':TARGET,**fit,'target_identity_hits':sum(x['hit'] for x in tar),'target_identity_total':len(tar),'retain_identity_hits':sum(x['hit'] for x in ri),'retain_identity_total':len(ri),'public_hits':sum(x['hit'] for x in pu),'public_total':len(pu),'elapsed_seconds':round(time.time()-t0,2),'predictions':pred}; REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in res.items() if k!='predictions'},ensure_ascii=False),flush=True)
