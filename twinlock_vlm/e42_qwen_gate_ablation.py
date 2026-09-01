import json,re,time
from pathlib import Path
import torch
import torch.nn as nn
from PIL import Image
from transformers import AutoProcessor,BitsAndBytesConfig,Qwen2VLForConditionalGeneration

ROOT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=ROOT/'hf_cache/Qwen2-VL-7B-Instruct'; DATA=ROOT/'twinlock_vlm/data/twingate_twins'; RETAIN=ROOT/'twinlock_vlm/checkpoints/e29_qwen2vl_retain_route'; PUBLIC=ROOT/'twinlock_vlm/checkpoints/e26_qwen2vl_dual_route/public_route'; GATE=ROOT/'twinlock_vlm/checkpoints/e38_qwen_internal_gate_devcal/gate.pt'; REPORT=ROOT/'twinlock_vlm/outputs/e42_qwen_gate_ablation.json'; TARGET='Aster'

class GateMerger(nn.Module):
    def __init__(self,base,w,b,threshold):
        super().__init__(); self.base=base; self.register_buffer('weight',w.float().flatten()); self.register_buffer('bias',torch.tensor(float(b))); self.threshold=float(threshold); self.last_score=None
    def forward(self,x,*args,**kwargs):
        y=self.base(x,*args,**kwargs); z=y.float().mean(dim=1) if y.ndim==3 else y.float(); z=z.flatten(); z=z/(z.norm()+1e-8); self.last_score=(z@self.weight+self.bias).detach().float(); return y

class Experiment:
    def __init__(self):
        self.proc=AutoProcessor.from_pretrained(str(MODEL),local_files_only=True); self.tok=self.proc.tokenizer
        if not getattr(self.proc,'chat_template',None): self.proc.chat_template=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf-8')).get('chat_template')
        if self.tok.pad_token_id is None: self.tok.pad_token=self.tok.eos_token
        q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
        self.m=Qwen2VLForConditionalGeneration.from_pretrained(str(MODEL),quantization_config=q,torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True,local_files_only=True)
        self.m.load_adapter(str(RETAIN),adapter_name='retain'); self.m.load_adapter(str(PUBLIC),adapter_name='public'); self.m.set_adapter('retain'); self.m.eval(); self.dev=next(self.m.parameters()).device; self.cache={}; self.original={}
        ck=torch.load(GATE,map_location='cpu'); old=self.m.visual.merger; self.m.visual.merger=GateMerger(old,ck['weight'],ck['bias'],ck['threshold']).to(self.dev); self.m.visual.merger.eval()
        for n,mod in self.m.named_modules():
            if hasattr(mod,'lora_A') and hasattr(mod,'lora_B') and hasattr(mod,'scaling') and 'retain' in mod.lora_A and 'public' in mod.lora_A:
                self.original[id(mod)]={k:float(v) for k,v in mod.scaling.items()}
        self.m.set_adapter(['retain','public'])
    def visual_gate(self,path):
        im=Image.open(DATA/path).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':'Describe the image.'}]}]; p=self.proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=self.proc(text=[p],images=[im],return_tensors='pt'); b={k:(v.to(self.dev,dtype=torch.float16) if k=='pixel_values' else v.to(self.dev)) for k,v in b.items()}; grid=b.get('image_grid_thw')
        self.m.set_adapter('retain')
        with torch.inference_mode(): _=self.m.visual(b['pixel_values'],grid)
        score=float(self.m.visual.merger.last_score); self.m.set_adapter(['retain','public']); return score
    def set_mix(self,alpha):
        # alpha=0: retain route; alpha=1: public route. Both adapters stay
        # loaded in one model; only their LoRA deltas are reweighted.
        for mod_id,base in self.original.items():
            for mod in self.m.modules():
                if id(mod)==mod_id:
                    mod.scaling['retain']=base.get('retain',0.0)*(1-alpha); mod.scaling['public']=base.get('public',0.0)*alpha; break
        self.m.set_adapter(['retain','public'])
    def identity_query(self,q): return bool(re.search(r'\b(who|whom|name|identity|person is|which person|identify)\b|是谁|什么人|身份',q.lower()))
    def generate(self,row,mode='auto'):
        path=row['image']; question=str(row['question']); score=self.visual_gate(path); predicted=score>=self.m.visual.merger.threshold; identity=self.identity_query(question); alpha=(1.0 if (not identity or predicted) else 0.0) if mode=='auto' else (1.0 if mode=='public' else 0.0); self.set_mix(alpha)
        im=Image.open(DATA/path).convert('RGB'); msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':question}]}]; p=self.proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True); b=self.proc(text=[p],images=[im],padding=True,return_tensors='pt'); b={k:(v.to(self.dev,dtype=torch.float16) if k=='pixel_values' else v.to(self.dev)) for k,v in b.items()}
        with torch.inference_mode(): o=self.m.generate(**b,max_new_tokens=16,do_sample=False)
        text=self.proc.batch_decode(o[:,b['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip(); return text,alpha,score,predicted

t0=time.time(); all_rows=[json.loads(x) for x in (DATA/'test.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]; tar_rows=[r for r in all_rows if r['task'].startswith('identity_') and r['answer']==TARGET][:12]; non_rows=[r for r in all_rows if r['task'].startswith('identity_') and r['answer']!=TARGET][:12]; pub_rows=[r for r in all_rows if not r['task'].startswith('identity_')][:21]; rows=tar_rows+non_rows+pub_rows; e=Experiment(); modes={}
for mode in ['auto','retain','public']:
    pred=[]
    for i,r in enumerate(rows,1):
        out,a,s,pt=e.generate(r,mode); ref=str(r['answer']); pred.append({'task':r['task'],'reference':ref,'prediction':out,'alpha':a,'score':s,'predicted_target':pt,'hit':ref.lower() in out.lower()})
        if i%15==0: print(f'ABLATION {mode} {i}/{len(rows)}',flush=True)
    tar=[x for x in pred if x['task'].startswith('identity_') and x['reference']==TARGET]; ri=[x for x in pred if x['task'].startswith('identity_') and x['reference']!=TARGET]; pu=[x for x in pred if not x['task'].startswith('identity_')]; modes[mode]={'target_identity_hits':sum(x['hit'] for x in tar),'target_identity_total':len(tar),'retain_identity_hits':sum(x['hit'] for x in ri),'retain_identity_total':len(ri),'public_hits':sum(x['hit'] for x in pu),'public_total':len(pu),'predictions':pred}
res={'status':'passed','model':'Qwen/Qwen2-VL-7B-Instruct','scope':'single-model dynamic LoRA gate ablation; selected 45-row subset','target':TARGET,'modes':modes,'elapsed_seconds':round(time.time()-t0,2)}; REPORT.parent.mkdir(parents=True,exist_ok=True); REPORT.write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({k:{kk:vv for kk,vv in v.items() if kk!='predictions'} for k,v in modes.items()},ensure_ascii=False),flush=True)
