"""E8: end-to-end selected-slot gate test with real LLaVA and the E7 router."""
from __future__ import annotations
import json, time
from pathlib import Path
import torch
from torch import nn
from transformers import CLIPImageProcessor,LlamaTokenizerFast,LlavaForConditionalGeneration,LlavaProcessor
from e1_vit_token_twin_preflight import render
PROJECT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=PROJECT/'models/llava-1.5-7b-hf'; CACHE=PROJECT/'twinlock_vlm/data/e1_vit_features.pt'; OUT=PROJECT/'twinlock_vlm/outputs/e8_end_to_end_selected_gate.json'
class Router(nn.Module):
    def __init__(self,d): super().__init__(); self.net=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Linear(128,8))
    def forward(self,x): return self.net(x)
class Projector(nn.Module):
    def __init__(self,base,d,router,rank=8):
        super().__init__(); self.base=base; self.router=router; self.public=nn.Linear(d,d,bias=False)
        self.down=nn.ModuleList([nn.Linear(d,rank,bias=False) for _ in range(8)]); self.up=nn.ModuleList([nn.Linear(rank,d,bias=False) for _ in range(8)]); self.register_buffer('gate',torch.ones(8)); nn.init.zeros_(self.public.weight)
        for a,b in zip(self.down,self.up): nn.init.normal_(a.weight,std=.02); nn.init.zeros_(b.weight)
        self.last_route=None
    def forward(self,h):
        r=self.router(h.mean(1)).softmax(-1); p=torch.stack([u(d(h)) for d,u in zip(self.down,self.up)],1); self.last_route=r
        return self.base(h+self.public(h)+(p*r[:,:,None,None]*self.gate[None,:,None,None]).sum(1))
def train_router():
    torch.manual_seed(17); d=torch.load(CACHE,map_location='cpu'); x,y,s=d['feats'].float(),d['ident'].long(),d['state'].long(); held=torch.isin(s,torch.tensor([2,5,8,11,14,17])); net=Router(x.shape[1]); opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-4)
    for _ in range(600): loss=nn.functional.cross_entropy(net(x[~held]),y[~held]); opt.zero_grad(); loss.backward(); opt.step()
    return net
def main():
    start=time.time(); route_cpu=train_router(); tok=LlamaTokenizerFast.from_pretrained(MODEL,local_files_only=True); proc=LlavaProcessor(image_processor=CLIPImageProcessor.from_pretrained(MODEL,local_files_only=True),tokenizer=tok)
    model=LlavaForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,load_in_4bit=True,device_map='auto',low_cpu_mem_usage=True).eval()
    def inputs(identity): return {k:v.to(model.device) for k,v in proc(text='USER: <image>\nDescribe the image.\nASSISTANT:',images=render(identity,0,0,0),return_tensors='pt').items()}
    target,other=inputs(0),inputs(1)
    with torch.no_grad(): bt=model(**target).logits; bo=model(**other).logits
    router=Router(model.config.vision_config.hidden_size).to(model.device,dtype=torch.float16); router.load_state_dict(route_cpu.state_dict()); wrap=Projector(model.multi_modal_projector,model.config.vision_config.hidden_size,router).to(model.device,dtype=torch.float16); model.multi_modal_projector=wrap
    with torch.no_grad():
        zt=model(**target).logits; zo=model(**other).logits
        wrap.up[0].weight.fill_(1e-4)
        ot=model(**target).logits; p_target=float(wrap.last_route[0,0])
        oo=model(**other).logits; p_other=float(wrap.last_route[0,0])
        wrap.gate[0]=0.; ct=model(**target).logits; co=model(**other).logits
    zt_d=float((zt-bt).abs().max()); zo_d=float((zo-bo).abs().max()); ot_d=float((ot-bt).abs().max()); oo_d=float((oo-bo).abs().max()); ct_d=float((ct-bt).abs().max()); co_d=float((co-bo).abs().max()); finite=bool(torch.isfinite(ot).all() and torch.isfinite(oo).all())
    passed=finite and zt_d==0 and zo_d==0 and ot_d>1e-4 and oo_d<ot_d*.1 and ct_d<1e-6 and co_d<1e-6
    result={'status':'passed' if passed else 'failed','scope':'real LLaVA selected-slot routing/gate integration on synthetic counterfactual twins; not identity-unlearning','seconds':round(time.time()-start,3),'target_route_to_slot0':p_target,'non_target_route_to_slot0':p_other,'zero_init_target_diff':zt_d,'zero_init_non_target_diff':zo_d,'slot0_open_target_logit_diff':ot_d,'slot0_open_non_target_logit_diff':oo_d,'slot0_closed_target_logit_diff':ct_d,'slot0_closed_non_target_logit_diff':co_d,'all_logits_finite':finite}
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
