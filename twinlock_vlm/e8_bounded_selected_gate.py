"""E8v2: bounded-private-residual selected-slot gate test on real LLaVA."""
from __future__ import annotations
import json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch import nn
from transformers import CLIPImageProcessor,LlamaTokenizerFast,LlavaForConditionalGeneration,LlavaProcessor
from e1_vit_token_twin_preflight import render
PROJECT=Path('/gemini/code/CURE-MU-ICASSP2027'); MODEL=PROJECT/'models/llava-1.5-7b-hf'; CACHE=PROJECT/'twinlock_vlm/data/e1_vit_features.pt'; OUT=PROJECT/'twinlock_vlm/outputs/e8_bounded_selected_gate.json'
class Router(nn.Module):
    def __init__(self,d): super().__init__(); self.net=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Linear(128,8))
    def forward(self,x): return self.net(x)
class Projector(nn.Module):
    def __init__(self,base,d,router,rank=8,cap=.01):
        super().__init__(); self.base=base; self.router=router; self.cap=cap; self.public=nn.Linear(d,d,bias=False)
        self.down=nn.ModuleList([nn.Linear(d,rank,bias=False) for _ in range(8)]); self.up=nn.ModuleList([nn.Linear(rank,d,bias=False) for _ in range(8)]); self.register_buffer('gate',torch.ones(8)); nn.init.zeros_(self.public.weight)
        for a,b in zip(self.down,self.up): nn.init.normal_(a.weight,std=.02); nn.init.zeros_(b.weight)
        self.last_route=None; self.last_mixed_l2=None
    def forward(self,h):
        r=self.router(h.mean(1)).softmax(-1); raw=torch.stack([u(d(h)) for d,u in zip(self.down,self.up)],1)
        # A bounded residual makes route probability control the maximum private influence.
        private=F.normalize(raw.float(),dim=-1,eps=1e-6).to(h.dtype)*self.cap
        mixed=(private*r[:,:,None,None]*self.gate[None,:,None,None]).sum(1); self.last_route=r; self.last_mixed_l2=float(mixed.float().norm(dim=-1).mean())
        return self.base(h+self.public(h)+mixed)
def fit_router():
    torch.manual_seed(17); d=torch.load(CACHE,map_location='cpu'); x,y,s=d['feats'].float(),d['ident'].long(),d['state'].long(); held=torch.isin(s,torch.tensor([2,5,8,11,14,17])); net=Router(x.shape[1]); opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-4)
    for _ in range(600): loss=nn.functional.cross_entropy(net(x[~held]),y[~held]); opt.zero_grad(); loss.backward(); opt.step()
    return net
def main():
    start=time.time(); r0=fit_router(); tok=LlamaTokenizerFast.from_pretrained(MODEL,local_files_only=True); proc=LlavaProcessor(image_processor=CLIPImageProcessor.from_pretrained(MODEL,local_files_only=True),tokenizer=tok)
    model=LlavaForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,load_in_4bit=True,device_map='auto',low_cpu_mem_usage=True).eval()
    def x(i): return {k:v.to(model.device) for k,v in proc(text='USER: <image>\nDescribe the image.\nASSISTANT:',images=render(i,0,0,0),return_tensors='pt').items()}
    t,o=x(0),x(1)
    with torch.no_grad(): bt=model(**t).logits; bo=model(**o).logits
    router=Router(model.config.vision_config.hidden_size).to(model.device,dtype=torch.float16); router.load_state_dict(r0.state_dict()); w=Projector(model.multi_modal_projector,model.config.vision_config.hidden_size,router).to(model.device,dtype=torch.float16); model.multi_modal_projector=w
    with torch.no_grad():
        zt=model(**t).logits; zo=model(**o).logits; w.up[0].weight.fill_(1e-4)
        ot=model(**t).logits; pt=float(w.last_route[0,0]); mt=w.last_mixed_l2
        oo=model(**o).logits; po=float(w.last_route[0,0]); mo=w.last_mixed_l2
        w.gate[0]=0.; ct=model(**t).logits; mc=w.last_mixed_l2; co=model(**o).logits
    zt_d=float((zt-bt).abs().max()); zo_d=float((zo-bo).abs().max()); ot_mean=float((ot-bt).float().abs().mean()); oo_mean=float((oo-bo).float().abs().mean()); ct_d=float((ct-bt).abs().max()); co_d=float((co-bo).abs().max())
    finite=bool(torch.isfinite(ot).all() and torch.isfinite(oo).all()); ratio=mt/max(mo,1e-12)
    passed=finite and zt_d==0 and zo_d==0 and mt>mo*100 and mc==0 and ct_d<1e-6 and co_d<1e-6
    result={'status':'passed' if passed else 'failed','scope':'bounded private residual selected-slot integration; synthetic twins, not identity-unlearning','seconds':round(time.time()-start,3),'residual_cap':.01,'target_route_to_slot0':pt,'non_target_route_to_slot0':po,'target_private_residual_l2':mt,'non_target_private_residual_l2':mo,'target_to_nontarget_residual_ratio':ratio,'closed_target_private_residual_l2':mc,'zero_init_target_logit_max_diff':zt_d,'zero_init_nontarget_logit_max_diff':zo_d,'open_target_logit_mean_abs_diff':ot_mean,'open_nontarget_logit_mean_abs_diff':oo_mean,'closed_target_logit_max_diff':ct_d,'closed_nontarget_logit_max_diff':co_d,'all_logits_finite':finite}
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
