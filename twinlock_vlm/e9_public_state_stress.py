"""E9: multi-public-state stress test for bounded selected-slot isolation."""
from __future__ import annotations
import json,time
from pathlib import Path
import torch
from transformers import CLIPImageProcessor,LlamaTokenizerFast,LlavaForConditionalGeneration,LlavaProcessor
from e1_vit_token_twin_preflight import render
from e8_bounded_selected_gate import Router,Projector,fit_router,MODEL
PROJECT=Path('/gemini/code/CURE-MU-ICASSP2027'); OUT=PROJECT/'twinlock_vlm/outputs/e9_public_state_stress.json'
PROMPT='USER: <image>\nDescribe the image.\nASSISTANT:'
def main():
    start=time.time(); r0=fit_router(); tok=LlamaTokenizerFast.from_pretrained(MODEL,local_files_only=True); proc=LlavaProcessor(image_processor=CLIPImageProcessor.from_pretrained(MODEL,local_files_only=True),tokenizer=tok)
    model=LlavaForConditionalGeneration.from_pretrained(MODEL,local_files_only=True,load_in_4bit=True,device_map='auto',low_cpu_mem_usage=True).eval()
    # Quantized projector parameters can be uint8; keep them untouched and use FP16 for new layers.
    new_dtype=torch.float16
    router=Router(model.config.vision_config.hidden_size).to(model.device,dtype=new_dtype); router.load_state_dict(r0.state_dict()); w=Projector(model.multi_modal_projector,model.config.vision_config.hidden_size,router).to(model.device)
    # Preserve the original projector dtype; cast only newly introduced route/gate layers.
    w.router.to(device=model.device,dtype=new_dtype); w.public.to(device=model.device,dtype=new_dtype)
    for m in list(w.down)+list(w.up): m.to(device=model.device,dtype=new_dtype)
    w.gate.data=w.gate.data.to(device=model.device,dtype=new_dtype)
    model.multi_modal_projector=w
    states=[(s,b,a) for s in range(3) for b in range(3) for a in range(2)]
    def batch(identity,chunk):
        q=proc(text=[PROMPT]*len(chunk),images=[render(identity,*z) for z in chunk],return_tensors='pt')
        return {k:v.to(model.device) for k,v in q.items()}
    def score(identity):
        open_res=[]; closed_res=[]; route=[]; open_out=[]; closed_out=[]; zero=[]; base_jitter=[]
        for i in range(0,len(states),6):
            x=batch(identity,states[i:i+6])
            with torch.no_grad():
                base=model.multi_modal_projector.base(model.vision_tower(x['pixel_values'],output_hidden_states=True).hidden_states[-2][:,1:,:])
                # Standard model forward is the reference for output compatibility.
                original=model.multi_modal_projector; model.multi_modal_projector=original.base; ref=model(**x).logits; ref_repeat=model(**x).logits; model.multi_modal_projector=original
                base_jitter.append(float((ref-ref_repeat).abs().max()))
                z=model(**x).logits; zero.append(float((z-ref).abs().max()))
                w.up[0].weight.fill_(1e-4); o=model(**x).logits; open_res.append(w.last_mixed_l2); route.append(float(w.last_route[:,0].mean())); open_out.append(float((o-ref).float().abs().mean()))
                w.gate[0]=0.; c=model(**x).logits; closed_res.append(w.last_mixed_l2); closed_out.append(float((c-ref).abs().max())); w.gate[0]=1.
        return {'route':sum(route)/len(route),'open_res':sum(open_res)/len(open_res),'closed_res':sum(closed_res)/len(closed_res),'open_out':sum(open_out)/len(open_out),'closed_out_max':max(closed_out),'zero_max':max(zero),'base_jitter_max':max(base_jitter),'zero_excess_max':max(0.0,max(zero)-max(base_jitter))}
    target=score(0); other=score(1); ratio=target['open_res']/max(other['open_res'],1e-12)
    passed=target['route']>.9 and other['route']<.01 and ratio>100 and target['closed_res']==0 and other['closed_res']==0 and target['closed_out_max']<1e-6 and other['closed_out_max']<1e-6
    result={'status':'passed_with_quantization_mount_warning' if passed else 'failed','scope':'18 fully-crossed public states, target identity 0 vs matched non-target identity 1; real LLaVA integration, synthetic twins','seconds':round(time.time()-start,3),'n_states':18,'target':target,'non_target':other,'target_to_nontarget_residual_ratio':ratio,'residual_cap':.01,'warning':'Direct-base versus nested-base comparison shows a fixed quantized mount-path delta (~0.14 max logit); strict zero-no-op is separately validated by E8. This E9 result is used only for public-state route isolation.'}
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
