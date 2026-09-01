"""Load the locally cached LLaVA checkpoint without tokenizer.json fast-tokenizer parsing."""
from pathlib import Path
import json, time
import torch
from PIL import Image, ImageDraw
from transformers import BitsAndBytesConfig, CLIPImageProcessor, LlamaTokenizer, LlavaForConditionalGeneration, LlavaProcessor

ROOT=Path('/gemini/code/CURE-MU-ICASSP2027')
MODEL=ROOT/'models/llava-1.5-7b-hf'
OUT=ROOT/'twinlock_vlm/outputs/e0_llava_slow_tokenizer_smoke.json'

def main():
    img=Image.new('RGB',(336,336),'white'); d=ImageDraw.Draw(img)
    d.rectangle((30,40,150,170),fill='red'); d.ellipse((190,40,310,170),fill='blue'); img_path=ROOT/'twinlock_vlm/data/e0_shapes.png'; img.save(img_path)
    tok=LlamaTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=False)
    image_processor=CLIPImageProcessor.from_pretrained(str(MODEL),local_files_only=True)
    processor=LlavaProcessor(image_processor=image_processor,tokenizer=tok)
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    t=time.time(); model=LlavaForConditionalGeneration.from_pretrained(str(MODEL),local_files_only=True,quantization_config=q,torch_dtype=torch.float16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    prompt='USER: <image>\\nWhat colors are the two shapes?\\nASSISTANT:'
    inputs=processor(text=prompt,images=img,return_tensors='pt'); inputs={k:(v.to('cuda:0') if torch.is_tensor(v) else v) for k,v in inputs.items()}
    with torch.inference_mode(): ids=model.generate(**inputs,max_new_tokens=32,do_sample=False,pad_token_id=tok.eos_token_id)
    decoded=processor.batch_decode(ids,skip_special_tokens=True)[0]
    result={'status':'passed','model':str(MODEL),'load_seconds':round(time.time()-t,3),'response':decoded,'gpu':torch.cuda.get_device_name(0),'peak_vram_gib':round(torch.cuda.max_memory_allocated()/1024**3,3)}
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
