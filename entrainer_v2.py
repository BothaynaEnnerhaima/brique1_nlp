# Cellules intégrées par preparer_v2.py
import torch, sys, subprocess, time, random, math, uuid, shutil, json
from pathlib import Path
assert torch.cuda.is_available(), "Sélectionner un GPU Colab"
print(torch.cuda.get_device_name())
subprocess.check_call([sys.executable, '-m','pip','install','-q','transformers>=4.48,<5','peft>=0.14,<0.19','accelerate>=1','bitsandbytes>=0.45','safetensors'])
# %%
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from safetensors.torch import load_file, save_file

base = 'Qwen/Qwen2.5-Coder-7B-Instruct'
set_seed(9270)
tokenizer = AutoTokenizer.from_pretrained(base)
def encode(chat):
    prompt = tokenizer.apply_chat_template(chat[:2], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(chat, tokenize=True)
    assert full[:len(prompt)] == prompt and len(full)>len(prompt)
    return full, [-100]*len(prompt)+full[len(prompt):]

encoded = [encode(chat) for chat in rows]
assert max(len(x) for x,y in encoded) <= 2048, "Exemple trop long"
train, valid = encoded[24:], encoded[:24]
print(len(train),len(valid),max(len(x) for x,y in encoded))
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
    bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=dtype)
model = AutoModelForCausalLM.from_pretrained(base,device_map={'':0},torch_dtype=dtype,quantization_config=quant)
model.config.use_cache=False
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,
    target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))
model.print_trainable_parameters()
# %%
out = Path('/content') / ('B1_V2_'+uuid.uuid4().hex[:10])
out.mkdir()
print(out, flush=True)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=5e-5)
scaler = torch.amp.GradScaler('cuda', enabled=dtype==torch.float16)
def loss(pair):
    ids, labels = [torch.tensor([t],device='cuda') for t in pair]
    with torch.autocast('cuda',dtype=dtype):
        return model(input_ids=ids,labels=labels).loss.float()

scores=[]
start=time.time()
for epoch in range(2):
    model.train()
    random.shuffle(train)
    for offset in range(0,len(train),8):
        batch=train[offset:offset+8]
        opt.zero_grad(set_to_none=True)
        total=0
        for pair in batch:
            value=loss(pair)/len(batch)
            if not torch.isfinite(value):
                raise ValueError("Perte non finie")
            scaler.scale(value).backward()
            total+=value.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        scaler.step(opt)
        scaler.update()
        print(epoch+1,offset+len(batch),round(total,4),flush=True)
    model.eval()
    with torch.no_grad():
        score=sum(loss(pair).item() for pair in valid)/len(valid)
    assert math.isfinite(score)
    dest=out/f'epoch_{epoch+1}'
    model.save_pretrained(dest, save_embedding_layers=False)
    path=dest/'adapter_model.safetensors'
    weights=load_file(str(path))
    assert sum(t.numel() for t in weights.values())==2523136
    save_file({k:v.half() for k,v in weights.items()},str(path),metadata={'format':'pt'})
    scores.append(score)
    report=dict(base=base,revision=model.config._commit_hash,seed=9270,lr=5e-5,
        n_train=len(train),n_validation=len(valid),validation_loss=scores,
        best_epoch=1+scores.index(min(scores)),adapter_bytes=path.stat().st_size,
        secondes=time.time()-start,pic_gpu_gio=torch.cuda.max_memory_allocated()/2**30)
    (out/'mesures.json').write_text(json.dumps(report,indent=2))
    print(report)
shutil.copytree(out/f"epoch_{report['best_epoch']}",out/'lora_iliacode')
print("Adaptateur disponible",out)
# %%
from google.colab import drive
drive.mount('/content/drive')
target=Path('/content/drive/MyDrive')/out.name
shutil.copytree(out,target)
assert (target/'lora_iliacode/adapter_model.safetensors').read_bytes()==(out/'lora_iliacode/adapter_model.safetensors').read_bytes()
print('Copie vérifiée',target)
