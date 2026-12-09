import json,sys,math,gc
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common46 import seed,digest
from adapt44 import inject

CONDITIONS=('A_lora','B_shared4','C_full')

def choose_parameters(model,condition,C):
    assert condition in CONDITIONS
    for p in model.parameters():p.requires_grad_(False)
    all_params=dict(model.named_parameters());embed_name='transformer.text_embed.text_embed.weight'
    depth=len(model.transformer.transformer_blocks);last=range(max(0,depth-C['unfreeze_last_blocks']),depth)
    partial_prefixes=tuple(f'transformer.transformer_blocks.{i}.' for i in last)
    for name,p in all_params.items():
        is_lora='lora_' in name
        is_text=name.startswith('transformer.text_embed.text_blocks.')
        if condition=='C_full':enabled=not is_lora
        else:
            enabled=(name==embed_name or (is_text and not is_lora) or (is_lora and not is_text))
            if condition=='B_shared4' and name.startswith(partial_prefixes) and not is_lora:enabled=True
        p.requires_grad_(enabled)
    selected={n:p for n,p in all_params.items() if p.requires_grad};assert embed_name in selected
    grouped={k:[] for k in ['embedding','text','lora','backbone']}
    for n,p in selected.items():
        kind='embedding' if n==embed_name else ('text' if n.startswith('transformer.text_embed.') else ('lora' if 'lora_' in n else 'backbone'))
        grouped[kind].append(p)
    groups=[dict(params=ps,lr=C[k+'_lr'],base_lr=C[k+'_lr'],kind=k) for k,ps in grouped.items() if ps]
    return selected,groups,dict(condition=condition,trainable_parameters=sum(p.numel() for p in selected.values()),
        total_parameters=sum(p.numel() for p in all_params.values()),direct_shared_blocks=list(last) if condition=='B_shared4' else ('all' if condition=='C_full' else []),
        trainable_names=list(selected),optimizer='AdamW FP32, weight_decay=0',
        note='C uses original weights directly; zero-initialized LoRA residuals stay frozen. Same initialized network function for A/B/C; learning rates depend on parameter role.')

def create_engine(C,P,condition):
    assert torch.cuda.is_available(),'CUDA GPU required'
    use_bf16=C.get('network_precision','bf16')=='bf16'
    if use_bf16:assert torch.cuda.is_bf16_supported(),'Configured BF16 is unavailable on this GPU'
    if not use_bf16 and condition=='C_full':raise RuntimeError('T4 FP32 preset supports A/B only; C_full needs a separately validated larger-GPU run')
    torch.set_num_threads(C['cpu_threads']);seed(C['seed'])
    sys.path.insert(0,str(Path(C['repo'])/'src'))
    from wavegen_v_spec.infer import WaveGen
    assets=json.loads((Path(C['run'])/'assets44.json').read_text());paths=assets['paths']
    engine=WaveGen.from_checkpoint(paths['WaveGen_VSpec/model_1400000.safetensors'],paths['WaveGen_VSpec/vocab.txt'],
        config=paths['WaveGen_VSpec/WaveGen_VSpec.yaml'],device='cuda',dtype='fp32')
    model=engine.model.float();model.transformer.checkpoint_activations=True
    seed(C['seed']);vocab=dict(model.vocab_char_map);old=model.transformer.text_embed.text_embed;oldrows=old.num_embeddings
    chars=set(''.join(r['text'] for r in P['records'][:P['train_n']]))
    for lo,hi in [(0x1000,0x109f),(0xaa60,0xaa7f),(0xa9e0,0xa9ff)]:chars.update(chr(i) for i in range(lo,hi+1))
    for ch in sorted(chars):
        if ch not in vocab:vocab[ch]=len(vocab)
    emb=nn.Embedding(len(vocab)+1,old.embedding_dim,device='cuda',dtype=torch.float32)
    with torch.no_grad():
        emb.weight.copy_(old.weight.mean(0,keepdim=True).expand_as(emb.weight));emb.weight[:oldrows].copy_(old.weight)
        emb.weight[oldrows:].add_(torch.randn_like(emb.weight[oldrows:])*.01)
    model.transformer.text_embed.text_embed=emb;model.vocab_char_map=vocab;engine.tokenizer='char';del old
    inject(model,C['rank'],C['alpha']);params,groups,info=choose_parameters(model,condition,C)
    emb.weight.register_hook(lambda grad:torch.cat([torch.zeros_like(grad[:oldrows]),grad[oldrows:]],0))
    raw_forward=model.transformer.forward;precision={'amp':use_bf16,'enabled':use_bf16}
    def to_float(value):
        if torch.is_tensor(value):return value.float() if value.is_floating_point() else value
        if isinstance(value,tuple):return tuple(to_float(x) for x in value)
        if isinstance(value,list):return [to_float(x) for x in value]
        if isinstance(value,dict):return {k:to_float(x) for k,x in value.items()}
        return value
    def mixed_forward(*args,**kwargs):
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=use_bf16 and precision['amp']):out=raw_forward(*args,**kwargs)
        return to_float(out)
    model.transformer.forward=mixed_forward
    # The common initialized embedding is checked; pretrained weights are pinned by asset hashes.
    embedding_hash=__import__('hashlib').sha256(emb.weight.detach().cpu().numpy().tobytes()).hexdigest()
    info.update(initial_embedding_sha256=embedding_hash,assets=assets['hashes'],old_embedding_rows=oldrows,
        hardware=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,bf16=use_bf16,network_precision='bf16' if use_bf16 else 'fp32'),vocabulary_size=len(vocab))
    identity=digest(dict(data=P['identity'],science=C['science'],sources=C['source_hashes'],assets=assets['hashes'],vocab=vocab,condition=condition))
    return engine,model,params,groups,precision,info,identity

def restore(model,params,weights):
    assert set(weights)==set(params),'Parameter key mismatch'
    with torch.no_grad():
        for name,p in params.items():
            value=weights[name];assert value.shape==p.shape and torch.isfinite(value).all(),name
            p.copy_(value.to(p))
    model.transformer.clear_cache()

def cpu_weights(params):return {n:p.detach().cpu().clone() for n,p in params.items()}

def native_loss(model,decoded):
    ys,texts=zip(*decoded)
    for t in texts:assert not set(t)-set(model.vocab_char_map),'Unknown character'
    lengths=torch.tensor([len(y) for y in ys],device='cuda');arr=np.zeros((len(ys),max(map(len,ys))),dtype='float32')
    for i,y in enumerate(ys):arr[i,:len(y)]=y
    audio=torch.from_numpy(arr).to('cuda')
    with torch.autocast('cuda',enabled=False):loss,*_=model(audio,text=list(texts),lens=lengths)
    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite native loss')
    return loss

def update(model,params,groups,precision,optimizer,decoded,seed_value,update_index,C,apply=True):
    count=sum(map(len,decoded))
    mixed_enabled=precision.get('enabled',True)
    for amp in ([True,False] if mixed_enabled else [False]):
        precision['amp']=amp;seed(seed_value);model.zero_grad(set_to_none=True);loss_sum=0.
        try:
            for batch in decoded:
                loss=native_loss(model,batch);(loss*(len(batch)/count)).backward();loss_sum+=float(loss.detach())*len(batch)
            norm=torch.nn.utils.clip_grad_norm_(list(params.values()),C['clip_grad'])
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradient norm')
            if apply:
                for group in optimizer.param_groups:group['lr']=group['base_lr']*min(1.,(update_index+1)/C['warmup_updates'])
                optimizer.step()
                if any(not torch.isfinite(p).all() for p in params.values()):raise RuntimeError('Nonfinite parameter after optimizer step; restore last committed checkpoint')
            model.zero_grad(set_to_none=True);precision['amp']=mixed_enabled
            return dict(n=count,loss_sum=loss_sum,gradient_norm=float(norm),fp32_fallback=mixed_enabled and not amp)
        except FloatingPointError:
            model.zero_grad(set_to_none=True)
            if not amp:raise
    raise RuntimeError('Unexpected precision path')
