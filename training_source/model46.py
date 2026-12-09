"""Start at original new50h_epoch3 function, not the FLEURS/OpenSLR-adapted weights."""
import gzip,json,gc
from pathlib import Path
import torch
from torch import nn
from common46 import sha,digest,seed
from model_parent51 import choose_parameters,restore,cpu_weights,update
from model_parent51 import create_engine as native_engine88

def create_engine(C,P,condition):
    parentfile=Path(C['run'])/'parent_protocol51.json.gz'
    assert sha(parentfile)==C['parent_protocol_sha256'],'Original100h reconstruction protocol changed'
    with gzip.open(parentfile,'rt',encoding='utf-8') as f:parent=json.load(f)
    engine,model,params,groups,precision,info,_=native_engine88(C,parent,condition)
    start=Path(C['starting_checkpoint88']);assert sha(start)==C['starting_checkpoint_sha88']
    ck=torch.load(start,map_location='cpu',weights_only=False)
    assert ck['identity']==C['starting_identity88'] and ck['epoch']==3 and ck['updates']==C['parent_updates88']
    # Strict native parameter names/shapes preserve the original vocabulary mapping.
    restore(model,params,ck['trained']);del ck,parent
    info.update(start_model88='new50h_epoch3',starting_sha88=C['starting_checkpoint_sha88'],optimizer='fresh AdamW; moments restored on experiment resume',scope88='unchanged B_shared4')
    if C.get('reference_mode88',False):
        # Exact starting model: no newly initialized training characters in this reference.
        return engine,model,params,groups,precision,info,C['starting_identity88']
    vocab=dict(model.vocab_char_map);added=sorted(set(P['training_characters'])-set(vocab))
    if added:
        previous=model.transformer.text_embed.text_embed
        for ch in added:vocab[ch]=len(vocab)
        seed(C['seed']);expanded=nn.Embedding(len(vocab)+1,previous.embedding_dim,device=previous.weight.device,dtype=previous.weight.dtype)
        with torch.no_grad():
            expanded.weight.copy_(previous.weight.mean(0,keepdim=True).expand_as(expanded.weight));expanded.weight.add_(torch.randn_like(expanded.weight)*.01)
            expanded.weight[:previous.num_embeddings].copy_(previous.weight)
        frozen=info['old_embedding_rows'];expanded.weight.register_hook(lambda grad:torch.cat([torch.zeros_like(grad[:frozen]),grad[frozen:]],0))
        model.transformer.text_embed.text_embed=expanded;model.vocab_char_map=vocab
    params,groups,scope=choose_parameters(model,condition,C);info.update(scope)
    assert set(P['training_characters'])<=set(model.vocab_char_map)
    model.transformer.clear_cache()
    identity=digest(dict(starting_checkpoint=C['starting_checkpoint_sha88'],data=P['identity'],sources=C['source_hashes'],science=C['science'],vocab=model.vocab_char_map,condition=condition))
    info.update(added_characters88=added,vocab88=model.vocab_char_map)
    gc.collect();return engine,model,params,groups,precision,info,identity
