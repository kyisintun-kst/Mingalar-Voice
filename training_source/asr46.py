import os
os.environ['MPLBACKEND']='Agg';os.environ['TOKENIZERS_PARALLELISM']='false'
import sys,json,io,math,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
import torch
from rapidfuzz.distance import Levenshtein
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
from omnilingual_asr.models.wav2vec2_llama.config import Wav2Vec2LlamaBeamSearchConfig
from common46 import *
from data44 import AudioStore
C=json.loads(Path(sys.argv[1]).read_text());action=sys.argv[2];run=Path(C['run']);P=load_protocol(C)
pipe=ASRInferencePipeline(model_card='omniASR_LLM_1B_v2',device='cuda',dtype=torch.float32,
    beam_search_config=Wav2Vec2LlamaBeamSearchConfig(nbest=1,length_norm=False))
def transcribe(wav):
    y,sr=sf.read(wav,dtype='float32',always_2d=True);y=y.mean(1)
    if sr!=16000:
        g=math.gcd(sr,16000);y=resample_poly(y,16000//g,sr//g).astype('float32')
    pieces=[]
    for start in range(0,len(y),400000):
        part=y[start:start+400000]
        if len(part)<1600:part=np.pad(part,(0,1600-len(part)))
        raw=io.BytesIO();sf.write(raw,part,16000,format='WAV',subtype='FLOAT')
        pred=pipe.transcribe([raw.getvalue()],lang=['mya_Mymr'],batch_size=1)
        assert len(pred)==1 and isinstance(pred[0],str);pieces.append(pred[0])
    return ' '.join(pieces)
if action=='prompt':
    dest=run/'prompt46.json'
    if dest.exists():
        prior=json.loads(dest.read_text());assert prior['data_identity']==P['identity']
        archive=run/'prompt_reference_exact.wav'
        assert archive.is_file() and sha(archive)==prior['wav_sha256'],'Stored reference WAV missing/changed; keep checkpoints and restore the original prompt'
        print('READY '+json.dumps(dict(prompt='reused',sample_id=prior['sample_id'])),flush=True);sys.exit(0)
    store=AudioStore(protocol_for_store(C,P),C['decode_workers']);audit=[]
    try:
        for i in P['prompt_candidates']:
            r=P['records'][i];y,_=store.read(i);wav=Path(C['local'])/f'prompt_candidate_{i}.wav'
            sf.write(wav,y[:round(r['seconds']*24000)],24000,subtype='FLOAT')
            prediction=transcribe(wav);ref=canonical_text(r['text']);hyp=canonical_text(prediction);cer=100*Levenshtein.distance(ref,hyp)/len(ref)
            audit.append(dict(index=i,sample_id=r['sample_id'],text=r['text'],prediction=prediction,cer_pct=cer,wav_sha256=sha(wav),data_identity=P['identity']))
    finally:store.close()
    jsave(run/'prompt_candidates46.json',audit);best=min(audit,key=lambda r:(r['cer_pct'],r['sample_id']))
    assert best['cer_pct']<=C['prompt_max_cer'],f'No reference prompt passes automatic transcript-agreement screen; inspect prompt_candidates46.json. Lowest CER={best["cer_pct"]:.1f}%'
    archive=run/'prompt_reference_exact.wav';tmp=archive.with_name(archive.name+'.tmp')
    shutil.copyfile(Path(C['local'])/f"prompt_candidate_{best['index']}.wav",tmp)
    assert sha(tmp)==best['wav_sha256'];tmp.replace(archive)
    jsave(dest,best)
    print('READY '+json.dumps(dict(prompt='fixed_for_all_conditions',sample_id=best['sample_id'],note='Chosen by ASR agreement among five references; not a certification of pronunciation or transcript correctness. No baseline ASR CER table computed.')),flush=True);sys.exit(0)
assert action=='evaluate'
condition=sys.argv[3];tag=sys.argv[4]
is_update=tag.startswith('update')
if is_update:
    step=int(tag.removeprefix('update'));epoch=0;folder=run/condition/f'evaluation_update{step:06d}'
else:
    epoch=int(tag);folder=run/condition/f'evaluation_epoch{epoch:03d}'
rows=json.loads((folder/'results46.json').read_text());results=[]
assert len(rows)==C['train_eval_n']+C['validation_n'] and len({r['sample_id'] for r in rows})==len(rows)
for r in rows:
    item=dict(condition=condition,epoch=epoch,evaluation_tag=tag,updates=r['updates'],sample_id=r['sample_id'],split=r['split'],reference=r['reference'],prediction='',status=r['status'])
    if r['status']=='ok':
        assert sha(r['wav'])==r['wav_sha256']
        key=digest(dict(wav=r['wav_sha256'],model='omniASR_LLM_1B_v2',lang='mya_Mymr',beam=1,length_norm=False,chunk=400000))
        cache=folder/(__import__('hashlib').sha256(r['sample_id'].encode()).hexdigest()[:20]+'_asr.json')
        old=json.loads(cache.read_text()) if cache.exists() else {}
        if old.get('identity')==key and old.get('status')=='ok':item=old
        else:
            try:item.update(identity=key,status='ok',prediction=transcribe(r['wav']))
            except Exception as exc:item.update(identity=key,status='asr_failed',error=repr(exc))
            jsave(cache,item)
    ref=canonical_text(item['reference']);hyp=canonical_text(item['prediction'])
    item.update(errors=Levenshtein.distance(ref,hyp),characters=len(ref));results.append(item)
frame=pd.DataFrame(results);frame.to_csv(folder/'per_sample46.csv',index=False);summary=[]
for split,g in frame.groupby('split'):
    summary.append(dict(condition=condition,epoch=epoch,evaluation_tag=tag,updates=int(g.updates.iloc[0]),split=split,n=len(g),cer_pct=100*g.errors.sum()/g.characters.sum(),
        character_errors=int(g.errors.sum()),reference_characters=int(g.characters.sum()),failed=int(g.status.ne('ok').sum()),empty=int(g.prediction.eq('').sum()),
        ranking_eligible=bool(g.status.eq('ok').all()),scope='50-hour B adaptation diagnostic; unseen tar validation, not historical dev300'))
jsave(folder/'summary46.json',summary);print('EVALUATION '+json.dumps(summary,ensure_ascii=False),flush=True)
if any(r['status']!='ok' for r in results):raise RuntimeError('ASR diagnostic has failed rows; fix evaluation before more training. Checkpoint preserved.')
