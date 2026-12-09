import sys,json,io,math,importlib.metadata
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
from omnilingual_asr.models.wav2vec2_llama.config import Wav2Vec2LlamaBeamSearchConfig
from core54 import *
A=json.loads(Path(sys.argv[1]).read_text());out=Path(A['out']);B=json.loads((out/'benchmark54.json').read_text())
entries=json.loads((out/'verified_models54.json').read_text())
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
environment=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,packages={n:importlib.metadata.version(n) for n in ['omnilingual-asr','fairseq2','soundfile','numpy']})
jsave(out/'asr_environment54.json',environment)
count=0;total=len(entries)*len(B['records']);all_scores=[];all_summary=[]
for e in entries:
    folder=out/e['label'];generation=json.loads((folder/'generation54.json').read_text());rows=[]
    for r in generation:
        item=dict(r,prediction='')
        if r['status']=='ok':
            assert sha(r['wav'])==r['wav_sha256']
            signature=digest(dict(wav=r['wav_sha256'],reference=r['reference'],benchmark=B['identity'],model='omniASR_LLM_1B_v2',
                lang='mya_Mymr',nbest=1,length_norm=False,chunk=400000,asr_source_sha256=sha(__file__),environment=environment))
            cache=folder/(r['sample_id']+'_asr54.json');old=json.loads(cache.read_text()) if cache.exists() else {}
            if old.get('asr_signature')==signature and old.get('status')=='ok':item=old
            else:
                try:item.update(status='ok',prediction=transcribe(r['wav']),asr_signature=signature)
                except Exception as exc:item.update(status='asr_failed',error=repr(exc),asr_signature=signature)
                jsave(cache,item)
        rows.append(item);count+=1
        print('PROGRESS54 '+json.dumps(dict(stage='asr',n=count,total=total)),flush=True)
    scores,summary=score_rows(rows,B['records'])
    for s in summary:s.update(model=e['label'],checkpoint_epoch=e['epoch'],benchmark_identity=B['identity'])
    jsave(folder/'scored54.json',scores);jsave(folder/'summary54.json',summary)
    all_scores.extend(scores);all_summary.extend(summary)
jsave(out/'all_per_sample54.json',all_scores);jsave(out/'all_summary54.json',all_summary)
print('DONE54 '+json.dumps(dict(models=len(entries),n=total,failed=sum(r['status']!='ok' for r in all_scores))),flush=True)
