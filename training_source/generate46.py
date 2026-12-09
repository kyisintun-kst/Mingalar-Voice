import os
os.environ['MPLBACKEND']='Agg';os.environ['TOKENIZERS_PARALLELISM']='false'
import sys,json,time,gc,shutil
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from common46 import *
from data44 import AudioStore
from model46 import create_engine,restore

C=json.loads(Path(sys.argv[1]).read_text());condition=sys.argv[2];tag=sys.argv[3];run=Path(C['run']);folder=run/condition
P=load_protocol(C);Q=protocol_for_store(C,P);pr=json.loads((run/'prompt46.json').read_text());assert pr['data_identity']==P['identity']
receipt=json.loads((folder/'latest46.json').read_text());is_update=tag.startswith('update')
if is_update:
    step=int(tag.removeprefix('update'));assert receipt['updates']==step,'Requested update is not the saved checkpoint';epoch=0
else:
    epoch=int(tag);assert receipt['epoch']==epoch and receipt['cursor']==0
assert sha(folder/receipt['file'])==receipt['sha256']
engine,model,params,_,precision,info,identity=create_engine(C,P,condition)
assert receipt['identity']==identity
saved=torch.load(folder/receipt['file'],map_location='cpu',weights_only=False);restore(model,params,saved['trained']);del saved;gc.collect()
model.eval();model.transformer.checkpoint_activations=False
store=AudioStore(Q,C['decode_workers']);index=pr['index'];prompt_record=P['records'][index];y,_=store.read(index)
archive=run/'prompt_reference_exact.wav';assert sha(archive)==pr['wav_sha256'],'Stored reference bytes changed'
actual,sr=sf.read(archive,dtype='float32',always_2d=True);expected=y[:round(prompt_record['seconds']*24000),None]
assert sr==24000 and actual.shape==expected.shape and np.array_equal(actual,expected),'Reference waveform samples genuinely changed'
prompt=Path(C['local'])/'prompt46.wav';shutil.copyfile(archive,prompt)
assert sha(prompt)==pr['wav_sha256'],'Copied reference bytes changed'
out=folder/(f'evaluation_update{step:06d}' if is_update else f'evaluation_epoch{epoch:03d}');out.mkdir(exist_ok=True);results=[]
try:
    for split,ids in [('train',P['train_eval']),('validation',P['dev_eval'])]:
        for i in ids:
            r=P['records'][i];sid=r['sample_id'];safe=__import__('hashlib').sha256(sid.encode()).hexdigest()[:20]
            dest=out/(safe+'.wav');report=out/(safe+'.json')
            signature=digest(dict(checkpoint=receipt['sha256'],sample_id=sid,reference=r['text'],prompt=pr,steps=C['generation_steps'],seed=C['seed']))
            old=json.loads(report.read_text()) if report.exists() else {}
            if old.get('signature')==signature and old.get('status')=='ok' and dest.exists() and sha(dest)==old.get('wav_sha256'):
                results.append(old);continue
            result=dict(signature=signature,condition=condition,epoch=epoch,evaluation_tag=tag,updates=receipt['updates'],sample_id=sid,split=split,reference=r['text'],status='tts_failed')
            start=time.perf_counter()
            try:
                sr,wave=engine.synthesize(str(prompt),prompt_record['text'],r['text'],steps=C['generation_steps'],seed=C['seed'],max_duration_frames=C['max_generation_frames'])
                wave=np.asarray(wave,dtype='float32').reshape(-1);assert len(wave)>0 and np.isfinite(wave).all()
                sf.write(dest,wave,sr,subtype='FLOAT')
                result.update(status='ok',wav=str(dest),wav_sha256=sha(dest),seconds=len(wave)/sr,rms=float(np.sqrt(np.mean(wave.astype('float64')**2))))
            except Exception as exc:result['error']=repr(exc)
            result['generation_seconds']=time.perf_counter()-start;jsave(report,result);results.append(result)
    jsave(out/'results46.json',results)
    print('EVALUATION '+json.dumps(dict(condition=condition,epoch=epoch,generated_n=len(results),failed=sum(r['status']!='ok' for r in results))),flush=True)
    if any(r['status']!='ok' for r in results):raise RuntimeError('Generation has failed rows. Check saved results before more training; checkpoint preserved.')
finally:store.close()
