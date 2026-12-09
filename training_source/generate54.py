import sys,json,shutil,gzip,gc,time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from core54 import *
A=json.loads(Path(sys.argv[1]).read_text());label=sys.argv[2];out=Path(A['out'])
entries=json.loads((out/'verified_models54.json').read_text());entry=next(e for e in entries if e['label']==label)
assert sha(entry['checkpoint'])==entry['checkpoint_sha256']
C=json.loads(Path(entry['config_path']).read_text());original_run=Path(entry['run'])
local=Path(A['local'])/'models'/label;local.mkdir(parents=True,exist_ok=True)
for name,expected in C['source_hashes'].items():
    source=original_run/'code'/name
    assert source.is_file() and sha(source)==expected,f'Model source differs: {source}'
    shutil.copyfile(source,local/name)
P=readp(original_run/'protocol46.json.gz')
reconstruction=local/'reconstruction';reconstruction.mkdir(exist_ok=True)
assets=json.loads((out/'environment/assets44.json').read_text())
assert assets['hashes']==json.loads((original_run/'assets44.json').read_text())['hashes']
jsave(reconstruction/'assets44.json',assets)
for name in ['parent_protocol51.json.gz','base_epoch004_51.pt']:
    source=original_run/name
    if source.exists():
        dest=reconstruction/name
        if dest.is_symlink():assert dest.resolve()==source.resolve()
        elif not dest.exists():dest.symlink_to(source)
        else:assert sha(dest)==sha(source)
# Only filesystem/repo locations change, leaving the training science/source identity intact.
C['run']=str(reconstruction);C['repo']=A['repo']
sys.path.insert(0,str(local))
from model46 import create_engine,restore
engine,model,params,_,precision,info,identity=create_engine(C,P,'B_shared4')
assert identity==entry['identity'],'Checkpoint/model reconstruction identity mismatch'
ck=torch.load(entry['checkpoint'],map_location='cpu',weights_only=False)
assert completed_epoch(ck)==entry['epoch'];restore(model,params,ck['trained']);del ck,P;gc.collect()
model.eval();model.transformer.checkpoint_activations=False
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.use_deterministic_algorithms(True,warn_only=True)
import random,importlib.metadata
env=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),precision=C.get('network_precision'),
    deterministic='warn_only',tf32=False,worker_sha256=sha(__file__),packages={n:importlib.metadata.version(n) for n in ['numpy','soundfile','scipy']})
(out/label).mkdir(exist_ok=True);jsave(out/label/'generation_environment62.json',env)
B=json.loads((out/'benchmark54.json').read_text());prompt=Path(A['prompt_wav']);assert sha(prompt)==A['prompt_sha256']
folder=out/label;folder.mkdir(exist_ok=True);rows=[]
settings={k:C[k] for k in ['generation_steps','max_generation_frames','seed']}
for i,t in enumerate(B['records'],1):
    sid=t['sample_id'];dest=folder/(sid+'.wav');report=folder/(sid+'.json')
    signature=digest(dict(checkpoint=entry['checkpoint_sha256'],benchmark=B['identity'],sample_id=sid,reference=t['reference'],
        prompt=A['prompt_sha256'],prompt_text=A['prompt_text'],settings=settings,worker=sha(__file__),environment=env))
    old=json.loads(report.read_text()) if report.exists() else {}
    if old.get('signature')==signature and old.get('status')=='ok' and dest.exists() and sha(dest)==old.get('wav_sha256'):r=old
    else:
        r=dict(model=label,sample_id=sid,source=t['source'],reference=t['reference'],signature=signature,status='tts_failed',checkpoint_sha256=entry['checkpoint_sha256'])
        start=time.perf_counter()
        try:
            assert not set(t['reference'])-set(model.vocab_char_map),'Unknown evaluation characters; no text is silently removed'
            random.seed(C['seed']);np.random.seed(C['seed']);torch.manual_seed(C['seed']);torch.cuda.manual_seed_all(C['seed'])
            sr,y=engine.synthesize(str(prompt),A['prompt_text'],t['reference'],steps=C['generation_steps'],seed=C['seed'],max_duration_frames=C['max_generation_frames'])
            y=np.asarray(y,dtype='float32').reshape(-1);assert len(y) and np.isfinite(y).all()
            sf.write(dest,y,sr,subtype='FLOAT');r.update(status='ok',wav=str(dest),wav_sha256=sha(dest),generated_seconds=len(y)/sr,
                reference_seconds=t['reference_seconds'],generation_seconds=time.perf_counter()-start)
        except Exception as exc:r['error']=repr(exc)
        jsave(report,r)
    rows.append(r);print('PROGRESS54 '+json.dumps(dict(stage='generation',model=label,n=i,total=len(B['records']))),flush=True)
jsave(folder/'generation54.json',rows)
print('DONE54 '+json.dumps(dict(model=label,n=len(rows),failed=sum(r['status']!='ok' for r in rows))),flush=True)
