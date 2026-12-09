"""Second exact-once epoch; restore epoch1 optimizer; immutable epoch88 files."""
import os
os.environ['MPLBACKEND']='Agg'
import sys,json,time,copy,gc,shutil
from pathlib import Path
import torch
from common46 import load_protocol,epoch_plan,sha,digest,jsave,savept
from model46 import create_engine,restore,cpu_weights,update
from data44 import AudioStore
A=json.loads(Path(sys.argv[1]).read_text());C=json.loads(Path(A['config88']).read_text());P=load_protocol(C)
source=Path(C['run'])/'B_shared4';folder=Path(A['out']);folder.mkdir(parents=True,exist_ok=True)
full=json.loads((source/'full_weights88.json').read_text());parentfile=source/full['file']
assert sha(parentfile)==full['sha256'] and full['epoch']==1
assert sha(A['config88'])==A['config88_sha256']
assert sha(__file__)==A['worker_sha256']
for name,h in C['source_hashes'].items():assert sha(Path(C['run'])/'code'/name)==h and sha(Path(__file__).parent/name)==h,name
assert all(Path(P['tar_paths'][n]).is_file() and sha(P['tar_paths'][n])==h for n,h in P['tar_hashes'].items()),'88번 runtime의 학습 tar 캐시가 필요합니다.'
assert len(P['records'])==P['train_n']
plan=epoch_plan(P['records'],C,1)
flat=[i for g in plan for b in g for i in b]
assert sorted(flat)==list(range(P['train_n'])),'Epoch2 must visit every item exactly once'
planmeta=dict(parent_sha256=full['sha256'],parent_identity=full['identity'],config88_sha256=A['config88_sha256'],worker_sha256=A['worker_sha256'],protocol_identity=P['identity'],plan=plan,epoch=2)
experiment=digest(planmeta);manifest=folder/'plan90.json'
if manifest.exists():assert json.loads(manifest.read_text())==planmeta
else:jsave(manifest,planmeta)
receipt=folder/'epoch002_weights90.json'
if receipt.exists():
    m=json.loads(receipt.read_text());assert m['continuation_identity']==experiment and sha(folder/m['file'])==m['sha256']
    print('DONE73 '+json.dumps(dict(already_saved=True,epoch=2)),flush=True);sys.exit(0)
# Reserve two resume files during atomic rotation, one final weights file and result headroom.
latest=folder/'latest90.json';origin=json.loads((source/'latest88.json').read_text())
size=(source/origin['file']).stat().st_size
owned=sum((folder/n).stat().st_size for n in ['resume_A90.pt','resume_B90.pt'] if (folder/n).is_file())
need=max(0,2*size-owned)+parentfile.stat().st_size+300_000_000
assert shutil.disk_usage(folder).free>need,f'Drive 공간이 부족합니다. 추가 {need/1e9:.2f}GB 이상 필요합니다.'
engine,model,params,groups,precision,info,identity=create_engine(C,P,'B_shared4')
assert identity==full['identity']
optimizer=torch.optim.AdamW(groups,weight_decay=0.,eps=1e-8,foreach=False)
if latest.exists():
    ptr=json.loads(latest.read_text());assert ptr['continuation_identity']==experiment
    f=folder/ptr['file'];assert sha(f)==ptr['sha256'];ck=torch.load(f,map_location='cpu',weights_only=False)
    assert ck['continuation_identity']==experiment and ck['identity']==identity
    state=ck['state90'];assert state['updates']==full['updates']+state['cursor']
else:
    assert origin['phase_updates']==len(P['plan88']) and origin['updates']==full['updates'],'88번 full 저장을 먼저 완료하세요.'
    f=source/origin['file'];assert sha(f)==origin['sha256'];ck=torch.load(f,map_location='cpu',weights_only=False)
    assert ck['identity']==identity and ck['state']['complete'] and ck['state']['seen']==P['train_n']
    assert ck['state']['updates']==full['updates'] and ck['state']['phase_updates']==len(P['plan88'])
    weights=torch.load(parentfile,map_location='cpu',weights_only=False)
    assert weights['identity']==identity and weights['updates']==full['updates']
    assert set(ck['trained'])==set(weights['trained']) and all(torch.equal(v,weights['trained'][k]) for k,v in ck['trained'].items()),'Epoch1 resume/weights mismatch'
    del weights
    state=dict(cursor=0,updates=full['updates'],seen=0,seconds=0.,loss_sum=0.,fallbacks=0)
restore(model,params,ck['trained']);optimizer.load_state_dict(ck['optimizer']);del ck;gc.collect()
assert 0<=state['cursor']<=len(plan)
jsave(folder/'parameters90.json',dict(info,continuation_identity=experiment,optimizer_preserved=True))
def commit():
    old=json.loads(latest.read_text()) if latest.exists() else {}
    name='resume_B90.pt' if old.get('file')=='resume_A90.pt' else 'resume_A90.pt'
    f=folder/name
    savept(f,dict(identity=identity,continuation_identity=experiment,trained=cpu_weights(params),optimizer=optimizer.state_dict(),state90=copy.deepcopy(state)))
    jsave(latest,dict(file=name,sha256=sha(f),identity=identity,continuation_identity=experiment,cursor=state['cursor'],updates=state['updates']))
    jsave(folder/'status90.json',state)
    if old.get('file') in ['resume_A90.pt','resume_B90.pt'] and old['file']!=name:(folder/old['file']).unlink(missing_ok=True)
store=AudioStore(P,C['decode_workers']);model.train()
print('READY73 '+json.dumps(dict(epoch=2,start_cursor=state['cursor'],updates=len(plan),samples=P['train_n'],optimizer_preserved=True)),flush=True)
try:
    while state['cursor']<len(plan):
        i=state['cursor'];tick=time.perf_counter();batches=[store.batch(b) for b in plan[i]]
        r=update(model,params,groups,precision,optimizer,batches,C['seed']+880000+len(P['plan88'])+i,state['updates'],C)
        torch.cuda.synchronize()
        state['seconds']+=time.perf_counter()-tick;state['cursor']+=1;state['updates']+=1;state['seen']+=r['n'];state['loss_sum']+=r['loss_sum'];state['fallbacks']+=int(r['fp32_fallback'])
        if state['cursor']%C['save_every_updates']==0:commit()
        print('PROGRESS73 '+json.dumps(dict(n=state['cursor'],total=len(plan),loss=r['loss_sum']/r['n'])),flush=True)
    assert state['seen']==P['train_n'] and state['updates']==full['updates']+len(plan)
    print('READY73 '+json.dumps(dict(stage='saving_final_checkpoint',note='학습 완료. Drive에 resume와 최종 weights 저장 중입니다.')),flush=True)
    commit();file=folder/'epoch002_weights90.pt'
    savept(file,dict(identity=identity,epoch=2,trained=cpu_weights(params),updates=state['updates'],phase_updates=len(P['plan88'])+len(plan),continuation_identity=experiment))
    jsave(receipt,dict(file=file.name,sha256=sha(file),identity=identity,epoch=2,updates=state['updates'],continuation_identity=experiment,parent_sha256=full['sha256']))
    jsave(folder/'report90.json',dict(state,epoch=2,mean_train_loss=state['loss_sum']/state['seen'],training_minutes=state['seconds']/60,hardware=info['hardware'],optimizer_preserved=True,plan_sha256=sha(manifest)))
    print('DONE73 '+json.dumps(dict(epoch=2,updates=state['updates'],sample_visits=state['seen'],training_minutes=state['seconds']/60)),flush=True)
finally:store.close()
