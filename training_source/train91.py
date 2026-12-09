"""Third exact-once epoch; restore epoch2 optimizer; immutable epoch88 files."""
import os
os.environ['MPLBACKEND']='Agg'
import sys,json,time,copy,gc,shutil
from pathlib import Path
import torch
from common46 import load_protocol,epoch_plan,sha,digest,jsave,savept
from model46 import create_engine,restore,cpu_weights,update
from data44 import AudioStore
A=json.loads(Path(sys.argv[1]).read_text());C=json.loads(Path(A['config88']).read_text());P=load_protocol(C)
source=Path(A['parent90']);drive_folder=Path(A['out']);drive_folder.mkdir(parents=True,exist_ok=True)
folder=Path(A['local_resume']);assert str(folder).startswith('/content/') and not str(folder).startswith('/content/drive/')
folder.mkdir(parents=True,exist_ok=True)
full=json.loads((source/'epoch002_weights90.json').read_text());parentfile=source/full['file']
assert sha(parentfile)==full['sha256'] and full['epoch']==2
assert sha(A['config88'])==A['config88_sha256']
assert sha(__file__)==A['worker_sha256']
for name,h in C['source_hashes'].items():assert sha(Path(C['run'])/'code'/name)==h and sha(Path(__file__).parent/name)==h,name
assert all(Path(P['tar_paths'][n]).is_file() and sha(P['tar_paths'][n])==h for n,h in P['tar_hashes'].items()),'88번 runtime의 학습 tar 캐시가 필요합니다.'
assert len(P['records'])==P['train_n']
plan=epoch_plan(P['records'],C,2)
parent_plan=json.loads((source/'plan90.json').read_text())
parent_budget=len(parent_plan['plan'])
assert parent_plan['parent_identity']==full['identity']
assert digest(parent_plan)==full['continuation_identity']
flat=[i for g in plan for b in g for i in b]
assert sorted(flat)==list(range(P['train_n'])),'Epoch3 must visit every item exactly once'
planmeta=dict(parent_sha256=full['sha256'],parent_identity=full['identity'],config88_sha256=A['config88_sha256'],worker_sha256=A['worker_sha256'],protocol_identity=P['identity'],plan=plan,epoch=3)
experiment=digest(planmeta);manifest=drive_folder/'plan91.json'
if manifest.exists():assert json.loads(manifest.read_text())==planmeta
else:jsave(manifest,planmeta)
receipt=drive_folder/'epoch003_weights91.json'
if receipt.exists():
    m=json.loads(receipt.read_text());assert m['continuation_identity']==experiment and sha(drive_folder/m['file'])==m['sha256']
    print('DONE73 '+json.dumps(dict(already_saved=True,epoch=3)),flush=True);sys.exit(0)
# Frequent resumes stay on Colab local disk. Drive receives final weights only.
latest=folder/'latest91.json';origin=json.loads((source/'latest90.json').read_text())
size=(source/origin['file']).stat().st_size
owned=sum((folder/n).stat().st_size for n in ['resume_A91.pt','resume_B91.pt'] if (folder/n).is_file())
local_need=max(0,2*size-owned)+500_000_000
drive_need=parentfile.stat().st_size+150_000_000
assert shutil.disk_usage(folder).free>local_need,f'Colab 로컬 공간 부족: {local_need/1e9:.2f}GB 필요'
assert shutil.disk_usage(drive_folder).free>drive_need,f'Drive 공간 부족: 최종 가중치 저장에 약 {drive_need/1e9:.2f}GB 필요'
engine,model,params,groups,precision,info,identity=create_engine(C,P,'B_shared4')
assert identity==full['identity']
optimizer=torch.optim.AdamW(groups,weight_decay=0.,eps=1e-8,foreach=False)
if latest.exists():
    ptr=json.loads(latest.read_text());assert ptr['continuation_identity']==experiment
    f=folder/ptr['file'];assert sha(f)==ptr['sha256'];ck=torch.load(f,map_location='cpu',weights_only=False)
    assert ck['continuation_identity']==experiment and ck['identity']==identity
    state=ck['state91'];assert state['updates']==full['updates']+state['cursor']
else:
    assert origin['cursor']==parent_budget and origin['updates']==full['updates'],'90번 epoch2 저장을 먼저 완료하세요.'
    assert origin['continuation_identity']==full['continuation_identity']
    f=source/origin['file'];assert sha(f)==origin['sha256'];ck=torch.load(f,map_location='cpu',weights_only=False)
    assert ck['identity']==identity and ck['continuation_identity']==full['continuation_identity'] and ck['state90']['seen']==P['train_n']
    assert ck['state90']['updates']==full['updates'] and ck['state90']['cursor']==parent_budget
    weights=torch.load(parentfile,map_location='cpu',weights_only=False)
    assert weights['identity']==identity and weights['updates']==full['updates']
    assert set(ck['trained'])==set(weights['trained']) and all(torch.equal(v,weights['trained'][k]) for k,v in ck['trained'].items()),'Epoch2 resume/weights mismatch'
    del weights
    state=dict(cursor=0,updates=full['updates'],seen=0,seconds=0.,loss_sum=0.,fallbacks=0)
restore(model,params,ck['trained']);optimizer.load_state_dict(ck['optimizer']);del ck;gc.collect()
assert 0<=state['cursor']<=len(plan)
jsave(drive_folder/'parameters91.json',dict(info,continuation_identity=experiment,optimizer_preserved=True))
def commit():
    old=json.loads(latest.read_text()) if latest.exists() else {}
    name='resume_B91.pt' if old.get('file')=='resume_A91.pt' else 'resume_A91.pt'
    f=folder/name
    savept(f,dict(identity=identity,continuation_identity=experiment,trained=cpu_weights(params),optimizer=optimizer.state_dict(),state91=copy.deepcopy(state)))
    jsave(latest,dict(file=name,sha256=sha(f),identity=identity,continuation_identity=experiment,cursor=state['cursor'],updates=state['updates']))
    jsave(folder/'status91.json',state)
    if old.get('file') in ['resume_A91.pt','resume_B91.pt'] and old['file']!=name:(folder/old['file']).unlink(missing_ok=True)
store=AudioStore(P,C['decode_workers']);model.train()
print('READY73 '+json.dumps(dict(resume_location=str(folder),drive_policy='final weights only; no intermediate Drive resume',epoch=3,start_cursor=state['cursor'],updates=len(plan),samples=P['train_n'],optimizer_preserved=True)),flush=True)
try:
    while state['cursor']<len(plan):
        i=state['cursor'];tick=time.perf_counter();batches=[store.batch(b) for b in plan[i]]
        r=update(model,params,groups,precision,optimizer,batches,C['seed']+880000+len(P['plan88'])+parent_budget+i,state['updates'],C)
        torch.cuda.synchronize()
        state['seconds']+=time.perf_counter()-tick;state['cursor']+=1;state['updates']+=1;state['seen']+=r['n'];state['loss_sum']+=r['loss_sum'];state['fallbacks']+=int(r['fp32_fallback'])
        if state['cursor']%C['save_every_updates']==0:commit()
        print('PROGRESS73 '+json.dumps(dict(n=state['cursor'],total=len(plan),loss=r['loss_sum']/r['n'])),flush=True)
    assert state['seen']==P['train_n'] and state['updates']==full['updates']+len(plan)
    print('READY73 '+json.dumps(dict(stage='saving_final_checkpoint',note='학습 완료. resume는 Colab 로컬에 보존하고 최종 weights만 Drive에 저장합니다.')),flush=True)
    commit();file=drive_folder/'epoch003_weights91.pt'
    savept(file,dict(identity=identity,epoch=3,trained=cpu_weights(params),updates=state['updates'],phase_updates=len(P['plan88'])+parent_budget+len(plan),continuation_identity=experiment))
    jsave(receipt,dict(file=file.name,sha256=sha(file),identity=identity,epoch=3,updates=state['updates'],continuation_identity=experiment,parent_sha256=full['sha256']))
    jsave(drive_folder/'report91.json',dict(state,epoch=3,mean_train_loss=state['loss_sum']/state['seen'],training_minutes=state['seconds']/60,hardware=info['hardware'],optimizer_preserved=True,plan_sha256=sha(manifest)))
    print('DONE73 '+json.dumps(dict(epoch=3,updates=state['updates'],sample_visits=state['seen'],training_minutes=state['seconds']/60)),flush=True)
finally:store.close()
