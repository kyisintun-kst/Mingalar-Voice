import sys,json,copy,shutil,gc
from pathlib import Path
import torch
from common46 import sha,jsave,savept,load_protocol
from model46 import create_engine,restore
C=json.loads(Path(sys.argv[1]).read_text());run=Path(C['run']);folder=run/'B_shared4';folder.mkdir(exist_ok=True)
P=load_protocol(C);engine,model,params,groups,precision,info,identity=create_engine(C,P,'B_shared4');latest=folder/'latest46.json'
if latest.exists():
    r=json.loads(latest.read_text());assert r['identity']==identity and sha(folder/r['file'])==r['sha256']
    assert (run/'lineage63.json').is_file()
    print('READY '+json.dumps(dict(resume=True,completed_epochs=r['epoch'],updates=r['updates'])),flush=True);sys.exit(0)
parent=Path(C['resume_parent63']);receipt=json.loads((parent/'B_shared4/latest46.json').read_text());source=parent/'B_shared4'/receipt['file']
assert receipt['epoch']==1 and receipt['cursor']==0 and receipt['sha256']==C['resume_parent_sha63'] and sha(source)==receipt['sha256']
ck=torch.load(source,map_location='cpu',weights_only=False);s=copy.deepcopy(ck['state'])
assert ck['identity']==receipt['identity'] and s['epoch']==1 and s['complete'] and s['cursor']==0 and s['epoch_seen']==0
assert s['seen']==P['train_n']
restore(model,params,ck['trained']);base_lrs=[g['base_lr'] for g in groups]
optimizer=torch.optim.AdamW(groups,weight_decay=0.,eps=1e-8,foreach=False);optimizer.load_state_dict(ck['optimizer'])
assert [g['base_lr'] for g in optimizer.param_groups]==base_lrs,'Parent learning-rate groups differ'
assert shutil.disk_usage(run).free>source.stat().st_size*3.2+10**9,'Drive 공간이 부족합니다. alternating 재개 상태와 epoch2/3/4 가중치 보존에 필요한 공간을 확보하세요.'
s['identity']=identity;s['complete']=False
savept(folder/'resume_A47.pt',dict(identity=identity,trained=ck['trained'],optimizer=optimizer.state_dict(),state=s))
pre=json.loads((parent/'B_shared4/preflight46.json').read_text());assert pre['passed']
jsave(folder/'preflight46.json',dict(identity=identity,passed=True,hardware=info['hardware'],parent_preflight=pre,
    note='Same model scope/data/LR. Complete parent Adam restored. No initialization optimizer update.'))
jsave(folder/'parameters46.json',info);jsave(folder/'status46.json',s)
jsave(run/'lineage63.json',dict(parent_run=str(parent),parent_checkpoint_sha256=receipt['sha256'],parent_updates=s['updates'],parent_seen=s['seen'],
    parent_training_seconds=s['training_seconds'],target_epochs=4,additional_epochs=3,optimizer_preserved=True,initialization_updates=0))
jsave(latest,dict(identity=identity,file='resume_A47.pt',sha256=sha(folder/'resume_A47.pt'),epoch=1,cursor=0,updates=s['updates']))
print('READY '+json.dumps(dict(start_epoch=1,target_epoch=4,optimizer_preserved=True,updates=s['updates'])),flush=True)
