import os
os.environ['MPLBACKEND']='Agg'
import sys,json,time,gc,copy,shutil,traceback
from pathlib import Path
import torch
from common46 import *
from model46 import create_engine,restore,cpu_weights,update
from data44 import AudioStore
C=json.loads(Path(sys.argv[1]).read_text());action=sys.argv[2];P=load_protocol(C);plan=P['plan88'];budget=len(plan);folder=Path(C['run'])/'B_shared4';folder.mkdir(exist_ok=True)
assert all(Path(P['tar_paths'][n]).is_file() and sha(P['tar_paths'][n])==h for n,h in P['tar_hashes'].items()),'Run data preparation again to restore local tar'
engine,model,params,groups,precision,info,identity=create_engine(C,P,'B_shared4');jsave(folder/'parameters88.json',info)
optimizer=torch.optim.AdamW(groups,weight_decay=0.,eps=1e-8,foreach=False);store=AudioStore(P,C['decode_workers']);latest=folder/'latest88.json'
state=dict(phase_updates=0,updates=C['parent_updates88'],seen=0,training_seconds=0.,loss_sum=0.,fallbacks=0,complete=False,identity=identity,sessions=[])
def commit():
    old=json.loads(latest.read_text()) if latest.exists() else {};name='resume_B88.pt' if old.get('file')=='resume_A88.pt' else 'resume_A88.pt';file=folder/name
    savept(file,dict(identity=identity,trained=cpu_weights(params),optimizer=optimizer.state_dict(),state=copy.deepcopy(state)))
    jsave(latest,dict(identity=identity,file=name,sha256=sha(file),phase_updates=state['phase_updates'],updates=state['updates']))
    jsave(folder/'status88.json',state)
    # Retire only this experiment's superseded resume, after new file and pointer are committed.
    if old.get('file') in ['resume_A88.pt','resume_B88.pt'] and old['file']!=name:
        previous=folder/old['file']
        if previous.exists():previous.unlink()
def snapshot(stop):
    label=stop['label'];file=folder/(label+'_weights88.pt');receipt=folder/(label+'_weights88.json')
    assert state['phase_updates']==stop['stop_updates']
    if receipt.exists():
        m=json.loads(receipt.read_text());assert m['identity']==identity and m['phase_updates']==stop['stop_updates'] and sha(file)==m['sha256'];return
    epoch=1 if label=='full' else 0
    savept(file,dict(identity=identity,epoch=epoch,trained=cpu_weights(params),updates=state['updates'],phase_updates=state['phase_updates'],recorded_audio_fraction=stop['recorded_audio_fraction']))
    jsave(receipt,dict(file=file.name,sha256=sha(file),identity=identity,epoch=epoch,phase_updates=state['phase_updates'],updates=state['updates'],recorded_audio_fraction=stop['recorded_audio_fraction'],parent_checkpoint_sha256=C['starting_checkpoint_sha88']))
if action=='preflight':
    index=max(range(budget),key=lambda j:max(max(P['records'][i]['model_samples']//480 for i in b)*len(b) for b in plan[j]));n=sum(p.numel() for p in params.values())
    peak=n*(12*2+4*3)+500_000_000
    owned=[folder/name for name in ['resume_A88.pt','resume_B88.pt','quarter_weights88.pt','half_weights88.pt','full_weights88.pt']]
    required=max(500_000_000,peak-sum(f.stat().st_size for f in owned if f.is_file()))
    assert shutil.disk_usage(folder).free>required,f'Drive 공간 부족: 새 실험 resume+임시 저장+3개 가중치에 약 {required/1e9:.2f}GB 필요. 기존 파일은 자동 삭제하지 않습니다.'
    try:
        model.train();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();r=update(model,params,groups,precision,optimizer,[store.batch(b) for b in plan[index]],C['seed']+880000+index,C['parent_updates88'],C)
        torch.cuda.synchronize();assert r['gradient_norm']>0
        receipt=dict(passed=True,identity=identity,largest_group_seconds=time.perf_counter()-start,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,required_free_GB=required/1e9,hardware=info['hardware'],note='One discarded optimizer update in separate process; not an epoch ETA')
        jsave(folder/'preflight88.json',receipt);print('DONE73 '+json.dumps(receipt),flush=True)
    finally:store.close()
    sys.exit(0)
assert action=='train';target=sys.argv[3];stop=next(s for s in P['milestones88'] if s['label']==target)
pre=json.loads((folder/'preflight88.json').read_text());assert pre['passed'] and pre['identity']==identity
if latest.exists():
    r=json.loads(latest.read_text());file=folder/r['file'];assert r['identity']==identity and sha(file)==r['sha256'];ck=torch.load(file,map_location='cpu',weights_only=False);assert ck['identity']==identity
    restore(model,params,ck['trained']);optimizer.load_state_dict(ck['optimizer']);state=ck['state'];del ck;gc.collect()
else:commit()
if (folder/(target+'_weights88.json')).exists():
    m=json.loads((folder/(target+'_weights88.json')).read_text());assert m['identity']==identity and sha(folder/m['file'])==m['sha256'];print('DONE73 '+json.dumps(dict(already_saved=target)),flush=True);store.close();sys.exit(0)
assert state['phase_updates']<=stop['stop_updates'],'Earlier milestone missing but training already passed it; cannot recreate old weights'
state['sessions'].append(dict(start_phase_updates=state['phase_updates'],hardware=info['hardware']));model.train();session_start=state['phase_updates']
try:
    while state['phase_updates']<stop['stop_updates']:
        index=state['phase_updates'];tick=time.perf_counter();decoded=[store.batch(b) for b in plan[index]]
        r=update(model,params,groups,precision,optimizer,decoded,C['seed']+880000+index,state['updates'],C);torch.cuda.synchronize()
        state['training_seconds']+=time.perf_counter()-tick;state['phase_updates']+=1;state['updates']+=1;state['seen']+=r['n'];state['loss_sum']+=r['loss_sum'];state['fallbacks']+=int(r['fp32_fallback'])
        if state['phase_updates']%C['save_every_updates']==0:commit()
        print('PROGRESS73 '+json.dumps(dict(n=state['phase_updates'],total=budget,loss=r['loss_sum']/r['n'])),flush=True)
        if state['phase_updates']-session_start==20:print('READY73 '+json.dumps(dict(training_minutes=state['training_seconds']/60,remaining_training_minutes=(budget-state['phase_updates'])*state['training_seconds']/state['phase_updates']/60,note='Observed update rate; excludes evaluations/checkpoints and variable lengths cause uncertainty')),flush=True)
    state['complete']=state['phase_updates']==budget
    if state['complete']:assert state['seen']==P['train_n'],'Full mixture epoch must visit every selected item once'
    commit();snapshot(stop)
    report=dict(milestone=target,phase_updates=state['phase_updates'],global_updates=state['updates'],sample_visits=state['seen'],mean_train_loss=state['loss_sum']/max(1,state['seen']),training_minutes=state['training_seconds']/60,fp32_fallback_updates=state['fallbacks'],hardware=info['hardware'],optimizer='fresh AdamW at initial branch; moments preserved across milestone/resume',recorded_audio_fraction=stop['recorded_audio_fraction'])
    jsave(folder/(target+'_report88.json'),report);print('DONE73 '+json.dumps(report),flush=True)
except BaseException as exc:
    jsave(folder/'error88.json',dict(error=repr(exc),traceback=traceback.format_exc(),note='Resume from last successful committed update; incomplete update not saved'));raise
finally:store.close()
