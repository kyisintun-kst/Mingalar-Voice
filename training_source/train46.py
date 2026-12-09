import os
os.environ['MPLBACKEND']='Agg';os.environ['TOKENIZERS_PARALLELISM']='false'
import sys,json,time,shutil,traceback,gc,copy
from pathlib import Path
import torch
from common46 import *
from data44 import AudioStore
from model46 import create_engine,restore,cpu_weights,update

C=json.loads(Path(sys.argv[1]).read_text());action=sys.argv[2]
if action=='prepare':prepare(C);sys.exit(0)
condition=sys.argv[3];folder=Path(C['run'])/condition;folder.mkdir(parents=True,exist_ok=True)
P=load_protocol(C);Q=protocol_for_store(C,P);records=P['records'][:P['train_n']]
engine,model,params,groups,precision,info,identity=create_engine(C,P,condition)
jsave(folder/'parameters46.json',info)
optimizer=torch.optim.AdamW(groups,weight_decay=0.,eps=1e-8,foreach=False)
store=AudioStore(Q,C['decode_workers'])
state=dict(epoch=0,cursor=0,updates=0,seen=0,training_seconds=0.,epoch_loss_sum=0.,epoch_seen=0,fallbacks=0,
    epoch_training_seconds=0.,complete=False,identity=identity,history=[])
latest=folder/'latest46.json'

def commit():
    # Two alternating files keep the previous committed checkpoint valid during interrupted writes.
    previous=json.loads(latest.read_text())['file'] if latest.exists() else None
    checkpoint=folder/('resume_B47.pt' if previous=='resume_A47.pt' else 'resume_A47.pt')
    savept(checkpoint,dict(identity=identity,trained=cpu_weights(params),optimizer=optimizer.state_dict(),state=copy.deepcopy(state)))
    jsave(latest,dict(identity=identity,file=checkpoint.name,sha256=sha(checkpoint),epoch=state['epoch'],cursor=state['cursor'],updates=state['updates']))
    jsave(folder/'status46.json',state)

if action=='preflight':
    plan=epoch_plan(records,C,0)
    # A real optimizer step allocates Adam moments; choose the largest padded group and restore via process exit.
    index=max(range(len(plan)),key=lambda j:max(max(records[i]['model_samples']//480 for i in b)*len(b) for b in plan[j]))
    decoded=[store.batch(batch) for batch in plan[index]];model.train();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    estimate=sum(p.numel()*12 for p in params.values())+10**7
    free=shutil.disk_usage(Path(C['run'])).free
    # On overwrite old checkpoint + temporary checkpoint coexist. Reserve a full new file plus margin.
    assert free>estimate*1.15+10**9,f'Drive free {free/1e9:.1f}GB; {condition} needs about {estimate/1e9:.1f}GB for one resumable checkpoint plus margin. Clear space before training.'
    try:
        result=update(model,params,groups,precision,optimizer,decoded,C['seed'],0,C)
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        assert result['gradient_norm']>0,'No learning gradient'
        report=dict(identity=identity,passed=True,hardware=info['hardware'],trainable_parameters=info['trainable_parameters'],
            peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,largest_group_seconds=seconds,
            checkpoint_estimated_GB=estimate/1e9,training_seconds_cap=C['max_training_seconds'],
            note='One rolled-back update in a separate process. Worst-batch timing is not an epoch ETA. No saved trained weights.')
        jsave(folder/'preflight46.json',report);print('READY '+json.dumps(dict(condition=condition,**report)),flush=True)
    finally:store.close()
    sys.exit(0)

assert action=='train'
pre=json.loads((folder/'preflight46.json').read_text());assert pre['identity']==identity and pre['passed']
if latest.exists():
    receipt=json.loads(latest.read_text());assert receipt['identity']==identity and sha(folder/receipt['file'])==receipt['sha256'],'Resume identity/hash differs'
    saved=torch.load(folder/receipt['file'],map_location='cpu',weights_only=False)
    assert saved['identity']==identity;restore(model,params,saved['trained']);optimizer.load_state_dict(saved['optimizer']);state=saved['state'];del saved;gc.collect()
if state['complete']:
    print('EPOCH '+json.dumps(dict(condition=condition,already_complete=True,epoch=state['epoch'],updates=state['updates'])),flush=True);store.close();sys.exit(0)
assert state['epoch']<C['epochs']
stop_after=int(sys.argv[4]) if len(sys.argv)>4 else C['epochs']
stop_updates=int(sys.argv[5]) if len(sys.argv)>5 else None
session_start_updates=state['updates'];model.train()
try:
    while state['epoch']<min(stop_after,C['epochs']):
        epoch=state['epoch'];plan=epoch_plan(records,C,epoch)
        assert 0<=state['cursor']<=len(plan)
        while state['cursor']<len(plan):
            if stop_updates is not None and state['updates']>=stop_updates:
                commit();print('READY '+json.dumps(dict(condition=condition,checkpoint_updates=state['updates'],samples_seen=state['seen'],note='Checkpoint for early diagnostic; no epoch completed yet')),flush=True);sys.exit(0)
            if state['training_seconds']>=C['max_training_seconds']:
                commit();print('PAUSED '+json.dumps(dict(condition=condition,reason='training_time_cap',epoch=epoch+1,cursor=state['cursor'],updates=state['updates'])),flush=True);sys.exit(0)
            index=state['cursor'];batches=plan[index];start=time.perf_counter();decoded=[store.batch(batch) for batch in batches]
            result=update(model,params,groups,precision,optimizer,decoded,C['seed']+(epoch+C.get('epoch_offset51',0))*100000+index,state['updates'],C)
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            state['updates']+=1;state['cursor']+=1;state['seen']+=result['n'];state['epoch_seen']+=result['n']
            state['epoch_loss_sum']+=result['loss_sum'];state['training_seconds']+=seconds;state['epoch_training_seconds']+=seconds;state['fallbacks']+=int(result['fp32_fallback'])
            if state['updates']%C['save_every_updates']==0:commit()
            if state['updates']-session_start_updates==C['eta_after_updates']:
                rate=state['epoch_seen']/state['epoch_training_seconds'];remaining=(C['epochs']*len(records)-state['seen'])/rate
                print('ETA '+json.dumps(dict(condition=condition,epoch=epoch+1,elapsed_training_minutes=round(state['training_seconds']/60,2),
                    remaining_training_minutes=round(remaining/60,2),estimated_total_training_minutes=round((state['training_seconds']+remaining)/60,2),
                    note='Observed sample rate; variable padded lengths cause uncertainty. Excludes setup, checkpoints, generation and ASR.')),flush=True)
        assert state['epoch_seen']==len(records)
        report=dict(condition=condition,epoch=epoch+1,epochs=C['epochs'],samples=len(records),mean_train_loss=state['epoch_loss_sum']/len(records),
            epoch_training_minutes=state['epoch_training_seconds']/60,total_training_minutes=state['training_seconds']/60,
            remaining_training_minutes=(C['epochs']-epoch-1)*state['training_seconds']/(epoch+1)/60,
            updates=state['updates'],trainable_parameters=info['trainable_parameters'],fp32_fallback_batches=state['fallbacks'])
        state['history'].append(report);state.update(epoch=epoch+1,cursor=0,epoch_loss_sum=0.,epoch_seen=0,epoch_training_seconds=0.,complete=epoch+1==C['epochs'])
        commit();print('EPOCH '+json.dumps(report),flush=True)
except BaseException as exc:
    if isinstance(exc,SystemExit):raise
    jsave(folder/'error46.json',dict(identity=identity,error=repr(exc),state=state,traceback=traceback.format_exc(),
        note='Failed state not saved as a resume checkpoint; rerun resumes last successful commit.'))
    raise
finally:store.close()
