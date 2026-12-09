import os,json,hashlib,random,gzip,math,io,tarfile,shutil
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import soundfile as sf
from data44 import sha,digest,jsave,nfc,canonical_text,effective_samples

def savept(path,value):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');torch.save(value,tmp);os.replace(tmp,path)

def seed(value):
    import torch
    random.seed(value);np.random.seed(value);torch.manual_seed(value)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(value)

def load_protocol(C):
    with gzip.open(Path(C['run'])/'protocol46.json.gz','rt',encoding='utf-8') as f:return json.load(f)

def epoch_plan(records,C,epoch):
    rng=random.Random(C['seed']+epoch+C.get('epoch_offset51',0));ids=list(range(len(records)));rng.shuffle(ids);batches=[]
    for start in range(0,len(ids),C['bucket_size']):
        block=sorted(ids[start:start+C['bucket_size']],key=lambda i:records[i]['model_samples']);batch=[];maximum=0
        for i in block:
            frames=records[i]['model_samples']//480;newmax=max(maximum,frames)
            if batch and (len(batch)>=C['micro_batch'] or newmax*(len(batch)+1)>C['frame_budget']):
                batches.append(batch);batch=[];maximum=0
            batch.append(i);maximum=max(maximum,frames)
        if batch:batches.append(batch)
    rng.shuffle(batches)
    groups=[batches[i:i+C['accum']] for i in range(0,len(batches),C['accum'])]
    flat=[i for group in groups for batch in group for i in batch]
    assert sorted(flat)==list(range(len(records)))
    return groups

def choose_hour(rows,target,seed_value):
    # Round-robin shards prevents one long source segment filling the entire subset.
    rng=random.Random(seed_value);pools={}
    for row in rows:pools.setdefault(row['tar'],[]).append(row)
    for pool in pools.values():rng.shuffle(pool)
    names=sorted(pools);selected=[];seconds=0.;seen_text=set()
    while seconds<target:
        progress=False
        for name in names:
            while pools[name]:
                row=pools[name].pop();text=canonical_text(row['transcript'])
                if text in seen_text:continue
                selected.append(row);seen_text.add(text);seconds+=float(row['seconds']);progress=True;break
            if seconds>=target:break
        if not progress:raise RuntimeError(f'Not enough unique-text candidate audio for {target/3600:.2f} hours')
    return selected

def stratified_examples(rows,n):
    assert len(rows)>=n
    order=sorted(rows,key=lambda r:(len(canonical_text(r['text'])),r['sample_id']))
    return [order[round(i*(len(order)-1)/(n-1))] for i in range(n)] if n>1 else [order[len(order)//2]]

def prepare(C):
    run=Path(C['run']);local=Path(C['local']);protocol=run/'protocol46.json.gz'
    if protocol.exists():
        P=load_protocol(C)
        assert P['science']==C['science'] and P['manifest_sha256']==sha(C['manifest']),'Existing subset/config differs; choose a new RUN_NAME'
        for name,expected in P['tar_hashes'].items():ensure_tar(C,name,expected)
        print('READY '+json.dumps(P['summary'],ensure_ascii=False),flush=True);return
    df=pd.read_csv(C['manifest'],keep_default_na=False)
    required={'sample_id','tar','member','ordinal','bytes','audio_sha256','decoded_sha256','transcript','seconds','frames','sample_rate','candidate_after_checks'}
    assert required<=set(df),required-set(df)
    assert df.sample_id.is_unique and df.candidate_after_checks.isin([True,'True',1]).all()
    all_names=sorted(df.tar.unique());heldout=set(C['validation_shards'])
    assert heldout and heldout<set(all_names),'Validation shards must exist and leave training shards'
    ascii_latin=lambda s:any('a'<=c<='z' or 'A'<=c<='Z' for c in s)
    rows=[r for r in df.to_dict('records') if r['transcript'].strip() and not ascii_latin(r['transcript'])]
    # Hold out entire tar files and also forbid exact text/PCM overlap across the two pools.
    dev_pool=[r for r in rows if r['tar'] in heldout]
    dev_text={canonical_text(r['transcript']) for r in dev_pool};dev_pcm={r['decoded_sha256'] for r in dev_pool}
    train_pool=[r for r in rows if r['tar'] not in heldout and canonical_text(r['transcript']) not in dev_text and r['decoded_sha256'] not in dev_pcm]
    train=choose_hour(train_pool,C['train_seconds'],C['seed'])
    # No 1–8s filter: retain candidate length range; no waveform cropping or relabelling.
    dev_pool=sorted(dev_pool,key=lambda r:hashlib.sha256((str(C['seed'])+r['sample_id']).encode()).hexdigest())
    unique=[];seen=set()
    for r in dev_pool:
        key=canonical_text(r['transcript'])
        if key not in seen:unique.append(r);seen.add(key)
        if len(unique)>=256:break
    def provisional(r):return dict(r,text=nfc(r['transcript']))
    dev=stratified_examples([provisional(r) for r in unique],C['validation_n'])
    # Different from all evaluation targets, no Latin. Long enough to carry voice, not a duration filter on training.
    prompt_pool=[r for r in train if 2<=r['seconds']<=4]
    assert prompt_pool,'No 2–4s prompt available'
    prompt_pool=sorted(prompt_pool,key=lambda r:(abs(r['seconds']-3),r['sample_id']))
    prompts=[];prompt_shards=set()
    for r in prompt_pool:
        if r['tar'] not in prompt_shards:prompts.append(r);prompt_shards.add(r['tar'])
        if len(prompts)==5:break
    assert len(prompts)==5,'Not enough distinct-shard prompt candidates'
    prompt_ids={r['sample_id'] for r in prompts}
    audit_examples=stratified_examples([provisional(r) for r in train if r['sample_id'] not in prompt_ids],C['train_eval_n'])
    chosen={r['sample_id']:r for r in train+dev};tar_hashes={};tar_paths={};offsets={}
    for name in sorted({r['tar'] for r in chosen.values()}):
        receipt=Path(C['audit'])/'shards'/(name+'.receipt.json');expected=json.loads(receipt.read_text())['tar_sha256']
        path=ensure_tar(C,name,expected);tar_hashes[name]=expected;tar_paths[name]=str(path)
        wanted={(r['member'],int(r['ordinal'])) for r in chosen.values() if r['tar']==name}
        with tarfile.open(path,'r:') as tf:
            for ordinal,m in enumerate(tf):
                if (m.name,ordinal) in wanted:
                    assert m.isfile();offsets[(name,m.name,ordinal)]=(m.offset_data,m.size)
    records=[]
    for r in train+dev:
        offset,size=offsets[(r['tar'],r['member'],int(r['ordinal']))];assert size==int(r['bytes'])
        text=nfc(r['transcript'])
        records.append(dict(sample_id=r['sample_id'],tar=r['tar'],member=r['member'],ordinal=int(r['ordinal']),offset=offset,size=size,
            audio_sha256=r['audio_sha256'],decoded_sha256=r['decoded_sha256'],text=text,seconds=float(r['seconds']),frames=int(r['frames']),
            sample_rate=int(r['sample_rate']),model_samples=effective_samples(r['frames'],r['sample_rate'],len(text))))
    train_records=records[:len(train)];dev_records=records[len(train):];lookup={r['sample_id']:i for i,r in enumerate(records)}
    assert not {canonical_text(r['text']) for r in train_records}&{canonical_text(r['text']) for r in dev_records}
    assert not {r['decoded_sha256'] for r in train_records}&{r['decoded_sha256'] for r in dev_records}
    train_eval=[lookup[r['sample_id']] for r in audit_examples];dev_eval=list(range(len(train),len(records)))
    summary=dict(train_n=len(train),train_hours=sum(r['seconds'] for r in train_records)/3600,validation_n=len(dev),train_eval_n=len(train_eval),
        train_shards=len({r['tar'] for r in train}),validation_shards=sorted(heldout),latin_excluded=True,duration_filter=False,
        min_seconds=min(r['seconds'] for r in train_records),max_seconds=max(r['seconds'] for r in train_records),
        note='Audited candidate subset. No 1–8s filter; no Latin for this reading-adaptation experiment. Transcript correctness/near-duplicate absence/speaker disjointness not certified. Same fixed unseen-tar validation design as46, not historical dev300.')
    P=dict(science=C['science'],manifest_sha256=sha(C['manifest']),records=records,train_n=len(train),train_eval=train_eval,dev_eval=dev_eval,
        prompt_candidates=[lookup[r['sample_id']] for r in prompts],tar_hashes=tar_hashes,tar_paths=tar_paths,summary=summary)
    P['identity']=digest({k:v for k,v in P.items() if k!='tar_paths'})
    tmp=protocol.with_name(protocol.name+'.tmp')
    with gzip.open(tmp,'wt',encoding='utf-8') as f:json.dump(P,f,ensure_ascii=False)
    os.replace(tmp,protocol);jsave(run/'data_summary46.json',summary)
    pd.DataFrame(records).assign(split=['train']*len(train)+['validation']*len(dev)).to_csv(run/'subset46.csv',index=False)
    print('READY '+json.dumps(summary,ensure_ascii=False),flush=True)

def ensure_tar(C,name,expected):
    local=Path(C['local']);dest=local/'tars'/name;dest.parent.mkdir(parents=True,exist_ok=True)
    # Reuse same-runtime 44 tar cache; otherwise copy each required shard once.
    candidates=[dest,Path('/content/wavegen46_work/tars')/name,Path('/content/wavegen44_work/tars')/name]+[Path(root)/name for root in C.get('reuse_tar_roots51',[])]
    for path in candidates:
        if path.is_file() and sha(path)==expected:return path
    source=Path(C['data'])/name;assert source.is_file(),source
    if shutil.disk_usage(local).free<source.stat().st_size+2*10**9:raise RuntimeError('Insufficient /content disk space for tar copy')
    tmp=dest.with_name(dest.name+'.tmp');shutil.copyfile(source,tmp)
    assert sha(tmp)==expected,'Audited tar changed: '+name
    os.replace(tmp,dest);return dest

def protocol_for_store(C,P):
    Q=dict(P);Q['tar_paths']={name:str(ensure_tar(C,name,h)) for name,h in P['tar_hashes'].items()};return Q
