import os,json,hashlib,math,tarfile,io,random,gzip
from pathlib import Path,PurePosixPath
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def jsave(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(q,p)
def load_data(run):
    with gzip.open(Path(run)/'data44.json.gz','rt',encoding='utf-8') as f:return json.load(f)

def nfc(t):
    import unicodedata
    return unicodedata.normalize('NFC',t)
def canonical_text(t):return ''.join(c for c in nfc(t) if not c.isspace())
def effective_samples(samples,sr,characters):
    # No waveform cropping and no duration exclusion. Technical zero padding
    # preserves all text tokens and permits centered native STFTs on tiny clips.
    length=math.ceil(int(samples)*24000/int(sr))
    return math.ceil(max(length,2400,(int(characters)+1)*480)/480)*480

def make_groups(records,C):
    rng=random.Random(C['seed']);order=list(range(len(records)));rng.shuffle(order)
    split=max(1,min(len(order)-1,round(len(order)*C['text_only_fraction'])))
    plan=[]
    for stage,ids in [('text_only',order[:split]),('joint',order[split:])]:
        batches=[]
        for start in range(0,len(ids),C['bucket_size']):
            block=sorted(ids[start:start+C['bucket_size']],key=lambda i:records[i]['model_samples'])
            batch=[];maximum=0
            for i in block:
                frames=records[i]['model_samples']//480;newmax=max(maximum,frames)
                if batch and (len(batch)>=C['max_batch'] or newmax*(len(batch)+1)>C['frame_budget']):
                    batches.append(batch);batch=[];maximum=0
                batch.append(i);maximum=max(maximum,frames)
            if batch:batches.append(batch)
        rng.shuffle(batches)
        for start in range(0,len(batches),C['accum']):plan.append(dict(stage=stage,batches=batches[start:start+C['accum']]))
    flat=[i for group in plan for batch in group['batches'] for i in batch]
    assert len(flat)==len(records) and len(set(flat))==len(records),'Plan must visit every candidate exactly once'
    return plan

def prepare(C):
    local=Path(C['local']);run=Path(C['run']);tar_dir=local/'tars';tar_dir.mkdir(parents=True,exist_ok=True)
    manifest=Path(C['manifest']);frame=pd.read_csv(manifest,keep_default_na=False)
    required=['sample_id','tar','member','ordinal','bytes','audio_sha256','transcript','seconds','frames','sample_rate','candidate_after_checks']
    if not set(required)<=set(frame):raise RuntimeError('Candidate manifest columns missing: '+str(set(required)-set(frame)))
    if frame.empty or not frame.sample_id.is_unique:raise RuntimeError('Empty/ambiguous candidate sample IDs')
    flags=frame.candidate_after_checks.isin([True,'True',1])
    if not flags.all():raise RuntimeError('Use candidate_manifest.csv.gz, not all_audio_audit.csv.gz')
    records=[];chars=set();locations={}
    for name in sorted(frame.tar.unique()):
        if Path(name).name!=name:raise RuntimeError('Invalid shard name')
        source=Path(C['data'])/name;dest=tar_dir/name
        receipt=Path(C['audit'])/'shards'/(name+'.receipt.json')
        if not receipt.exists():raise FileNotFoundError('Audit shard receipt missing: '+str(receipt))
        expected=json.loads(receipt.read_text())['tar_sha256']
        if not dest.exists() or sha(dest)!=expected:
            temp=dest.with_name(dest.name+'.tmp');h=hashlib.sha256()
            with open(source,'rb') as inp,open(temp,'wb') as out:
                for b in iter(lambda:inp.read(4<<20),b''):out.write(b);h.update(b)
            if h.hexdigest()!=expected:raise RuntimeError('Source tar differs from audited bytes: '+name)
            os.replace(temp,dest)
        locations[name]=str(dest)
        wanted={(str(r.member),int(r.ordinal)) for r in frame[frame.tar==name].itertuples()}
        entries={}
        # Direct byte offsets are valid only for the verified uncompressed tar.
        with tarfile.open(dest,'r:') as archive:
            for ordinal,member in enumerate(archive):
                key=(str(PurePosixPath(member.name)),ordinal)
                if key in wanted:
                    if not member.isfile():raise RuntimeError('Candidate is not a regular file')
                    entries[key]=(member.offset_data,member.size)
        if len(entries)!=len(wanted):raise RuntimeError('Audited tar member identities differ: '+name)
        for row in frame[frame.tar==name].to_dict('records'):
            transcript=nfc(row['transcript'])
            if not transcript.strip():raise RuntimeError('Empty candidate transcript: '+row['sample_id'])
            offset,size=entries[(row['member'],int(row['ordinal']))]
            if size!=int(row['bytes']):raise RuntimeError('Audio size mismatch')
            row=dict(sample_id=row['sample_id'],tar=name,member=row['member'],ordinal=int(row['ordinal']),offset=offset,size=size,
                audio_sha256=row['audio_sha256'],text=transcript,seconds=float(row['seconds']),
                frames=int(row['frames']),sample_rate=int(row['sample_rate']))
            row['model_samples']=effective_samples(row['frames'],row['sample_rate'],len(transcript))
            chars.update(transcript);records.append(row)
    records.sort(key=lambda r:r['sample_id'])
    plan=make_groups(records,C)
    prompt_pool=[i for i,r in enumerate(records) if 2<=r['seconds']<=4]
    if not prompt_pool:prompt_pool=list(range(len(records)))
    prompt=min(prompt_pool,key=lambda i:(abs(records[i]['seconds']-3),records[i]['sample_id']))
    # Prompt choice does not remove any training item.
    identity=digest(dict(manifest_sha256=sha(manifest),records=records,plan=plan))
    P=dict(identity=identity,records=records,tar_paths=locations,train_chars=sorted(chars),plan=plan,prompt_index=prompt)
    if (run/'data44.json.gz').exists() and load_data(run)['identity']!=identity:raise RuntimeError('Data or batch plan changed. Use a new RUN_NAME.')
    temp=run/'data44.json.gz.tmp'
    with gzip.open(temp,'wt',encoding='utf-8') as f:json.dump(P,f,ensure_ascii=False,separators=(',',':'))
    os.replace(temp,run/'data44.json.gz')
    rows=[]
    for stage in ['text_only','joint']:
        groups=[g for g in plan if g['stage']==stage];indices=[i for g in groups for b in g['batches'] for i in b]
        rows.append(dict(stage=stage,n=len(indices),hours=sum(records[i]['seconds'] for i in indices)/3600,updates=len(groups)))
    jsave(run/'data_summary44.json',dict(n=len(records),hours=sum(r['seconds'] for r in records)/3600,
        min_seconds=min(r['seconds'] for r in records),max_seconds=max(r['seconds'] for r in records),
        duration_excluded_n=0,total_updates=len(plan),stages=rows,
        technically_padded_n=sum(r['model_samples']>math.ceil(r['frames']*24000/r['sample_rate']/480)*480 for r in records),
        note='All audited candidate rows used exactly once. Technical padding is not additional recorded speech. Total one epoch, not one epoch per stage.'))
    # The held-out benchmark is new, deterministic and source-balanced; no baseline ASR is run.
    import pyarrow.parquet as pq
    pf=pq.ParquetFile(C['validation_parquet']);meta=pf.read(columns=['transcription','source']).to_pandas()
    selected=[];train_texts={canonical_text(r['text']) for r in records}
    for source in sorted(meta.source.unique()):
        indices=[int(i) for i in meta.index if meta.loc[i,'source']==source]
        indices.sort(key=lambda i:hashlib.sha256((str(C['seed'])+'|'+str(source)+'|'+str(i)).encode()).hexdigest())
        if len(indices)<C['eval_per_source']:raise RuntimeError('Not enough held-out rows for '+str(source))
        selected.extend(indices[:C['eval_per_source']])
    desired=set(selected);rows={};offset=0;outdir=local/'evaluation';outdir.mkdir(exist_ok=True)
    for group in range(pf.num_row_groups):
        count=pf.metadata.row_group(group).num_rows
        if any(offset<=i<offset+count for i in desired):
            col=pf.read_row_group(group,columns=['audio']).column('audio')
            for i in desired:
                if not offset<=i<offset+count:continue
                raw=col[i-offset].as_py()['bytes'];y,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True);y=y.mean(1)
                if not len(y) or not np.isfinite(y).all():raise RuntimeError('Invalid held-out audio')
                ref=nfc(meta.iloc[i].transcription)
                if canonical_text(ref) in train_texts:raise RuntimeError('Held-out transcript appears in training candidate: row '+str(i))
                rows[i]=dict(sample_id=f'validation_{i:06d}',source=str(meta.iloc[i].source),reference=ref,seconds=len(y)/sr,raw_sha256=hashlib.sha256(raw).hexdigest())
        offset+=count
    evaluation=[rows[i] for i in selected]
    eid=digest([ {k:v for k,v in r.items() if k!='wav'} for r in evaluation])
    old=run/'evaluation44.json'
    if old.exists() and json.loads(old.read_text())['identity']!=eid:raise RuntimeError('Held-out identity changed')
    jsave(old,dict(identity=eid,records=evaluation,scope='New deterministic source-balanced held-out set; not claimed identical to historical dev300.'))

class AudioStore:
    def __init__(self,P,workers=2):
        self.P=P;self.fds={k:os.open(v,os.O_RDONLY) for k,v in P['tar_paths'].items()};self.pool=ThreadPoolExecutor(max_workers=workers)
    def read(self,index):
        r=self.P['records'][index];raw=os.pread(self.fds[r['tar']],r['size'],r['offset'])
        if hashlib.sha256(raw).hexdigest()!=r['audio_sha256']:raise RuntimeError('Raw audio identity mismatch: '+r['sample_id'])
        y,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True);y=y.mean(1)
        if not len(y) or not np.isfinite(y).all():raise RuntimeError('Invalid audio: '+r['sample_id'])
        if sr!=24000:
            g=math.gcd(sr,24000);y=resample_poly(y,24000//g,sr//g).astype('float32')
        length=effective_samples(len(y),24000,len(r['text']))
        y=np.pad(y,(0,max(0,length-len(y)))).astype('float32')
        return y,r['text']
    def batch(self,indices):return list(self.pool.map(self.read,indices))
    def close(self):
        self.pool.shutdown()
        for fd in self.fds.values():os.close(fd)
