import sys,json,gzip,hashlib,math,io,os
from pathlib import Path
import numpy as np,soundfile as sf,pandas as pd,pyarrow.parquet as pq
from scipy.signal import resample_poly
from common46 import sha,digest,jsave,canonical_text,epoch_plan
from logic88 import milestones88
A=json.loads(Path(sys.argv[1]).read_text());out=Path(A['out']);source=Path(A['source86']);parent=Path(A['parent']);C=A['training_config']
def readp(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return json.load(f)
old=readp(source/'protocol46.json.gz');clean=json.loads((out/'store_clean88.json').read_text())
assert old['input_identity86']==json.loads((source/'dataset_receipt86.json').read_text())['input_identity']
assert digest({k:v for k,v in old.items() if k not in ['identity','tar_paths']})==old['identity'],'86 data protocol identity changed'
books=[dict(r) for r in old['records'][:old['train_n']] if r['source'].startswith('audiobook_')]
assert len(books)==old['summary86']['audiobook_n'] and {r['source'] for r in books}=={'audiobook_book1','audiobook_book2','audiobook_book3'}
assert clean['train_n']==len(clean['records']) and {r['source'] for r in clean['records']}=={'fleurs','openslr'}
assert old['science']['asr_csv_sha256']==json.loads((source/'config86.json').read_text())['science']['asr_csv_sha256']
B=json.loads(Path(A['benchmark']).read_text());assert B['identity']==A['benchmark_identity'] and len(B['records'])==60
val=Path(A['validation_parquet']);assert sha(val)==B['dev_parquet_sha256'],'Validation parquet changed'
forbidden_text=set();forbidden_raw=set();forbidden_pcm=set()
def pcmhash(y):return hashlib.sha256(np.asarray(y,dtype='<f4').tobytes()).hexdigest()
def decode(raw):
    y,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True);y=y.mean(1)
    assert len(y)>0 and np.isfinite(y).all()
    if sr!=24000:
        g=math.gcd(sr,24000);y=resample_poly(y,24000//g,sr//g).astype('float32')
    return y
pf=pq.ParquetFile(val);key=next(k for k in ['transcription','transcription_my','text'] if k in pf.schema_arrow.names)
for batch in pf.iter_batches(batch_size=16,columns=[key,'audio']):
    for r in batch.to_pylist():
        forbidden_text.add(canonical_text(str(r[key] or '')));raw=(r['audio'] or {}).get('bytes')
        if raw:forbidden_raw.add(hashlib.sha256(raw).hexdigest());forbidden_pcm.add(pcmhash(decode(raw)))
for t in B['records']:forbidden_text.add(canonical_text(t['reference']));forbidden_raw.add(t['raw_audio_sha256'])
# Keep every eligible audiobook segment and every archived clean train row, no replay ratio.
records=books+[dict(r,sample_id='fullclean88_'+r['sample_id'],label_origin='dataset_transcript') for r in clean['records']]
assert len({r['sample_id'] for r in records})==len(records)
tar_paths={};tar_hashes={}
for protocol in [old,clean]:
    for name,h in protocol['tar_hashes'].items():
        if name in tar_hashes:assert tar_hashes[name]==h,'Tar-name collision'
        file=Path(protocol['tar_paths'][name]);assert file.is_file() and sha(file)==h,'Cached tar changed'
        tar_paths[name]=str(file);tar_hashes[name]=h
for i,r in enumerate(records,1):
    assert r['text'].strip() and canonical_text(r['text']) not in forbidden_text,'Empty text or heldout overlap: '+r['sample_id']
    assert r['audio_sha256'] not in forbidden_raw,'Heldout raw overlap: '+r['sample_id']
    with Path(tar_paths[r['tar']]).open('rb') as inp:inp.seek(r['offset']);raw=inp.read(r['size'])
    assert hashlib.sha256(raw).hexdigest()==r['audio_sha256'],'Cached row binding differs: '+r['sample_id']
    assert pcmhash(decode(raw)) not in forbidden_pcm,'Heldout PCM overlap: '+r['sample_id']
    if i%100==0 or i==len(records):print('PROGRESS73 '+json.dumps(dict(n=i,total=len(records))),flush=True)
plan=epoch_plan(records,C,0);stops=milestones88(records,plan)
summary=dict(audiobook_n=len(books),clean_n=clean['train_n'],unique_samples=len(records),updates=len(plan),source_hours={s:sum(r['seconds'] for r in records if r['source']==s)/3600 for s in sorted({r['source'] for r in records})},source_samples={s:sum(r['source']==s for r in records) for s in sorted({r['source'] for r in records})},total_hours=sum(r['seconds'] for r in records)/3600,milestones=stops,no_audio_reextraction=True,no_replay_percentage=True,excluded_empty_in_original86=old['summary86'].get('excluded_empty_n'),note='Full archived FLEURS/OpenSLR train plus all nonempty successful full-book ASR segments in86; every selected item once. Exact text/raw/24k PCM heldout checks. Original book ASR errors retained; neither semantic/speaker-disjointness nor transcript correctness is certified.')
P=dict(records=records,train_n=len(records),training_characters=sorted({c for r in records for c in r['text']}),tar_paths=tar_paths,tar_hashes=tar_hashes,plan88=plan,milestones88=stops,summary88=summary,source_protocol_sha88=sha(source/'protocol46.json.gz'),clean_protocol_sha88=sha(parent/'protocol46.json.gz'),science=C['science'])
P['identity']=digest({k:v for k,v in P.items() if k!='tar_paths'});file=out/'protocol46.json.gz'
if file.exists():
    prior=readp(file);assert prior['identity']==P['identity'],'Data/config changed; use a new RUN_NAME88'
# Paths are runtime-local and do not enter identity. Refresh them after verified restore.
temp=file.with_suffix('.tmp')
with gzip.open(temp,'wt',encoding='utf-8') as f:json.dump(P,f,ensure_ascii=False)
os.replace(temp,file)
jsave(out/'mixture_summary88.json',summary)
pd.DataFrame(records).to_csv(out/'training_manifest88.csv',index=False,encoding='utf-8-sig')
print('DONE73 '+json.dumps(summary),flush=True)
