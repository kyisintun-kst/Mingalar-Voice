import sys,json,gzip,io,tarfile,hashlib,os,shutil
from pathlib import Path
import pyarrow.parquet as pq
from common46 import sha,jsave,nfc
A=json.loads(Path(sys.argv[1]).read_text());parent=Path(A['parent']);out=Path(A['out']);local=Path(A['local']);PC=json.loads((parent/'config63.json').read_text())
with gzip.open(parent/'protocol46.json.gz','rt',encoding='utf-8') as f:P=json.load(f)
records=P['records'][:P['train_n']];assert len(records)==len(P['records']),'Unexpected validation rows in train-only protocol'
assert {'fleurs','openslr'}=={r['source'] for r in records}
# Reuse exact bytes in place; no duplicate clean tar copy.
reuse_file=Path(A['source86'])/'store_clean86.json'
reuse=json.loads(reuse_file.read_text()).get('tar_paths',{}) if reuse_file.exists() else {}
locations={}
for name,expected in P['tar_hashes'].items():
    candidates=[Path(reuse.get(name,'')),Path(P['tar_paths'].get(name,'')),local/'tars'/name]+[Path(x)/name for x in PC.get('reuse_tar_roots51',[])]+list(Path('/content').glob('wavegen*_work/tars/'+name))+list(Path('/content').glob('wavegen*_work/*/native/tars/'+name))
    for file in candidates:
        if file.is_file() and sha(file)==expected:
            locations[name]=str(file);break
if len(locations)<len(P['tar_hashes']):
    assert len(P['tar_hashes'])==1,'Only native paired62.tar reconstruction is implemented'
    train=Path(A.get('train_override') or PC['train_parquet']);assert train.is_file(),str(train)
    assert sha(train)==P['input_hashes']['train'],'Wrong training parquet bytes'
    name=next(iter(P['tar_hashes']));dest=local/'tars'/name;dest.parent.mkdir(exist_ok=True);temp=dest.with_suffix('.tmp')
    wanted={r['parquet_row']:r for r in records};raws={};index=0;pf=pq.ParquetFile(train)
    key=next(k for k in ['transcription','transcription_my','text'] if k in pf.schema_arrow.names)
    for batch in pf.iter_batches(batch_size=32,columns=['audio','source',key]):
        for row in batch.to_pylist():
            idx=index;index+=1
            if idx not in wanted:continue
            r=wanted[idx];raw=(row['audio'] or {}).get('bytes')
            assert row['source']==r['source'] and nfc(str(row[key] or ''))==r['text']
            assert hashlib.sha256(raw).hexdigest()==r['audio_sha256']
            raws[idx]=raw
        if len(raws)==len(wanted):break
    assert len(raws)==len(wanted)
    with tarfile.open(temp,'w',format=tarfile.USTAR_FORMAT) as tf:
        for r in records:
            raw=raws.pop(r['parquet_row']);m=tarfile.TarInfo(r['member']);m.size=len(raw);tf.addfile(m,io.BytesIO(raw))
    assert sha(temp)==P['tar_hashes'][name],'Rebuilt tar bytes differ from original protocol'
    os.replace(temp,dest);locations[name]=str(dest)
Q=dict(P,tar_paths=locations);jsave(out/'store_clean88.json',Q)
print('DONE73 '+json.dumps(dict(clean_cache_ready=True,samples=len(records))),flush=True)
