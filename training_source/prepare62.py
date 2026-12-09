import sys,json,gzip,io,tarfile,hashlib,math,shutil,os
from pathlib import Path
import numpy as np,soundfile as sf
import pyarrow.parquet as pq
from common46 import sha,digest,jsave,nfc,canonical_text,effective_samples

def pcm(raw):
    y,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True);y=y.mean(1)
    assert len(y)>0 and np.isfinite(y).all(),'Invalid audio'
    return y,sr,hashlib.sha256(str((sr,len(y))).encode()+np.ascontiguousarray(y,dtype='<f4').tobytes()).hexdigest()
def text_key(pf):
    names=pf.schema_arrow.names
    for key in ['transcription','transcription_my','text']:
        if key in names:return key
    raise RuntimeError('No Myanmar transcription column')
def rows(path):
    pf=pq.ParquetFile(path);key=text_key(pf)
    assert {'audio','source'}<=set(pf.schema_arrow.names)
    index=0
    for batch in pf.iter_batches(batch_size=32,columns=['audio','source',key]):
        for r in batch.to_pylist():
            yield index,dict(source=str(r['source']),text=nfc(str(r[key] or '')),raw=(r['audio'] or {}).get('bytes'))
            index+=1

def prepare(C):
    run=Path(C['run']);local=Path(C['local']);dest=local/'tars/paired62.tar';dest.parent.mkdir(parents=True,exist_ok=True)
    train=Path(C['train_parquet']);val=Path(C['validation_parquet']);assert train.is_file() and val.is_file()
    input_hashes=dict(train=sha(train),validation=sha(val));protocol=run/'protocol46.json.gz'
    if protocol.exists():
        with gzip.open(protocol,'rt',encoding='utf-8') as f:old=json.load(f)
        assert old['input_hashes']==input_hashes and old['science']==C['science']
        if dest.is_file() and sha(dest)==old['tar_hashes'][dest.name]:print('READY '+json.dumps(old['summary']),flush=True);return
    forbidden_text=set();forbidden_bytes=set();forbidden_pcm=set()
    validation=[]
    for i,r in rows(val):
        assert r['raw'],f'Validation audio bytes missing: {i}'
        y,sr,h=pcm(r['raw']);forbidden_text.add(canonical_text(r['text']));forbidden_bytes.add(hashlib.sha256(r['raw']).hexdigest());forbidden_pcm.add(h)
        validation.append(dict(index=i,source=r['source'],text=r['text'],raw_sha256=hashlib.sha256(r['raw']).hexdigest()))
    B=json.loads((Path(C['evaluation_root62'])/'benchmark54.json').read_text())
    assert input_hashes['validation']==B['dev_parquet_sha256'],'Validation parquet byte identity mismatch'
    assert len(B['records'])==60 and B['identity']==C['benchmark_identity62']
    # Bind every fixed target to the actual validation parquet by identity, not text-only lookup.
    for t in B['records']:
        idx=int(t['sample_id'].split('_')[-1]);r=validation[idx]
        assert r['source']==t['source'] and r['text']==t['reference'] and r['raw_sha256']==t['raw_audio_sha256'],'Validation parquet differs from fixed dev60'
    assert shutil.disk_usage(local).free>train.stat().st_size+2*10**9,'Insufficient local disk for raw-audio tar cache'
    records=[];excluded=[];source_seen={};temporary=dest.with_suffix('.tmp');chars=set()
    with tarfile.open(temporary,'w',format=tarfile.USTAR_FORMAT) as archive:
        for idx,r in rows(train):
            if r['source'] not in ['fleurs','openslr']:continue
            source_seen[r['source']]=source_seen.get(r['source'],0)+1
            reason=None;raw=r['raw'];text=r['text'];y=None
            if not text.strip() or not raw:reason='empty_text_or_audio'
            elif canonical_text(text) in forbidden_text:reason='validation_text_overlap'
            else:
                try:
                    y,sr,h=pcm(raw)
                    if hashlib.sha256(raw).hexdigest() in forbidden_bytes:reason='validation_audio_bytes_overlap'
                    elif h in forbidden_pcm:reason='validation_decoded_audio_overlap'
                except Exception as e:reason='decode_failed:'+repr(e)
            if reason:excluded.append(dict(parquet_row=idx,source=r['source'],reason=reason));continue
            name=f'{idx:08d}.audio';m=tarfile.TarInfo(name);m.size=len(raw);archive.addfile(m,io.BytesIO(raw))
            records.append(dict(sample_id=f'train62_{idx:06d}',parquet_row=idx,source=r['source'],tar=dest.name,member=name,ordinal=len(records),size=len(raw),audio_sha256=hashlib.sha256(raw).hexdigest(),
                decoded_sha256=h,text=text,seconds=len(y)/sr,frames=len(y),sample_rate=sr,model_samples=effective_samples(len(y),sr,len(text))))
            chars.update(text)
    offsets={}
    with tarfile.open(temporary,'r:') as archive:
        for m in archive:offsets[m.name]=m.offset_data
    for r in records:r['offset']=offsets[r['member']]
    assert records and {'fleurs','openslr'}=={r['source'] for r in records},'Both training sources are required'
    tar_hash=sha(temporary);summary=dict(train_n=len(records),train_hours=sum(r['seconds'] for r in records)/3600,by_source={s:dict(n=sum(r['source']==s for r in records),hours=sum(r['seconds'] for r in records if r['source']==s)/3600) for s in ['fleurs','openslr']},source_rows_seen=source_seen,excluded_n=len(excluded),duration_filter=False,latin_filter=False,within_train_dedup=False,validation_overlap_checks='all validation text, raw bytes, native-rate decoded mono samples; near duplicates not certified')
    P=dict(records=records,train_n=len(records),training_characters=sorted(chars),science=C['science'],input_hashes=input_hashes,tar_hashes={dest.name:tar_hash},tar_paths={dest.name:str(dest)},summary=summary)
    P['identity']=digest({k:v for k,v in P.items() if k not in ['tar_paths','identity']})
    if protocol.exists():assert old['identity']==P['identity'],'Rebuilt protocol differs from saved one'
    os.replace(temporary,dest)
    if not protocol.exists():
        temp=protocol.with_suffix('.tmp')
        with gzip.open(temp,'wt',encoding='utf-8') as f:json.dump(P,f,ensure_ascii=False)
        os.replace(temp,protocol)
    jsave(run/'data_summary62.json',summary);jsave(run/'excluded62.json',excluded)
    print('READY '+json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':prepare(json.loads(Path(sys.argv[1]).read_text()))
