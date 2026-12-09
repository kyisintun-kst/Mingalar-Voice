"""Reuse exact cached audio bytes; no audio re-extraction or re-encoding."""
import os,sys,json,gzip,hashlib,shutil
from pathlib import Path
from data44 import sha,jsave
A=json.loads(Path(sys.argv[1]).read_text());source=Path(A['source86']);local=Path(A['local']);out=Path(A['out'])
with gzip.open(source/'protocol46.json.gz','rt',encoding='utf-8') as f:old=json.load(f)
for name,expected in old['tar_hashes'].items():
    assert Path(name).name==name
    target=Path(old['tar_paths'][name]);assert str(target).startswith('/content/') and not str(target).startswith('/content/drive/'),'Expected runtime-local tar'
    if target.is_file() and sha(target)==expected:continue
    backup=source/'dataset_cache86';packed=backup/(name+'.gz');receipt=backup/'backup87.json'
    assert packed.is_file() and receipt.is_file(),f'24k tar 캐시가 없습니다: {target}\n87번 무손실 백업을 복원하거나,86번의 데이터 준비만 다시 실행해야 합니다.88번은 오디오북을 몰래 재추출하지 않습니다.'
    m=json.loads(receipt.read_text());assert m['protocol_identity']==old['identity'] and m['tar_sha256']==expected and sha(packed)==m['gzip_sha256']
    assert not target.exists(),'Different local tar exists; no overwrite: '+str(target)
    target.parent.mkdir(parents=True,exist_ok=True);assert shutil.disk_usage(target.parent).free>m['tar_bytes']+500_000_000
    temp=target.with_name(target.name+'.restore88.partial');h=hashlib.sha256();count=0
    with gzip.open(packed,'rb') as inp,temp.open('wb') as dest:
        for block in iter(lambda:inp.read(8<<20),b''):
            dest.write(block);h.update(block);count+=len(block);print('PROGRESS73 '+json.dumps(dict(n=count,total=m['tar_bytes'])),flush=True)
    assert count==m['tar_bytes'] and h.hexdigest()==expected
    os.replace(temp,target)
# Locate the original full clean tar without duplicating it.
parent=Path(A['parent']);PC=json.loads((parent/'config63.json').read_text())
with gzip.open(parent/'protocol46.json.gz','rt',encoding='utf-8') as f:clean=json.load(f)
locations={};hints={}
qfile=out/'store_clean88.json'
if qfile.exists():hints=json.loads(qfile.read_text()).get('tar_paths',{})
for name,expected in clean['tar_hashes'].items():
    candidates=[Path(hints.get(name,'')),Path(clean['tar_paths'].get(name,'')),local/'tars'/name]
    candidates+=list(Path('/content').glob('wavegen*_work/tars/'+name))+list(Path('/content').glob('wavegen*_work/*/native/tars/'+name))
    candidates += [Path(x)/name for x in PC.get('reuse_tar_roots51',[])]
    for file in candidates:
        if file.is_file() and sha(file)==expected:locations[name]=str(file);break
    assert name in locations,f'Full FLEURS/OpenSLR tar missing: {name}. Run clean cache recovery cell before mixture preparation.'
jsave(out/'store_clean88.json',dict(clean,tar_paths=locations))
print('DONE73 '+json.dumps(dict(audiobook_tar_reused=True,full_clean_train_samples=clean['train_n'],clean_tar_reused=True,new_audio_extraction=False)),flush=True)
