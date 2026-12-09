import sys,json
from pathlib import Path
import pyarrow.parquet as pq
from common46 import sha,jsave
A=json.loads(Path(sys.argv[1]).read_text());ROOT=Path(A['root']);B=json.loads(Path(A['benchmark']).read_text())
def resolve(kind,override):
    if override:
        path=Path(override);assert path.is_file(),path;return path
    guesses=[]
    old=Path(A['parent_validation']);guesses += [old if kind=='validation' else old.with_name(old.name.replace('validation','train'))]
    for directory in [ROOT/'data',ROOT/'class_challenge_parquet',old.parent]:
        if directory.is_dir():guesses.extend(p for p in directory.rglob('*.parquet') if kind in p.name.lower() and not any(x in p.name.lower() for x in ['english','korean']))
    valid=[];seen=set()
    for path in guesses:
        if not path.is_file() or str(path.resolve()) in seen:continue
        seen.add(str(path.resolve()))
        try:
            names=set(pq.ParquetFile(path).schema_arrow.names)
            if {'audio','source'}<=names and names&{'transcription','transcription_my','text'}:valid.append(path)
        except Exception:pass
    if kind=='validation':valid=[p for p in valid if sha(p)==B['dev_parquet_sha256']]
    assert valid,f'{kind} Myanmar Parquet를 찾지 못했습니다. 맨 위 {kind.upper()}_PARQUET_OVERRIDE에 실제 파일 경로를 입력하세요.'
    hashes={str(p):sha(p) for p in valid}
    assert len(set(hashes.values()))==1,f'{kind} 후보가 여러 종류입니다. override에 실제 경로를 지정하세요: {hashes}'
    return valid[0]
train=resolve('train',A['train_override']);val=resolve('validation',A['validation_override'])
assert sha(val)==B['dev_parquet_sha256'];assert train.resolve()!=val.resolve()
jsave(A['out'],dict(train_parquet=str(train),validation_parquet=str(val),train_sha256=sha(train),validation_sha256=sha(val)))
print('READY '+json.dumps(dict(train=str(train),validation=str(val)),ensure_ascii=False),flush=True)
