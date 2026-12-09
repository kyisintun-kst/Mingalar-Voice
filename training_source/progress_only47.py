import sys,json,hashlib,runpy,gc,inspect
from pathlib import Path

target=Path(sys.argv[1]);args=sys.argv[2:]
C=json.loads(Path(args[0]).read_text())
expected=C['source_hashes'].get(target.name)
assert expected and hashlib.sha256(target.read_bytes()).hexdigest()==expected,'Original worker code changed'
sys.path.insert(0,str(target.parent))
import common46

def emit(stage,n,total,**extra):
    print('TQDM47 '+json.dumps(dict(stage=stage,n=int(n),total=int(total),**extra)),flush=True)

stage=target.stem;total=C['train_eval_n']+C['validation_n'];observed={'rows':0,'started':False}
native_digest=common46.digest

def watched_digest(value):
    selected=(stage=='generate46' and isinstance(value,dict) and {'checkpoint','sample_id','prompt'}<=set(value)) or (
        stage=='asr46' and isinstance(value,dict) and {'wav','model','chunk'}<=set(value))
    if selected:
        # A new row starts only after the previous row has finished, including cache hits.
        emit(stage,observed['rows'],total)
        observed['rows']+=1
    return native_digest(value)

common46.digest=watched_digest
if stage=='train46':
    P=common46.load_protocol(C);sample_total=P['train_n']*C['epochs'];del P;gc.collect()
    import model46
    native_update=model46.update
    def watched_update(*args,**kwargs):
        caller=inspect.currentframe().f_back
        state=caller.f_globals.get('state',{});del caller
        before=int(state.get('seen',0))
        if not observed['started']:
            emit(stage,before,sample_total);observed['started']=True
        result=native_update(*args,**kwargs)
        emit(stage,before+result['n'],sample_total,loss=result['loss_sum']/result['n'])
        return result
    model46.update=watched_update

sys.argv=[str(target),*args]
ok=False
try:
    try:
        runpy.run_path(str(target),run_name='__main__')
        ok=True
    except SystemExit as exc:
        ok=exc.code in (None,0)
        raise
finally:
    if ok and stage in ('generate46','asr46'):
        emit(stage,total,total)
    common46.digest=native_digest
    if stage=='train46':model46.update=native_update
