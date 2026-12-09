import json,gzip,hashlib,unicodedata,math,re
from pathlib import Path
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def jsave(path,obj):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)
def norm(s):return ''.join(c for c in unicodedata.normalize('NFC',s) if not c.isspace())
def readp(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return json.load(f)
def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):new.append(min(new[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=new
    return row[-1]
def completed_epoch(ck):
    state=ck.get('state',{})
    if state and (state.get('cursor',0)!=0 or state.get('epoch_seen',0)!=0):return None
    return ck.get('epoch',state.get('epoch'))
def choose_rows(meta,per_source,seed):
    sources=['fleurs','mig-burmese-audio-transcription','openslr'];chosen=[]
    assert set(sources)<=set(meta.source),f'Expected sources: {sources}'
    for source in sources:
        indices=[int(i) for i in meta.index if meta.loc[i,'source']==source]
        indices.sort(key=lambda i:hashlib.sha256(f'{seed}|{source}|{i}'.encode()).hexdigest())
        assert len(indices)>=per_source
        chosen.extend(indices[:per_source])
    return chosen
def repeat_candidate(text):
    words=text.split()
    for width in [1,2,3]:
        for start in range(max(0,len(words)-width*5+1)):
            block=words[start:start+width]
            if all(words[start+j*width:start+(j+1)*width]==block for j in range(5)):return True
    return False
def score_rows(rows,targets):
    assert len({r['sample_id'] for r in rows})==len(rows)
    lookup={r['sample_id']:r for r in rows};assert set(lookup)=={r['sample_id'] for r in targets}
    result=[]
    for t in targets:
        r=lookup[t['sample_id']];assert r['reference']==t['reference']
        hyp=r.get('prediction','') if r['status']=='ok' else ''
        a,b=norm(t['reference']),norm(hyp);assert a
        result.append(dict(r,source=t['source'],errors=distance(a,b),characters=len(a),cer_pct=100*distance(a,b)/len(a),
            has_latin=bool(re.search('[A-Za-z]',t['reference'])),prediction_characters=len(b),
            asr_repeat_candidate=repeat_candidate(hyp),asr_length_ratio=len(b)/len(a)))
    summaries=[]
    for source in ['all']+sorted({r['source'] for r in result}):
        group=[r for r in result if source=='all' or r['source']==source]
        errors=sum(r['errors'] for r in group);chars=sum(r['characters'] for r in group)
        summaries.append(dict(source=source,n=len(group),cer_pct=100*errors/chars,character_errors=errors,reference_characters=chars,
            failed=sum(r['status']!='ok' for r in group),empty=sum(not r.get('prediction','') for r in group),
            ranking_eligible=all(r['status']=='ok' for r in group),asr_repeat_candidates=sum(r['asr_repeat_candidate'] for r in group),
            largest_sentence_error_share_pct=100*max(r['errors'] for r in group)/max(1,errors)))
    return result,summaries
