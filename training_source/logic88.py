"""Exact-once full-data exposure milestones; no dataset subset sampler."""
def milestones88(records,plan):
    flat=[i for g in plan for b in g for i in b]
    assert sorted(flat)==list(range(len(records))),'Every selected training item must be visited exactly once'
    total=sum(r['seconds'] for r in records);cum=[];seconds=0.
    for g in plan:
        seconds+=sum(records[i]['seconds'] for b in g for i in b);cum.append(seconds)
    stops=[next(i+1 for i,v in enumerate(cum) if v>=total*f-1e-7) for f in [.25,.5,1.]]
    assert len(set(stops))==3,'Too few updates for distinct quarter/half/full evaluations'
    return [dict(label=label,stop_updates=u,recorded_audio_fraction=cum[u-1]/total) for label,u in zip(['quarter','half','full'],stops)]
