import json,sys
from pathlib import Path
import torch
from common46 import sha,savept,jsave
C=json.loads(Path(sys.argv[1]).read_text());folder=Path(C['run'])/'B_shared4';r=json.loads((folder/'latest46.json').read_text());source=folder/r['file'];assert sha(source)==r['sha256']
name='midpoint62_weights';dest=folder/(name+'.pt');meta=folder/(name+'.json')
if not meta.exists():
    ck=torch.load(source,map_location='cpu',weights_only=False)
    savept(dest,dict(identity=ck['identity'],trained=ck['trained'],epoch=0,updates=r['updates'],incomplete_epoch=True,source_resume_sha256=r['sha256']))
    jsave(meta,dict(file=dest.name,sha256=sha(dest),phase_updates=r['updates'],epoch_completed=False,source_resume_sha256=r['sha256']))
else:assert sha(dest)==json.loads(meta.read_text())['sha256']
print('READY '+json.dumps(dict(midpoint_weights=str(dest),note='Incomplete epoch snapshot; not used as final evaluation.')),flush=True)
