import sys,json
from pathlib import Path
import torch
from common46 import sha,savept,jsave
C=json.loads(Path(sys.argv[1]).read_text());epoch=int(sys.argv[2]);folder=Path(C['run'])/'B_shared4'
r=json.loads((folder/'latest46.json').read_text());assert r['epoch']==epoch and r['cursor']==0
source=folder/r['file'];assert sha(source)==r['sha256']
meta=folder/f'epoch{epoch:03d}_weights50.json';dest=folder/f'epoch{epoch:03d}_weights50.pt'
if meta.exists():
    old=json.loads(meta.read_text());assert old['source_resume_sha256']==r['sha256'] and sha(dest)==old['sha256']
else:
    ck=torch.load(source,map_location='cpu',weights_only=False);assert ck['identity']==r['identity']
    savept(dest,dict(identity=ck['identity'],trained=ck['trained'],epoch=epoch,updates=r['updates'],source_resume_sha256=r['sha256']))
    jsave(meta,dict(file=dest.name,sha256=sha(dest),epoch=epoch,updates=r['updates'],identity=r['identity'],source_resume_sha256=r['sha256']))
print('READY '+json.dumps(dict(saved_epoch=epoch,file=str(dest))),flush=True)
