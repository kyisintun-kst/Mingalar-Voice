import sys,json
from pathlib import Path
import torch
from data44 import sha,jsave
A=json.loads(Path(sys.argv[1]).read_text());file=Path(A['checkpoint']);assert sha(file)==A['sha256']
ck=torch.load(file,map_location='cpu',weights_only=False)
assert ck['identity']==A['identity'] and ck['epoch']==3 and isinstance(ck['trained'],dict) and ck['trained']
assert isinstance(ck['updates'],int)
jsave(Path(A['out']),dict(identity=ck['identity'],epoch=3,updates=ck['updates'],sha256=A['sha256'],trainable_tensors=len(ck['trained']),note='Original new50h_epoch3 weights preserved in frozen_base_epoch3_62.pt; no FLEURS/OpenSLR epoch2 weights loaded for this training branch'))
print('DONE73 '+json.dumps(dict(start_model='new50h_epoch3',epoch=3,updates=ck['updates'],trainable_tensors=len(ck['trained']))),flush=True)
