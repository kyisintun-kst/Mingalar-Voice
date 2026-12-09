import sys,json,gc
from pathlib import Path
import torch
from common46 import sha,jsave,savept
C=json.loads(Path(sys.argv[1]).read_text());condition=sys.argv[2];tag=sys.argv[3];folder=Path(C['run'])/condition
is_update=tag.startswith('update')
if is_update:
    step=int(tag.removeprefix('update'));epoch=0;evaluation_folder=folder/f'evaluation_update{step:06d}'
else:
    epoch=int(tag);evaluation_folder=folder/f'evaluation_epoch{epoch:03d}'
metrics=json.loads((evaluation_folder/'summary46.json').read_text());dev=next(r for r in metrics if r['split']=='validation')
prior_path=folder/'best46.json';prior=json.loads(prior_path.read_text()) if prior_path.exists() else None
if not dev['ranking_eligible'] or (prior and dev['cer_pct']>=prior['metrics']['cer_pct']):sys.exit(0)
receipt=json.loads((folder/'latest46.json').read_text())
if is_update:assert receipt['updates']==step
else:assert receipt['epoch']==epoch and receipt['cursor']==0
assert sha(folder/receipt['file'])==receipt['sha256']
ck=torch.load(folder/receipt['file'],map_location='cpu',weights_only=False)
savept(folder/'best_weights46.pt',dict(identity=ck['identity'],trained=ck['trained'],epoch=epoch,evaluation_tag=tag,updates=receipt['updates'],metrics=dev))
jsave(prior_path,dict(identity=ck['identity'],file='best_weights46.pt',sha256=sha(folder/'best_weights46.pt'),epoch=epoch,evaluation_tag=tag,updates=receipt['updates'],metrics=dev))
