import sys,json,shutil
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
from safetensors import safe_open
from data44 import sha,jsave
C=json.loads(Path(sys.argv[1]).read_text());local=Path(C['local']);run=Path(C['run'])
names=['model_1400000.safetensors','WaveGen_VSpec.yaml','vocab.txt'];required=['WaveGen_VSpec/'+n for n in names]
folder=local/'pretrained';folder.mkdir(exist_ok=True);paths={}
source=Path(C['pretrained_dir']) if C.get('pretrained_dir') else None
entries=None
if source is None:
    info=HfApi().model_info(C['model_id'],revision=C['model_revision'],files_metadata=True)
    entries={x.rfilename:x for x in info.siblings}
    if not all(n in entries for n in required):raise RuntimeError('Requested model files missing on Hub')
for rel,name in zip(required,names):
    if source is not None:
        origin=source/rel
        if not origin.is_file():origin=source/name
        if not origin.is_file():raise FileNotFoundError(str(origin))
        dest=folder/name
        if origin.resolve()!=dest.resolve():
            if not dest.exists() or sha(dest)!=sha(origin):shutil.copy2(origin,dest)
    else:
        dest=Path(hf_hub_download(repo_id=C['model_id'],revision=C['model_revision'],filename=rel,local_dir=str(folder)))
        size=entries[rel].size
        if size is not None and dest.stat().st_size!=size:raise RuntimeError('Asset size mismatch: '+rel)
    paths[rel]=str(dest)
with safe_open(paths[required[0]],framework='pt',device='cpu') as f:
    if not list(f.keys()):raise RuntimeError('Empty checkpoint')
report=dict(paths=paths,hashes={rel:sha(p) for rel,p in paths.items()},
    requested_revision=C['model_revision'],provenance='user_supplied_assets' if source else 'pinned_hub_revision')
old=run/'assets44.json'
if old.exists():
    previous=json.loads(old.read_text())
    if previous['hashes']!=report['hashes']:raise RuntimeError('Pretrained asset bytes changed; use a new RUN_NAME')
jsave(old,report)
