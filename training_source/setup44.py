import os,sys,json,subprocess,shutil
from pathlib import Path
C=json.loads(Path(sys.argv[1]).read_text());local=Path(C['local']);run=Path(C['run']);local.mkdir(parents=True,exist_ok=True)
uv=shutil.which('uv')
if not uv:
    subprocess.run([sys.executable,'-m','pip','install','uv'],check=True);uv=shutil.which('uv')
if not uv:raise RuntimeError('uv installation failed')
python=Path(C['python']);env=python.parent.parent
if not python.is_file():subprocess.run([uv,'venv','--python','3.11',str(env)],check=True)
constraints=local/'constraints44.txt'
constraints.write_text('torch==2.8.0+cu128\ntorchaudio==2.8.0+cu128\nnumpy==1.26.4\npyarrow==20.0.0\n')
def install(packages,options=()):
    subprocess.run([uv,'pip','install','--python',str(python),'-c',str(constraints),*options,*packages],check=True)
install(['torch==2.8.0','torchaudio==2.8.0'],['--index-url','https://download.pytorch.org/whl/cu128'])
probe="import torch; assert torch.cuda.is_available(),'No GPU'; print(torch.cuda.get_device_name()); print(torch.ones(16,device='cuda').sum().item())"
if C.get('network_precision','bf16')=='bf16':probe+="; assert torch.cuda.is_bf16_supported(),'BF16 GPU required by config'"
subprocess.run([str(python),'-c',probe],check=True)
install(['numpy==1.26.4','scipy==1.15.3','soundfile==0.13.1','pandas==2.2.3','pyarrow==20.0.0',
    'huggingface_hub==0.36.2','safetensors','omegaconf==2.3.0','hydra-core==1.3.2','accelerate==1.6.0',
    'einops==0.8.2','x-transformers==2.11.24','torchdiffeq','librosa==0.10.2.post1','rjieba','pypinyin',
    'matplotlib==3.9.4','pydantic==2.10.6','tqdm','setuptools==78.1.0','wheel'])
subprocess.run([uv,'pip','check','--python',str(python)],check=True)
repo=Path(C['repo'])
if not (repo/'.git').is_dir():subprocess.run(['git','clone','--no-checkout','https://github.com/sh-lee-prml/WaveGen.git',str(repo)],check=True)
subprocess.run(['git','-C',str(repo),'checkout','--detach',C['code_revision']],check=True)
subprocess.run([str(python),str(local/'assets44.py'),sys.argv[1]],check=True)
with (run/'packages44.txt').open('w') as out:subprocess.run([uv,'pip','freeze','--python',str(python)],stdout=out,check=True)
