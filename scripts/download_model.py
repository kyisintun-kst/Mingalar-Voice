"""Download and verify the epoch3 GitHub Release asset; standard library only."""
import argparse,hashlib,json,os,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--repo',default='kyisintun-kst/Mingalar-Voice');p.add_argument('--out',default='checkpoints');a=p.parse_args()
m=json.loads((Path(__file__).resolve().parents[1]/'metadata/release_manifest.json').read_text())
headers={'Accept':'application/vnd.github+json'}
if os.getenv('GITHUB_TOKEN'):headers['Authorization']='Bearer '+os.environ['GITHUB_TOKEN']
u='https://api.github.com/repos/'+a.repo+'/releases/tags/epoch3-v1'
with urllib.request.urlopen(urllib.request.Request(u,headers=headers),timeout=60) as r:j=json.load(r)
asset=next(x for x in j['assets'] if x['name']==m['checkpoint'])
d=Path(a.out);d.mkdir(parents=True,exist_ok=True);dest=d/m['checkpoint'];temp=dest.with_suffix('.partial')
h=hashlib.sha256();size=0;headers['Accept']='application/octet-stream'
with urllib.request.urlopen(urllib.request.Request(asset['url'],headers=headers),timeout=300) as src,temp.open('wb') as f:
 for b in iter(lambda:src.read(8<<20),b''):f.write(b);h.update(b);size+=len(b)
if size!=m['bytes'] or h.hexdigest()!=m['sha256']:
 temp.unlink(missing_ok=True);raise RuntimeError('Checkpoint verification failed')
temp.replace(dest);print('Verified:',dest)
