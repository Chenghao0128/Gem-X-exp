"""Offline synthetic regression only; no inference."""
from pathlib import Path
import depth as d, tempfile,sys,os,json,hashlib,zipfile,ast
import numpy as np
v=d.D
queue=d.read(v/'manifests/queue.json')
rng=np.random.default_rng(234)
assert len(d.grid())==41 and len(set(d.grid()))==41
with tempfile.TemporaryDirectory(dir=v/'tmp') as tmp:
 d.D=Path(tmp);d.E=d.D/'evaluation';d.O=d.D/'optimization';d.G=d.D/'baseline/gvhmr'
 for p in (d.E,d.O,d.G,d.D/'manifests'):p.mkdir(parents=True)
 d.dump(d.D/'manifests/queue.json',queue)
 for i,row in enumerate(queue):
  p=d.G/row['clip_id'];p.mkdir()
  n=180;t=np.arange(n);K=np.tile(np.diag([1200.,1200.,1.]),(n,1,1))
  m=np.ones(n,bool)
  if i==1:m[60:115]=False
  xy=np.stack([30*np.sin(t/7),10*np.cos(t/4)],1)
  box=np.tile([[10,10,200,300],[210,10,400,300]],(n,1,1)).transpose(1,0,2)
  np.savez(p/'flow.npz',flow=np.stack([np.diff(xy,axis=0)]*2),boxes=box)
  for j,tag in enumerate('AB'):
   z=4+.55*np.sin(t/26)+.014*rng.normal(size=n)
   x=np.column_stack([(xy+j*50)*z[:,None]/1200,z])
   c=np.tile([200.,200.,400.],(n,1))
   np.savez(p/f'gv_{tag}.npz',x=x)
   np.savez(p/f'gem_{tag}.npz',x=x,K=K,kp=np.ones((n,77,3)),crop=c,m=m,cam=np.column_stack([6/z,xy]),verified=i!=3)
 rs=d.load(queue[1]);a=rs[0]
 for name in d.grid():
  y=d.apply(a,name);assert np.isfinite(y).all() and np.allclose(y[~a['m']],a['x'][~a['m']])
  if name.startswith(('B09','B10','B11')):assert np.allclose(d.project(y,K),d.project(a['x'],K))
 assert d.apply(d.load(queue[3])[0],'B10_3_0.9_4') is None
 assert np.allclose(d.clean(np.linspace(5,2,50),3),np.linspace(5,2,50))
 spike=np.ones(50)*4;spike[20]=5;assert d.clean(spike,3)[20]==4
 d.main()
 assert not d.read(d.E/'errors.json'),d.read(d.E/'errors.json')[:1]
 assert d.read(d.E/'summary.json')['paired']==30 and d.read(d.E/'summary.json')['test']==9
 assert d.read(d.E/'summary.json')['winner']
 assert not d.read(d.O/(queue[1]['clip_id']+'.json'))['accepted']
 before=[p.read_bytes() for p in sorted(d.O.iterdir())]
 d.main()
 assert before==[p.read_bytes() for p in sorted(d.O.iterdir())]
 print('Synthetic freeze, gap protection, projection, search, fallback, resume OK')
 source=(v/'scripts/worker.py').read_text(encoding='utf8')
 assert "                with capture_cam(out,tag):" in source
 assert "temp.parents[1]==OUT/'jobs'" in (v/'scripts/render.py').read_text()
 for f in (v/'scripts').glob('*.py'):ast.parse(f.read_bytes())
 assert b'\r' not in (v/'scripts/start.sh').read_bytes()
 with zipfile.ZipFile(v/'GEM06_night.zip') as z:
  for p,h in json.loads(z.read('manifests/hashes.json')).items():
   assert hashlib.sha256(z.read(p)).hexdigest()==h
 print('Archive OK')
