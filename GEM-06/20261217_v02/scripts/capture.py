"""Passive observation of inference outputs."""
import numpy as np
import json,torch
from contextlib import contextmanager
from unittest.mock import patch
from metrics import arr,optical
def read(p):return json.loads(p.read_bytes())
@contextmanager
def capture_cam(out,t):
 import gem.motion.pipeline as pipe
 fn=getattr(pipe,'compute_transl_full_cam',None)
 calls=[]
 def capture(*args,**kw):
  y=fn(*args,**kw)
  if args:calls.append(arr(args[0]).copy())
  return y
 if fn is None:
  yield
  return
 with patch.object(pipe,'compute_transl_full_cam',capture):
  yield
 if calls:np.save(out/(t+'_raw.npy'),calls[-1])
def dump_gv(job,t,path):
 d=torch.load(path,map_location='cpu',weights_only=False)
 p=d['smpl_params_incam']
 np.savez_compressed(job/('gv_'+t+'.npz'),x=arr(p['transl']).reshape(-1,3),rot=arr(p['global_orient']).reshape(-1,3),K=arr(d['K_fullimg']))
def dump_gem(job,rs):
 info=read(job/'prep.json');n=info['frames']
 out=job.parents[1]/'gemx'/job.name
 for t,r in zip('AB',rs):
  p=r['pred_soma_params_incam'];c=r['conditions']
  x=arr(p['transl']).reshape(n,3)
  K=arr(c['K_fullimg']).reshape(n,3,3)
  crop=arr(c['bbx_xys']).reshape(n,3)
  kp=arr(c['kp2d_native77'][0])
  m=arr(r['tracking']['observed_primary']).reshape(n).astype(bool)
  assert np.array_equal(m,read(job/'observation_masks.json')[t])
  raw=out/(t+'_raw.npy')
  cam=np.load(raw,allow_pickle=False).reshape(-1,3) if raw.exists() else np.empty((0,3))
  verified=len(cam)==n and np.isfinite(cam).all() and np.allclose(2*K[:,0,0]/(cam[:,0]*crop[:,2]+1e-9),x[:,2],rtol=2e-5,atol=1e-5)
  np.savez_compressed(job/('gem_'+t+'.npz'),x=x,rot=arr(p['global_orient']).reshape(n,3),K=K,crop=crop,kp=kp,m=m,cam=cam,verified=bool(verified))
def flow(job):
 p=read(job/'prep.json');rows=read(job/'tracks.json')
 boxes=np.asarray([[next((a['xyxy'] for a in f['tracker_output'] if a['track_id']==tid),[np.nan]*4) for f in rows] for tid in p['ids']],float)
 np.savez_compressed(job/'flow.npz',flow=optical(job,boxes,p),boxes=boxes)
if __name__=='__main__':
 import sys
 from pathlib import Path
 flow(Path(sys.argv[1]))
