"""GEM-06 B comparison. Sources stay read-only. No meshes and no model installation."""
import sys,os,time,json,csv,tempfile,subprocess,shutil,hashlib,random,runpy,copy
from pathlib import Path
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=Path('/opt/hhi')
P=BASE/'projects/GEM-X'
G=BASE/'projects/GVHMR'
PIPE=G/'inputs/batch_hhi/batch_two_person.py'
YOLO=G/'inputs/checkpoints/yolo/yolov8x.pt'
D=HERE.parent
ROOT=D/'baseline/gvhmr'
PY={k:str(BASE/'envs'/k/'bin/python') for k in ('gemx','gvhmr')}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,obj):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1))
    temp.replace(p)
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
check=require
QUEUE=read(D/'manifests/queue.json')
EXPECTED={}
def source(x):return D/'inputs'/x['filename']
def select(rows):
    scores={}
    for row in rows:
        for t in row['tracker_output']:
            x,y,u,v=t['xyxy']
            k=t['track_id']
            scores[k]=scores.get(k,0)+(u-x)*(v-y)
    top=sorted(scores,key=scores.get,reverse=True)[:2]
    if len(top)<2:return None
    selected={tag:{} for tag in 'AB'}
    for i,row in enumerate(rows):
        for t in row['tracker_output']:
            if t['track_id'] in top:
                selected['AB'[top.index(t['track_id'])]][i]=t
    return top,selected

def tracking(x,job):
    import torch,cv2
    from ultralytics import YOLO as Detector
    src=source(x)
    dst=job/'input_30fps.mp4'
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-ss',str(x['start']),'-i',str(src),'-t',str(x['duration']),'-an','-vf',
        'fps=30,scale=min(1280\\,iw):-2','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(dst)],check=True)
    cap=cv2.VideoCapture(str(dst))
    w,h=int(cap.get(3)),int(cap.get(4))
    model=Detector(str(YOLO))
    rows=[]
    while True:
        ok,f=cap.read()
        if not ok:break
        pred=model.track(f,persist=True,tracker='bytetrack.yaml',classes=[0],conf=.1,iou=.7,imgsz=640,device=0,verbose=False)[0].boxes
        tr=[]
        if pred.id is not None:
            for box,score,tid in zip(pred.xyxy.tolist(),pred.conf.tolist(),pred.id.tolist()):
                if box[2]>box[0] and box[3]>box[1]:
                    tr.append(dict(track_id=int(tid),xyxy=box,confidence=score))
        rows.append(dict(frame=len(rows),tracker_output=tr,post_nms_detections=[],decoded_bgr_sha256=hashlib.sha256(f.tobytes()).hexdigest()))
    cap.release()
    n=len(rows)
    require(n>0 and abs(n-float(x['duration'])*30)<6,'unexpected normalized length')
    write(job/'tracks.json',rows)
    write(job/'manifest.json',dict(source_relative_path=x['filename'],signature=dict(camera='static',source_sha256=x['sha256'],max_side=1280),
        source_metadata=dict(fps=float(x['fps']),duration_seconds=float(x['duration'])),processed_metadata=dict(width=w,height=h,frames=n,fps=30.,duration_seconds=n/30)))
    result=select(rows)
    record=dict(frames=n,width=w,height=h,video_hash=sha(dst),track_hash=sha(job/'tracks.json'),both=0,ids=[],note='Tracker output only. Pre-association detections not exported.')
    if result:
        ids,assigned=result
        history,masks,provenance,summary=job_state(rows,assigned)
        torch.save(history,job/'tracking_history.pt')
        for name,obj in [('observation_masks',masks),('track_provenance',provenance),('tracking_summary',summary)]:write(job/(name+'.json'),obj)
        record.update(ids=ids,both=sum(a and b for a,b in zip(masks['A'],masks['B'])),counts=[sum(masks[t]) for t in 'AB'])
    write(job/'prep.json',record)

import torch
def aa_to_rotmat(aa):
    aa = np.asarray(aa, dtype=np.float64)
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    small = theta < 1e-8
    axis = np.where(small, 0.0, aa / np.where(small, 1.0, theta))
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c, s = np.cos(theta[..., 0]), np.sin(theta[..., 0])
    C = 1.0 - c
    R = np.zeros((len(aa), 3, 3), dtype=np.float64)
    R[:, 0, 0] = c + x*x*C;   R[:, 0, 1] = x*y*C - z*s; R[:, 0, 2] = x*z*C + y*s
    R[:, 1, 0] = y*x*C + z*s; R[:, 1, 1] = c + y*y*C;   R[:, 1, 2] = y*z*C - x*s
    R[:, 2, 0] = z*x*C - y*s; R[:, 2, 1] = z*y*C + x*s; R[:, 2, 2] = c + z*z*C
    return R

def rot_delta_deg(aa):
    R = aa_to_rotmat(aa)
    tr = np.sum(R[:-1] * R[1:], axis=(1, 2))
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))

def auto_l2_gate_v11(vp_np):
    T = len(vp_np)
    bad = np.zeros((T, 17), dtype=bool)
    full17 = np.zeros(T, dtype=bool)

    # Part A: Arm collapse (<25px) + single-joint teleport (>35px) + bridge (<=12f)
    for l_idx, r_idx in ((7, 8), (9, 10)):
        dist = np.linalg.norm(vp_np[:, l_idx, :2] - vp_np[:, r_idx, :2], axis=1)
        col = dist < 25.0
        l_lower = vp_np[:, l_idx, 2] <= vp_np[:, r_idx, 2]
        bad[:, l_idx] |= (col & l_lower)
        bad[:, r_idx] |= (col & (~l_lower))
    for j in (5, 6, 7, 8, 9, 10):
        st = np.linalg.norm(np.diff(vp_np[:, j, :2], axis=0), axis=1)
        for f in np.where(st > 35.0)[0] + 1:
            bad[max(0, f-1):min(T, f+2), j] = True
    for j in (5, 6, 7, 8, 9, 10):
        idx = np.where(bad[:, j])[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a <= 12:
                bad[a:b+1, j] = True

    # Part B (v1.1 turn-exempt): shoulder/hip flip-flop (<=18f) OR flip with torso teleport (>35px)
    torso_step = np.zeros(T, dtype=np.float64)
    for j in (5, 6, 11, 12):
        st = np.linalg.norm(np.diff(vp_np[:, j, :2], axis=0), axis=1)
        torso_step[1:] = np.maximum(torso_step[1:], st)

    for l_idx, r_idx in ((5, 6), (11, 12)):
        dx = vp_np[:, l_idx, 0] - vp_np[:, r_idx, 0]
        valid = np.where((vp_np[:, l_idx, 2] > 0.35) & (vp_np[:, r_idx, 2] > 0.35) & (np.abs(dx) > 10.0))[0]
        if len(valid) < 2:
            continue
        signs = np.sign(dx[valid])
        flip_events = []
        for k in range(1, len(valid)):
            if signs[k] != signs[k-1] and (valid[k] - valid[k-1]) <= 15:
                flip_events.append((int(valid[k-1]), int(valid[k])))
        for i_ev, (fa, fb) in enumerate(flip_events):
            if i_ev + 1 < len(flip_events) and (flip_events[i_ev + 1][1] - fa) <= 18:
                full17[max(0, fa - 3):min(T, flip_events[i_ev + 1][1] + 5)] = True
            if torso_step[max(0, fa - 2):min(T, fb + 3)].max() > 35.0:
                full17[max(0, fa - 3):min(T, fb + 5)] = True

    bad[full17, :] = True
    out = vp_np.copy()
    out[bad, 2] = 0.0
    return out, bad, full17

def eval_hmr(pt_path):
    res = torch.load(pt_path, map_location="cpu",weights_only=False)
    bp = res["smpl_params_incam"]["body_pose"].numpy().reshape(-1, 21, 3)
    go = res["smpl_params_incam"]["global_orient"].numpy()
    go_d = rot_delta_deg(go)
    arm_d = np.max([np.linalg.norm(np.diff(bp[:, i, :], axis=0), axis=1) for i in (15,16,17,18,19,20)], axis=0)
    return {
        "go_max": float(go_d.max()),
        "arm_max": float(arm_d.max()),
        "arm_p99": float(np.percentile(arm_d, 99)),
    }

def check_gate(mb, ma):
    regressed = (ma["go_max"] > mb["go_max"] * 1.05 + 0.5) or (ma["arm_max"] > mb["arm_max"] * 1.05 + 0.01)
    improved = (ma["go_max"] < mb["go_max"] * 0.90) or (ma["arm_max"] < mb["arm_max"] * 0.90) or (ma["arm_p99"] < mb["arm_p99"] * 0.90)
    if regressed:
        return "FALLBACK(reg)"
    if improved:
        return "ACCEPT"
    return "FALLBACK(noop)"

def modify(inputs,edits,method):
    x,b,mask,tid=inputs
    y=x.copy()
    vis=visible(x,b)
    log=[]
    for j,i,left,right in edits:
        require(left<i<right and mask[j,left:right+1].all() and len(set(tid[j,left:right+1]))==1,'Unsafe bridge')
        t=(i-left)/(right-left)
        xy=(1-t)*x[j,left,:,:2]+t*x[j,right,:,:2]
        # Remove visible observations for suspect person-frames, restore only supported joints.
        use=vis[j,i]
        y[j,i,use,2]=0
        keep=use&vis[j,left]&vis[j,right]&(np.abs(xy-b[j,i,:2])<=b[j,i,2]/2).all(-1)
        if method=='mask': keep[:]=False
        y[j,i,keep,:2]=xy[keep]
        y[j,i,keep,2]=np.minimum(x[j,left,keep,2],x[j,right,keep,2])
        log.append(dict(person='AB'[j],frame=i,anchors=[left,right],masked=int((use&~keep).sum()),interpolated=int(keep.sum())))
    return y,log
# Archive-backed no-render entrypoint. Do not import the historical 34-job driver.
DEMO=BASE/'work/p02_full34_eval_20261211/demo_norender.py'
GATE=BASE/'work/p02_full34_eval_20261211/run_full34_v11.py'
def gv(job,tag):
    import torch,types
    os.chdir(G)
    sys.path.insert(0,str(G))
    random.seed(0);np.random.seed(0);torch.manual_seed(0)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    worker=runpy.run_path(str(PIPE),run_name='gvhmr_batch_api')['infer_job']
    def launch(path,run_name):
        require(Path(path).resolve()==(G/'tools/demo/demo.py').resolve(),'Unexpected demo')
        if '--verbose' in sys.argv:sys.argv.remove('--verbose')
        return runpy.run_path(str(DEMO),run_name=run_name)
    worker.__globals__['runpy']=types.SimpleNamespace(run_path=launch)
    worker(job,tag,'static')
    path=prediction(job,tag)
    checked_prediction(path,read(job/'prep.json')['frames'])
    p=torch.load(path,map_location='cpu',weights_only=False)['smpl_params_incam']
    from capture import dump_gv
    dump_gv(job,tag,path)
    write(job/(tag+'.json'),dict(sha=sha(path),metrics=motion_metrics(p,read(job/'observation_masks.json')[tag])))

def gate_gv(job,tag):
    import torch
    base=prediction(job,tag)
    require(sha(base)==read(job/(tag+'.json'))['sha'],'Base changed')
    n=read(job/'prep.json')['frames']
    vp=base.parent/'preprocess/vitpose.pt'
    before_hash=sha(vp)
    kp=torch.load(vp,map_location='cpu',weights_only=False).numpy()
    require(kp.shape==(n,17,3) and np.isfinite(kp).all(),'ViTPose input invalid')
    new,bad,full=auto_l2_gate_v11(kp)
    mb=eval_hmr(base)
    ma=mb
    decision='SKIP(clean)'
    effective=base
    dest=job/('v11_'+tag+'.pt')
    if bad.any() and not np.array_equal(kp,new):
        with tempfile.TemporaryDirectory(dir=job,prefix='gv_candidate_') as tmp:
            d=Path(tmp)/'input_30fps'
            shutil.copytree(base.parent/'preprocess',d/'preprocess')
            torch.save(torch.from_numpy(new),d/'preprocess/vitpose.pt')
            env=dict(os.environ,PYTHONPATH=str(G))
            subprocess.run([PY['gvhmr'],'-B',str(DEMO),'--video',str(job/'input_30fps.mp4'),
                           '--output_root',tmp,'-s'],env=env,cwd=G,check=True)
            output=d/'hmr4d_results.pt'
            checked_prediction(output,n)
            ma=eval_hmr(output)
            decision=check_gate(mb,ma)
            output.replace(dest)
            if decision=='ACCEPT': effective=dest
    require(sha(vp)==before_hash,'ViTPose was modified')
    obs=np.asarray(read(job/'observation_masks.json')[tag],bool)
    np.savez_compressed(job/('gate_'+tag+'.npz'),bad=bad,full17=full,observed=obs)
    write(job/('gate_'+tag+'.json'),dict(decision=decision,before=mb,raw=ma,
          masked_frames=int(bad.any(1).sum()),full17=int(full.sum()),observed_frames=int(obs.sum()),
          effective=str(effective.relative_to(job)),pair_acceptance='unverified',base_vitpose_sha256=before_hash))

def motion_metrics(p,observed):
    from scipy.spatial.transform import Rotation
    n=len(observed)
    t=p['transl'].numpy().reshape(n,3)
    orient=p['global_orient'].numpy().reshape(n,3)
    rot=Rotation.from_rotvec(orient)
    mask=np.array(observed,bool)
    valid=mask[1:]&mask[:-1]
    values=[np.linalg.norm(np.diff(t,axis=0),axis=1),np.rad2deg((rot[:-1].inv()*rot[1:]).magnitude())]
    return {k:np.percentile(v[valid],[95,100]).tolist() if valid.any() else None for k,v in zip(['step_m_p95_max','turn_deg_p95_max'],values)}

def gem(job):
    import torch
    os.chdir(P)
    sys.path.insert(0,str(P))
    from gem.inference import video
    from gem.common.detectors import tracks as tr
    torch.manual_seed(0)
    info=read(job/'prep.json')
    rows=read(job/'tracks.json')
    src=job/'input_30fps.mp4'
    require(sha(src)==info['video_hash'] and sha(job/'tracks.json')==info['track_hash'],'cache mismatch')
    n=len(rows)
    data=dict(camera='static',name=job.name,frames=rows,cache_sha256=info['track_hash'],
              groups={'control':[[tag,tid,0,n-1] for tag,tid in zip('AB',info['ids'])]})
    EXPECTED[job.name+'/control']=tuple(info['counts']+[info['both']])
    out=D/'baseline/gemx'/job.name
    out.mkdir(exist_ok=True)
    w,h=info['width'],info['height']
    targets=prepare(tr,data,'control',w,h,out)
    with tempfile.TemporaryDirectory(dir=job) as td:
        subprocess.run([PY['gvhmr'],'-B',str(Path(__file__).resolve()),'pixels',str(job),td],check=True)
        reader=pixel_reader(video.VideoFrames,src,td,n,w,h)
        with patch.object(video,'normalize_video',aligned),patch.object(video,'VideoFrames',reader):
            rs=infer(data,targets,src,out)
    from capture import dump_gem
    dump_gem(job,rs)
    measures={k:motion_metrics(r['pred_soma_params_incam'],r['tracking']['observed_primary']) for k,r in zip('AB',rs)}
    edits=automatic(*arrays(rs))
    write(job/'gem.json',dict(metrics=measures,conflict_candidates=edits,sha=[sha(out/(tag+'.pt')) for tag in 'AB']))

def pixels(job,td):
    import cv2
    cap=cv2.VideoCapture(str(job/'input_30fps.mp4'))
    with (Path(td)/'pixels.rgb').open('xb') as f:
        for row in read(job/'tracks.json'):
            ok,bgr=cap.read()
            require(ok and hashlib.sha256(bgr.tobytes()).hexdigest()==row['decoded_bgr_sha256'],'pixel mismatch')
            f.write(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB).tobytes())
    cap.release()

def longest_missing(mask):
    best=length=0
    for present in mask:
        length=0 if present else length+1
        best=max(best,length)
    return best

def job_state(rows,assigned):
    import numpy as np
    history=[[] for _ in rows];masks={role:[False]*len(rows) for role in assigned}
    provenance=[{'frame':f,'A_source_track_id':None,'B_source_track_id':None} for f in range(len(rows))]
    tracks=[]
    for role,tid in [('A',1),('B',2)]:
        for f,d in assigned[role].items():
            box=np.asarray(d['xyxy'],dtype=np.float32)
            check(box.shape==(4,) and np.isfinite(box).all() and (box[2:]>box[:2]).all(),'Invalid source box')
            history[f].append({'id':tid,'bbx_xyxy':box});masks[role][f]=True
            provenance[f][role+'_source_track_id']=int(d['track_id'])
        fs=sorted(assigned[role]);tracks.append({'track_id':tid,'observed_frames':len(fs),
            'coverage':len(fs)/len(rows),'first_frame':fs[0],'last_frame':fs[-1],
            'observed_frame_ids':fs,'longest_missing_frames':longest_missing(masks[role])})
    summary={'total_frames':len(rows),'track_count':2,'selection':{'A':1,'B':2},'tracks':tracks,
        'frames_with_fewer_than_two_detections':sum(len(h)<2 for h in history),
        'frames_with_more_than_two_detections':0,
        'warning':'Observed masks exclude native GVHMR interpolation. Control may contain identity switches.'}
    return history,masks,provenance,summary


def checked_prediction(path,frames):
    import torch
    check(path.is_file(),f'Missing actual prediction: {path}')
    data=torch.load(path,map_location='cpu',weights_only=False)
    def finite(x):
        if isinstance(x,torch.Tensor):return bool(torch.isfinite(x).all())
        if isinstance(x,dict):return all(finite(v) for v in x.values())
        if isinstance(x,(list,tuple)):return all(finite(v) for v in x)
        return True
    check(finite(data),'Non-finite values in model output')
    check(data['smpl_params_incam']['body_pose'].shape[0]==frames,'Prediction frame count differs')
    check(data['smpl_params_global']['body_pose'].shape[0]==frames,'Global prediction frame count differs')
    return sha(path)


def prediction(job,role):return job/f'person_{role}/input_30fps/hmr4d_results.pt'



def pixel_reader(original,src,td,n,w,h):
    import numpy as np
    rgb=np.memmap(Path(td)/'pixels.rgb',dtype=np.uint8,mode='r',shape=(n,h,w,3))
    class ReferenceFrames:
        def __init__(self,path):
            self.path=str(Path(path).resolve())
            self.width,self.height,self.frame_count,self.fps=w,h,n,30.
        def __len__(self): return n
        def __getitem__(self,index):
            if isinstance(index,slice):
                return [self[i] for i in range(*index.indices(n))]
            return rgb[index].copy()
        def __enter__(self): return self
        def __exit__(self,*args): pass
    def open_frames(path):
        if Path(path).resolve()==src.resolve():
            return ReferenceFrames(path)
        return original(path)
    return open_frames

def prepare(tr,data,group,w,h,out=None):
    import numpy as np
    rows=data['frames']
    n=len(rows)
    spans=data['groups'][group]
    def xy(items):
        return np.asarray([it['xyxy'] for it in items],dtype=np.float32).reshape(-1,4)
    people=[r['tracker_output'] for r in rows]
    raw=[xy(r['post_nms_detections']) for r in rows]
    scores=[np.asarray([it['confidence'] for it in r['post_nms_detections']],np.float32) for r in rows]
    full=[xy(items) for items in people]
    targets=[]
    for tag in 'AB':
        ids=np.full(n,-1,np.int32)
        boxes=np.zeros((n,4),np.float32)
        others=[]
        reasons=[]
        for i,items in enumerate(people):
            allowed={tid for role,tid,a,b in spans if role==tag and a<=i<=b}
            hits=[it for it in items if it['track_id'] in allowed]
            require(len(hits)<=1,f'Conflicting assignments {tag} f{i}')
            if hits:
                ids[i]=hits[0]['track_id']
                boxes[i]=hits[0]['xyxy']
                x,y,x2,y2=boxes[i]
                require(np.isfinite(boxes[i]).all() and x2>x and y2>y and x<w and y<h and x2>0 and y2>0,f'Bad box f{i}')
            reasons.append('observed' if hits else ('missing' if allowed else 'unassigned'))
            others.append(xy([it for it in items if it['track_id']!=ids[i]]))
        mask=ids>=0
        idx=np.flatnonzero(mask)
        require(len(idx)>0,'No observations for '+tag)
        # Match upstream filling policy, without inventing identity in the source IDs.
        for j in range(4):
            boxes[:,j]=np.interp(np.arange(n),idx,boxes[idx,j])
        boxes[:,[0,2]]=boxes[:,[0,2]].clip(0,w-1)
        boxes[:,[1,3]]=boxes[:,[1,3]].clip(0,h-1)
        require((boxes[:,2:]>boxes[:,:2]).all(),'Degenerate crop')
        crops=tr.square_crops(tr.smooth_boxes(boxes),1.2)
        targets.append(tr.TrackResult(np.arange(n),boxes,crops,ids,mask,(int(idx[0]),int(idx[-1])),
                                      full,others,raw,scores,reasons))
    a,b=targets
    both=a.observed_primary & b.observed_primary
    require(not ((a.track_ids==b.track_ids)&both).any(),'Duplicate A/B assignment')
    counts=tuple(int(m.sum()) for m in (a.observed_primary,b.observed_primary,both))
    key=data['name']+'/'+group
    require(counts==EXPECTED[key],f'{key} unexpected counts {counts}')
    print('MASK_OK',key,'A B both',counts)
    if out:
        with (out/'observed.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['frame','A_id','B_id','A_source','B_source','both'])
            for i in range(n):
                writer.writerow([i,a.track_ids[i],b.track_ids[i],a.selection_sources[i],b.selection_sources[i],int(both[i])])
        write(out/'tracking_summary.json',dict(case=key,frames=n,A=counts[0],B=counts[1],both=counts[2],
            spans=spans,camera=data['camera'],cache_sha256=data['cache_sha256'],
            gaps='Filled boxes for model context only. Unobserved meshes hidden. IDs -1 are unavailable.'))
    return targets

def aligned(input_path,output_path,*,start=0.,duration=None):
    from gem.inference.video import _metadata
    require(start==0 and duration is None,'Full clips only')
    Path(output_path).symlink_to(Path(input_path).resolve())
    src=_metadata(input_path)
    src.update(requested_start=start,requested_duration=None,selected_duration=src['duration'])
    return {'source':src,'normalized':_metadata(output_path)}

def infer(data,targets,src,out):
    n=len(data['frames'])
    import torch
    from gem.inference import body_video as bv
    from gem.common.detectors import tracks as tr
    cfg = bv.load_body_video_config(P/'docs/configs/body_video_native77.yaml')
    cfg['camera']['mode']=data['camera']
    def save(obj,path):
        tmp=path.with_suffix('.partial')
        torch.save(obj,tmp)
        tmp.replace(path)
    def load(path):
        return torch.load(path,map_location='cpu',weights_only=False)
    camera = bv.camera_motion
    results=[]
    for j,tag in enumerate('AB'):
        path=out/f'{tag}.pt'
        if path.exists():
            result=load(path)
        else:
            def track(frames,detector,**kw):
                if len(frames)!=n:
                    raise ValueError(f'Normalized length changed to {len(frames)}')
                return targets[j]
            def shared(*args,**kw):
                if j:
                    return results[0]['camera']
                return camera(*args,other_person_boxes=targets[0].other_person_boxes,**kw)
            detect = (lambda *a,**k: None)
            print('INFERENCE',tag)
            with patch.object(bv,'detect_track',track), patch.object(bv,'YOLOXONNX',detect), \
                 patch.object(bv,'camera_motion',shared):
                from capture import capture_cam
                with capture_cam(out,tag):
                    result=bv.run_body_video(str(src),cfg,device='cuda',progress=print)
        for key in ('incam','global'):
            params=result['pred_soma_params_'+key]
            if params['body_pose'].shape[:2]!=(1,n):
                raise ValueError('Pose length mismatch')
            for v in params.values():
                if torch.is_tensor(v) and not torch.isfinite(v).all():
                    raise ValueError('Nonfinite '+tag+' '+key)
        import numpy as np
        require(np.array_equal(result['tracking']['track_ids'],targets[j].track_ids),'Result ID mismatch')
        require(np.array_equal(result['conditions']['bbx_xys'][0].numpy(),targets[j].boxes_xys),'Model crop mismatch')
        if not path.exists():
            save(result,path)
        results.append(result)
        torch.cuda.empty_cache()
    for key in ('K_fullimg','cam_angvel'):
        if not torch.equal(*(r['conditions'][key] for r in results)):
            raise ValueError('Shared camera mismatch')
    return results


TORSO=[0,3,4,6,11,12,39,40,67,72]

def arrays(rs):
    x=np.stack([r['conditions']['kp2d_native77'][0].numpy() for r in rs])
    box=np.stack([r['conditions']['bbx_xys'][0].numpy() for r in rs])
    mask=np.stack([r['tracking']['observed_primary'] for r in rs])
    tid=np.stack([r['tracking']['track_ids'] for r in rs])
    require(all('obs' not in r['conditions'] for r in rs),'Prepared obs would bypass intervention')
    require(np.isfinite(x).all() and np.isfinite(box).all() and (box[:,:,2]>0).all(),'Invalid cache')
    return x,box,mask,tid
def norm(v): return np.linalg.norm(v,axis=-1)
def visible(x,b):
    return (x[...,2]>.5)&(np.abs(x[...,:2]-b[:,:,None,:2])<=b[:,:,None,2:]/2).all(-1)
def automatic(x,b,mask,tid):
    # Short isolated collision with separated bracketing observations; no case or frame constants.
    gap=np.median(norm(x[0][:,TORSO,:2]-x[1][:,TORSO,:2]),axis=1)/b[:,:,2].min(0)
    ok=mask.all(0)
    near=(gap<.02)&ok
    changes=np.diff(np.r_[0,near.astype(int),0])
    edits=[]
    for l,r in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
        if l==0 or r>=len(ok) or r-l>3 or not ok[l-1:r+1].all():continue
        if min(gap[l-1],gap[r])<.08 or (np.diff(tid[:,l-1:r+1],axis=1)!=0).any():continue
        for i in range(l,r):
            t=(i-l+1)/(r-l+1)
            pred=(1-t)*x[:,l-1,TORSO,:2]+t*x[:,r,TORSO,:2]
            err=np.median(norm(x[:,i,TORSO,:2]-pred),axis=1)/b[:,i,2]
            j=int(err.argmax())
            if err[j]>.09 and err[1-j]<.045:
                edits.append((j,int(i),int(l-1),int(r)))
    return edits



def preflight():
    require(len(QUEUE)==30 and len({x['sha256'] for x in QUEUE})==30,'Expected 30 unique clips')
    for x in QUEUE:
        require(sha(source(x))==x['sha256'],'File mismatch '+x['filename'])
    for p in [PIPE,YOLO,P/'docs/configs/body_video_native77.yaml',P/'weights/body_s240000.ckpt',P/'weights/vitpose.pth',P/'weights/motion_native77_e774_s292175.ckpt',P/'weights/motion_stats_raw.npz']:
        require(p.is_file(),str(p))
    require(shutil.which('ffmpeg'),'Missing ffmpeg')
    require(sha(PIPE)=='34ac9931443883832ca68c1b76810a412a67fa4f21575396f1241444e53e1875','GVHMR worker changed; review required')
    for env,modules in [('gvhmr','import ultralytics,cv2,scipy'),('gemx','import cv2,scipy,gem.inference.body_video')]:
        subprocess.run([PY[env],'-B','-c',modules+';import torch;assert torch.cuda.is_available();print(torch.cuda.get_device_name())'],cwd=G if env=='gvhmr' else P,check=True)
    require(sha(DEMO)=='0e43ca79797a96ce4ac5d619dd56e771df31ed5e71a0265d33eb890adc1c3098','no-render demo differs')
    require(sha(GATE)=='1262a6311ff875c1755188de08416c39f718c7571d26c0a3104b0bb6c0cc1e20','gate source differs')
    subprocess.run([PY['gvhmr'],'-B','-c','import runpy;runpy.run_path('+repr(str(DEMO))+',run_name="test_import")'],cwd=G,check=True)
    print('PREFLIGHT_PASS 30',flush=True)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='check':preflight()

    elif action=='pixels':pixels(Path(sys.argv[2]),sys.argv[3])
    else:
        x=QUEUE[int(sys.argv[2])]
        job=ROOT/x['clip_id']
        if action=='prep':tracking(x,job)
        elif action=='gem':gem(job)
        elif action in ('A','B'):gv(job,action)
        elif action in ('gate_A','gate_B'):gate_gv(job,action[-1])
        else:raise ValueError(action)
