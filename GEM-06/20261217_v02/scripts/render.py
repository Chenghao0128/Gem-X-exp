"""GEM-06 B: original, GVHMR, GEM-X and gated translation."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

import traceback
import zipfile

base = Path('/opt/hhi')
gx = base/'projects/GEM-X'
gv = base/'projects/GVHMR'
D=Path(__file__).resolve().parents[1]
root=D/'baseline/gvhmr'
OUT=D/'renders'
PLAN=json.loads((D/'evaluation/plan.json').read_bytes())
def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    digest = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()

def check(ok, label):
    if not ok:
        raise ValueError(label)


SCRIPT = Path(__file__).resolve()


COLORS = [(255, 104, 44), (45, 158, 255)]  # RGB
MODELS = ('gvhmr', 'gemx')


def decode(job, temp, p):
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(str(job/'input_30fps.mp4'))
    tracks = read(job/'tracks.json')
    n = p['frames']
    check(len(tracks) == n and abs(cap.get(cv2.CAP_PROP_FPS)-30) < .001, 'video metadata')
    frames = np.lib.format.open_memmap(temp/'rgb.npy', mode='w+', dtype='uint8',
                                      shape=(n, p['height'], p['width'], 3))
    try:
        for i, row in enumerate(tracks):
            ok, frame = cap.read()
            check(ok and row['frame'] == i, f'decode {i}')
            check(hashlib.sha256(frame.tobytes()).hexdigest() == row['decoded_bgr_sha256'],
                  f'pixel mismatch {i}')
            frames[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        check(not cap.read()[0], 'extra video frames')
        frames.flush()
    finally:
        cap.release()


def geometry(mode, job, temp):
    import numpy as np
    import torch
    p = read(job/'prep.json')
    n = p['frames']
    if mode == 'gvhmr':
        from hmr4d.utils.smplx_utils import make_smplx
        decode(job, temp, p)
        model = make_smplx('supermotion').cuda()
        mapper = torch.load(gv/'hmr4d/utils/body_model/smplx2smpl_sparse.pt',
                            map_location='cpu', weights_only=False).cuda()
        faces = make_smplx('smpl').faces.astype(np.int32)

        def chunks(data):
            params = data['smpl_params_incam']
            for start in range(0, n, 32):
                batch = {k: v[start:start+32].cuda() for k, v in params.items()}
                verts = model(**batch).vertices
                yield start, torch.stack([torch.matmul(mapper, v) for v in verts]).cpu().numpy()
    else:
        from gem.motion.geometry import MotionGeometry
        model = MotionGeometry(gx/'assets/soma', device='cuda', chunk_size=16)
        faces = model.faces.numpy().astype(np.int32)

        def chunks(data):
            for start, batch in model.iter_chunks(data['pred_soma_params_incam']):
                yield start, batch['vertices'][0].numpy()

    np.save(temp/f'{mode}_faces.npy', faces)
    with torch.no_grad():
        for j, tag in enumerate('AB'):
            if mode == 'gvhmr':
                path = job/f'person_{tag}/input_30fps/hmr4d_results.pt'
                expected = PLAN[job.name][5+j]
            else:
                path = D/'baseline/gemx'/job.name/f'{tag}.pt'
                expected = PLAN[job.name][7+j]
            check(sha(path) == expected, f'prediction changed {path}')
            data = torch.load(path, map_location='cpu', weights_only=False)
            if mode == 'gemx':
                observed = torch.as_tensor(data['tracking']['observed_primary']).flatten().tolist()
                check(observed == read(job/'observation_masks.json')[tag], 'GEM mask')
                k = data['conditions']['K_fullimg'][0].numpy()
            else:
                k = data['K_fullimg'].numpy()
            check(k.shape == (n, 3, 3) and np.isfinite(k).all(), 'camera')
            if not j:
                ka = k
                np.save(temp/f'{mode}_K.npy', k)
            else:
                check(np.allclose(ka, k), 'A/B camera mismatch')
            count = 0
            for start, v in chunks(data):
                check(start == count and v.ndim == 3 and v.shape[-1] == 3 and
                      np.isfinite(v).all(), f'{mode} {tag} invalid vertices at {start}')
                if start == 0:
                    check(0 <= faces.min() and faces.max() < v.shape[1], 'face index')
                    buf = np.lib.format.open_memmap(temp/f'{mode}_{tag}.npy', mode='w+',
                                                    dtype='float32', shape=(n, v.shape[1], 3))
                count += len(v)
                buf[start:count] = v
            check(count == n, 'mesh length')
            buf.flush()
            print(mode, tag, buf.shape, 'K', k[0].tolist())
            del buf, data


def tile(rgb, title, i, note=''):
    import cv2
    import numpy as np
    h, w = rgb.shape[:2]
    scale = min(960/w, 540/h)
    tw, th = round(w*scale), round(h*scale)
    x, y = (960-tw)//2, (540-th)//2
    result = np.full((540, 960, 3), (15, 19, 26), np.uint8)
    result[y:y+th, x:x+tw] = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
    band = result[:35]
    band[:] = band*.24 + 12
    for text, left, color in [(title, 14, (255,255,255)), (note, 200, (255,215,125)),
                              (f'f{i:04d}   {i/30:.2f}s', 752, (224,233,244))]:
        cv2.putText(result, text, (left, 25), 0, .64, color, 1, cv2.LINE_AA)
    return result


def tracking(rgb, row, ids, visible):
    import cv2
    out = rgb.copy()
    for j, tid in enumerate(ids):
        boxes = [t['xyxy'] for t in row['tracker_output'] if t['track_id'] == tid]
        check(len(boxes) == int(j in visible), 'track/mask mismatch')
        if boxes:
            x, y, u, v = map(round, boxes[0])
            cv2.rectangle(out, (x,y), (u,v), COLORS[j], 3)
            cv2.putText(out, f'{"AB"[j]} ID {tid}', (max(0,x), max(68,y-5)),
                        0, .75, COLORS[j], 2, cv2.LINE_AA)
    return out


def overlay(renderer, mesh, i, visible, rgb):
    import numpy as np
    if not visible:
        return rgb
    verts, faces, camera = mesh
    size = verts[0].shape[1]
    renderer.paint = np.repeat(np.array([COLORS[j] for j in visible])/255., size, axis=0)
    vertices = np.concatenate([verts[j][i] for j in visible])
    triangles = np.concatenate([faces + k*size for k in range(len(visible))])
    return renderer.render(vertices, triangles, camera[i], np.eye(4),
                           background=rgb.copy(), opacity=.82)


def grid(renderer,meshes,rgb,row,ids,visible,i,clip):
    import numpy as np
    label,delta=meshes['adjust']
    def view(mode,change=False):
        verts,faces,K=meshes[mode]
        if not change:return overlay(renderer,meshes[mode],i,visible,rgb)
        visible_mesh=[(verts[j][i]+delta[j,i])[None] for j in range(2)]
        return overlay(renderer,(visible_mesh,faces,K[i:i+1]),0,visible,rgb)
    note='A orange B blue '+''.join(' GAP'+t for j,t in enumerate('AB') if j not in visible)
    return np.vstack([np.hstack([tile(rgb,'ORIGINAL',i,clip),tile(view('gvhmr'),'GVHMR',i,note)]),
                      np.hstack([tile(view('gemx'),'GEM-X',i,note),tile(view('gemx',True),'DEPTH V1',i,label)])])

def render(job, temp, run):
    import cv2
    import numpy as np
    from gem.common.rendering import MotionMeshRenderer
    from gem.inference.render import RGBVideoWriter

    class Colored(MotionMeshRenderer):
        def _body_color(self, background):
            return [1., 1., 1., 1.]

        def _mesh(self, vertices, faces):
            mesh = super()._mesh(vertices, faces)
            mesh.vertex_colors = self._o3d.utility.Vector3dVector(self.paint)
            return mesh

    def load(key):
        return np.load(temp/(key+'.npy'), mmap_mode='r', allow_pickle=False)

    p = read(job/'prep.json')
    lo, hi = PLAN[job.name][:2]
    n = hi-lo
    masks = read(job/'observation_masks.json')
    rows = read(job/'tracks.json')
    frames = load('rgb')
    record=read(D/'optimization'/(job.name+'.json'))
    fp=D/'optimization'/(job.name+'.npz')
    check(sha(fp)==record['sha']==PLAN[job.name][9],'optimization changed')
    delta=np.load(fp)['delta']
    check(delta.shape==(2,p['frames'],3) and np.isfinite(delta).all(),'invalid adjustments')
    label=('ACCEPT '+record['winner']) if record['accepted'] else 'FALLBACK ORIGINAL'
    meshes = {'adjust':(label,delta)}
    for mode in MODELS:
        verts = [load(mode+'_'+tag) for tag in 'AB']
        check(verts[0].shape == verts[1].shape, 'mesh dimensions')
        meshes[mode] = verts, load(mode+'_faces'), load(mode+'_K')
    with Colored(p['width'], p['height'], backend='software') as renderer, \
            RGBVideoWriter(run/'partial.mp4', 1920, 1080, 30) as writer:
        for pos, i in enumerate(range(lo, hi)):
            visible = [j for j,t in enumerate('AB') if masks[t][i]]
            check(len(visible)<=2,'bad mask')
            image = grid(renderer, meshes, frames[i], rows[i], p['ids'], visible, i, job.name)
            writer.write(image)
            if pos in {0, n//4, n//2, 3*n//4, n-1}:
                path = run/'snapshots'/f'f{i:04d}.png'
                check(cv2.imwrite(str(path), image[:,:,::-1]), 'PNG write')
                check(np.array_equal(cv2.imread(str(path))[:,:,::-1], image), 'PNG read')
            if pos % 25 == 0 or pos == n-1:
                print('render', pos+1, '/', n)


def verify(movie, n):
    stream = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=codec_name,width,height,avg_frame_rate,nb_read_frames,pix_fmt',
        '-of', 'json', str(movie)]))['streams'][0]
    check((stream['codec_name'], stream['width'], stream['height'], stream['pix_fmt'],
           Fraction(stream['avg_frame_rate']), int(stream['nb_read_frames'])) ==
          ('h264', 1920, 1080, 'yuv420p', 30, n), str(stream))
    return stream


def inputs(clip):
    job = root/clip
    lo, hi, n, video, tracks, *pred = PLAN[clip]
    p = read(job/'prep.json')
    check(p['frames'] == n and 0 <= lo <= hi <= n and hi-lo >= 175, 'interval')
    check(sha(job/'input_30fps.mp4') == p['video_hash'] == video, 'video mismatch')
    check(sha(job/'tracks.json') == p['track_hash'] == tracks, 'track mismatch')
    masks = read(job/'observation_masks.json')
    rows = read(job/'tracks.json')
    check(len(rows)==n and len(set(p['ids']))==2, 'track length/IDs')
    for tag, tid in zip('AB', p['ids']):
        seen = [any(t['track_id']==tid for t in row['tracker_output']) for row in rows]
        check(masks[tag] == seen, 'observation gap '+tag)
    paths = [job/f'person_{t}/input_30fps/hmr4d_results.pt' for t in 'AB']
    paths += [D/'baseline/gemx'/job.name/f'{t}.pt' for t in 'AB']
    for path, expected in zip(paths, pred):
        check(sha(path) == expected, f'prediction mismatch {path}')


def generate(clip, run):
    for name in ('snapshots','logs'):
        (run/name).mkdir()
    with tempfile.TemporaryDirectory(dir=run, prefix='work_') as work:
        for stage, project, envname in [('gvhmr',gv,'gvhmr'), ('gemx',gx,'gemx'), ('render',gx,'gemx')]:
            print(clip, stage, flush=True)
            env = dict(os.environ, PYTHONPATH=str(project), TMPDIR=work)
            cmd = [str(base/'envs'/envname/'bin/python'), '-B', '-u', str(SCRIPT),
                   '--worker', stage, clip, work]
            with (run/'logs'/(stage+'.log')).open('w') as log:
                proc = subprocess.Popen(cmd, cwd=project, env=env, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors='replace')
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end='', flush=True)
                check(proc.wait() == 0, f'{stage} failed, see {log.name}')


def save_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def process(clip, stem, folder):
    inputs(clip)
    lo, hi = PLAN[clip][:2]
    movie = folder/'videos'/(stem+'.mp4')
    marker = folder/'records'/(stem+'.json')
    if marker.is_file():
        old = read(marker)
        if (old['plan']==PLAN[clip] and movie.is_file() and sha(movie)==old['sha256']
                and all((folder/name).is_file() and sha(folder/name)==digest
                        for name,digest in old['snapshots'].items())):
            verify(movie, hi-lo)
            print('RESUME_OK', clip)
            return old
    check(shutil.disk_usage(folder).free > 12*1024**3, 'free space below 12 GiB')
    run = Path(tempfile.mkdtemp(prefix=stem+'_',dir=folder/'jobs'))
    generate(clip, run)
    stream = verify(run/'partial.mp4', hi-lo)
    snapshots = {str(p.relative_to(folder)):sha(p) for p in sorted((run/'snapshots').glob('*.png'))}
    check(len(snapshots)==5,'snapshot count')
    (run/'partial.mp4').replace(movie)
    info = dict(clip=clip,plan=PLAN[clip],stream=stream,sha256=sha(movie),
                snapshots=snapshots,video=str(movie.relative_to(folder)),visual_review='pending')
    save_json(marker, info)
    print('VIDEO_CHECK_OK', movie)
    return info



if __name__=='__main__':
    if sys.argv[1]=='--worker':
        stage,clip,work=sys.argv[2:]
        temp=Path(work).resolve()
        check(temp.parents[1]==OUT/'jobs' and clip in PLAN,'invalid job')
        if stage=='render':render(root/clip,temp,temp.parent)
        else:geometry(stage,root/clip,temp)
    else:
        clip=sys.argv[1]
        process(clip,clip,OUT)
