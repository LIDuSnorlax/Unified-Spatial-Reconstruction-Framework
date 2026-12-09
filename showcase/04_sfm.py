"""USF Showcase stage 04: calibrated RGB-only COLMAP SfM.
Known intrinsics only; GT poses used exclusively after reconstruction for evaluation.
Requires NumPy, SciPy, Pillow and external COLMAP. No old USF imports.
"""
import argparse, hashlib, json, shutil, subprocess, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p, x): p.write_text(json.dumps(x, indent=2, allow_nan=False), encoding='utf-8')
def ply(p, xyz, rgb):
    a=np.empty(len(xyz), dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))]); a['xyz']=xyz; a['rgb']=rgb
    with p.open('wb') as f:
        f.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'.encode()); f.write(a.tobytes())


def parse_model(p):
    lines=(p/'images.txt').read_text(encoding='utf-8').splitlines(); poses={}; i=0
    while i<len(lines):
        line=lines[i].strip(); i+=1
        if not line or line.startswith('#'): continue
        x=line.split(maxsplit=9); i+=1 # second line is observations, possibly empty
        qw,qx,qy,qz=map(float,x[1:5]); R=Rotation.from_quat([qx,qy,qz,qw]).as_matrix(); t=np.array(x[5:8],float)
        T=np.eye(4); T[:3,:3]=R.T; T[:3,3]=-R.T@t; poses[Path(x[9]).stem]=T
    xyz=[]; rgb=[]; err=[]
    for line in (p/'points3D.txt').read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'): continue
        x=line.split(); xyz.append([float(v) for v in x[1:4]]); rgb.append([int(v) for v in x[4:7]]); err.append(float(x[7]))
    return poses,np.array(xyz).reshape(-1,3),np.array(rgb,dtype=np.uint8).reshape(-1,3),err


def evaluate(poses, gt):
    ids=sorted(set(poses)&set(gt)); a=np.array([poses[k][:3,3] for k in ids]); b=np.array([gt[k]['center_world_m'] for k in ids]); x=a-a.mean(0); y=b-b.mean(0)
    if len(ids)<3 or np.linalg.matrix_rank(x)<2: return None
    u,d,v=np.linalg.svd(y.T@x); D=np.eye(3); D[-1,-1]=np.linalg.det(u@v); R=u@D@v; s=float((d*np.diag(D)).sum()/(x*x).sum()); t=b.mean(0)-s*R@a.mean(0)
    if s<=0: return None
    e=np.linalg.norm(s*a@R.T+t-b,axis=1); rot=[float(np.degrees(Rotation.from_matrix(np.asarray(gt[k]['R_camera_to_world']).T@R@poses[k][:3,:3]).magnitude())) for k in ids]
    return dict(scale=s,R=R.tolist(),t=t.tolist(),ate_rmse_mm=float(np.sqrt(np.mean(e**2))*1000),rotation_rmse_deg=float(np.sqrt(np.mean(np.square(rot)))),per_scan=[dict(id=k,translation_mm=float(z*1000),rotation_deg=r) for k,z,r in zip(ids,e,rot)])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--colmap',default='colmap'); p.add_argument('--gpu',action='store_true'); p.add_argument('--preset',choices=['standard','sensitive'],default='standard'); a=p.parse_args()
    data=a.data.resolve(); out=a.out.resolve(); meta=read(data/'metadata.json'); intr=read(data/'observations/intrinsics.json'); splits=read(data/'splits.json'); K=np.asarray(intr['K'],float)
    if meta.get('capture_state',{}).get('rgb')!='complete': raise SystemExit('RGB capture not complete')
    ids=splits['train']; allids=[k for group in ('train','validation','test') for k in splits[group]]
    if len(set(allids))!=len(allids) or len(allids)!=meta['rgb_count'] or set(allids)!={x.stem for x in (data/'observations/rgb').glob('*.png')}: raise SystemExit('RGB count or split mismatch')
    if K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0: raise SystemExit('Invalid intrinsics')
    hashes=set()
    for k in allids:
        f=data/'observations/rgb'/f'{k}.png'
        with Image.open(f) as im:
            if im.size!=(intr['width'],intr['height']): raise SystemExit(f'Wrong image size: {f}')
            digest=hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
        if digest in hashes: raise SystemExit(f'Identical RGB pixels: {f}')
        hashes.add(digest)
    print(f'RGB validated: {len(allids)}; train={len(ids)}, validation={len(splits["validation"])}, test={len(splits["test"])}',flush=True)
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose new --out')
    def command(sub,*args): return [a.colmap,sub,*map(str,args)]
    def helptext(sub):
        r=subprocess.run(command(sub,'-h'),stdout=subprocess.PIPE,stderr=subprocess.STDOUT); return r.stdout.decode('utf-8',errors='replace')
    def flag(h,*names):
        for n in names:
            if n in h: return n
        raise RuntimeError('COLMAP option not found: '+str(names))
    fh=helptext('feature_extractor'); mh=helptext('exhaustive_matcher'); bh=helptext('mapper')
    fg=flag(fh,'--FeatureExtraction.use_gpu','--SiftExtraction.use_gpu'); mg=flag(mh,'--FeatureMatching.use_gpu','--SiftMatching.use_gpu')
    out.mkdir(parents=True); images=out/'images'; images.mkdir(); sparse=out/'sparse'; sparse.mkdir(); db=out/'database.db'
    for k in ids: shutil.copy2(data/'observations/rgb'/f'{k}.png',images/f'{k}.png')
    def run(sub,*args):
        cmd=command(sub,*args); print(sub,flush=True)
        with (out/'colmap.log').open('a',encoding='utf-8') as f:
            f.write('\n'+repr(cmd)+'\n'); f.flush(); subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    start=time.time(); opts=['--database_path',db,'--image_path',images,'--ImageReader.single_camera',1,'--ImageReader.camera_model','PINHOLE','--ImageReader.camera_params',','.join(map(str,[K[0,0],K[1,1],K[0,2],K[1,2]])),fg,int(a.gpu)]
    if a.preset=='sensitive': opts += [flag(fh,'--SiftExtraction.peak_threshold'),0.001,flag(fh,'--SiftExtraction.max_num_features'),16384]
    try:
        run('feature_extractor',*opts); run('exhaustive_matcher','--database_path',db,mg,int(a.gpu)); run('mapper','--database_path',db,'--image_path',images,'--output_path',sparse,flag(bh,'--Mapper.ba_refine_focal_length'),0,flag(bh,'--Mapper.ba_refine_principal_point'),0,flag(bh,'--Mapper.ba_refine_extra_params'),0)
    except subprocess.CalledProcessError as e:
        save(out/'metrics.json',dict(status='colmap_failed',returncode=e.returncode)); raise SystemExit(f'COLMAP failed. Inspect {out/"colmap.log"}')
    gt={k['id']:k for k in read(data/'ground_truth/camera_poses.json')}; models=[]
    for folder in sorted(sparse.iterdir()):
        if not folder.is_dir() or not (folder/'images.bin').exists() and not (folder/'images.txt').exists(): continue
        dest=out/f'component_{folder.name}'; dest.mkdir(); run('model_converter','--input_path',folder,'--output_path',dest,'--output_type','TXT'); poses,xyz,rgb,errors=parse_model(dest)
        ply(dest/'sparse.ply',xyz,rgb); save(dest/'poses.json',dict(frame='colmap_arbitrary_similarity',camera_to_map={k:T.tolist() for k,T in poses.items()}))
        ev=evaluate(poses,gt) if len(poses)>=3 else None
        if ev:
            R=np.array(ev['R']); t=np.array(ev['t']); s=ev['scale']; ply(dest/'evaluation_only_aligned.ply',s*xyz@R.T+t,rgb)
            aligned={}
            for k,T in poses.items():
                A=np.eye(4); A[:3,:3]=R@T[:3,:3]; A[:3,3]=s*R@T[:3,3]+t; aligned[k]=A.tolist()
            save(dest/'evaluation_only_poses.json',dict(frame='GT world',camera_to_map=aligned))
        models.append(dict(component=dest.name,registered=len(poses),ids=sorted(poses),points=len(xyz),mean_reprojection_px=float(np.mean(errors)) if errors else None,evaluation_only_alignment=ev))
    best=max(models,key=lambda m:m['registered']) if models else None
    result=dict(status='completed' if best else 'no_model',preset=a.preset,total=len(ids),registered=best['registered'] if best else 0,registered_fraction=best['registered']/len(ids) if best else 0,components=models,best_component=best['component'] if best else None,missing=sorted(set(ids)-set(best['ids'])) if best else ids,points=best['points'] if best else 0,gt_used_for_estimation=False,known_intrinsics=True,runtime_s=time.time()-start)
    save(out/'metrics.json',result); print(json.dumps({k:v for k,v in result.items() if k not in ('components','missing')},indent=2)); print('Outputs:',out)

if __name__=='__main__': main()
