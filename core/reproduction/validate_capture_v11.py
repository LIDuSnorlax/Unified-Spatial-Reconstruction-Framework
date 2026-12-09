"""Offline capture validation. Run in usf environment (numpy, Pillow)."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image

def main():
    p=argparse.ArgumentParser(); p.add_argument('dataset',type=Path); args=p.parse_args(); root=args.dataset
    def read(path): return json.loads((root/path).read_text(encoding='utf-8'))
    meta=read('metadata.json'); assert meta['status']=='complete','Incomplete capture'
    intr=read('observations/intrinsics.json'); poses=read('ground_truth/camera_poses.json'); lp=read('ground_truth/lidar_poses.json'); splits=read('splits.json')
    w,h=intr['width'],intr['height']; K=np.array(intr['K']); y,x=np.mgrid[:h,:w]; factor=np.sqrt(1+((x+.5-K[0,2])/K[0,0])**2+((y+.5-K[1,2])/K[1,1])**2)
    ids=[v['id'] for v in poses]; flat=[v for s in splits.values() for v in s]; assert sorted(ids)==sorted(flat) and len(flat)==len(set(flat))
    assert len(poses)==meta['rgb_count'] and len(lp)==meta['lidar_count']
    max_orth=max_det=max_t=max_depth=0.; hits=[]; scans=[]; target_stats=[]; lidar_stats=[]
    for v in poses+lp:
        R=np.asarray(v['R_camera_to_world']); C=np.asarray(v['center_world_m']); t=np.asarray(v['t_world_to_camera_m']); max_orth=max(max_orth,float(np.linalg.norm(R.T@R-np.eye(3)))); max_det=max(max_det,abs(float(np.linalg.det(R))-1)); max_t=max(max_t,float(np.linalg.norm(t+R.T@C))); assert np.allclose(R.T,v['R_world_to_camera'],atol=1e-6)
    def ply(path):
        with path.open('rb') as f:
            header=[]
            while True:
                line=f.readline(); assert line, 'Invalid PLY'; header.append(line.decode('ascii').strip())
                if header[-1]=='end_header': break
            assert 'format binary_little_endian 1.0' in header
            n=int(next(x.split()[-1] for x in header if x.startswith('element vertex ')))
            pts=np.frombuffer(f.read(),dtype='<f4').reshape(-1,3); assert len(pts)==n
            return pts
    for id in ids:
        with Image.open(root/'observations/rgb'/f'{id}.png') as im: assert im.size==(w,h); im.verify()
        def load(k): return np.load(root/'ground_truth'/k/f'{id}.npy',allow_pickle=False)
        r,z,n,m=map(load,['range','z','normals','masks']); assert r.shape==z.shape==m.shape==(h,w) and n.shape==(h,w,3); assert np.array_equal(m,np.isfinite(r)) and np.array_equal(m,np.isfinite(z)); assert m.any(),f'No depth hits {id}'; assert np.all(r[m]>0) and np.isfinite(n[m]).all(); max_depth=max(max_depth,float(np.max(abs(r[m]-z[m]*factor[m])))); hits.append(int(m.sum()))
        if meta['version']=='1.1':
            tm=load('target_masks'); assert tm.shape==(h,w) and tm.dtype==bool and not np.any(tm & ~m)
            yy,xx=np.where(tm); assert len(yy)>0, f'No target visible {id}'
            target_stats.append(dict(id=id,pixels=int(tm.sum()),area_fraction=float(tm.mean()),bbox_height_fraction=float((yy.max()-yy.min()+1)/h),bbox_width_fraction=float((xx.max()-xx.min()+1)/w),touches_border=bool(yy.min()==0 or xx.min()==0 or yy.max()==h-1 or xx.max()==w-1)))
    for v in lp:
        id=v['id']; f=root/'observations/lidar'/f'{id}.ply'
        with f.open('rb') as fp:
            header=[]
            while True:
                line=fp.readline(); assert line,'Invalid PLY'; header.append(line.decode('ascii').strip());
                if header[-1]=='end_header': break
            pts=np.frombuffer(fp.read(),dtype='<f4').reshape(-1,3)
        assert len(pts)==v['points'] and len(pts)>0 and np.isfinite(pts).all(); assert len(np.load(root/'observations/lidar'/f'{id}_ray_ids.npy',allow_pickle=False))==len(pts); scans.append(len(pts))
        if meta['version']=='1.1':
            labels=np.load(root/'ground_truth/lidar_target_ids'/f'{id}.npy',allow_pickle=False)
            target=ply(root/'ground_truth/lidar_target'/f'{id}.ply'); clean=ply(root/'ground_truth/lidar_clean'/f'{id}.ply')
            assert labels.dtype==bool and labels.shape==(len(pts),) and len(clean)==len(pts)
            assert np.array_equal(target,pts[labels]) and len(target)==v['target_points'] and len(target)>0
            rayids=np.load(root/'observations/lidar'/f'{id}_ray_ids.npy',allow_pickle=False); nh=intr['lidar']['horizontal_samples']; nv=intr['lidar']['vertical_samples']
            assert np.unique(rayids).size==len(pts) and np.all((rayids>=0)&(rayids<nh*nv))
            assert np.isfinite(clean).all() and np.max(np.linalg.norm(clean,axis=1))<=v['max_range_m']+1e-5
            lidar_stats.append(dict(id=id,points=len(pts),target_points=len(target),target_fraction=len(target)/len(pts),max_clean_range_m=float(np.max(np.linalg.norm(clean,axis=1))),range_noise_rmse_m=float(np.sqrt(np.mean(np.sum((pts-clean)**2,axis=1))))))
    assert max_orth<1e-5 and max_det<1e-5 and max_t<1e-5 and max_depth<1e-4*max(1,meta['target_diagonal_m'])
    report=dict(status='pass',rgb_count=len(ids),lidar_count=len(lp),splits={k:len(v) for k,v in splits.items()},depth_hits_min=min(hits),depth_hits_max=max(hits),lidar_points=scans,max_rotation_orthogonality_error=max_orth,max_determinant_error=max_det,max_extrinsic_translation_error_m=max_t,max_range_z_error_m=max_depth)
    if target_stats:
        report.update(target_rgb=target_stats,target_lidar=lidar_stats,quality_warnings=[f"RGB {x['id']}: target framing needs review" for x in target_stats if x['touches_border'] or x['bbox_height_fraction']<.55]+[f"LiDAR {x['id']}: fewer than 500 target points" for x in lidar_stats if x['target_points']<500])
    (root/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))
if __name__=='__main__':main()
