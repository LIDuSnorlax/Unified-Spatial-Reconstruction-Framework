"""USF Showcase stage 02: validate capture-01 LiDAR, using GT poses only.
Requires numpy and scipy. Does not modify the dataset or estimate poses.
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def read_ply(p):
    with p.open('rb') as f:
        header=[]
        while True:
            line=f.readline()
            if not line: raise ValueError(f'Incomplete PLY header: {p}')
            s=line.decode('ascii').strip(); header.append(s)
            if s=='end_header': break
        if header[:2]!=['ply','format binary_little_endian 1.0'] or [x for x in header if x.startswith('property ')]!=['property float x','property float y','property float z']:
            raise ValueError(f'Expected capture-01 binary XYZ PLY: {p}')
        n=int(next(x.split()[-1] for x in header if x.startswith('element vertex ')))
        a=np.frombuffer(f.read(),dtype='<f4')
    if a.size!=3*n or n==0 or not np.isfinite(a).all(): raise ValueError(f'Invalid point data: {p}')
    return a.reshape(-1,3).astype(float)


def write_ply(p,xyz,rgb=None):
    xyz=np.asarray(xyz,dtype='<f4'); n=len(xyz)
    with p.open('wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty float x\nproperty float y\nproperty float z\n'+('property uchar red\nproperty uchar green\nproperty uchar blue\n' if rgb is not None else '')+'end_header\n').encode())
        if rgb is None: f.write(xyz.tobytes())
        else:
            a=np.empty(n,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))]); a['xyz']=xyz; a['rgb']=rgb; f.write(a.tobytes())


def voxel(p,v):
    _,idx=np.unique(np.floor(p/v).astype(np.int64),axis=0,return_index=True)
    return p[idx]


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--data',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--voxel',type=float,default=.012); ap.add_argument('--distance',type=float,default=.024); a=ap.parse_args()
    if a.voxel<=0 or a.distance<=0: ap.error('voxel and distance must be positive')
    d=a.data; gt=d/'ground_truth'; obs=d/'observations/lidar'; meta=json.loads((d/'metadata.json').read_text(encoding='utf-8'))
    if meta.get('version')!='capture-01' or meta.get('capture_state',{}).get('lidar')!='complete': raise ValueError('Expected completed capture-01 LiDAR data')
    poses=json.loads((gt/'lidar_poses.json').read_text()); ids=[str(x['id']) for x in poses]
    if len(ids)!=meta['lidar_count'] or len(set(ids))!=len(ids) or set(ids)!={x.stem for x in obs.glob('*.ply')}: raise ValueError('Scan/pose ID or count mismatch')
    print('Dataset:',d.resolve(),'Scans:',len(ids),'RGB:',meta['rgb_count'],flush=True)
    clouds=[]; targets=[]; colors=[]; entries=[]; samples=[]; target_samples=[]
    for i,p in enumerate(poses):
        k=ids[i]; R=np.asarray(p['R_camera_to_world']); C=np.asarray(p['center_world_m']); q=read_ply(obs/f'{k}.ply'); mask=np.load(gt/'lidar_target_ids'/f'{k}.npy'); clean=read_ply(gt/'lidar_clean'/f'{k}.ply'); tar=read_ply(gt/'lidar_target'/f'{k}.ply')
        if R.shape!=(3,3) or C.shape!=(3,) or not np.isfinite(R).all() or not np.isfinite(C).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or abs(np.linalg.det(R)-1)>1e-5: raise ValueError(f'Invalid rotation/center {k}')
        if mask.dtype!=bool or mask.shape!=(len(q),) or clean.shape!=q.shape or not mask.any() or len(q)!=p['points'] or mask.sum()!=p['target_points'] or tar.shape!=q[mask].shape or not np.allclose(tar,q[mask],atol=1e-6): raise ValueError(f'Invalid target/clean/count data {k}')
        if np.any(q[:,2]<=0): raise ValueError(f'Points behind sensor {k}')
        world=q@R.T+C; target=world[mask]; clouds.append(world); targets.append(target); samples.append(voxel(world,a.voxel)); target_samples.append(voxel(target,a.voxel)); colors.append(np.tile(np.array([int(127+120*np.cos(i*2.399)),int(127+120*np.cos(i*2.399+2.094)),int(127+120*np.cos(i*2.399+4.189))],dtype=np.uint8),(len(target),1)))
        e=dict(id=k,orbit=p.get('orbit'),azimuth_deg=p.get('azimuth_deg'),elevation_deg=p.get('elevation_deg'),points=len(q),target_points=int(mask.sum()),target_fraction=float(mask.mean()),clean_rmse_m=float(np.sqrt(np.mean(np.sum((q-clean)**2,axis=1))))); entries.append(e); print(k,e['orbit'],e['points'],'target',e['target_points'],flush=True)
    # GT-aligned overlap is an observation diagnostic, NOT registration fitness from estimated poses.
    def overlaps(arr):
        trees=[cKDTree(x) for x in arr]; n=len(arr); mat=np.eye(n)
        for i in range(n):
            for j in range(i):
                f=np.mean(trees[j].query(arr[i],distance_upper_bound=a.distance)[0]<=a.distance); b=np.mean(trees[i].query(arr[j],distance_upper_bound=a.distance)[0]<=a.distance); mat[i,j]=mat[j,i]=min(f,b)
        return mat
    m=overlaps(samples); t=overlaps(target_samples)
    for i,e in enumerate(entries):
        best=sorted((j for j in range(len(ids)) if j!=i),key=lambda j:m[i,j],reverse=True)[:3]; e['best_gt_overlap_neighbors']=[{'id':ids[j],'raw_overlap':float(m[i,j]),'target_overlap':float(t[i,j])} for j in best]; e['previous_three_gt_overlap_max']=float(max(m[i,max(0,i-3):i])) if i else None
    a.out.mkdir(parents=True,exist_ok=True); raw=np.concatenate(clouds); target=np.concatenate(targets)
    write_ply(a.out/'gt_merged_raw.ply',raw); write_ply(a.out/'gt_merged_target.ply',target); write_ply(a.out/'gt_target_by_scan.ply',target,np.concatenate(colors)); np.savetxt(a.out/'raw_overlap.csv',m,delimiter=',',header=','.join(ids),comments=''); np.savetxt(a.out/'target_overlap.csv',t,delimiter=',',header=','.join(ids),comments='')
    report=dict(status='structural_checks_passed',gt_assisted=True,scan_count=len(ids),rgb_count=meta['rgb_count'],raw_points=len(raw),target_points=len(target),target_bounds_m=[target.min(0).tolist(),target.max(0).tolist()],target_extent_m=np.ptp(target,axis=0).tolist(),metadata_extent_m=meta['target_dimensions_m'],overlap_voxel_m=a.voxel,overlap_distance_m=a.distance,scans=entries,limitations='No registration performed. GT pose and labels used. Visual inspection and mesh agreement still required; overlap does not prove successful registration.')
    (a.out/'validation.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8'); print('GT merged target extent (m):',report['target_extent_m']); print('Outputs:',a.out.resolve()); print('Structural checks passed; inspect merged PLY before proceeding.')

if __name__=='__main__': main()
