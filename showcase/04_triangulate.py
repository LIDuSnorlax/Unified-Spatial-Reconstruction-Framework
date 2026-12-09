"""Known-pose multi-view triangulation from COLMAP verified matches.
Requires numpy, scipy, pillow; uses SQLite read-only. GT camera poses and optional
GT target masks are explicit inputs; no GT depth or mesh is used.
"""
import argparse, json, sqlite3
from pathlib import Path
import numpy as np
from PIL import Image

MAX_ID=2147483647

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def unit(x): return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def ply(path,p,c):
    a=np.empty(len(p),dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))]); a['xyz']=p; a['rgb']=c
    with path.open('wb') as f:
        f.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'.encode()); f.write(a.tobytes())

def triangulate(C,D):
    A=np.eye(3)[None]-D[:,:,None]*D[:,None,:]
    return np.linalg.lstsq(A.sum(0),np.einsum('nij,nj->i',A,C),rcond=None)[0]

def project(X,R,C,K):
    q=np.einsum('nji,nj->ni',R,X-C); z=q[:,2]; uv=q@K.T
    return uv[:,:2]/np.where(abs(z)>1e-10,z,1e-10)[:,None],z

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('data','database','out'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--reproj-px',type=float,default=2.0); p.add_argument('--epipolar-px',type=float,default=1.5); p.add_argument('--min-angle-deg',type=float,default=3.0); p.add_argument('--min-views',type=int,default=3); p.add_argument('--all-scene',action='store_true'); a=p.parse_args()
    if a.min_views<2 or min(a.reproj_px,a.epipolar_px,a.min_angle_deg)<=0: p.error('invalid thresholds')
    ds=a.data; intr=read(ds/'observations/intrinsics.json'); K=np.array(intr['K'],float); inv=np.linalg.inv(K); W,H=intr['width'],intr['height']; train=set(read(ds/'splits.json')['train']); gt={x['id']:x for x in read(ds/'ground_truth/camera_poses.json')}; meta=read(ds/'metadata.json')
    if a.out.exists(): raise SystemExit('Output exists; choose another --out')
    a.out.mkdir(parents=True); cams={}; keys={}; rays={}; colors={}; valid={}
    con=sqlite3.connect(a.database.resolve().as_uri()+'?mode=ro',uri=True)
    with con:
        for i,name in con.execute('SELECT image_id,name FROM images'):
            k=Path(name).stem
            if k not in train: continue
            R=np.array(gt[k]['R_camera_to_world']); C=np.array(gt[k]['center_world_m']); cams[i]=(R,C,k)
            row=con.execute('SELECT rows,cols,data FROM keypoints WHERE image_id=?',(i,)).fetchone()
            if not row: raise RuntimeError(f'No keypoints for {k}')
            n,m,b=row; uv=np.frombuffer(b,dtype='<f4').reshape(n,m)[:,:2].astype(float) if n else np.empty((0,2)); keys[i]=uv
            pix=np.floor(uv).astype(int); ok=(pix[:,0]>=0)&(pix[:,0]<W)&(pix[:,1]>=0)&(pix[:,1]<H); x=np.clip(pix[:,0],0,W-1); y=np.clip(pix[:,1],0,H-1)
            if not a.all_scene: ok &= np.load(ds/'ground_truth/target_masks'/f'{k}.npy')[y,x].astype(bool)
            valid[i]=ok; rays[i]=unit(np.c_[uv,np.ones(n)]@inv.T@R.T)
            with Image.open(ds/'observations/rgb'/f'{k}.png') as im: colors[i]=np.asarray(im.convert('RGB'))[y,x]
        edges=[]; total=0; passed=0; pairs=0
        for pid,n,m,b in con.execute('SELECT pair_id,rows,cols,data FROM two_view_geometries WHERE rows>0'):
            i,j=divmod(pid,MAX_ID)
            if i not in cams or j not in cams or m!=2: continue
            ij=np.frombuffer(b,dtype='<u4').reshape(n,2); total+=n; pairs+=1
            ix,jx=ij.T; keep=valid[i][ix]&valid[j][jx]; ix,jx=ix[keep],jx[keep]
            if not len(ix): continue
            Ri,Ci,_=cams[i]; Rj,Cj,_=cams[j]; t=Rj.T@(Ci-Cj); tx=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]]); F=inv.T@tx@Rj.T@Ri@inv
            x=np.c_[keys[i][ix],np.ones(len(ix))]; y=np.c_[keys[j][jx],np.ones(len(ix))]; Fx=x@F.T; Fty=y@F; err=abs((y*Fx).sum(1))/np.sqrt(np.maximum((Fx[:,:2]**2).sum(1)+(Fty[:,:2]**2).sum(1),1e-20))
            d1=rays[i][ix]; d2=rays[j][jx]; dot=(d1*d2).sum(1); denom=1-dot**2; w=Cj-Ci; u=d1@w; v=d2@w
            l1=(u-dot*v)/np.maximum(denom,1e-12); l2=(dot*u-v)/np.maximum(denom,1e-12)
            keep=(err<=a.epipolar_px)&(denom>=np.sin(np.deg2rad(a.min_angle_deg))**2)&(l1>0)&(l2>0)
            for k in np.flatnonzero(keep): edges.append((float(err[k]),(i,int(ix[k])),(j,int(jx[k]))))
            passed+=int(keep.sum())
    con.close(); print(f'Verified matches {total}; known-pose gated {passed}; pairs {pairs}',flush=True)
    # Union tracks, never allow two keypoints from the same image in one track.
    parent={}; groups={}
    def root(k):
        if k not in parent: parent[k]=k; groups[k]={k[0]:k[1]}
        while parent[k]!=k: parent[k]=parent[parent[k]]; k=parent[k]
        return k
    for _,u,v in sorted(edges):
        r,s=root(u),root(v)
        if r==s or groups[r].keys()&groups[s].keys(): continue
        if len(groups[r])<len(groups[s]): r,s=s,r
        parent[s]=r; groups[r].update(groups.pop(s))
    pts=[]; rgb=[]; tracks=[]; errors=[]
    center=np.array(meta['target_center_m']); extent=np.array(meta['target_dimensions_m']); lo=center-extent/2-.15; hi=center+extent/2+.15
    for g in groups.values():
        if len(g)<a.min_views: continue
        obs=list(g.items()); R=np.array([cams[i][0] for i,j in obs]); C=np.array([cams[i][1] for i,j in obs]); D=np.array([rays[i][j] for i,j in obs]); uv=np.array([keys[i][j] for i,j in obs]); keep=np.arange(len(obs))
        while len(keep)>=a.min_views:
            X=triangulate(C[keep],D[keep]); pred,z=project(X,R[keep],C[keep],K); e=np.linalg.norm(pred-uv[keep],axis=1); e[z<=0]=np.inf
            if np.max(e)<=a.reproj_px: break
            keep=np.delete(keep,np.argmax(e))
        if len(keep)<a.min_views: continue
        angle=np.degrees(np.arccos(np.clip(D[keep]@D[keep].T,-1,1))).max()
        if angle<a.min_angle_deg or (not a.all_scene and (np.any(X<lo) or np.any(X>hi))): continue
        chosen=[obs[k] for k in keep]; c=np.median([colors[i][j] for i,j in chosen],axis=0).astype(np.uint8); pts.append(X); rgb.append(c); errors.extend(e.tolist())
        tracks.append(dict(xyz_world_m=X.tolist(),rgb=c.tolist(),reprojection_rmse_px=float(np.sqrt(np.mean(e**2))),observations=[dict(id=cams[i][2],xy=keys[i][j].tolist()) for i,j in chosen]))
    xyz=np.array(pts).reshape(-1,3); col=np.array(rgb,dtype=np.uint8).reshape(-1,3); ply(a.out/'sparse.ply',xyz,col); save(a.out/'tracks.json',tracks); save(a.out/'poses.json',dict(frame='GT world',camera_to_map={k:np.block([[R,C[:,None]],[np.zeros((1,3)),np.ones((1,1))]]).tolist() for R,C,k in cams.values()}))
    result=dict(status='completed' if len(pts) else 'no_points',points=len(pts),input_train_cameras=len(cams),cameras_with_tracks=len({o['id'] for tr in tracks for o in tr['observations']}),verified_matches=total,gated_matches=passed,mean_reprojection_px=float(np.mean(errors)) if errors else None,mean_track_length=float(np.mean([len(t['observations']) for t in tracks])) if tracks else None,gt_camera_poses_used=True,gt_target_masks_and_bounds_used=not a.all_scene,gt_depth_used=False,frame='GT world',min_views=a.min_views)
    save(a.out/'metrics.json',result); print(json.dumps(result,indent=2)); print('Outputs:',a.out)

if __name__=='__main__': main()
