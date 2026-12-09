from pathlib import Path
import json, numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
ROOT=Path(r'E:\A0Render\Render')
DATA=ROOT/'datasets'/'scene_chair_002_full'
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def pose(r):
 T=np.eye(4); T[:3,:3]=Rotation.from_matrix(r['R_camera_to_world']).as_matrix(); T[:3,3]=r['center_world_m']; return T
def transform(p,T): return p@T[:3,:3].T+T[:3,3]
def align(a,b,scale=False):
 a,b=np.asarray(a),np.asarray(b); x=a-a.mean(0); y=b-b.mean(0)
 if len(a)<3 or np.linalg.matrix_rank(x)<2: raise ValueError('Insufficient noncollinear centers for alignment')
 u,d,v=np.linalg.svd(y.T@x); D=np.eye(3); D[-1,-1]=np.linalg.det(u@v); R=u@D@v; s=float((d*np.diag(D)).sum()/(x*x).sum()) if scale else 1.; t=b.mean(0)-s*R@a.mean(0); return s,R,t
def pose_eval(est,gt,scale=False):
 ids=sorted(set(est)&set(gt)); a=np.array([est[i][:3,3] for i in ids]); b=np.array([gt[i][:3,3] for i in ids]); s,R,t=align(a,b,scale); e=np.linalg.norm(s*a@R.T+t-b,axis=1); rot=[float(Rotation.from_matrix(gt[i][:3,:3].T@R@est[i][:3,:3]).magnitude()*180/np.pi) for i in ids]; return dict(count=len(ids),scale=s,R=R.tolist(),t=t.tolist(),ate_rmse_m=float(np.sqrt(np.mean(e**2))),rotation_mean_deg=float(np.mean(rot)),per_pose=[dict(id=i,translation_m=float(v),rotation_deg=w) for i,v,w in zip(ids,e,rot)])
def geom_eval(p,q):
 if not len(p) or not len(q): return {'status':'empty'}
 a=cKDTree(q).query(p)[0]; b=cKDTree(p).query(q)[0]; out={'accuracy_mean_m':float(a.mean()),'completeness_mean_m':float(b.mean()),'chamfer_L1_sum_m':float(a.mean()+b.mean())}
 for mm in [5,10,20]:
  pr=float(np.mean(a<=mm/1000)); re=float(np.mean(b<=mm/1000)); out[str(mm)+'mm']={'precision':pr,'recall':re,'fscore':2*pr*re/max(pr+re,1e-12)}
 return out
def ply(path,p,rgb=None):
 p=np.asarray(p,dtype='<f4').reshape(-1,3); path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('wb') as f:
  f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n'%len(p)+('property uchar red\nproperty uchar green\nproperty uchar blue\n' if rgb is not None else '')+'end_header\n').encode());
  if rgb is None: f.write(p.tobytes())
  else:
   a=np.empty(len(p),dtype=[('p','<f4',(3,)),('c','u1',(3,))]); a['p']=p; a['c']=rgb; f.write(a.tobytes())
def args_base(parser):
 parser.add_argument('--data',type=Path,default=DATA); parser.add_argument('--out',type=Path,default=ROOT/'results'/'scene_chair_002_full'); return parser
