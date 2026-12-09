"""Identical original/fused fields must give identical common-ray scores."""
import tempfile,argparse
from common import *
from usf08 import Field
from usf import evaluate_field
with tempfile.TemporaryDirectory() as td:
    root=Path(td); data=root/'data'; gt=data/'ground_truth'; out=root/'out'; work=root/'work'; run=work/'controlled'/'guarded'; run.mkdir(parents=True)
    centers=[[0,0,0],[.1,0,0],[0,.1,0]]; ps={}; rows=[]
    for i,c in enumerate(centers):
        k=f'{i:04d}'; T=np.eye(4); T[:3,3]=c; ps[k]=T.tolist(); rows.append(dict(id=k,R_camera_to_world=np.eye(3).tolist(),center_world_m=c))
    save(gt/'lidar_poses.json',rows); save(gt/'camera_poses.json',rows); save(out/'track_p/raw/poses.json',dict(sensor_to_map=ps)); save(data/'splits.json',dict(train=['0001'],validation=['0000'],test=['0002'])); save(data/'observations/intrinsics.json',dict(width=8,height=8,K=[[8,0,4],[0,8,4],[0,0,1]]))
    for name in ('range','target_masks'): (gt/name).mkdir()
    yy,xx=np.meshgrid(np.arange(8)+.5,np.arange(8)+.5,indexing='ij'); r=np.sqrt(1+((xx-4)/8)**2+((yy-4)/8)**2); np.save(gt/'range/0000.npy',r); np.save(gt/'target_masks/0000.npy',np.ones((8,8),bool))
    shape=(30,30,30); origin=np.array([-.75,-.75,0]); z=origin[2]+(np.indices(shape)[2]+.5)*.05; phi=np.clip(1-z,-.1,.1).astype('f4'); w=np.ones(shape,'f4'); f=Field(origin,.05,phi,w,np.zeros(shape,'u4'),np.ones(shape,'u4'),np.ones(shape,'u2')); f.save(work/'field.npz'); f.save(run/'fused_field.npz'); a=argparse.Namespace(work=work,out=out,data=data,mode='controlled',run_name='guarded',field_eval_resolution=8,test=False); row=evaluate_field(a)[0]; assert row['original']==row['fused'] and row['common_coverage']==1.0 and row['fused']['rmse_mm']<.01; print('FIELD EVALUATION PASS')
