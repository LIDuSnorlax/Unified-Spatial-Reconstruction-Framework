import tempfile, sys, subprocess, os
from usf09 import *
from usf import update
from usf10_core import reverse_update

def main():
    rng=np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); data=root/'data'; out=root/'out'; work=root/'field'; obs=data/'observations'; (obs/'rgb').mkdir(parents=True); (obs/'lidar').mkdir(); ids=['0000','0001','0002']; K=np.array([[40,0,16],[0,40,16],[0,0,1.]])
        # Three nonparallel visible patches, asymmetric sampling.
        p=np.concatenate([np.c_[rng.uniform(-.35,.35,500),rng.uniform(-.25,.25,500),np.ones(500)],np.c_[np.full(300,.25),rng.uniform(-.25,.25,300),rng.uniform(.65,1.,300)],np.c_[rng.uniform(-.25,.25,200),np.full(200,-.2),rng.uniform(.7,1.,200)]])
        ps={}; models={}; cameras={}; points={str(i):dict(xyz=v.tolist(),rgb=[80,120,170],track=3,error=.5) for i,v in enumerate(p[::15])}; P=np.array([v['xyz'] for v in points.values()]); observations={}
        for j,k in enumerate(ids):
            T=np.eye(4); T[:3,3]=[.06*j,.02*j*j,0]; ps[k]=T.tolist(); ply(obs/'lidar'/f'{k}.ply',p-T[:3,3]); Image.fromarray(np.full((32,32,3),100,np.uint8)).save(obs/'rgb'/f'{k}.png'); q=P-T[:3,3]; uv=q[:,:2]/q[:,2:]*40+16; observations[k]=dict(image_id=j+1,uv=uv.tolist(),pid=list(map(int,points)))
        save(out/'track_p/raw/poses.json',dict(sensor_to_map=ps)); save(obs/'intrinsics.json',dict(K=K.tolist(),width=32,height=32)); save(data/'splits.json',dict(train=ids,validation=[],test=[])); a=argparse.Namespace(data=data,out=out,work=work,stride=1,voxel=.05,trunc=.1); build(a); f=Field.load(work/'field.npz'); assert len(f.surface())>0; assert np.isfinite(f.raycast(np.array([[0,0,0.]]),np.array([[0,0,1.]]),far=2)).all()
        R=Rotation.from_rotvec([.2,-.3,.1]).as_matrix(); t=np.array([.3,.2,-.1]); v=(P-t)@R/1.3; c=(np.array([np.array(T)[:3,3] for T in ps.values()])-t)@R/1.3; best,cands=fit_similarity(v,c,f,np.ones(len(v)),starts=48,visibility=(np.repeat(c[:1],len(v),axis=0),v)); assert np.isfinite(best['cost']); print('Similarity candidate',pack(best),flush=True)
        # Test BA and native-frame training independently of ambiguity gate.
        models=dict(name='0',accepted=True,poses=ps,points=points,observations=observations); save(work/'blind/component_0/model.json',models); a.mode='blind'; a.uniform=False; a.ba_iterations=1; a.allow_ambiguous=False; a.no_pnp=True; a.sfm=None; refine(a); a.run_name='smoke'; a.resolution=32; a.batch=8; a.geo_batch=8; a.samples=16; a.lr=.0005; a.pose_lr=.0001; a.steps=4; a.warmup=0; a.geometry_weight=.02; a.optimize='alternating'; a.guard=True; a.reprojection_weight=.001; a.camera_rays=16; a.refresh=1; train_neural(a); assert (work/'blind/smoke/checkpoint.pt').exists(); assert (work/'blind/smoke/poses.json').exists(); a.resolution=32; a.update_rays=16; update(a); assert (work/'blind/smoke/fused_field.npz').exists(); assert (work/'blind/smoke/pose_guard.json').exists(); g=Field.load(work/'blind/smoke/fused_field.npz'); assert np.array_equal(g.views,f.views) and np.array_equal(g.free,f.free); color_native(a); assert (work/'blind/smoke/surface_fused.ply').exists(); a.work=work; a.field_run='smoke'; a.run_name='round2'; a.steps=2; train_neural(a); update(a); assert (work/'blind/round2/fused_field.npz').exists(); assert read(work/'blind/round2/configuration.json')['parent_run']=='smoke'; assert not (data/'ground_truth').exists(); print('SELFTEST PASS (no GT directory)',flush=True)
if __name__=='__main__': main()
