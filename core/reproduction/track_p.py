import argparse, copy, time
from common import *

def main():
 ap=args_base(argparse.ArgumentParser()); ap.add_argument('--mode',choices=['raw','target','auto','gt'],default='auto'); ap.add_argument('--voxel',type=float,default=.012); ap.add_argument('--no-graph',action='store_true'); ap.add_argument('--gicp',action='store_true'); ap.add_argument('--evaluate',action='store_true'); a=ap.parse_args()
 import open3d as o
 r=o.pipelines.registration; o.utility.random.seed(2026); v=a.voxel; start=time.time(); out=a.out/'track_p'/(a.mode+('_gicp' if a.gicp else '')+('_chain' if a.no_graph else '')); out.mkdir(parents=True,exist_ok=True)
 src=a.data/('ground_truth/lidar_target' if a.mode=='target' else 'observations/lidar'); files=sorted(src.glob('*.ply')); assert len(files)>=3,src
 ids=[p.stem for p in files]; clouds=[]; features=[]; full=[]; kept=[]
 for f in files:
  c=o.io.read_point_cloud(str(f)); assert len(c.points)>100,f
  idx=np.arange(len(c.points))
  if a.mode=='auto':
   _,ix=c.segment_plane(distance_threshold=.012,ransac_n=3,num_iterations=1200)
   if len(ix)>len(c.points)*.4: c=c.select_by_index(ix,invert=True); idx=np.setdiff1d(idx,ix)
  kept.append(idx)
  full.append(c); c=c.voxel_down_sample(v); c.estimate_normals(o.geometry.KDTreeSearchParamHybrid(radius=3*v,max_nn=40)); c.orient_normals_towards_camera_location(np.zeros(3)); clouds.append(c); features.append(r.compute_fpfh_feature(c,o.geometry.KDTreeSearchParamHybrid(radius=5*v,max_nn=100)))
 def pair(i,j,init=None):
  x,y=clouds[i],clouds[j]
  if init is None:
   z=r.registration_ransac_based_on_feature_matching(x,y,features[i],features[j],True,2*v,r.TransformationEstimationPointToPoint(False),3,[r.CorrespondenceCheckerBasedOnEdgeLength(.9),r.CorrespondenceCheckerBasedOnDistance(2*v)],r.RANSACConvergenceCriteria(50000,.999)); init=z.transformation
  if a.gicp: z=r.registration_generalized_icp(x,y,2*v,init,r.TransformationEstimationForGeneralizedICP(),r.ICPConvergenceCriteria(max_iteration=60))
  else: z=r.registration_icp(x,y,2*v,init,r.TransformationEstimationPointToPlane(),r.ICPConvergenceCriteria(max_iteration=60))
  rev=r.evaluate_registration(y,x,2*v,np.linalg.inv(z.transformation)); return z,min(z.fitness,rev.fitness)
 edges=[]; poses={}; n=len(ids)
 if a.mode=='gt': poses={x['id']:pose(x) for x in read(a.data/'ground_truth/lidar_poses.json')}; frame='blender_world_gt_assisted'
 else:
  frame='scan_0000'; graph=r.PoseGraph(); graph.nodes.append(r.PoseGraphNode(np.eye(4))); poses[ids[0]]=np.eye(4)
  for j in range(1,n):
   cand=[]
   for i in range(max(0,j-3),j):
    if ids[i] not in poses: continue
    z,score=pair(j,i); edges.append(dict(source=ids[j],target=ids[i],fitness=float(score),rmse=float(z.inlier_rmse),kind='candidate')); cand.append((score,i,z))
   if not cand or max(c[0] for c in cand)<.20:
    save(out/'edges.json',edges); raise RuntimeError(f'No reliable connection for scan {ids[j]}; partial results logged, not silently merged')
   score,i,z=max(cand,key=lambda c:c[0]); T=z.transformation; poses[ids[j]]=poses[ids[i]]@T; graph.nodes.append(r.PoseGraphNode(poses[ids[j]])); graph.edges.append(r.PoseGraphEdge(j,i,T,r.get_information_matrix_from_point_clouds(clouds[j],clouds[i],2*v,T),False)); print(ids[j],i,score,flush=True)
  if not a.no_graph:
   for j in range(n):
    for i in range(j):
     if min(j-i,n-j+i)>4: continue
     T=np.linalg.inv(poses[ids[i]])@poses[ids[j]]; z,score=pair(j,i,T); delta=np.linalg.inv(T)@z.transformation
     if score>.30 and np.linalg.norm(delta[:3,3])<.08 and Rotation.from_matrix(delta[:3,:3]).magnitude()<.15:
      graph.edges.append(r.PoseGraphEdge(j,i,z.transformation,r.get_information_matrix_from_point_clouds(clouds[j],clouds[i],2*v,z.transformation),True)); edges.append(dict(source=ids[j],target=ids[i],fitness=float(score),kind='loop'))
   r.global_optimization(graph,r.GlobalOptimizationLevenbergMarquardt(),r.GlobalOptimizationConvergenceCriteria(),r.GlobalOptimizationOption(max_correspondence_distance=2*v,edge_prune_threshold=.25,reference_node=0)); poses={k:graph.nodes[i].pose for i,k in enumerate(ids)}
 p=np.concatenate([transform(np.asarray(c.points),poses[k]) for k,c in zip(ids,full)]); ply(out/'merged.ply',p); save(out/'poses.json',{'frame':frame,'sensor_to_map':{k:t.tolist() for k,t in poses.items()}}); save(out/'edges.json',edges); metrics={'mode':a.mode,'count':len(poses),'runtime_s':time.time()-start,'input_gt_labels':a.mode=='target','input_gt_poses':a.mode=='gt'}
 if a.evaluate:
  gt={x['id']:pose(x) for x in read(a.data/'ground_truth/lidar_poses.json')}; ev=pose_eval(poses,gt); metrics['evaluation_only_alignment']=ev; s,R,t=ev['scale'],np.array(ev['R']),np.array(ev['t']); pp=p@R.T+t; mesh=o.io.read_triangle_mesh(str(a.data/'ground_truth/target.obj')); q=np.asarray(mesh.sample_points_uniformly(100000).points); labels=np.concatenate([np.ones(len(c.points),bool) if a.mode=='target' else np.load(a.data/'ground_truth/lidar_target_ids'/f'{k}.npy').astype(bool)[ix] for k,c,ix in zip(ids,full,kept)]); metrics['evaluation_only_target_geometry']=geom_eval(pp[labels],q); metrics['retained_target_fraction']=float(labels.mean()); ply(out/'evaluation_only_aligned.ply',pp); ply(out/'evaluation_only_target.ply',pp[labels])
 save(out/'metrics.json',metrics)
if __name__=='__main__': main()
