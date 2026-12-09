import argparse, subprocess, shutil, time
from common import *
from PIL import Image

def parse_model(folder):
 lines=(folder/'images.txt').read_text().splitlines(); est={}; j=0
 while j<len(lines):
  line=lines[j].strip(); j+=1
  if not line or line.startswith('#'): continue
  x=line.split(); j+=1; qw,qx,qy,qz=map(float,x[1:5]); R=Rotation.from_quat([qx,qy,qz,qw]).as_matrix(); t=np.array(x[5:8],float); T=np.eye(4); T[:3,:3]=R.T; T[:3,3]=-R.T@t; est[Path(x[9]).stem]=T
 pts=[]; colors=[]; errors=[]
 for line in (folder/'points3D.txt').read_text().splitlines():
  if not line.strip() or line.startswith('#'): continue
  x=line.split(); pts.append(list(map(float,x[1:4]))); colors.append(list(map(int,x[4:7]))); errors.append(float(x[7]))
 return est,np.array(pts).reshape(-1,3),np.array(colors,dtype=np.uint8).reshape(-1,3),errors

def main():
 ap=args_base(argparse.ArgumentParser()); ap.add_argument('--colmap',default='colmap'); ap.add_argument('--mode',choices=['raw','target'],default='raw'); ap.add_argument('--gpu',action='store_true'); ap.add_argument('--dense',action='store_true'); ap.add_argument('--evaluate',action='store_true'); a=ap.parse_args(); start=time.time(); out=(a.out/'track_m'/a.mode).resolve(); out.mkdir(parents=True,exist_ok=True)
 if (out/'database.db').exists(): raise SystemExit('Existing database: choose new --out or archive previous run')
 ids=read(a.data/'splits.json')['train']; intr=read(a.data/'observations/intrinsics.json'); K=np.array(intr['K']); images=out/'images'; images.mkdir(); masks=out/'masks'
 for i in ids:
  name=i+'.png'; shutil.copy2(a.data/'observations/rgb'/name,images/name)
  if a.mode=='target':
   masks.mkdir(exist_ok=True); p=a.data/'ground_truth/target_masks'/name
   if not p.exists(): p=p.with_suffix('.npy'); m=np.load(p)
   else: m=np.asarray(Image.open(p).convert('L'))
   Image.fromarray((m>0).astype('uint8')*255).save(masks/(name+'.png'))
 def cmd(sub,*args):
  command=[a.colmap,sub,*map(str,args)]; print(command,flush=True)
  with (out/'colmap.log').open('a',encoding='utf-8') as f: subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
 def gpu_flag(sub,old,new):
  h=subprocess.run([a.colmap,sub,'-h'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True).stdout; return new if new in h else old
 db=out/'database.db'; sparse=out/'sparse'; sparse.mkdir(); flag=gpu_flag('feature_extractor','--SiftExtraction.use_gpu','--FeatureExtraction.use_gpu')
 opts=['--database_path',db,'--image_path',images,'--ImageReader.single_camera','1','--ImageReader.camera_model','PINHOLE','--ImageReader.camera_params',','.join(map(str,[K[0,0],K[1,1],K[0,2],K[1,2]])),flag,int(a.gpu)]
 if a.mode=='target': opts+=['--ImageReader.mask_path',masks]
 cmd('feature_extractor',*opts); cmd('exhaustive_matcher','--database_path',db,gpu_flag('exhaustive_matcher','--SiftMatching.use_gpu','--FeatureMatching.use_gpu'),int(a.gpu)); cmd('mapper','--database_path',db,'--image_path',images,'--output_path',sparse,'--Mapper.ba_refine_focal_length',0,'--Mapper.ba_refine_principal_point',0,'--Mapper.ba_refine_extra_params',0)
 models=[]
 for p in sorted(sparse.iterdir()):
  if not p.is_dir(): continue
  txt=out/('text_'+p.name); txt.mkdir(); cmd('model_converter','--input_path',p,'--output_path',txt,'--output_type','TXT'); models.append((p,parse_model(txt)))
 if not models: save(out/'metrics.json',{'status':'no_model','registered':0,'total':len(ids)}); return
 p,(est,pts,rgb,errors)=max(models,key=lambda x:len(x[1][0])); ply(out/'sparse.ply',pts,rgb); save(out/'poses.json',{'frame':'colmap_arbitrary_similarity','camera_to_map':{i:t.tolist() for i,t in est.items()}}); metrics={'registered':len(est),'total':len(ids),'registered_fraction':len(est)/len(ids),'components':[len(x[1][0]) for x in models],'missing':sorted(set(ids)-set(est)),'points':len(pts),'mean_reprojection_px':float(np.mean(errors)) if errors else None,'gt_mask_assisted':a.mode=='target','runtime_s':time.time()-start}
 if a.evaluate and len(est)>=3:
  gt={x['id']:pose(x) for x in read(a.data/'ground_truth/camera_poses.json')}; ev=pose_eval(est,gt,True); metrics['evaluation_only_alignment']=ev; ply(out/'evaluation_only_aligned.ply',ev['scale']*pts@np.array(ev['R']).T+np.array(ev['t']),rgb)
 save(out/'metrics.json',metrics)
 if a.dense:
  dense=out/'dense'; cmd('image_undistorter','--image_path',images,'--input_path',p,'--output_path',dense,'--output_type','COLMAP'); cmd('patch_match_stereo','--workspace_path',dense,'--PatchMatchStereo.geom_consistency',1); cmd('stereo_fusion','--workspace_path',dense,'--input_type','geometric','--output_path',dense/'fused.ply')
if __name__=='__main__': main()
