"""Dataset Generator 1.1. Run in Blender Scripting workspace; select chair meshes first.
No USF dependency. Camera convention: OpenCV x right, y down, z forward.
"""
import bpy, math, json, time
from pathlib import Path
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

# ---- User configuration ----
ROOT = Path(r'E:\A0Render\Render\datasets')
NAME = 'scene_chair_002_quick'
QUICK = True                  # False: 90 RGB + 24 LiDAR scans
WIDTH, HEIGHT = 800, 800
TARGET_HEIGHT_M = 1.0  # assumed chair height; set None to use scene units
FRAME_FILL = 0.80
LIDAR_FILL = 0.85
ENGINE = 'CYCLES'             # or 'BLENDER_EEVEE_NEXT' on Blender 4.x
SAMPLES = 32
LIDAR_H, LIDAR_V = 360, 192
LIDAR_H_FOV, LIDAR_V_FOV = 55., 60.
LIDAR_NOISE_M = 0.005
LIDAR_DROPOUT = 0.01
SEED = 2026
# ----------------------------

def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

def pose(center, target):
    c = Vector(center)
    rot = (Vector(target)-c).to_track_quat('-Z','Y').to_matrix()
    R = np.array(rot, dtype=float) @ np.diag([1.,-1.,-1.])
    return R, np.array(c,dtype=float), rot

def record(R,C,scale):
    C = C*scale
    return dict(R_camera_to_world=R.tolist(), center_world_m=C.tolist(),
                R_world_to_camera=R.T.tolist(), t_world_to_camera_m=(-R.T@C).tolist())

def orbit(target,radius,az,el):
    a,e = np.radians([az,el]); return target+radius*np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])

def write_ply(path, points):
    points=np.asarray(points,dtype='<f4').reshape(-1,3)
    with path.open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header\n'%len(points)).encode())
        f.write(points.tobytes())

def main():
    scene=bpy.context.scene
    selected=set(bpy.context.selected_objects)
    def belongs(o):
        while o is not None:
            if o in selected: return True
            o=o.parent
        return False
    if not selected: raise RuntimeError('Select chair mesh(es) or parent before running; do not select floor/lights.')
    deps=bpy.context.evaluated_depsgraph_get()
    verts=[]; faces=[]; target_pts=[]; names=[]; target_faces=[]; target_names=[]; face_target=[]
    # Freeze evaluated geometry once for both GT and independent scan rays.
    # Includes ordinary visible mesh objects; instances and shader displacement are not expanded.
    for o in scene.objects:
        if o.type!='MESH' or o.hide_render or not o.visible_get(): continue
        ev=o.evaluated_get(deps); mesh=ev.to_mesh()
        try:
            if not mesh or not mesh.vertices: continue
            vv=[ev.matrix_world@v.co for v in mesh.vertices]
            off=len(verts); verts.extend(vv)
            mesh.calc_loop_triangles(); ff=[tuple(off+i for i in t.vertices) for t in mesh.loop_triangles]; faces.extend(ff)
            face_target.extend([belongs(o)]*len(ff))
            if belongs(o): target_faces.extend(ff); target_names.append(o.name)
            names.append(o.name)
            if belongs(o): target_pts.extend(vv)
        finally: ev.to_mesh_clear()
    if not target_pts or not faces: raise RuntimeError('No selected visible chair mesh found.')
    arr=np.array(target_pts); target=(arr.min(0)+arr.max(0))/2
    size=float(np.linalg.norm(arr.max(0)-arr.min(0)))
    if size<1e-6: raise RuntimeError('Chair bounds degenerate')
    scale=float(scene.unit_settings.scale_length or 1.)
    if TARGET_HEIGHT_M is not None:
        height=float(np.ptp(arr[:,2]))
        if height<=1e-6 or TARGET_HEIGHT_M<=0: raise RuntimeError('Invalid target height')
        scale=TARGET_HEIGHT_M/height
    corners=np.array([[x,y,z] for x in [arr[:,0].min(),arr[:,0].max()] for y in [arr[:,1].min(),arr[:,1].max()] for z in [arr[:,2].min(),arr[:,2].max()]])
    face_target=np.asarray(face_target,dtype=bool)
    def fit_radius(az,el,fx,fy,fill):
        R,_,_=pose(orbit(target,size,az,el),target)
        q=(corners-target)@R
        return max(size*.55,float(np.max(np.maximum(abs(q[:,0])*fx,abs(q[:,1])*fy)/fill-q[:,2])))*1.02
    radius=2.2*size
    bvh=BVHTree.FromPolygons(verts,faces,all_triangles=True)
    out=ROOT/(NAME if QUICK else NAME.removesuffix('_quick')+'_full')
    if out.exists() and any(out.iterdir()): raise RuntimeError(f'Output exists: {out}. Change NAME to avoid overwrite.')
    for d in ['observations/rgb','observations/lidar','ground_truth/range','ground_truth/z','ground_truth/normals','ground_truth/masks','ground_truth/target_masks','ground_truth/lidar_target','ground_truth/lidar_target_ids']:
        (out/d).mkdir(parents=True,exist_ok=True)
    dump(out/'metadata.json',dict(status='incomplete',version='1.1',quick=QUICK))
    with (out/'ground_truth/scene.obj').open('w') as f:
        f.write('# world coordinates in meters; evaluated mesh triangles\n')
        for v in verts: f.write('v %.9g %.9g %.9g\n'%tuple(np.array(v)*scale))
        for a,b,c in faces: f.write(f'f {a+1} {b+1} {c+1}\n')
    with (out/'ground_truth/target.obj').open('w') as f:
        used=sorted({i for face in target_faces for i in face}); remap={j:i+1 for i,j in enumerate(used)}
        for j in used: f.write('v %.9g %.9g %.9g\n'%tuple(np.array(verts[j])*scale))
        for face in target_faces: f.write('f %d %d %d\n'%tuple(remap[j] for j in face))
    # Save original scene settings, temporary camera only.
    render=scene.render; oldcam=scene.camera
    attrs=['engine','resolution_x','resolution_y','resolution_percentage','pixel_aspect_x','pixel_aspect_y','filepath','film_transparent','use_border','use_crop_to_border','use_file_extension','use_compositing','use_sequencer']
    old={k:getattr(render,k) for k in attrs}; oldfmt=render.image_settings.file_format; oldcolor=render.image_settings.color_mode; olddepth=render.image_settings.color_depth
    oldsamples=scene.cycles.samples if hasattr(scene,'cycles') else None
    camdata=bpy.data.cameras.new('DatasetCapture_TEMP'); cam=bpy.data.objects.new('DatasetCapture_TEMP',camdata); scene.collection.objects.link(cam)
    rgbposes=[]; lidarposes=[]; stats=[]; rng=np.random.default_rng(SEED)
    w,h=(400,400) if QUICK else (WIDTH,HEIGHT)
    camdata.type='PERSP'; camdata.sensor_fit='HORIZONTAL'; camdata.sensor_width=36; camdata.lens=35; camdata.clip_start=max(size*.001,1e-5); camdata.clip_end=radius+size*30
    focal=camdata.lens/camdata.sensor_width*w; K=[[focal,0,w/2],[0,focal,h/2],[0,0,1]]
    def ray(o,d): return bvh.ray_cast(Vector(o),Vector(d),camdata.clip_end)
    try:
        scene.camera=cam; render.engine=ENGINE
        if ENGINE=='CYCLES': scene.cycles.samples=SAMPLES
        render.resolution_x=w; render.resolution_y=h; render.resolution_percentage=100
        render.pixel_aspect_x=render.pixel_aspect_y=1; render.film_transparent=False
        render.use_border=False; render.use_crop_to_border=False; render.use_file_extension=True; render.use_compositing=False; render.use_sequencer=False
        render.image_settings.file_format='PNG'; render.image_settings.color_mode='RGB'; render.image_settings.color_depth='8'
        count=24 if QUICK else 90
        elevations=[15,35,55]; per=count//3
        splits={'train':[],'validation':[],'test':[]}
        for i in range(count):
            ring,j=divmod(i,per); az=360*j/per+ring*180/per
            rr=fit_radius(az,elevations[ring],2*focal/w,2*focal/h,FRAME_FILL)
            R,C,rot=pose(orbit(target,rr,az,elevations[ring]),target)
            cam.location=Vector(C); cam.rotation_euler=rot.to_euler(); bpy.context.view_layer.update()
            stem=f'{i:04d}'; render.filepath=str(out/'observations/rgb'/f'{stem}.png'); bpy.ops.render.render(write_still=True)
            ranges=np.full((h,w),np.nan,np.float32); z=ranges.copy(); normals=np.full((h,w,3),np.nan,np.float32)
            target_mask=np.zeros((h,w),bool)
            for y in range(h):
                for x in range(w):
                    d=np.array([(x+.5-w/2)/focal,(y+.5-h/2)/focal,1.]); d/=np.linalg.norm(d)
                    loc,n,idx,dist=ray(C,R@d)
                    if loc is not None:
                        ranges[y,x]=dist*scale; z[y,x]=dist*d[2]*scale; normals[y,x]=np.asarray(n); target_mask[y,x]=face_target[idx]
            mask=np.isfinite(ranges)
            for folder,a in [('range',ranges),('z',z),('normals',normals),('masks',mask),('target_masks',target_mask)]: np.save(out/'ground_truth'/folder/f'{stem}.npy',a)
            split='test' if j==per-1 or (not QUICK and j==per//2) else 'validation' if j==per//3 or (not QUICK and j==2*per//3) else 'train'
            splits[split].append(stem)
            rgbposes.append(dict(id=stem,**record(R,C,scale)))
            stats.append(dict(id=stem,valid_depth_pixels=int(mask.sum()),target_pixels=int(target_mask.sum()),split=split)); print(f'RGB {i+1}/{count}: {mask.sum()} hits, {target_mask.sum()} target pixels',flush=True)
        scans=8 if QUICK else 24
        nh,nv=(240,128) if QUICK else (LIDAR_H,LIDAR_V)
        for i in range(scans):
            az=360*(i+.37)/scans; el=18 if i%2==0 else 32
            # fixed angular grid, adaptive distance; angular elevation differs from pinhole
            rr=fit_radius(az,el,1/math.tan(math.radians(LIDAR_H_FOV/2)),1/math.tan(math.radians(LIDAR_V_FOV/2)),LIDAR_FILL)
            R,C,_=pose(orbit(target,rr,az,el),target)
            max_range=float(np.max(np.linalg.norm(corners-C,axis=1)))+size*.20
            pts=[]; clean=[]; rayids=[]; labels=[]
            for y,e in enumerate(np.linspace(-LIDAR_V_FOV/2,LIDAR_V_FOV/2,nv)):
                for x,a in enumerate(np.linspace(-LIDAR_H_FOV/2,LIDAR_H_FOV/2,nh)):
                    a,e1=np.radians([a,e]); d=np.array([np.sin(a)*np.cos(e1),np.sin(e1),np.cos(a)*np.cos(e1)])
                    loc,n,idx,dist=bvh.ray_cast(Vector(C),Vector(R@d),max_range)
                    if loc is None or rng.random()<LIDAR_DROPOUT: continue
                    r=dist*scale; rn=r+rng.normal(0,LIDAR_NOISE_M)
                    if rn<=0: continue
                    pts.append(d*rn); clean.append(d*r); rayids.append(y*nh+x); labels.append(face_target[idx])
            stem=f'{i:04d}'; write_ply(out/'observations/lidar'/f'{stem}.ply',pts)
            (out/'ground_truth/lidar_clean').mkdir(exist_ok=True); write_ply(out/'ground_truth/lidar_clean'/f'{stem}.ply',clean)
            np.save(out/'observations/lidar'/f'{stem}_ray_ids.npy',np.asarray(rayids,np.int32))
            labels=np.asarray(labels,bool); pts_arr=np.asarray(pts).reshape(-1,3)
            write_ply(out/'ground_truth/lidar_target'/f'{stem}.ply',pts_arr[labels])
            np.save(out/'ground_truth/lidar_target_ids'/f'{stem}.npy',labels)
            lidarposes.append(dict(id=stem,**record(R,C,scale),points=len(pts),target_points=int(labels.sum()),max_range_m=max_range*scale))
            print(f'LiDAR {i+1}/{scans}: {len(pts)} hits, {labels.sum()} target points',flush=True)
        dump(out/'observations/intrinsics.json',dict(width=w,height=h,K=K,pixel_convention='pixel centers x+0.5,y+0.5',distortion=[0,0,0,0,0],lidar=dict(horizontal_samples=nh,vertical_samples=nv,horizontal_fov_deg=LIDAR_H_FOV,vertical_fov_deg=LIDAR_V_FOV,axes='x right y down z forward')))
        dump(out/'ground_truth/camera_poses.json',rgbposes); dump(out/'ground_truth/lidar_poses.json',lidarposes)
        dump(out/'splits.json',splits)
        dump(out/'metadata.json',dict(status='complete',version='1.1',quick=QUICK,engine=ENGINE,blender_version=bpy.app.version_string,source_blend=bpy.data.filepath,unit_scale_m=scale,original_unit_scale_m=float(scene.unit_settings.scale_length or 1.),assumed_target_height_m=TARGET_HEIGHT_M,target_height_m=float(np.ptp(arr[:,2]))*scale,target_mesh_objects=target_names,target_center_m=(target*scale).tolist(),target_diagonal_m=size*scale,mesh_objects=names,rgb_count=count,lidar_count=scans,lidar_noise_m=LIDAR_NOISE_M,lidar_dropout=LIDAR_DROPOUT,seed=SEED,depth='range along unit ray; z optical-axis depth; NaN invalid',normals='world geometric triangle normals',rgb_stats=stats,limitations='Static evaluated visible meshes; no instance expansion, transparency or shader displacement in ray geometry. LiDAR XYZ only, independent ray directions but shared scene geometry. Target masks and target point subsets are GT-assisted; do not use in blind benchmarks. Physical scale is assumed if target height specified.'))
        print('Dataset complete:',out,flush=True)
    finally:
        scene.camera=oldcam
        for k,v in old.items(): setattr(render,k,v)
        render.image_settings.file_format=oldfmt; render.image_settings.color_mode=oldcolor; render.image_settings.color_depth=olddepth
        if oldsamples is not None: scene.cycles.samples=oldsamples
        bpy.data.objects.remove(cam,do_unlink=True); bpy.data.cameras.remove(camdata)

if __name__=='__main__': main()
