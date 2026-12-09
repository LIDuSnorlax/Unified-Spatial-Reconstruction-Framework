"""USF Showcase clean pipeline — stage 01: capture. Run in Blender Scripting workspace; select target meshes or their parents.
No USF dependency. Camera convention: OpenCV x right, y down, z forward.
"""
import bpy, math, json, time, hashlib
from pathlib import Path
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

# ---- User configuration ----
ROOT = Path(r'E:\A0Render\USF_Showcase\datasets')
NAME = 'scene_sofa_001'
QUICK = True                  # True: 30 RGB / 16 scans; False: 180 RGB / 48 scans
MODE = "both"                 # "both", "rgb", or "lidar"
WIDTH, HEIGHT = 1024, 1024
TARGET_HEIGHT_M = None  # use Blender scene units; set e.g. 1.0 to assume a target height in meters
FRAME_FILL = 0.80
LIDAR_FILL = 0.85
ENGINE = 'CYCLES'             # or 'BLENDER_EEVEE_NEXT' on Blender 4.x
SAMPLES = 32
LIDAR_H, LIDAR_V = 360, 192
LIDAR_H_FOV, LIDAR_V_FOV = 55., 60.
LIDAR_NOISE_M = 0.0
LIDAR_DROPOUT = 0.0
SEED = 2026
# ----------------------------

def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)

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
    if MODE not in ('both','rgb','lidar'): raise ValueError('MODE must be both, rgb or lidar')
    if not bpy.data.filepath: raise RuntimeError('Save the source .blend first')
    if not 0 <= LIDAR_DROPOUT < 1 or LIDAR_NOISE_M < 0: raise ValueError('Invalid LiDAR noise/dropout')
    if WIDTH != HEIGHT: raise ValueError('This capture uses square images; WIDTH must equal HEIGHT')
    if any(v<=0 for v in (WIDTH,HEIGHT,LIDAR_H,LIDAR_V)): raise ValueError('Invalid dimensions')
    if not 0 < FRAME_FILL <= 1 or not 0 < LIDAR_FILL <= 1 or not 0 < LIDAR_H_FOV < 180 or not 0 < LIDAR_V_FOV < 180: raise ValueError('Invalid FOV/fill')
    selected=set(bpy.context.selected_objects)
    def belongs(o):
        while o is not None:
            if o in selected: return True
            o=o.parent
        return False
    if not selected: raise RuntimeError('Select target mesh(es) or parent before running; do not select floor/lights.')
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
    if not target_pts or not faces: raise RuntimeError('No selected visible target mesh found.')
    arr=np.array(target_pts); target=(arr.min(0)+arr.max(0))/2
    size=float(np.linalg.norm(arr.max(0)-arr.min(0)))
    if size<1e-6: raise RuntimeError('Target bounds degenerate')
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
    # Fixed radius across all planned views, computed conservatively from the bounding box.
    w,h=(400,400) if QUICK else (WIDTH,HEIGHT)
    focal=35./36*w
    K=[[focal,0,w/2],[0,focal,h/2],[0,0,1]]
    count=30 if QUICK else 180
    elevations=[5,15,22,35,55]; per=count//len(elevations)
    rgb_angles=[(360*j/per+ring*180/per,el) for ring,el in enumerate(elevations) for j in range(per)]
    main_n,high_n=(12,4) if QUICK else (36,12)
    lidar_angles=[(360*i/main_n,20.) for i in range(main_n)]+[(360*i/high_n+180/high_n,45.) for i in range(high_n)]
    scans=len(lidar_angles)
    nh,nv=(240,128) if QUICK else (LIDAR_H,LIDAR_V)
    rgb_radius=max(fit_radius(az,el,2*focal/w,2*focal/h,FRAME_FILL) for az,el in rgb_angles)
    lidar_radius=max(fit_radius(az,el,1/math.tan(math.radians(LIDAR_H_FOV/2)),1/math.tan(math.radians(LIDAR_V_FOV/2)),LIDAR_FILL) for az,el in lidar_angles)
    radius=max(rgb_radius,lidar_radius)
    bvh=BVHTree.FromPolygons(verts,faces,all_triangles=True)
    out=ROOT/(NAME+'_pilot' if QUICK else NAME)
    fingerprint=hashlib.sha256()
    for arr_hash in (np.asarray(verts,dtype='<f8'),np.asarray(faces,dtype='<i8'),face_target): fingerprint.update(arr_hash.tobytes())
    config=dict(version='capture-01',source_blend=bpy.data.filepath,frame=scene.frame_current,geometry_sha256=fingerprint.hexdigest(),target_mesh_objects=target_names,unit_scale_m=scale,quick=QUICK,width=w,height=h,engine=ENGINE,samples=SAMPLES,frame_fill=FRAME_FILL,lidar_fill=LIDAR_FILL,lidar_h=nh,lidar_v=nv,lidar_h_fov=LIDAR_H_FOV,lidar_v_fov=LIDAR_V_FOV,lidar_noise_m=LIDAR_NOISE_M,lidar_dropout=LIDAR_DROPOUT,seed=SEED,rgb_radius_m=rgb_radius*scale,lidar_radius_m=lidar_radius*scale)
    meta_path=out/'metadata.json'
    requested=['rgb','lidar'] if MODE=='both' else [MODE]
    if out.exists() and any(out.iterdir()):
        if not meta_path.is_file(): raise RuntimeError(f'Unrecognized output: {out}. Change NAME.')
        meta=json.loads(meta_path.read_text(encoding='utf-8'))
        if meta.get('capture_config')!=config: raise RuntimeError('Capture configuration or geometry changed. Use new NAME or restore original settings.')
        states=meta['capture_state']
        for part in requested:
            if states[part]!='pending': raise RuntimeError(f'{part} is {states[part]}; refusing overwrite. Choose other MODE or new NAME.')
    else:
        for d in ['observations/rgb','observations/lidar','ground_truth/range','ground_truth/z','ground_truth/normals','ground_truth/masks','ground_truth/target_masks','ground_truth/lidar_target','ground_truth/lidar_target_ids','ground_truth/lidar_clean']:
            (out/d).mkdir(parents=True,exist_ok=True)
        states={'rgb':'pending','lidar':'pending'}
        meta=dict(status='incomplete',version='capture-01',capture_config=config,capture_state=states,quick=QUICK,engine=ENGINE,blender_version=bpy.app.version_string,source_blend=bpy.data.filepath,unit_scale_m=scale,original_unit_scale_m=float(scene.unit_settings.scale_length or 1.),assumed_target_height_m=TARGET_HEIGHT_M,target_height_m=float(np.ptp(arr[:,2]))*scale,target_mesh_objects=target_names,target_center_m=(target*scale).tolist(),target_diagonal_m=size*scale,target_dimensions_m=(np.ptp(arr,axis=0)*scale).tolist(),mesh_objects=names,rgb_count=0,lidar_count=0,lidar_noise_m=LIDAR_NOISE_M,lidar_dropout=LIDAR_DROPOUT,seed=SEED,depth='range along unit ray; z optical-axis depth; NaN invalid',normals='world geometric triangle normals',limitations='Static evaluated visible meshes; no instance expansion, transparency or shader displacement in ray geometry. LiDAR XYZ only. Target masks and target point subsets are GT-assisted. Physical scale follows Blender units unless target height specified.')
        with (out/'ground_truth/scene.obj').open('w') as f:
            f.write('# world coordinates in meters; evaluated mesh triangles\n')
            for v in verts: f.write('v %.9g %.9g %.9g\n'%tuple(np.array(v)*scale))
            for a,b,c in faces: f.write(f'f {a+1} {b+1} {c+1}\n')
        with (out/'ground_truth/target.obj').open('w') as f:
            used=sorted({i for face in target_faces for i in face}); remap={j:i+1 for i,j in enumerate(used)}
            for j in used: f.write('v %.9g %.9g %.9g\n'%tuple(np.array(verts[j])*scale))
            for face in target_faces: f.write('f %d %d %d\n'%tuple(remap[j] for j in face))
        dump(meta_path,meta)
    dump(out/'observations/intrinsics.json',dict(width=w,height=h,K=K,pixel_convention='pixel centers x+0.5,y+0.5',distortion=[0,0,0,0,0],lidar=dict(horizontal_samples=nh,vertical_samples=nv,horizontal_fov_deg=LIDAR_H_FOV,vertical_fov_deg=LIDAR_V_FOV,axes='x right y down z forward')))
    print('Target:',target_names,'dimensions (m):',meta['target_dimensions_m'],flush=True)
    print('Output:',out,'mode:',MODE,'RGB radius (m):',rgb_radius*scale,'LiDAR radius (m):',lidar_radius*scale,flush=True)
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
    markers=[(m,m.camera) for m in scene.timeline_markers if m.camera is not None]
    seen=set()
    try:
        if 'rgb' in requested:
            states['rgb']='running'; dump(meta_path,meta)
            for m,_ in markers: m.camera=None
            scene.camera=cam; render.engine=ENGINE
            if ENGINE=='CYCLES': scene.cycles.samples=SAMPLES
            render.resolution_x=w; render.resolution_y=h; render.resolution_percentage=100
            render.pixel_aspect_x=render.pixel_aspect_y=1; render.film_transparent=False
            render.use_border=False; render.use_crop_to_border=False; render.use_file_extension=True; render.use_compositing=False; render.use_sequencer=False
            render.image_settings.file_format='PNG'; render.image_settings.color_mode='RGB'; render.image_settings.color_depth='8'
            splits={'train':[],'validation':[],'test':[]}
            for i in range(count):
                ring,j=divmod(i,per); az,el=rgb_angles[i]
                R,C,rot=pose(orbit(target,rgb_radius,az,el),target)
                cam.location=Vector(C); cam.rotation_euler=rot.to_euler(); bpy.context.view_layer.update()
                scene.camera=cam
                bpy.context.view_layer.update()
                if scene.camera != cam: raise RuntimeError('Capture camera overridden')
                actual=np.array(cam.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world)
                if not np.allclose(actual[:3,3],C,atol=1e-5) or not np.allclose(actual[:3,:3],np.array(rot),atol=1e-5): raise RuntimeError('Evaluated camera pose differs from planned pose')
                stem=f'{i:04d}'; rgbpath=out/'observations/rgb'/f'{stem}.png'; render.filepath=str(rgbpath); bpy.ops.render.render(write_still=True)
                if scene.camera != cam: raise RuntimeError('Render switched camera')
                actual_after=np.array(cam.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world)
                if not np.allclose(actual_after,actual,atol=1e-5): raise RuntimeError('Camera moved during render')
                digest=hashlib.sha256(rgbpath.read_bytes()).hexdigest()
                if digest in seen: raise RuntimeError(f'Duplicate RGB frame {stem}; check render handlers and camera bindings')
                seen.add(digest)
                ranges=np.full((h,w),np.nan,np.float32); z=ranges.copy(); normals=np.full((h,w,3),np.nan,np.float32)
                target_mask=np.zeros((h,w),bool)
                for y in range(h):
                    for x in range(w):
                        d=np.array([(x+.5-w/2)/focal,(y+.5-h/2)/focal,1.]); d/=np.linalg.norm(d)
                        loc,n,idx,dist=ray(C,R@d)
                        if loc is not None:
                            ranges[y,x]=dist*scale; z[y,x]=dist*d[2]*scale; normals[y,x]=np.asarray(n); target_mask[y,x]=face_target[idx]
                mask=np.isfinite(ranges)
                if not target_mask.any(): raise RuntimeError(f'No target visible in RGB {stem}')
                for folder,a in [('range',ranges),('z',z),('normals',normals),('masks',mask),('target_masks',target_mask)]: np.save(out/'ground_truth'/folder/f'{stem}.npy',a)
                split='test' if j==per-1 or (not QUICK and j==per//2) else 'validation' if j==per//3 or (not QUICK and j==2*per//3) else 'train'
                splits[split].append(stem)
                rgbposes.append(dict(id=stem,azimuth_deg=az,elevation_deg=el,**record(R,C,scale)))
                stats.append(dict(id=stem,valid_depth_pixels=int(mask.sum()),target_pixels=int(target_mask.sum()),split=split)); print(f'RGB {i+1}/{count}: {mask.sum()} hits, {target_mask.sum()} target pixels',flush=True)
            dump(out/'ground_truth/camera_poses.json',rgbposes)
            dump(out/'splits.json',splits)
            meta.update(rgb_count=count,rgb_stats=stats)
            states['rgb']='complete'; dump(meta_path,meta)
        if 'lidar' in requested:
            states['lidar']='running'; dump(meta_path,meta)
            for i,(az,el) in enumerate(lidar_angles):
                R,C,_=pose(orbit(target,lidar_radius,az,el),target)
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
                if not any(labels): raise RuntimeError(f'No target hits in LiDAR {i:04d}')
                stem=f'{i:04d}'; write_ply(out/'observations/lidar'/f'{stem}.ply',pts)
                (out/'ground_truth/lidar_clean').mkdir(exist_ok=True); write_ply(out/'ground_truth/lidar_clean'/f'{stem}.ply',clean)
                np.save(out/'observations/lidar'/f'{stem}_ray_ids.npy',np.asarray(rayids,np.int32))
                labels=np.asarray(labels,bool); pts_arr=np.asarray(pts).reshape(-1,3)
                write_ply(out/'ground_truth/lidar_target'/f'{stem}.ply',pts_arr[labels])
                np.save(out/'ground_truth/lidar_target_ids'/f'{stem}.npy',labels)
                lidarposes.append(dict(id=stem,azimuth_deg=az,elevation_deg=el,orbit="main" if i<main_n else "high",**record(R,C,scale),points=len(pts),target_points=int(labels.sum()),max_range_m=max_range*scale))
                print(f'LiDAR {i+1}/{scans}: {len(pts)} hits, {labels.sum()} target points',flush=True)
            dump(out/'ground_truth/lidar_poses.json',lidarposes)
            meta['lidar_count']=scans
            states['lidar']='complete'; dump(meta_path,meta)
        meta['status']='complete' if all(v=='complete' for v in states.values()) else 'partial'
        dump(meta_path,meta)
        print('Capture finished:',out,states,flush=True)
    except BaseException:
        for part in requested:
            if states[part]=='running': states[part]='failed'
        meta['status']='incomplete'; dump(meta_path,meta)
        raise
    finally:
        for m,c in markers: m.camera=c
        scene.camera=oldcam
        for k,v in old.items(): setattr(render,k,v)
        render.image_settings.file_format=oldfmt; render.image_settings.color_mode=oldcolor; render.image_settings.color_depth=olddepth
        if oldsamples is not None: scene.cycles.samples=oldsamples
        bpy.data.objects.remove(cam,do_unlink=True); bpy.data.cameras.remove(camdata)

if __name__=='__main__': main()
