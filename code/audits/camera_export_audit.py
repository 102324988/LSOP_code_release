
"""Compare source-camera and exported calibration silhouettes on original GSO images."""
import numpy as np
import pyrender
import trimesh

from archive_inputs import Renders
from audit_paths import HERE, RESULTS, read_json, write_json
from independent_geometry import D5, MESHES


def iou(x,y):
    return float((x&y).sum()/max(1,(x|y).sum()))

def evaluate(source, name, renderer):
    mesh=trimesh.load(MESHES/f"{name}.glb",force="mesh")
    ori=read_json(D5/name/"meta.json")
    mesh.vertices=(mesh.vertices-np.array(ori["bbox_center"]))*ori["scale"]
    cameras, views, photos = source.views(name)
    meta = cameras["meta"]
    scene=pyrender.Scene()
    scene.add(pyrender.Mesh.from_trimesh(mesh,smooth=False))
    cams={}
    for label,fx in (("renderer_square_pixels",meta["fy"]),("archived_export",meta["fx"])):
        camera=pyrender.IntrinsicsCamera(fx,meta["fy"],meta["cx"],meta["cy"])
        cams[label]=scene.add(camera,pose=np.eye(4))
    scores={key:[] for key in cams}
    for v, photo in zip(views, photos):
        rgb = np.asarray(photo, dtype=np.float32)
        border=np.concatenate((rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]))
        mask=(np.abs(rgb-np.median(border,axis=0)).max(-1)>18)
        pose=np.eye(4)
        pose[:3,:3]=v["R_gl"]
        pose[:3,3]=v["t"]
        for label,cam in cams.items():
            scene.main_camera_node=cam
            scene.set_pose(cam,pose)
            depth=renderer.render(scene,flags=pyrender.RenderFlags.DEPTH_ONLY)
            scores[label].append(iou(depth>0,mask))
    return scores

names = read_json(RESULTS / "camera_export_audit.json")["per_object"]
rows = {}
renderer = pyrender.OffscreenRenderer(800, 600)
try:
    with Renders() as sources:
        for name in names:
            if name not in sources.names:
                raise FileNotFoundError(f"Missing original camera-audit object: {name}")
            rows[name] = evaluate(sources, name, renderer)
finally:
    renderer.delete()
a,b=np.array([[np.median(r[key]) for key in ("renderer_square_pixels","archived_export")] for r in rows.values()]).T
d=a-b
rng=np.random.default_rng(260823206)
idx=rng.integers(0,len(d),size=(30000,len(d)))
report={"n":len(d),"frames_each":8,"median_square_iou":float(np.median(a)),
        "median_exported_iou":float(np.median(b)),"median_paired_iou_difference":float(np.median(d)),
        "ci95":np.quantile(np.median(d[idx],axis=1),[.025,.975]).tolist(),"per_object":rows}
write_json(HERE/"camera_export_audit.json",report)
print({k:v for k,v in report.items() if k!="per_object"},flush=True)
