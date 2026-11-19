"""Deterministic artificial inputs for smoke tests, NOT an accuracy benchmark."""
from pathlib import Path
import json
import numpy as np
from .pipeline import write_json, replay


def synthetic_source(seed=42, made=True, clutter=True):
    rng=np.random.default_rng(seed)
    hoop=[470.,255.,530.,265.]
    crossing=(650+np.sqrt(650**2-4*340*220))/(2*340)
    vx=(500-160)/crossing
    if not made:
        vx+=(85 if seed%2 else -85)/crossing
    frames=[]; truth=[]
    for i in range(120):
        t=i/60; x=160+vx*t; y=480-650*t+340*t*t
        detections=[]
        if rng.random()>.08:
            noisy=np.array([x,y])+rng.normal(0,.8,2)
            detections.append({"box":[float(noisy[0]-8),float(noisy[1]-8),float(noisy[0]+8),float(noisy[1]+8)],"confidence":.92,"kind":"ball"})
        if clutter:
            detections.append({"box":[880.,570.,900.,590.],"confidence":.35,"kind":"ball"})
        frames.append({"frame":i,"t":t,"detections":detections,"prediction_allowed":bool(t<crossing)})
        truth.append({"frame":i,"x":x,"y":y,"visible":1})
    return {"hoop":hoop,"frames":frames,"synthetic":True,"pose_enabled":False,"fps":60.,
            "truth":{"label":int(made),"release_t":0.,"contact_t":float(crossing),"frames":truth}}


def demo(out, video=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    for name,made in (("make",True),("miss",False)):
        source=synthetic_source(42,made)
        path=out/f"{name}.detections.json"; write_json(path,source)
        result=replay(path,out/name)
        if video:
            render_video(source,result,out/name/"annotated.mp4")
    return {"output":str(out),"synthetic":True,"note":"Generated ball positions; does not exercise YOLO or pose estimation"}


def render_video(source,result,path):
    from .vision import cv2_module
    cv2=cv2_module(); writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),60.,(960,640))
    if not writer.isOpened():
        raise ValueError("Cannot create synthetic video")
    rows={r["frame"]:r for r in result["tracks"]}
    try:
        for item in source["frames"]:
            frame=np.full((640,960,3),32,dtype=np.uint8)
            cv2.rectangle(frame,(450,205),(550,270),(180,180,180),2)
            cv2.line(frame,(470,260),(530,260),(0,100,255),4)
            cv2.putText(frame,"SYNTHETIC SMOKE TEST - NOT REAL FOOTAGE",(20,35),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
            for d in item["detections"]:
                a,b,c,e=d["box"]
                cv2.circle(frame,(int((a+c)/2),int((b+e)/2)),int((c-a)/2),(20,145,255),-1)
            forecasts=[f for f in result["forecasts"] if f["frame"]<=item["frame"]]
            if forecasts:
                cv2.putText(frame,forecasts[-1]["quadratic"]["prediction"],(20,70),cv2.FONT_HERSHEY_SIMPLEX,.8,(100,255,120),2)
            writer.write(frame)
    finally:
        writer.release()
