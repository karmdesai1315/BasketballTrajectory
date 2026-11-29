"""Run `python -m basketball --help`. Heavy imports are command-local."""
import argparse
import json
from pathlib import Path
from .pipeline import write_json


def resolve_hoop(value):
    if value == "auto":
        return value
    if Path(value).is_file():
        return json.loads(Path(value).read_text(encoding="utf-8"))["hoop"]
    try:
        return [float(x) for x in value.split(",")]
    except ValueError as exc:
        raise ValueError("--hoop must be a calibration JSON, x1,y1,x2,y2, or auto") from exc


def vision_args(p):
    p.add_argument("--weights",default="yolov8n.pt")
    p.add_argument("--pose",action="store_true",help="Run pretrained COCO-17 player pose model")
    p.add_argument("--pose-weights",default="yolov8n-pose.pt")
    p.add_argument("--device",default="cpu",help="cpu or CUDA device, e.g. 0")
    p.add_argument("--imgsz",type=int,default=960)
    p.add_argument("--confidence",type=float,default=.15)
    p.add_argument("--stride",type=int,default=1,help="Process every Nth frame; windows count detections, not skipped frames")
    p.add_argument("--ball-classes",default="sports ball,ball,basketball")
    p.add_argument("--hoop-classes",default="rim,rim_only",help="Only classes whose boxes enclose the actual rim")
    p.add_argument("--roi",help="Restrict ball centers: x1,y1,x2,y2 in original pixels")
    p.add_argument("--gate",type=float,help="Max association distance in pixels; default 8 percent of largest dimension")
    p.add_argument("--max-gap",type=float,default=.35,help="Seconds without observation before a new track")
    p.add_argument("--no-video",action="store_true")


def vision_kwargs(args):
    keys=("weights","pose","pose_weights","device","imgsz","confidence","stride","ball_classes","hoop_classes","gate","max_gap","no_video")
    result={k:getattr(args,k) for k in keys}
    result["roi"]=[float(x) for x in args.roi.split(",")] if args.roi else None
    if result["roi"]:
        from .core import validate_hoop
        validate_hoop(result["roi"])
    if not 0 < args.confidence <= 1 or args.max_gap <= 0 or args.gate is not None and args.gate <= 0:
        raise ValueError("Confidence must be in (0,1]; gap and gate must be positive")
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description="Fixed-camera basketball: detect, track, fit, pose and predict")
    sub=p.add_subparsers(dest="command",required=True)
    a=sub.add_parser("run",help="Analyze one shot, beginning at ball release")
    a.add_argument("video"); a.add_argument("--out",required=True); a.add_argument("--hoop",required=True)
    a.add_argument("--start",type=float,default=0.,help="Absolute release time for tracking, seconds")
    a.add_argument("--video-start",type=float,help="Start the annotated preview earlier while beginning tracking at --start")
    a.add_argument("--end",type=float,help="Absolute end time, seconds")
    a.add_argument("--cutoff",type=float,help="Stop NEW predictions before this absolute time (first rim/backboard contact)")
    a.add_argument("--shot-model",help="Trained .npz classifier; no untrained neural fallback")
    vision_args(a)
    a=sub.add_parser("mark-hoop",help="Draw a rim-only box once on fixed-camera footage")
    a.add_argument("video"); a.add_argument("--out",required=True); a.add_argument("--time",type=float,default=0.)
    a=sub.add_parser("replay",help="Rerun numerical stages on saved detections, without YOLO")
    a.add_argument("detections"); a.add_argument("--out",required=True); a.add_argument("--shot-model")
    a.add_argument("--gate",type=float,default=100.); a.add_argument("--max-gap",type=float,default=.35)
    a=sub.add_parser("demo",help="Synthetic numerical smoke test, not a real-video benchmark")
    a.add_argument("--out",default="runs/demo"); a.add_argument("--video",action="store_true")
    a=sub.add_parser("collect",help="Download optional datasets/video, or copy your own recording")
    a.add_argument("source",choices=["local","hotshot","hoops","hooper","apidis","deepsport","phone-video"])
    a.add_argument("--out",default="data/raw"); a.add_argument("--file"); a.add_argument("--version",type=int)
    a=sub.add_parser("frames",help="Extract images with original-frame timestamps for manual annotation")
    a.add_argument("video"); a.add_argument("--out",required=True); a.add_argument("--every",type=float,default=.2)
    a.add_argument("--start",type=float,default=0.); a.add_argument("--end",type=float)
    a=sub.add_parser("split-manifest",help="Assign train/val/test by whole recording session")
    a.add_argument("manifest"); a.add_argument("--out",required=True); a.add_argument("--seed",type=int,default=42)
    a=sub.add_parser("prepare",help="Extract pre-contact tracks/poses from every labeled shot")
    a.add_argument("manifest"); a.add_argument("--out",required=True); vision_args(a)
    a=sub.add_parser("train-shot",help="Train NumPy MLP on human-labeled pre-contact tracks")
    a.add_argument("manifest"); a.add_argument("--out",default="models/shot_net.npz"); a.add_argument("--epochs",type=int,default=300)
    a=sub.add_parser("evaluate",help="Make/miss + baseline evaluation at 5/10/20/30 observations")
    a.add_argument("manifest"); a.add_argument("--model",required=True); a.add_argument("--out",required=True)
    a=sub.add_parser("evaluate-tracks",help="Evaluate measured ball centers against human frame labels")
    a.add_argument("result"); a.add_argument("truth_csv"); a.add_argument("--threshold",type=float,default=20.); a.add_argument("--out",required=True)
    a=sub.add_parser("trajectory-eval",help="Forecast future human-labeled positions at 0.1/0.25/0.5 second horizons")
    a.add_argument("result"); a.add_argument("truth_csv"); a.add_argument("--out",required=True)
    for name in ("train-detector","validate-detector"):
        a=sub.add_parser(name)
        a.add_argument("--data",required=True); a.add_argument("--weights",default="yolov8n.pt")
        a.add_argument("--device",default="cpu"); a.add_argument("--imgsz",type=int,default=960)
        a.add_argument("--project",default="runs/detect"); a.add_argument("--name",default="basketball")
        if name=="train-detector":
            a.add_argument("--epochs",type=int,default=50); a.add_argument("--batch",type=int,default=8)
        else:
            a.add_argument("--split",default="test",choices=["val","test"])
    args=p.parse_args(argv)
    try:
        if args.command=="run":
            from .pipeline import run_video
            r=run_video(args.video,args.out,resolve_hoop(args.hoop),shot_model=args.shot_model,
                        start=args.start,end=args.end,cutoff=args.cutoff,video_start=args.video_start,**vision_kwargs(args))
            print(json.dumps({"output":args.out,"forecasts":len(r["forecasts"]),"warnings":r["warnings"]},indent=2))
        elif args.command=="mark-hoop":
            from .vision import mark_hoop
            print(mark_hoop(args.video,args.out,args.time))
        elif args.command=="replay":
            from .pipeline import replay
            r=replay(args.detections,args.out,args.shot_model,args.gate,args.max_gap)
            print(json.dumps({"output":args.out,"forecasts":len(r["forecasts"])},indent=2))
        elif args.command=="demo":
            from .demo import demo
            print(json.dumps(demo(args.out,args.video),indent=2))
        elif args.command=="collect":
            from .data import collect
            print(collect(args.source,args.out,args.file,args.version))
        elif args.command=="frames":
            from .data import extract_frames
            print(f"Extracted {extract_frames(args.video,args.out,args.every,args.start,args.end)} frames")
        elif args.command=="split-manifest":
            from .data import split_annotations
            print(json.dumps(split_annotations(args.manifest,args.out,args.seed),indent=2))
        elif args.command=="prepare":
            from .data import prepare_manifest
            print(prepare_manifest(args.manifest,args.out,**vision_kwargs(args)))
        elif args.command=="train-shot":
            from .learning import train_manifest
            if args.epochs < 1 or Path(args.out).suffix != ".npz":
                raise ValueError("Use positive epochs and a .npz output path")
            r=train_manifest(args.manifest,args.out,args.epochs)
            print(json.dumps({"model":args.out,"unique_shots":r["unique_shots"],"test":r["test"]},indent=2))
        elif args.command=="evaluate":
            from .learning import load_examples,ShotNet,evaluate_examples
            model=ShotNet.load(args.model); data=load_examples(args.manifest)
            heldout={r["group"] for r in data if r["split"]=="test"}
            used=set(model.metadata.get("training_groups",[])+model.metadata.get("validation_groups",[]))
            if heldout & used:
                raise ValueError("Test groups overlap model training/validation groups")
            r=evaluate_examples(data,model); write_json(args.out,r); print(json.dumps(r.get("test",{}),indent=2))
        elif args.command=="evaluate-tracks":
            from .data import evaluate_tracks
            r=evaluate_tracks(args.result,args.truth_csv,args.threshold); write_json(args.out,r); print(json.dumps(r,indent=2))
        elif args.command=="trajectory-eval":
            from .data import evaluate_trajectory
            r=evaluate_trajectory(args.result,args.truth_csv); write_json(args.out,r); print(f"Saved {args.out}")
        elif args.command in ("train-detector","validate-detector"):
            import yaml
            from ultralytics import YOLO
            data_path=Path(args.data).resolve()
            if not data_path.is_file():
                raise ValueError(f"Missing dataset YAML: {data_path}")
            config=yaml.safe_load(data_path.read_text(encoding="utf-8"))
            if not config.get("names"):
                raise ValueError("Dataset YAML must define class names")
            model=YOLO(args.weights)
            kwargs=dict(data=str(data_path),device=args.device,imgsz=args.imgsz,project=args.project,name=args.name,exist_ok=False)
            if args.command=="train-detector":
                model.train(**kwargs,epochs=args.epochs,batch=args.batch,workers=0,seed=42)
            else:
                result=model.val(**kwargs,split=args.split)
                print(result.results_dict)
    except (ValueError,RuntimeError,ImportError,FileNotFoundError,KeyError) as exc:
        p.exit(2,f"Error: {exc}\n")


if __name__=="__main__":
    main()
