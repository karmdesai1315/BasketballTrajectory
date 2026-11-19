"""Audit the actual dataset, then try real YOLO inference on ONE clip.

Run from the project folder. A blocked or failed ML test exits nonzero and
explicitly does not certify training readiness. No synthetic fallback is used.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from basketball.basketball51 import inventory,save_catalog,mp4_metadata


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',default='data/datasets/Basketball_51 dataset')
    p.add_argument('--out',default='runs/basketball51_smoke')
    p.add_argument('--video',help='Optional alternative example; default first ft1 clip')
    p.add_argument('--device',default='cpu')
    p.add_argument('--weights',default='yolov8n.pt')
    p.add_argument('--imgsz',type=int,default=960)
    p.add_argument('--confidence',type=float,default=.15,help='Candidate threshold; low-confidence detections require visual review')
    p.add_argument('--ball-classes',default='sports ball,ball,basketball',help='Comma-separated class names in the detector')
    p.add_argument('--threads',type=int,default=4,help='CPU PyTorch threads; avoids excessive threading on laptops')
    p.add_argument('--roi',help='Restrict accepted ball centers: x1,y1,x2,y2 in original pixels (not an inference crop)')
    p.add_argument('--max-gap',type=float,default=.35,help='Seconds before a track reset in the optional trajectory pass')
    p.add_argument('--gate',type=float,help='Pixel association gate in the optional trajectory pass')
    p.add_argument('--pose',action='store_true')
    p.add_argument('--hoop',help='Reviewed rim calibration JSON for the optional trajectory pass')
    p.add_argument('--start',type=float,help='Reviewed absolute release time in the sample clip')
    p.add_argument('--cutoff',type=float,help='Reviewed first rim/backboard contact time')
    args=p.parse_args()
    if not 0<args.confidence<=1 or args.threads<1:
        p.error('--confidence must be in (0,1] and --threads must be positive')
    roi=None
    if args.roi:
        from basketball.core import validate_hoop
        try: roi=validate_hoop([float(x) for x in args.roi.split(',')])
        except ValueError as exc: p.error(f'Invalid --roi: {exc}')
    if args.max_gap<=0 or args.gate is not None and args.gate<=0:
        p.error('--max-gap and --gate must be positive')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'smoke_report.json').exists():
        p.exit(2,'Use a new --out folder to preserve the previous smoke report.\n')
    rows,report=inventory(args.dataset);save_catalog(rows,out/'catalog.csv')
    sample=Path(args.video) if args.video else Path(next(r['video'] for r in rows if r['class']=='ft1'))
    report.update(sample=str(sample),sample_metadata=mp4_metadata(sample),status='metadata_passed',training_ready=False)
    dependencies={name:importlib.util.find_spec(name) is not None for name in ('numpy','cv2','torch','ultralytics')}
    report['dependencies']=dependencies
    report['detector_settings']={'weights':args.weights,'imgsz':args.imgsz,'confidence':args.confidence,
                                 'ball_classes':args.ball_classes,'device':args.device,'cpu_threads':args.threads,
                                 'roi':roi,'max_gap':args.max_gap,'gate':args.gate}
    report['limitations']=[
        'Folder labels alone do not supply release/contact timestamps or rim coordinates.',
        'Inspect camera motion/cuts and tiny ball detections before training the fixed-camera model.',
        'No real neural classifier training or accuracy measurement is performed by this one-clip check.'
    ]
    if not all(dependencies.values()):
        report['status']='blocked_ml_dependencies'
        write(out/'smoke_report.json',report)
        print(json.dumps(report,indent=2))
        p.exit(2,'Real YOLO smoke test BLOCKED. Install requirements in your local terminal, then rerun with a new --out.\n')
    try:
        import cv2
        import torch
        from basketball.vision import YoloDetector
        torch.set_num_threads(args.threads)
        report['torch']={'version':torch.__version__,'cuda_available':torch.cuda.is_available()}
        detector=YoloDetector(args.weights,imgsz=args.imgsz,confidence=args.confidence,device=args.device,
                              pose=args.pose,ball_classes=args.ball_classes,roi=roi)
        report['model_classes']=detector.model.names
        cap=cv2.VideoCapture(str(sample))
        if not cap.isOpened():raise RuntimeError('OpenCV cannot open the sample')
        fps=cap.get(cv2.CAP_PROP_FPS);w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer=cv2.VideoWriter(str(out/'detections.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        if not writer.isOpened():cap.release();raise RuntimeError('MP4 video writer failed')
        frames=[];i=0;contact=[]
        try:
            while True:
                ok,frame=cap.read()
                if not ok:break
                balls,_=detector.detect(frame)
                chosen=max(balls,key=lambda d:d.confidence).center if balls else None
                pose=detector.pose(frame,chosen) if args.pose else None
                frames.append({'frame':i,'t':i/fps,'detections':[d.__dict__ for d in balls],'pose':pose})
                for d in balls:
                    a,b,c,e=map(int,d.box);cv2.rectangle(frame,(a,b),(c,e),(0,255,255),1)
                cv2.putText(frame,f'{i}  {i/fps:.2f}s | ball candidates {len(balls)}',(4,16),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,255,255),1)
                writer.write(frame)
                if i%12==0:contact.append((i,frame.copy()))
                i+=1
        finally:cap.release();writer.release()
        write(out/'raw_detections.json',{'source':str(sample),'fps':fps,'frames':frames})
        import numpy as np
        if contact:
            sheet=np.zeros((((len(contact)+3)//4)*(h+20),w*4,3),dtype=np.uint8)
            for j,(frame_id,image) in enumerate(contact):
                x=j%4*w;y=j//4*(h+20);sheet[y:y+h,x:x+w]=image
            cv2.imwrite(str(out/'contact_sheet.jpg'),sheet)
        report.update(decoded_frames=i,frames_with_ball_candidates=sum(bool(r['detections']) for r in frames),
                      status='detector_executed_needs_visual_review')
        if not any(r['detections'] for r in frames):
            report['next_step']='Generic COCO detection may miss tiny basketballs. Test basketball-trained --weights, inspect candidates, and validate tracking before shot-classifier training. Outcome labels cannot train a bounding-box detector.'
            raise RuntimeError('Detector found no ball candidates. This is a detection failure, not a dependency or GPU failure. See smoke_report.json; trajectory training remains blocked.')
        if args.hoop and args.start is not None and args.cutoff is not None:
            from basketball.pipeline import run_video
            from basketball.cli import resolve_hoop
            if not 0<=args.start<args.cutoff<=i/fps:
                raise ValueError('Reviewed times must lie inside the clip')
            r=run_video(sample,out/'trajectory',resolve_hoop(args.hoop),weights=args.weights,pose=args.pose,
                        start=args.start,end=args.cutoff,cutoff=args.cutoff,device=args.device,imgsz=args.imgsz,
                        confidence=args.confidence,ball_classes=args.ball_classes,roi=roi,
                        gate=args.gate,max_gap=args.max_gap)
            report['trajectory_forecasts']=len(r['forecasts']);report['trajectory_warnings']=r['warnings']
            report['status']='trajectory_executed_needs_visual_review'
            if not r['forecasts']:raise RuntimeError('No causal forecast generated; inspect tracking and shot boundaries')
        else:
            report['next_step']='Review detections.mp4, then mark rim/release/contact and rerun with --hoop --start --cutoff for the trajectory pass.'
        write(out/'smoke_report.json',report)
        print(json.dumps(report,indent=2))
    except Exception as exc:
        report.update(status='ml_smoke_failed',error=str(exc));write(out/'smoke_report.json',report)
        p.exit(2,f'Real-video smoke FAILED: {exc}\n')


if __name__=='__main__':main()
