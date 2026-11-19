"""Local Basketball-51 inventory and lightweight MP4 metadata inspection."""
import csv
import re
import struct
from collections import Counter
from pathlib import Path

CLASSES={"2p0":0,"2p1":1,"3p0":0,"3p1":1,"ft0":0,"ft1":1,"mp0":0,"mp1":1}


def inventory(root):
    root=Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    rows=[]; unexpected=[]
    for label in CLASSES:
        folder=root/label
        if not folder.is_dir(): continue
        for path in sorted(folder.glob('*.mp4')):
            match=re.fullmatch(r'(2p[01]|3p[01]|ft[01]|mp[01])_v(\d+)_(\d+)_x264\.mp4',path.name)
            if not match or match[1]!=label:
                unexpected.append(str(path));continue
            rows.append({"id":path.stem,"video":str(path),"class":label,"label":CLASSES[label],
                         "group":f"game_v{match[2]}","source_timestamp":match[3],"bytes":path.stat().st_size,
                         "release_t":"","contact_t":"","hoop_file":"","review_status":"needs_temporal_and_rim_review"})
    if not rows:
        raise ValueError("No recognized Basketball-51 MP4 clips. Point --dataset at the folder containing ft0/ft1 etc.")
    return rows,{"dataset":str(root),"clips":len(rows),"class_counts":dict(Counter(r['class'] for r in rows)),
                 "source_game_groups":len({r['group'] for r in rows}),"bytes":sum(r['bytes'] for r in rows),
                 "empty_files":[r['video'] for r in rows if r['bytes']==0],"unexpected_names":unexpected,
                 "annotation_scope":"Class folders supply outcome labels only; no verified frame boxes, poses, release/contact times or rim calibration."}


def save_catalog(rows,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def mp4_metadata(path):
    """Parse video track timing and dimensions. Header inspection is not decoding."""
    def boxes(data):
        pos=0
        while pos+8<=len(data):
            size,kind=struct.unpack_from('>I4s',data,pos);header=8
            if size==1:
                if pos+16>len(data):raise ValueError('Truncated extended MP4 box')
                size=struct.unpack_from('>Q',data,pos+8)[0];header=16
            elif size==0:size=len(data)-pos
            if size<header or pos+size>len(data):raise ValueError('Invalid MP4 box size')
            yield kind,data[pos+header:pos+size]
            pos+=size
    def child(data,kind):
        return next((payload for tag,payload in boxes(data) if tag==kind),None)
    moov=None
    with Path(path).open('rb') as f:
        while True:
            header=f.read(8)
            if not header:break
            if len(header)!=8:raise ValueError('Truncated MP4 header')
            size,kind=struct.unpack('>I4s',header);n=8
            if size==1:size=struct.unpack('>Q',f.read(8))[0];n=16
            if size<n:raise ValueError('Unsupported/truncated top-level MP4 box')
            if kind==b'moov':moov=f.read(size-n);break
            f.seek(size-n,1)
    if moov is None:raise ValueError('No MP4 moov box')
    for kind,track in boxes(moov):
        if kind!=b'trak':continue
        mdia=child(track,b'mdia')
        if mdia is None:continue
        handler=child(mdia,b'hdlr')
        if handler is None or handler[8:12]!=b'vide':continue
        mdhd=child(mdia,b'mdhd');version=mdhd[0]
        if version==0:timescale,duration=struct.unpack_from('>II',mdhd,12)
        else:timescale,duration=struct.unpack_from('>IQ',mdhd,20)
        minf=child(mdia,b'minf');stbl=child(minf,b'stbl')
        stts=child(stbl,b'stts');count=struct.unpack_from('>I',stts,4)[0]
        entries=[struct.unpack_from('>II',stts,8+8*i) for i in range(count)]
        frames=sum(c for c,d in entries);ticks=sum(c*d for c,d in entries)
        stsd=child(stbl,b'stsd');width=height=None;codec=None
        for tag,entry in boxes(stsd[8:]):
            if tag in (b'avc1',b'avc3',b'hvc1',b'hev1',b'mp4v'):
                width,height=struct.unpack_from('>HH',entry,24);codec=tag.decode();break
        return {"width":width,"height":height,"frames":frames,"fps":frames*timescale/ticks,
                "duration_seconds":duration/timescale,"codec":codec,
                "constant_frame_interval":len({d for c,d in entries})==1}
    raise ValueError('No supported video track')
