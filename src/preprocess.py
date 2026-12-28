"""Inspect and prepare the annotated Road Damage Dataset for YOLO detection."""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import yaml

NAMES = {0: "Pothole", 1: "Crack", 2: "Manhole"}
SEED = 42

def clean_labels(text):
    """Clip small boundary overshoots; reject malformed or severely invalid boxes."""
    rows, events, seen = [], [], set()
    for i, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            c, x, y, w, h = map(float, line.split())
            if c not in NAMES or not all(math.isfinite(v) for v in (x,y,w,h)):
                raise ValueError("invalid class or nonfinite value")
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError("invalid normalized coordinates")
            a,b,d,e = x-w/2, y-h/2, x+w/2, y+h/2
            excess = max(0, -a, -b, d-1, e-1)
            if excess > 0.02:
                raise ValueError("box extends more than 2% outside image")
            if excess > 1e-6:
                events.append((i, "clipped", line))
            a,b,d,e = max(0,a), max(0,b), min(1,d), min(1,e)
            if d <= a or e <= b:
                raise ValueError("degenerate box")
            row = (int(c), (a+d)/2, (b+e)/2, d-a, e-b)
            key = tuple(round(v, 8) for v in row)
            if key in seen:
                events.append((i, "duplicate_label", line))
                continue
            seen.add(key)
            rows.append(row)
        except (ValueError, TypeError) as exc:
            events.append((i, "invalid: "+str(exc), line))
    return rows, events

def frame_group(stem):
    # Recording IDs unavailable: use capture dates or blocks of adjacent frame numbers.
    m = re.fullmatch(r"vlcsnap-(\d+)(?:-MSI)?", stem)
    if m:
        return f"video_block_{(int(m[1])-1)//100:03d}"
    m = re.match(r"vlcsnap[-_](\d{4}-\d{2}-\d{2})", stem)
    if m:
        return "date_"+m[1].replace("-","")
    if re.match(r"^\d{8}_", stem):
        return "date_"+stem[:8]
    return "other_"+stem

def choose_splits(records):
    """Keep filename-based groups together; choose a deterministic balanced assignment."""
    groups = defaultdict(list)
    for r in records:
        groups[r["group"]].append(r)
    keys = sorted(groups)
    rng = random.Random(SEED)
    target = (0.70, 0.15, 0.15)
    totals = Counter(c for r in records for c,*_ in r["rows"])
    stats = {k: (len(v), Counter(c for r in v for c,*_ in r["rows"])) for k,v in groups.items()}
    best = None
    for _ in range(2000):
        order = keys.copy()
        rng.shuffle(order)
        buckets = [[], [], []]
        sizes = [0,0,0]
        for k in order:
            # Fill the split with the lowest current fraction of its target.
            idx = min(range(3), key=lambda j: sizes[j]/target[j])
            buckets[idx].append(k)
            sizes[idx] += stats[k][0]
        score = sum(abs(s/len(records)-t) for s,t in zip(sizes,target))
        for b,t in zip(buckets,target):
            ct = sum((stats[k][1] for k in b), Counter())
            score += sum(abs(ct[c]/totals[c]-t) for c in totals)/3
            if any(ct[c]==0 for c in totals):
                score += 10
        if best is None or score < best[0]:
            best = score, buckets
    return {k: split for split,b in zip(("train","val","test"),best[1]) for k in b}

def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)

def draw_boxes(blob, rows):
    im=Image.open(io.BytesIO(blob)).convert("RGB")
    draw=ImageDraw.Draw(im)
    colors=["#e53935","#f7bc24","#27ae60"]
    W,H=im.size
    for c,x,y,w,h in rows:
        box=((x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H)
        draw.rectangle(box, outline=colors[c], width=2)
        draw.text((box[0], max(0,box[1]-11)), NAMES[c], fill=colors[c], stroke_width=1,stroke_fill="black")
    return im

def prepare(archive, out, evidence):
    archive,out,evidence=map(Path,(archive,out,evidence))
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output {out} is not empty. Choose a fresh directory.")
    evidence.mkdir(parents=True,exist_ok=True)
    records=[]; log=[]; seen={}; raw_counts=Counter(); resolutions=Counter()
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        images=sorted(n for n in names if n.startswith("data/images/") and n.lower().endswith((".jpg",".jpeg",".png")))
        labels={Path(n).stem:n for n in names if n.startswith("data/labels-YOLO/") and n.endswith(".txt")}
        for stem in sorted(set(labels)-{Path(n).stem for n in images}):
            log.append((stem,"","orphan_label",""))
        for n in images:
            stem=Path(n).stem
            if stem not in labels:
                log.append((stem,"","missing_label","")); continue
            text=z.read(labels[stem]).decode("utf-8")
            for line in text.splitlines():
                if line.strip():
                    try: raw_counts[int(line.split()[0])]+=1
                    except ValueError: raw_counts["unknown"]+=1
            rows, events=clean_labels(text)
            log.extend((stem,*event) for event in events)
            if any(action.startswith("invalid") for _,action,_ in events):
                log.append((stem,"","quarantined_invalid_labels","")); continue
            blob=z.read(n)
            try:
                with Image.open(io.BytesIO(blob)) as im:
                    im.load()
                    size=im.size
                    digest=hashlib.sha256(im.convert("RGB").tobytes()+str(size).encode()).hexdigest()
            except Exception as exc:
                log.append((stem,"","unreadable_image",str(exc))); continue
            if digest in seen:
                log.append((stem,"","duplicate_image",seen[digest])); continue
            seen[digest]=stem
            resolutions[f"{size[0]}x{size[1]}"]+=1
            records.append(dict(stem=stem, image=n, rows=rows, group=frame_group(stem), digest=digest))
        if not records:
            raise RuntimeError("No usable images found")
        assignments=choose_splits(records)
        split_stats=defaultdict(Counter); manifest=[]
        for split in ("train","val","test"):
            for folder in ("images","labels"):
                (out/folder/split).mkdir(parents=True,exist_ok=True)
        for r in records:
            split=assignments[r["group"]]; stem=r["stem"]
            suffix=Path(r["image"]).suffix.lower()
            (out/"images"/split/(stem+suffix)).write_bytes(z.read(r["image"]))
            lines=[" ".join([str(c),*(f"{v:.8f}" for v in vals)]) for c,*vals in r["rows"]]
            (out/"labels"/split/(stem+".txt")).write_text("\n".join(lines)+("\n" if lines else ""))
            ct=split_stats[split]; ct["images"]+=1
            ct["empty_labels"]+=not bool(lines)
            for c,*_ in r["rows"]: ct[NAMES[c]]+=1
            manifest.append((stem,split,r["group"],r["digest"],len(lines)))
        # Evidence: choose genuine source examples containing each target class.
        examples=[]
        for c in NAMES:
            r=next(r for r in records if any(row[0]==c for row in r["rows"]) and r["stem"] not in examples)
            examples.append(r["stem"])
            draw_boxes(z.read(r["image"]),r["rows"]).save(evidence/f"example_{NAMES[c].lower()}.jpg")
    cfg={"path":str(out.resolve()),"train":"images/train","val":"images/val","test":"images/test","names":NAMES}
    (out/"data.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    counts=Counter(c for r in records for c,*_ in r["rows"])
    summary={"original_images":len(images),"original_yolo_labels":len(labels),"raw_annotations":sum(raw_counts.values()),
             "raw_class_counts":{NAMES[c]:raw_counts[c] for c in NAMES},
             "usable_images":len(records),"clean_annotations":sum(counts.values()),
             "clean_class_counts":{NAMES[c]:counts[c] for c in NAMES},
             "image_class_presence":{NAMES[c]:sum(any(row[0]==c for row in r["rows"]) for r in records) for c in NAMES},
             "cleaning_events":dict(Counter(a for _,_,a,_ in log)),
             "resolutions":dict(resolutions),"seed":SEED,"splits":{s:dict(split_stats[s]) for s in ("train","val","test")}}
    (evidence/"dataset_summary.json").write_text(json.dumps(summary,indent=2))
    write_csv(evidence/"cleaning_log.csv",["image","line","action","detail"],log)
    write_csv(evidence/"split_manifest.csv",["image","split","group","pixel_sha256","objects"],manifest)
    write_csv(evidence/"split_distribution.csv",["split","images","empty_labels",*NAMES.values()],
              [[s,*(split_stats[s][k] for k in ["images","empty_labels",*NAMES.values()])] for s in ("train","val","test")])
    fig,ax=plt.subplots(figsize=(7,4))
    bars=ax.bar(list(NAMES.values()),[counts[c] for c in NAMES],color=["#326c91","#4e8b74","#d39a47"])
    ax.bar_label(bars,padding=3); ax.set_ylabel("Bounding-box annotations"); ax.set_title("Cleaned road-object class distribution")
    ax.spines[["top","right"]].set_visible(False); ax.set_ylim(0,max(counts.values())*1.15)
    fig.tight_layout(); fig.savefig(evidence/"class_distribution.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    splits=["train","val","test"]; bars=ax.bar(splits,[split_stats[s]["images"] for s in splits],color="#326c91")
    ax.bar_label(bars,padding=3); ax.set_ylim(0,max(split_stats[s]["images"] for s in splits)*1.15)
    ax.set_ylabel("Images"); ax.set_title("Grouped dataset split"); ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(evidence/"split_distribution.png",dpi=160); plt.close(fig)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True); p.add_argument("--out",default="dataset")
    p.add_argument("--evidence",default="outputs/member1")
    a=p.parse_args()
    print(json.dumps(prepare(a.archive,a.out,a.evidence),indent=2))
