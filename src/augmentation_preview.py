"""Demonstrate label-aware letterboxing, brightness and horizontal flipping."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
import matplotlib.pyplot as plt

def letterbox(im, rows, size=640):
    w,h=im.size
    scale=min(size/w,size/h)
    nw,nh=round(w*scale),round(h*scale)
    left,top=(size-nw)//2,(size-nh)//2
    canvas=Image.new("RGB",(size,size),(114,114,114))
    canvas.paste(im.resize((nw,nh),Image.Resampling.BILINEAR),(left,top))
    new=[(c,(x*nw+left)/size,(y*nh+top)/size,bw*nw/size,bh*nh/size) for c,x,y,bw,bh in rows]
    return canvas,new

def overlay(im, rows):
    im=im.copy(); d=ImageDraw.Draw(im); W,H=im.size
    names=["Pothole","Crack","Manhole"]; colors=["red","yellow","lime"]
    for c,x,y,w,h in rows:
        d.rectangle(((x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H),outline=colors[c],width=2)
        d.text(((x-w/2)*W,max(0,(y-h/2)*H-12)),names[c],fill=colors[c],stroke_width=1,stroke_fill="black")
    return im

def preview(dataset, output):
    dataset=Path(dataset); output=Path(output)
    path=next(iter(sorted((dataset/"images/train").glob("*.jpg"))))
    im=Image.open(path).convert("RGB")
    rows=[(int(r[0]),*map(float,r[1:])) for line in (dataset/"labels/train"/(path.stem+".txt")).read_text().splitlines() if (r:=line.split())]
    boxed,labels=letterbox(im,rows)
    flipped=ImageOps.mirror(boxed)
    flipped_labels=[(c,1-x,y,w,h) for c,x,y,w,h in labels]
    variants=[("Original",im,rows),("Letterbox 640 x 640",boxed,labels),("Brightness +25%",ImageEnhance.Brightness(boxed).enhance(1.25),labels),("Horizontal flip",flipped,flipped_labels)]
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for ax,(title,img,lab) in zip(axes.flat,variants):
        ax.imshow(overlay(img,lab)); ax.set_title(title); ax.axis("off")
    fig.tight_layout(); output.parent.mkdir(parents=True,exist_ok=True); fig.savefig(output,dpi=150); plt.close(fig)
    return path.name

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--dataset",default="dataset");p.add_argument("--output",default="outputs/member1/augmentation_preview.png")
    a=p.parse_args(); print(preview(a.dataset,a.output))
