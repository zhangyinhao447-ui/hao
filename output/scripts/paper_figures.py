"""Recover source figure panels at their original aspect ratio and record their provenance."""
from pathlib import Path
import json, re, io
import fitz
from PIL import Image,ImageOps,ImageDraw
from template_xml import ROOT,OUT,TMP
S=TMP/'sources'; PDFS=Path.home()/'Desktop'
def path(k):
    if (S/(k+'.pdf')).exists():return S/(k+'.pdf')
    folder,pattern={
      'russell1':(ROOT/'方案1/代码/CDAGAN材料/NASA_MillingDataSet/引用论文NewSearch','v001t*.pdf'),
      'russell2':(ROOT/'方案1/代码/CDAGAN材料/NASA_MillingDataSet/引用论文NewSearch','1137-*.pdf'),
      'kim':(PDFS/'跨工况论文','kim25w.pdf'),'eden':(PDFS/'跨工况论文','NeurIPS*sensor*.pdf'),
      'zheng':(PDFS/'跨工况论文','*25010052*.pdf'),'yao':(PDFS/'跨工况论文','*26004504*.pdf'),
      'shao':(PDFS/'组会','1.pdf'),'broad':(PDFS/'组会','宽度学习+gan-main.pdf'),
      'liang':(PDFS/'组会','Cutting tool life prediction*.pdf'),
      'chen':(PDFS/'组会','10-s2*.pdf')
    }[k]
    return next(folder.glob(pattern))
# One-based PDF page and the number printed in the figure caption.
SELECT={'dan':(3,1),'dann':(12,1),'adda':(3,2),'cdan':(4,1),'russell1':(3,2),'russell2':(4,1),'wang22':(3,1),'kim':(4,1),'eden':(4,1),'zheng':(6,2),'yao':(6,2),'cgan':(3,1),'dcgan':(4,1),'stackgan':(4,2),'shao':(4,2),'timegan':(4,1),'diffaug':(4,4),'broad':(4,3),'liang':(4,2),'chen':(4,1),'9257b':(10,1)}
def sheet():
    data={}
    for idx,(k,(pg,fig)) in enumerate(SELECT.items()):
        if idx%7==0:
            sheet=Image.new('RGB',(4*235,2*326),'#dfdfdf'); dr=ImageDraw.Draw(sheet)
        doc=fitz.open(path(k));p=doc[pg-1];rect=p.rect
        scale=min(230/rect.width,292/rect.height)
        pm=p.get_pixmap(matrix=fitz.Matrix(scale,scale),alpha=False)
        im=Image.frombytes("RGB",[pm.width,pm.height],pm.samples)
        x=(idx%7)%4*235;y=(idx%7)//4*326
        sheet.paste(im,(x,y+18));dr.text((x+5,y),f'{k}  F{fig} / p{pg}',fill='black')
        data[k]={'w':rect.width,'h':rect.height,'imgs':[[round(v,1) for v in it["bbox"]] for it in p.get_image_info() if fitz.Rect(it["bbox"]).width*fitz.Rect(it["bbox"]).height>1000],'cap':[list(b[:4])+[b[4][:70]] for b in p.get_text('blocks') if re.match(rf'^\s*(?:Fig(?:ure)?\.?)\s*{fig}[.: ]',b[4],re.I)]}
        if idx%7==6 or idx==len(SELECT)-1:sheet.save(TMP/f'papers{idx//7}.jpg',quality=88)
    (TMP/'page_boxes.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
CLIPS={
    'dan':(305,67,543,153),'dann':(113,77,513,255),'adda':(306,70,548,205),
    'cdan':(106,68,504,170),'russell1':(152,74,458,217),'russell2':(53,273,298,372),
    'wang22':(35,48,403,177),'kim':(53,75,545,358),'eden':(107,74,505,296),
    'zheng':(73,304,482,675),'yao':(40,289,507,673),'cgan':(158,238,455,513),
    'dcgan':(108,80,505,249),'stackgan':(84,64,516,261),'shao':(124,58,464,219),
    'timegan':(106,521,505,695),'diffaug':(105,67,506,122),'broad':(103,54,491,239),
    'liang':(76,54,520,298),'chen':(125,54,470,464),'9257b':(246,409,517,573)}
def tight(im):
    import numpy as np
    rgb=np.array(im.convert('RGB'));mask=rgb.min(axis=2)<237
    y,x=np.where(mask)
    return im.crop((max(0,int(x.min())-4),max(0,int(y.min())-4),min(im.width,int(x.max())+5),min(im.height,int(y.max())+5)))
def figures():
    folder=OUT/'figures/文献原图';folder.mkdir(parents=True,exist_ok=True)
    scene=OUT/'figures/设备与实物';scene.mkdir(exist_ok=True)
    for k,positions in CLIPS.items():
        doc=fitz.open(path(k));pg,num=SELECT[k];p=doc[pg-1]
        pix=p.get_pixmap(matrix=fitz.Matrix(4,4),clip=fitz.Rect(positions),alpha=False)
        im=tight(Image.frombytes('RGB',(pix.width,pix.height),pix.samples))
        im.save((folder/(k+f'-F{num}.png')) if k!='9257b' else (scene/'9257B.png'))
    # Preserve the whole figure above. Select the original component describing the task
    # in the very narrow timeline slots, without rescaling one axis independently.
    def pdfpanel(k,page,clip):
        doc=fitz.open(path(k));pix=doc[page-1].get_pixmap(matrix=fitz.Matrix(4,4),clip=fitz.Rect(clip),alpha=False)
        return tight(Image.frombytes('RGB',(pix.width,pix.height),pix.samples))
    pdfpanel('kim',4,(360,76,544,334)).save(folder/'kim-F1-B.png')
    pdfpanel('cdan',4,(105,68,308,169)).save(folder/'cdan-F1-a.png')
    d1=pdfpanel('diffaug',4,(106,67,306,122));d2=pdfpanel('diffaug',4,(307,67,506,122))
    sheet=Image.new('RGB',(max(d1.width,d2.width),d1.height+d2.height+42),'white')
    sheet.paste(d1,(0,0));sheet.paste(d2,(0,d1.height+42));sheet.save(folder/'diffaug-F4-双子图.png')
    for k,num in [('liu25',2),('ding26',4)]:
        Image.open(S/f'{k}-fig{num}.jpg').save(folder/f'{k}-F{num}.png')
    Image.open(S/'hsc-3.jpg').save(scene/'HSC30.png')
    figures6=Image.open(S/'data-fig6.jpg');figures7=Image.open(S/'data-fig7.jpg')
    def cut(im, bounds, filename):
        x0,y0,x1,y1=bounds
        region=im.crop((int(x0*im.width),int(y0*im.height),int(x1*im.width),int(y1*im.height)))
        region.save(scene/(filename+'.png'))
    cut(figures7,(0.009,0.487,0.364,0.991),'铣削装夹')
    cut(figures6,(0.132,0.49,0.196,0.842),'立铣刀')
    for bounds,k in [((0.311,0.442,0.470,0.929),'VB0'),((0.556,0.442,0.716,0.929),'VB53'),((0.807,0.442,0.963,0.929),'VB143')]:
        cut(figures6,bounds,k)
if __name__=='__main__':figures()
