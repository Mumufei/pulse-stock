# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

root = Path(__file__).resolve().parents[2]
out = root / "output" / "model-cards-20261225" / "figures"
font = root / "work/deepseek/amis/doc/report_assets/SimSun.ttf"
W, H = 1800, 940
img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
navy=(16,24,40); blue=(37,99,235); green=(4,120,87); purple=(109,40,217); orange=(194,65,12); grey=(80,95,115); light=(245,247,251); dark=(25,35,50)

def F(size): return ImageFont.truetype(str(font), size)
def txt(x,y,s,size=22,color=dark,bold=False):
    d.text((x,y),s,font=F(size),fill=color,stroke_width=1 if bold else 0,stroke_fill=color)
def box(x,y,w,h,col):
    d.rounded_rectangle((x,y,x+w,y+h),radius=18,fill="white",outline=col,width=3)
def band(x,y,w,col,label):
    d.rounded_rectangle((x,y,x+w,y+55),radius=16,fill=col)
    txt(x+18,y+10,label,26,"white",True)
def arrow(x1,y1,x2,y2,color=grey,width=4):
    d.line((x1,y1,x2,y2),fill=color,width=width)
    ang=math.atan2(y2-y1,x2-x1)
    for a in (ang+math.pi-.42,ang+math.pi+.42):
        d.line((x2,y2,x2+16*math.cos(a),y2+16*math.sin(a)),fill=color,width=width)

d.rectangle((0,0,W,110),fill=navy)
txt(38,22,"PULSE 阶段五 M3-simple：全特征简单模型上限测试",38,"white",True)
txt(41,74,"真实 K16 子集 · 300只 · 33个锚点日 · 不训练大模型 · CPU · 只用 valid 选模型",21,(225,232,240))

# data
x,y,w,h=38,145,380,460
box(x,y,w,h,blue); band(x,y,w,blue,"L1 真实 K16 数据")
for i,s in enumerate([
    "沪深300 · 300只", "33个11:30锚点日",
    "train 3,876行（15日）", "valid 2,384行（8日）",
    "test 2,992行（10日）", "5日非重叠 · 11:30锚点",
    "标签：未来40根30mbar收益", "标签仅用于评价/拟合",
    "无代理KiT：全部 actual",
]):
    txt(x+20,y+75+i*35,s,18,dark,i in (0,1,8))

arrow(425,365,478,365,blue)
# features
x2,w2=480,500
box(x2,y,w2,h,green); band(x2,y,w2,green,"L2 已提取特征（87维）")
for i,s in enumerate([
    "R 规则文本：18维", "  rule-v1 7基础 + 10事件占比 + 熵",
    "T LoRA 文本：6维", "  S/I/D、text_n、bull_ratio、coverage",
    "K KiT 统计：9维", "  mean/std/P_up/q05/q25/q50/q75/q95/vol",
    "行情/2H/30M/日线：53维", "M0 P_fusion：1维",
    "填充缺失→StandardScaler（train拟合）",
]):
    txt(x2+20,y+75+i*35,s,18,dark,i in (0,2,4,6,8))

arrow(985,365,1038,365,green)
# model
x3,w3=1040,430
box(x3,y,w3,h,purple); band(x3,y,w3,purple,"L3 上限模型：Ridge")
for i,s in enumerate([
    "主模型：Ridge 回归",
    "  α 从 .01/.1/1/10/100/1000 选",
    "  按 valid RankIC 选出 α=10",
    "候选：HistGradientBoosting",
    "  max_iter=200, lr=.05, leaves=15",
    "同组 baseline：R/T/K/RTK/MKT/ALL-noM0",
    "输出：未来40bar收益回归分数",
    "测试：只做最终评估",
]):
    txt(x3+20,y+75+i*39,s,18,dark,i in (0,3))
# result
x4,w4=1500,260
box(x4,y,w4,460,orange); band(x4,y,w4,orange,"L4 结果")
for i,s in enumerate(["test RankIC", "-0.0041", "test AUC", "0.4948", "valid RankIC", "0.0046"]):
    txt(x4+22,y+83+i*52,s,20 if i%2==0 else 29,(90,100,115) if i%2==0 else (35,80,135),i%2==1)

d.rounded_rectangle((38,655,W-38,810),radius=16,fill=light)
txt(60,675,"结论：把 R/T/K/行情/2H 全部 87 维一起给 Ridge/HGB，test RankIC -0.0041、AUC 0.4948；没有超过 M1（test RankIC 0.1811 / AUC 0.5814）。",22,(50,65,85),True)
txt(60,720,"说明：不等于特征完全没提取出来；R 单组 test RankIC 0.0763、T 单组 0.0992 略正，但 K/行情为负；合并后信号被稀释。",18,(80,92,110))
txt(60,755,"这是一个特征上限测试，不是最终推荐模型；线上/主线仍为 M1。",18,(80,92,110))
txt(44,882,"Pulse · Stage 5 · M3-simple · 2026-12-25 · 离线 CPU 研究",16,grey)
img.save(out/"pulse-stage5-m3-simple-architecture.png")
print(out/"pulse-stage5-m3-simple-architecture.png")

