# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

root = Path(__file__).resolve().parents[2]
out = root / "output" / "model-cards-20261225" / "figures"
font = root / "work/deepseek/amis/doc/report_assets/SimSun.ttf"
W, H = 1800, 970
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
txt(38,22,"PULSE 阶段五 N0-v1：N0-1 特征提取器 + N0-2 未来K线预测",38,"white",True)
txt(41,74,"当前版本已冻结 · 只用 train 训练 · test 仅最终评估 · N0-2 训练后丢弃",21,(225,232,240))

# inputs
x,y,w,h=38,145,400,500
box(x,y,w,h,blue); band(x,y,w,blue,"L1 输入（锚点前）")
for i,s in enumerate([
    "过去40根30分钟K线",
    "  每根3维：收益/振幅/log成交量",
    "87维结构化特征",
    "  R规则文本 18维",
    "  T LoRA文本 6维",
    "  K KiT统计 9维",
    "  行情/2H/30M/日线 53维",
    "  M0 P_fusion 1维",
    "缺失填0；用train做标准化",
    "不使用任何未来信息",
]):
    txt(x+20,y+75+i*35,s,18,dark,i in (0,2,9))

arrow(445,385,498,385,blue)
# N0-1
x2,w2=500,480
box(x2,y,w2,h,green); band(x2,y,w2,green,"L2 N0-1：特征提取器")
for i,s in enumerate([
    "87维特征 → 16维投影",
    "K线(3维) + 特征投影(16维)",
    "逐时间步早期融合",
    "GRU hidden=64",
    "MLP + LayerNorm + GELU",
    "输出 z = 64维",
    "N0-1 是最终保留的提取器",
    "权重固定（冻结）",
]):
    txt(x2+20,y+75+i*45,s,18,dark,i in (5,6))

arrow(985,385,1038,385,green)
# N0-2
x3,w3=1040,420
box(x3,y,w3,h,purple); band(x3,y,w3,purple,"L3 N0-2：未来K线解码")
for i,s in enumerate([
    "只接收 z（不接收原始K线）",
    "MLP 64→128→128→120",
    "输出未来40根K线",
    "  每根3维：ret/range/logvol",
    "MSE 训练；目标用train标准化",
    "N0-2 训练后丢弃",
    "不是最终预测器",
]):
    txt(x3+20,y+75+i*50,s,18,dark,i in (0,5))

arrow(1465,385,1518,385,purple)
# results
x4,w4=1520,240
box(x4,y,w4,h,orange); band(x4,y,w4,orange,"L4 冻结后验收")
for i,s in enumerate([
    "未来K线 R²",
    "0.5458",
    "ret维 R²",
    "0.1522",
    "冻结z probe",
    "0.0302",
    "probe AUC",
    "0.5149",
]):
    txt(x4+18,y+76+i*50,s,17 if i%2==0 else 26,(90,100,115) if i%2==0 else (35,80,135),i%2==1)

d.rounded_rectangle((38,685,W-38,835),radius=16,fill=light)
txt(60,705,"冻结结论：N0-1 能还原未来K线波动/振幅（全模态 test R² 0.5458），但未来40bar收益 probe test RankIC 只有 0.0302/AUC 0.5149，尚未证明预测有效。",21,(50,65,85),True)
txt(60,750,"辅助信息诊断：去掉K线、只用R/T/K/M0时 test R² 0.2877 > persistence 0.1785；但全模态不优于Kline-only（0.5458 vs 0.5474），说明当前融合没有利用增益信息。",18,(80,92,110))
txt(60,785,"状态：N0-v1 冻结，不再训练/调参，不用于线上；后续实验另建 N0-v2。",18,(80,92,110))
txt(44,912,"Pulse · Stage 5 · N0-v1 · 2026-12-25 · 离线 CPU 研究",16,grey)
img.save(out/"pulse-stage5-n0-v1-architecture.png")
print(out/"pulse-stage5-n0-v1-architecture.png")

