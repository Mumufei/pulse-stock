# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

root = Path(__file__).resolve().parents[2]
out = root / "output" / "model-cards-20261225" / "figures"
font = root / "work/deepseek/amis/doc/report_assets/SimSun.ttf"
W, H = 1800, 940
img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
navy=(16,24,40); green=(4,120,87); purple=(109,40,217); orange=(194,65,12); teal=(13,148,136); light=(245,247,251); dark=(25,35,50); grey=(80,92,110)

def F(size): return ImageFont.truetype(str(font), size)
def txt(x,y,s,size=22,color=dark,bold=False):
    d.text((x,y),s,font=F(size),fill=color,stroke_width=1 if bold else 0,stroke_fill=color)
def box(x,y,w,h,col):
    d.rounded_rectangle((x,y,x+w,y+h),radius=16,fill="white",outline=col,width=3)
def band(x,y,w,col,label):
    d.rounded_rectangle((x,y,x+w,y+52),radius=15,fill=col)
    txt(x+16,y+9,label,24,"white",True)
def arrow(x1,y1,x2,y2,color=grey,width=4):
    d.line((x1,y1,x2,y2),fill=color,width=width)
    ang=math.atan2(y2-y1,x2-x1)
    for a in (ang+math.pi-.42,ang+math.pi+.42):
        d.line((x2,y2,x2+15*math.cos(a),y2+15*math.sin(a)),fill=color,width=width)

d.rectangle((0,0,W,110),fill=navy)
txt(38,22,"PULSE 阶段五 M7：条件门控（Regime-Gated M1 36角色）",38,"white",True)
txt(41,74,"36个固定专家 + 小门控网络；MSE / ListNet 两版；valid选、test一次",20,(225,232,240))

# experts
x,y,w,h=38,145,480,500
box(x,y,w,h,green); band(x,y,w,green,"Experts：M1 36 固定角色")
for i,s in enumerate(["36个角色分数 s_i（全特征、不训练）",
                      "6 archetype ×3 timescale ×2 risk",
                      "门控只能改变角色权重",
                      "不改角色内部Feature weight",
                      "不使用原始文本/原始K线"]):
    txt(x+20,y+72+i*48,s,18,dark,i in (0,2))
# gate
x2,w2=550,520
box(x2,y,w2,h,teal); band(x2,y,w2,teal,"Gate：条件门控网络")
for i,s in enumerate(["输入：20个状态/市场特征",
                      "  波动: kit_vol/d_vol/m30_vol/h2_vol",
                      "  趋势: m30/h2/d ret、RSI",
                      "  新闻覆盖: text_n/coverage",
                      "  同时点市场横截面中位数",
                      "  kit actual/proxy 标识",
                      "Linear(20→16)+LN+GELU+Linear(16→36)",
                      "softmax → 36个门控权重",
                      "用 train 训练 gate；valid 选方案"]):
    txt(x2+20,y+72+i*39,s,17,dark,i in (0,7,8))
# output
x3,w3=1110,650
box(x3,y,w3,h,purple); band(x3,y,w3,purple,"输出与两版训练")
for i,s in enumerate(["pred = Σ softmax(g_i) × s_i",
                      "M7-gating-MSE：点对点 MSE（12 epoch）",
                      "M7-gating-ListNet：按锚点日 ListNet",
                      "同一个 gate 结构，分别训练",
                      "valid RankIC 选：本版选 ListNet",
                      "test只评估一次；不按test选",
                      "M1 36角色；无新角色；无新特征"]):
    txt(x3+20,y+72+i*48,s,18,dark,i in (0,4,6))

d.rounded_rectangle((38,680,W-38,850),radius=15,fill=light)
txt(58,700,"结果（test）：M1 0.1112/0.1811；M7-gating-MSE 0.1491/0.2239（但valid -0.0561）；M7-gating-ListNet 0.0579/0.0313（被valid选中，valid -0.0292）。",20,(50,65,85),True)
txt(58,744,"结论：MSE版test高但valid为负；ListNet版valid略好却被选中后test低。条件门控没有带来稳定的跨期增益，M7暂不采纳。",17,(80,92,110))
txt(58,784,"下一步：滚动验证MSE版；门控特征/正则化；只有valid和滚动同时为正才继续，不能按test结果回头选MSE。",17,(80,92,110))
txt(44,895,"Pulse · Stage 5 · M7-gating · 2026-12-25 · 服务器CPU",15,grey)
img.save(out/"pulse-stage5-m7-gating-architecture.png")
print(out/"pulse-stage5-m7-gating-architecture.png")

