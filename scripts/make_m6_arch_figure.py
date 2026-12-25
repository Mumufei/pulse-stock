# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

root = Path(__file__).resolve().parents[2]
out = root / "output" / "model-cards-20261225" / "figures"
font = root / "work/deepseek/amis/doc/report_assets/SimSun.ttf"
W, H = 1840, 960
img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
navy=(16,24,40); blue=(37,99,235); green=(4,120,87); purple=(109,40,217); orange=(194,65,12); teal=(13,148,136); light=(245,247,251); dark=(25,35,50); grey=(80,92,110)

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
txt(38,22,"PULSE 阶段五 M6：M1 36角色的连续聚合与元模型堆叠",38,"white",True)
txt(41,74,"不改36角色、不换特征：M6-continuous 无新训练；M6-stack 训练轻量元模型；同一全量test",20,(225,232,240))

# M1 source
x,y,w,h=38,145,360,540
box(x,y,w,h,teal); band(x,y,w,teal,"M1 36角色（只读已有输出）")
for i,s in enumerate(["36角色：6 archetype ×3 timescale ×2 risk",
                      "每个角色：score / confidence / action",
                      "全特征，不按模态过滤",
                      "M1聚合：mu_swarm（action投票）",
                      "valid 11,993 / test 14,999",
                      "真实K16 test 2,992 / 10日",
                      "不改变角色权重"]):
    txt(x+18,y+72+i*42,s,17,dark,i in (0,3,5))

arrow(404,330,450,330,teal)
arrow(404,510,450,510,teal)

# branch continuous
x2,w2=455,650
box(x2,y,w2,245,green); band(x2,y,w2,green,"M6-continuous：不改模型，只改聚合")
for i,s in enumerate(["连续角色分：cont_equal = mean(score)",
                      "置信度加权：cont_conf = Σ(score×conf)/Σconf",
                      "valid 选 cont_conf，test 只读一次",
                      "无新训练；无新角色；无新特征"]):
    txt(x2+20,y+72+i*33,s,17,dark,i in (1,2))

# branch stack
x3,w3=455,650
box(x3,y+270,w3,270,purple); band(x3,y+270,w3,purple,"M6-stack：轻量元模型")
for i,s in enumerate(["36 role_score +36 confidence +36 action + mu_swarm",
                      "110维特征",
                      "Ridge α网格 与 HistGradientBoosting 候选",
                      "按valid RankIC选；本版选HGB",
                      "只用train拟合；test只最终评估"]):
    txt(x3+20,y+342+i*34,s,17,dark,i in (0,3,4))

# results
x4,w4=1150,650
box(x4,y,w4,245,orange); band(x4,y,w4,orange,"结果：M6-continuous（选中 cont_conf）")
for i,s in enumerate(["M1 mu_swarm       full 0.1112 / K16 0.1811",
                      "M6-continuous     full 0.1170 / K16 0.1882",
                      "M6-continuous AUC full 0.5536 / K16 0.5845",
                      "提升很小但方向为正；valid仍为负；未冻结"]):
    txt(x4+20,y+72+i*35,s,17,dark,i in (1,2,3))

box(x4,y+270,w4,270,orange); band(x4,y+270,w4,orange,"结果：M6-stack（选HGB）")
for i,s in enumerate(["M6-stack full 0.0340 / K16 0.0898",
                      "M6-stack AUC full 0.5121 / K16 0.5377",
                      "低于M1，也低于M6-continuous",
                      "原因：110维多角色特征 + HGB由valid选中后过拟合",
                      "M1 action投票仍比该stack强"]):
    txt(x4+20,y+342+i*34,s,17,dark,i in (0,2,3))

d.rounded_rectangle((38,715,W-38,875),radius=15,fill=light)
txt(58,733,"结论：M6-continuous 小幅超过M1（full 0.1170 vs 0.1112；K16 0.1882 vs 0.1811），说明M1的action阈值确实丢了少量连续信息。",20,(50,65,85),True)
txt(58,775,"M6-stack失败：110维角色特征直接用HGB元模型容易过拟合；valid/test方向不一致。",17,(80,92,110))
txt(58,810,"下一步：限制stack特征/正则化、用OOF/rolling、只训练1个角色；不要直接上36个Qwen角色。",17,(80,92,110))
txt(45,910,"Pulse · Stage 5 · M6 · 2026-12-25 · 服务器CPU · 无原始数据",15,grey)
img.save(out/"pulse-stage5-m6-continuous-stack-architecture.png")
print(out/"pulse-stage5-m6-continuous-stack-architecture.png")
