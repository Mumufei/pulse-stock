# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

root = Path(__file__).resolve().parents[2]
out = root / "output" / "model-cards-20261225" / "figures"
font = root / "work/deepseek/amis/doc/report_assets/SimSun.ttf"
W, H = 1840, 1010
img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
navy=(16,24,40); blue=(37,99,235); green=(4,120,87); purple=(109,40,217); orange=(194,65,12); teal=(13,148,136); light=(245,247,251); dark=(25,35,50); grey=(80,92,110)

def F(size): return ImageFont.truetype(str(font), size)
def txt(x,y,s,size=22,color=dark,bold=False):
    d.text((x,y),s,font=F(size),fill=color,stroke_width=1 if bold else 0,stroke_fill=color)
def box(x,y,w,h,col):
    d.rounded_rectangle((x,y,x+w,y+h),radius=18,fill="white",outline=col,width=3)
def band(x,y,w,col,label):
    d.rounded_rectangle((x,y,x+w,y+55),radius=16,fill=col)
    txt(x+18,y+10,label,25,"white",True)
def arrow(x1,y1,x2,y2,color=grey,width=4):
    d.line((x1,y1,x2,y2),fill=color,width=width)
    ang=math.atan2(y2-y1,x2-x1)
    for a in (ang+math.pi-.42,ang+math.pi+.42):
        d.line((x2,y2,x2+15*math.cos(a),y2+15*math.sin(a)),fill=color,width=width)

d.rectangle((0,0,W,110),fill=navy)
txt(38,22,"PULSE 阶段五 M4：KiT底稿 + 四角色零样本智能体蜂群",38,"white",True)
txt(41,74,"最小版本 · Qwen2.5-7B-Instruct · 不训练角色 · 不看未来 · 全量test 14,999行",21,(225,232,240))

# base
x,y,w,h=38,145,330,560
box(x,y,w,h,teal); band(x,y,w,teal,"L1 Base：KiT K线底稿")
for i,s in enumerate([
    "KiT K16 路径/分位预测",
    "  kit_ret_mean / kit_ret_std",
    "  kit_p_up",
    "  q05 / q25 / q50 / q75 / q95",
    "  kit_realized_vol",
    "kit_source: actual / proxy",
    "冻结：不做任何训练",
    "目标：未来40根30m K线",
    "Base最终分数 = kit_ret_mean",
]):
    txt(x+18,y+75+i*39,s,17,dark,i in (0,6))

arrow(368,400,385,400,teal)

# analysts
x2,w2=390,470
box(x2,y,w2,560,green); band(x2,y,w2,green,"L2 独立分析师（只读自己的模态）")
txt(x2+18,y+72,"新闻分析师",22,(4,120,87),True)
txt(x2+18,y+110,"只读：新闻特征 T6（S/I/D/bull/text_n/coverage）",16,dark)
txt(x2+18,y+142,"输出：delta_news、confidence、reason",16,dark)
txt(x2+18,y+186,"财报/R分析师",22,(4,120,87),True)
txt(x2+18,y+224,"只读：rule_event_* / R事件与财报规则特征",16,dark)
txt(x2+18,y+256,"输出：delta_r、confidence、reason",16,dark)
txt(x2+18,y+310,"约束",20,(4,120,87),True)
# put constraints with indices
for j,s in enumerate(["两个分析师之间不共享特征","delta 单位=Kit标准差，范围[-2,2]",
                      "提示词不含未来标签","不读取对方的理由/输出"]):
    txt(x2+18,y+345+j*30,s,16,dark)

arrow(865,400,905,400,green)

# researcher
x3,w3=910,380
box(x3,y,w3,560,purple); band(x3,y,w3,purple,"L3 研判师")
for i,s in enumerate([
    "收到 Base",
    "收到 delta_news / confidence / reason",
    "收到 delta_r / confidence / reason",
    "处理分歧，不能简单相加",
    "输出 delta_research、confidence、reason",
    "提示词不含未来标签",
]):
    txt(x3+18,y+75+i*50,s,17,dark,i in (0,2,4))

arrow(1295,400,1335,400,purple)

# judge
x4,w4=1340,460
box(x4,y,w4,560,orange); band(x4,y,w4,orange,"L4 裁判 + 最终裁决")
for i,s in enumerate([
    "看到 Base + 新闻 + R + 研判师输出",
    "看不到未来真实K线（训练时可用未来）",
    "输出：三个角色0-1分数、feedback",
    "输出 final_delta，范围[-2,2]",
    "M4最终分数 = Base + final_delta×KitStd",
    "裁判反馈本版不用于训练（zero-shot）",
]):
    txt(x4+18,y+75+i*53,s,17,dark,i in (0,3))

d.rounded_rectangle((38,730,W-38,900),radius=16,fill=light)
txt(60,750,"验收目标：同一个 KiT 底稿上，新闻/R修正、研判师、裁判最终分数是否能在 full test 和真实K16子集上超过 M1 / Base。",21,(50,65,85),True)
txt(60,795,"本版是 M4 的最小 zero-shot 基线：四角色分别 prompt，不训练，不用 test 标签，不做裁判反馈回路；所有结果只用于离线评估。",17,(80,92,110))
txt(60,832,"底座：KiT K16 K线；全量test 14,999行；真实K16 test 2,992行；M1等权Swarm为对照。",17,(80,92,110))
txt(60,868,"状态：M4-minimal，先验证方向；若有效，再加入裁判反馈训练/RL。",17,(80,92,110))
txt(44,952,"Pulse · Stage 5 · M4-minimal · 2026-12-25 · Qwen2.5-7B-Instruct · vLLM",15,grey)
img.save(out/"pulse-stage5-m4-prompt-swarm-architecture.png")
print(out/"pulse-stage5-m4-prompt-swarm-architecture.png")
