# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

root = Path(__file__).resolve().parents[2]
out = root / "output" / "model-cards-20261225" / "figures"
font = root / "work/deepseek/amis/doc/report_assets/SimSun.ttf"
W, H = 1800, 980
img = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(img)
navy = (16, 24, 40); blue = (37, 99, 235); green = (4, 120, 87); purple = (109, 40, 217); orange = (194, 65, 12); grey = (80, 95, 115); light = (245, 247, 251); dark = (25, 35, 50)


def F(size): return ImageFont.truetype(str(font), size)
def txt(x, y, s, size=22, color=dark, bold=False):
    d.text((x, y), s, font=F(size), fill=color, stroke_width=1 if bold else 0, stroke_fill=color)
def box(x, y, w, h, col, r=18):
    d.rounded_rectangle((x, y, x + w, y + h), radius=r, fill="white", outline=col, width=3)
def band(x, y, w, color, label):
    d.rounded_rectangle((x, y, x + w, y + 55), radius=16, fill=color)
    txt(x + 18, y + 10, label, 26, "white", True)
def arrow(x1, y1, x2, y2, color=grey, width=4):
    d.line((x1, y1, x2, y2), fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    for a in (ang + math.pi - .42, ang + math.pi + .42):
        d.line((x2, y2, x2 + 16 * math.cos(a), y2 + 16 * math.sin(a)), fill=color, width=width)

d.rectangle((0, 0, W, 110), fill=navy)
txt(38, 22, "PULSE 阶段五 M2：特征前置的 Qwen LoRA 预测", 38, "white", True)
txt(41, 74, "与 M1 对比：不把原文直接喂给大模型；只输入提取好的结构化特征 + M0 P_fusion", 21, (225, 232, 240))

# left features
x, y, w, h = 38, 145, 510, 530
box(x, y, w, h, blue); band(x, y, w, blue, "L1 输入：先提取特征")
for i, s in enumerate([
    "每个股票-锚点 1 个样本",
    "M0 公式分数 P_fusion（1个）",
    "14 个截面 z 特征（-1..1）：",
    "  KiT: mean return, P_up, realized vol,",
    "       q25, q75",
    "  T:  sentiment S, impact I, disagreement D,",
    "       text coverage, text count",
    "  30m: ret5bar, vol20bar, RSI12",
    "  daily: ret20d",
    "不输入：原始新闻正文、M1角色票、标签",
    "提示词约 310 tokens",
]):
    txt(x + 18, y + 74 + i * 34, s, 18, dark, i in (1, 9))

# arrow
arrow(552, 380, 602, 380, blue)

# model
x2, w2 = 605, 535
box(x2, y, w2, h, green); band(x2, y, w2, green, "L2 大模型：Qwen2.5-7B + QLoRA")
for i, s in enumerate([
    "基座：Qwen2.5-7B-Instruct",
    "4-bit NF4；LoRA r=16, α=32, dropout=0.05",
    "可训练参数：40,370,176",
    "任务：只输出一个数字 0/1（未来40根",
    "      30分钟bar收益是否为正）",
    "训练样本：4,000 条 train 子样本",
    "验证样本：1,000 条 valid 子样本",
    "epochs：按模型卡 §5 当前配置",
    "损失：仅对答案 token 的交叉熵",
    "seed=20261225",
]):
    txt(x2 + 18, y + 74 + i * 34, s, 18, dark, i in (0, 3, 6))

# right output
x3, w3 = 1180, 580
box(x3, y, w3, h, purple); band(x3, y, w3, purple, "L3 预测与比较")
for i, s in enumerate([
    "prompt 最后位置取 logits(0) / logits(1)",
    "p_up = P(token=1) / [P(0)+P(1)]",
    "预测方向：p_up>0.5 → 上涨；否则 0",
    "评价：AUC、方向准确率、RankIC（用",
    "future 40bar return）、按日期截面",
    "比较：同一 test 实际 K16 子集（2,992行/",
    "10个日期）上的 M0 / M1 / M2",
    "M1 同子集：test RankIC 0.1811 / AUC .5814",
    "M2 结果见模型卡 §6（不使用M1票作输入）",
]):
    txt(x3 + 18, y + 74 + i * 37, s, 18, dark, i in (1, 8))

# bottom note
d.rounded_rectangle((38, 715, W - 38, 865), radius=16, fill=light)
txt(60, 735, "固定口径：M2 不修改 M0 公式，不修改 M1 规则，也不把测试标签用于训练或选权重。", 22, (50, 65, 85), True)
txt(60, 778, "M2 只是在 Stage5 test 的 actual-K16 子集上回答一个问题：把 T/K/行情先提成特征后，7B LoRA 能不能从这些特征里学到排序信号。", 18, (80, 92, 110))
txt(45, 915, "Pulse · Stage 5 · M2 · 2026-12-25 · 离线研究；不改线上 K16 / rule-v1", 16, grey)
img.save(out / "pulse-stage5-m2-architecture.png")
print(out / "pulse-stage5-m2-architecture.png")

