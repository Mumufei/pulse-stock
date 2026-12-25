# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

root = Path(__file__).resolve().parents[2]
out = root / "output" / "model-cards-20261225" / "figures"
out.mkdir(parents=True, exist_ok=True)
font_path = root / "work/deepseek/amis/doc/report_assets/SimSun.ttf"
W, H = 1800, 1180
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
navy = (16, 24, 40); blue = (37, 99, 235); green = (4, 120, 87); purple = (109, 40, 217); orange = (194, 65, 12); grey = (80, 93, 110); light = (245, 247, 251); dark = (25, 35, 50)


def F(size): return ImageFont.truetype(str(font_path), size)
def txt(x, y, s, size=20, color=dark, bold=False, maxw=None):
    f = F(size)
    if maxw and d.textlength(s, font=f) > maxw:
        raise ValueError(f"too wide {d.textlength(s, font=f):.0f} > {maxw}: {s}")
    d.text((x, y), s, font=f, fill=color, stroke_width=1 if bold else 0, stroke_fill=color)
def box(x, y, w, h, outline, fill="white", r=18):
    d.rounded_rectangle((x, y, x + w, y + h), radius=r, fill=fill, outline=outline, width=2)
def band(x, y, w, h, color, label):
    d.rounded_rectangle((x, y, x + w, y + h), radius=15, fill=color)
    txt(x + 18, y + 9, label, 26, "white", True)
def arrow(x1, y1, x2, y2, color=grey, width=4):
    d.line((x1, y1, x2, y2), fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    for a in (ang + math.pi - .42, ang + math.pi + .42):
        d.line((x2, y2, x2 + 16 * math.cos(a), y2 + 16 * math.sin(a)), fill=color, width=width)

# header
d.rectangle((0, 0, W, 110), fill=navy)
txt(38, 22, "PULSE 阶段五 Swarm：从角色投票到可复算回测", 37, "white", True)
txt(41, 74, "36 角色 · 6 原型 × 3 观察周期 × 2 风险偏好 · 300只 · 11:30锚点 · 5日持有", 21, (225, 232, 240))

# data
x, y, w, h = 38, 142, 330, 250
box(x, y, w, h, blue)
band(x, y, w, 53, blue, "L1 数据 / 特征")
for i, s in enumerate([
    "300只 · 65,115个股-锚点",
    "218个11:30锚点日",
    "30m / 2h / 1d 行情特征",
    "48h新闻公告特征",
    "KiT K16 actual/proxy",
    "标签只用于评价，不进特征",
]):
    txt(x + 18, y + 68 + i * 28, s, 17, dark)
# arrow
arrow(372, 270, 418, 270, blue)

# roles
x2, w2 = 420, 470
box(x2, y, w2, h, green)
band(x2, y, w2, 53, green, "L2 36 Role Cards（独立投票）")
for i, s in enumerate([
    "6 原型：VALUE_EVENT / QUANT / EVENT /",
    "             RISK / REVERSAL / SENTIMENT",
    "每个角色：6–9个固定特征权重",
    "按锚点日截面 z：2·rank_pct-1",
    "s=Σ w_f·z_f，阈值→BUY/SELL/HOLD",
    "active / primary_driver / feature_source",
]):
    txt(x2 + 18, y + 68 + i * 28, s, 16, dark)
arrow(892, 270, 940, 270, green)

# aggregate
x3, w3 = 942, 420
box(x3, y, w3, h, purple)
band(x3, y, w3, 53, purple, "L3 确定性统计聚合")
for i, s in enumerate([
    "eff_w = w_r·c_r / Σ w_r·c_r",
    "P_buy / P_hold / P_sell → μ=mean",
    "H_norm = -ΣP lnP / ln3",
    "Polar = 4·P_buy·P_sell",
    "target_pos_buy：加权截尾均值+CI",
    "p_max = |μ|·(1-0.5Polar)(1-0.5H)·min(1,σ*/σ)",
]):
    txt(x3 + 18, y + 68 + i * 28, s, 16, dark)
arrow(1366, 270, 1400, 270, purple)

# gate
x4, w4 = 1402, 360
box(x4, y, w4, h, orange)
band(x4, y, w4, 53, orange, "L4 CIO / 规则门控")
for i, s in enumerate([
    "μ≥0.20 & Polar≤0.60 & H≤0.80",
    "且 n_active≥5",
    "事件风险 → RAG_VETO",
    "BUY：target_weight=min(...);",
    "SELL：0；HOLD：null",
    "BUY/SELL/HOLD + gate_reason",
]):
    txt(x4 + 16, y + 68 + i * 28, s, 16, dark)

# middle section: roles and features
mid_y = 445
box(38, mid_y, 1724, 240, grey, light)
txt(60, mid_y + 18, "六个原型（每个 3 个观察周期 × 2 个风险档）：", 22, (50, 65, 82), True)
arch = [
    ("QUANT", "KiT均值/上行概率/波动\n趋势/均线/MACD"),
    ("EVENT", "规则文本S/I/D/条数\n量能 + KiT q75"),
    ("SENTIMENT", "LoRA文本S/I/D、bull\n规则情绪 + 短期收益"),
    ("REVERSAL", "RSI/Boll/短期收益\n规则情绪反向"),
    ("RISK", "KiT/特征波动、回撤\nRSI偏离度"),
    ("VALUE_EVENT", "事件类型权重、60日收益\n波动、量能（事件代理）"),
]
cw = 274
for i, (name, desc) in enumerate(arch):
    cx = 60 + i * (cw + 15)
    d.rectangle((cx, mid_y + 60, cx + cw, mid_y + 183), fill="white", outline=(200, 210, 225), width=1)
    txt(cx + 10, mid_y + 66, name, 17, (35, 80, 135), True)
    lines = desc.split("\n")
    for k, s in enumerate(lines):
        txt(cx + 10, mid_y + 97 + k * 28, s, 14, (65, 75, 90))
txt(60, mid_y + 200, "每个原型有 6 张卡片（3 时间尺度 × 2 风险）；风险档只改阈值/目标上限/止损，不改特征权重。", 16, (80, 92, 110))

# backtest
by = 715
box(38, by, 1724, 330, blue, light)
txt(60, by + 18, "L5 评价：离线组合回测（test 2026-09-28 → 2026-12-11）", 24, blue, True)
for i, s in enumerate([
    "30只等权 topN BUY · 每5个交易日调仓 · test共50个交易日/10次调仓",
    "13:30（下一根30m bar）open 执行 · 最后窗口为部分窗口 · 不使用当根 low/high",
    "费用：佣金2.5bp/边、过户费0.1bp/边、印花税5bp仅卖、滑点10bp/边",
    "信号层：RankIC / AUC / 方向准确率；组合层：收益、Sharpe、MDD、超额",
]):
    txt(62, by + 65 + i * 31, s, 18, dark)
# metric pills
pills = [("test RankIC", "0.1112"), ("总收益", "+1.35%"), ("最大回撤", "-3.41%"), ("Sharpe", "0.7893"), ("相对300等权", "+8.84pp")]
for i, (k, v) in enumerate(pills):
    px = 62 + i * 330
    d.rounded_rectangle((px, by + 205, px + 300, by + 302), radius=12, fill="white", outline=(180, 196, 220))
    txt(px + 16, by + 217, k, 16, (80, 95, 115))
    txt(px + 16, by + 245, v, 27, (35, 80, 135), True)
txt(62, by + 305, "注意：valid RankIC -0.0704，与 test 方向不一致；这是单段 test 结果，不代表稳定 alpha。", 17, (130, 60, 35))

# footer
txt(45, 1080, "主模型：等权 36-role Swarm（valid 选）；角色信誉版本为消融。未实现 LLM 角色、RAG检索、Walk-Forward 和止盈止损。", 16, (90, 100, 115))
txt(45, 1110, "Pulse · Stage 5 · 2026-12-25 · 离线研究，不改线上 K16/rule-v1", 16, (90, 100, 115))
img.save(out / "pulse-stage5-swarm-architecture.png")
print(out / "pulse-stage5-swarm-architecture.png", img.size)

