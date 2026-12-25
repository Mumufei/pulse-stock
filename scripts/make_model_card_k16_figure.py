# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

root = Path(__file__).resolve().parents[2]
out = root / "output" / "model-cards-20261225" / "figures"
out.mkdir(parents=True, exist_ok=True)
outfile = out / "pulse-k16-tk-architecture.png"
font_path = root / "work/deepseek/amis/doc/report_assets/SimSun.ttf"

W, H = 1800, 1120
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
navy = (16, 24, 40)
blue = (37, 99, 235)
green = (4, 120, 87)
purple = (109, 40, 217)
orange = (194, 65, 12)
dark = (24, 36, 54)
grey = (82, 96, 114)
light = (245, 247, 251)


def t(x, y, s, size=21, color=dark, bold=False, maxw=None):
    f = ImageFont.truetype(str(font_path), size)
    if maxw and d.textlength(s, font=f) > maxw:
        raise ValueError(f"text too wide ({d.textlength(s, font=f):.0f}>{maxw}): {s}")
    d.text((x, y), s, font=f, fill=color, stroke_width=1 if bold else 0, stroke_fill=color)


def rounded(x, y, w, h, fill, outline=None, r=18, width=2):
    d.rounded_rectangle((x, y, x + w, y + h), radius=r, fill=fill, outline=outline, width=width)


def arrow(x1, y1, x2, y2, color=grey, width=4):
    d.line((x1, y1, x2, y2), fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    for a in (ang + math.pi - 0.42, ang + math.pi + 0.42):
        d.line((x2, y2, x2 + 16 * math.cos(a), y2 + 16 * math.sin(a)), fill=color, width=width)


# Header
d.rectangle((0, 0, W, 112), fill=navy)
t(38, 21, "PULSE 阶段四 K16 主融合模型：T + K 公式版", 38, "white", True)
t(41, 73, "300 只沪深300 · 30分钟K线 11:30锚点 · 5日非重叠 · K=16 / steps=4", 21, (224, 231, 240))

# Data strip
rounded(38, 132, W - 76, 63, light, None, 14)
t(58, 151, "数据：300只 / 9,252行 / 33窗口  ·  文本 84,289条  ·  K16统计 187原生 + 113 fallback", 21, grey)

# T box
x, y, w, h = 38, 225, 830, 395
rounded(x, y, w, h, "white", green, 18)
rounded(x, y, w, 59, green, None, 18)
t(x + 20, y + 12, "T｜Qwen2.5-7B LoRA 模型文本", 28, "white", True)
lines_t = [
    "Qwen2.5-7B-Instruct + QLoRA（r=16, α=32）",
    "教师 Qwen2.5-14B 4-bit → 3,000 银标 → 2,400 / 300 / 300",
    "84,289 条新闻公告；48h 窗口；available_at 对齐",
    "每篇输出：event_type / polarity / impact /",
    "          confidence / half_life / evidence",
    "聚合 6 维：S_ext_model, I_ext_model, D_ext_model,",
    "            text_n_model, bull_ratio_model, text_model_coverage",
    "Z_ext = 0.8 · S_ext_model · I_ext_model / (1 + D_ext_model)",
]
for i, s in enumerate(lines_t):
    t(x + 22, y + 82 + i * 34, s, 19, dark, i == 7, w - 44)

# K box
x2 = 922
rounded(x2, y, w, h, "white", purple, 18)
rounded(x2, y, w, 59, purple, None, 18)
t(x2 + 20, y + 12, "K｜KiT step_market_284M（冻结）", 28, "white", True)
lines_k = [
    "输入 640 根 30m K线 → 未来 40 根；K=16 条路径，steps=4",
    "统计：μ_ret, σ_vol, P_up, q05/q25/q50/q75/q95,",
    "      realized_vol",
    "覆盖：187 原生 instrument + 113 fallback",
    "fallback：raw 30m parquet，vocab_index=0，sector=0",
    "公式使用：μ_ret, σ_vol, P_up → Z_in",
    "q 分位、realized_vol 用于 display 与 f_in 对照",
]
for i, s in enumerate(lines_k):
    t(x2 + 22, y + 82 + i * 39, s, 19, dark, i in (0, 5), w - 44)

# arrows down to fusion
arrow(455, 620, 560, 685, green)
arrow(1345, 620, 1250, 685, purple)

# Fusion box
fx, fy, fw, fh = 38, 685, W - 76, 295
rounded(fx, fy, fw, fh, "white", orange, 18)
rounded(fx, fy, fw, 56, orange, None, 18)
t(fx + 20, fy + 10, "融合（固定系数，无端到端训练） →  Platt 校准（valid 拟合）", 27, "white", True)
form_lines = [
    "Z_in = 1.5 · μ_ret / (σ_vol · √40) + 2.0 · (P_up - 0.5)",
    "Z_ext = 0.8 · S_ext_model · I_ext_model / (1 + D_ext_model)",
    "vol_gate = 1 / (1 + max(0, σ_vol / median_train(σ_vol) - 1))",
    "P_fusion = sigmoid( vol_gate × (Z_in + Z_ext) )",
    "p_calibrated = sigmoid( 0.2186 × logit(P_fusion) - 0.0943 )",
]
for i, s in enumerate(form_lines):
    t(fx + 28, fy + 76 + i * 38, s, 20, dark, i >= 3)

# Output / footer
rounded(38, 1000, W - 76, 78, light, None, 14)
t(58, 1018, "输出：P_fusion ∈ (0,1)，越高越偏多；另给校准值。评测：valid 8窗，test 10窗。", 21, dark, True)
t(58, 1047, "数据划分：训练 3,876 行 / 验证 2,384 行 / 测试 2,992 行；完整训练与评价配置见模型卡 M0。", 18, grey)

img.save(outfile)
print(outfile, img.size)

