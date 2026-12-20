"""Deterministic rule-based text quantification for stage 4.

Design goals:
* every score is reproducible (no external model / API key required);
* each quantified item carries a short evidence span from the source text;
* the rules are intentionally conservative and transparent.
"""
from __future__ import annotations

import math
import re
from typing import Any

QUANT_VERSION = "rule-v1-20261220"

# Longest matches win, so overlapping sub-terms are not double counted.
POSITIVE_TERMS: dict[str, float] = {
    "预增": 2.0,
    "扭亏为盈": 2.0,
    "扭亏": 2.0,
    "业绩大增": 2.0,
    "净利大增": 2.0,
    "重大合同": 2.0,
    "中标": 2.0,
    "签署": 1.6,
    "签订": 1.6,
    "获批": 1.8,
    "批准": 1.4,
    "回购": 1.8,
    "增持": 1.8,
    "分红": 1.8,
    "现金红利": 2.0,
    "特别分红": 2.0,
    "派发现金": 1.8,
    "超预期": 2.0,
    "净流入": 1.6,
    "上调评级": 1.8,
    "买入评级": 1.6,
    "维持买入": 1.4,
    "首次覆盖": 0.8,
    "增长": 1.2,
    "盈利": 1.2,
    "增收": 1.0,
    "上涨": 1.0,
    "提升": 1.0,
    "改善": 1.0,
    "扩张": 1.0,
    "扩产": 1.2,
    "投产": 1.2,
    "达产": 1.0,
    "合作": 1.0,
    "订单": 1.2,
    "合同": 1.2,
    "供货": 1.0,
    "客户": 0.6,
    "战略合作": 1.4,
    "专利": 0.8,
    "新产品": 0.8,
    "研发成功": 1.2,
    "突破": 1.0,
    "创新高": 1.2,
    "补贴": 0.8,
    "补助": 0.8,
    "政策支持": 1.2,
    "利好": 1.4,
    "净买入": 1.2,
    "融资净买入": 1.2,
    "股权激励": 0.8,
    "上调": 1.0,
    "回暖": 0.8,
    "复苏": 0.8,
    "恢复": 0.8,
    "受益": 0.8,
    "看好": 0.8,
    "积极": 0.6,
    "稳定": 0.5,
    "增加": 0.6,
    "提高": 0.6,
    "推荐": 0.5,
    "关注": 0.4,
    "机会": 0.5,
    "上涨空间": 0.8,
    "盈利预测上调": 1.4,
    "目标价上调": 1.6,
    "评级上调": 1.8,
}

NEGATIVE_TERMS: dict[str, float] = {
    "预减": 2.0,
    "预亏": 2.0,
    "亏损": 1.8,
    "巨亏": 2.0,
    "业绩下滑": 2.0,
    "退市": 2.2,
    "退市风险": 2.2,
    "立案调查": 2.2,
    "立案": 2.0,
    "重大违法": 2.2,
    "强制退市": 2.2,
    "暂停上市": 2.0,
    "违约": 1.8,
    "爆雷": 2.0,
    "暴雷": 2.0,
    "商誉减值": 1.8,
    "大额减值": 1.8,
    "资金链断裂": 2.0,
    "停产": 1.6,
    "重大事故": 1.8,
    "减持": 1.8,
    "清仓": 1.8,
    "被处罚": 1.8,
    "处罚": 1.6,
    "罚款": 1.2,
    "监管函": 1.4,
    "警示函": 1.4,
    "关注函": 1.2,
    "问询函": 1.0,
    "问询": 1.0,
    "诉讼": 1.2,
    "仲裁": 1.2,
    "冻结": 1.4,
    "质押": 0.8,
    "平仓": 1.4,
    "风险": 1.2,
    "风险警示": 1.8,
    "终止": 1.2,
    "失败": 1.2,
    "净流出": 1.6,
    "流出": 1.0,
    "下调评级": 1.8,
    "卖出评级": 1.8,
    "评级下调": 1.8,
    "目标价下调": 1.6,
    "利空": 1.6,
    "暴跌": 1.8,
    "跌停": 1.6,
    "减值": 1.2,
    "计提": 1.0,
    "亏损扩大": 2.0,
    "产能过剩": 1.0,
    "竞争加剧": 0.8,
    "下降": 1.2,
    "下滑": 1.2,
    "减少": 0.8,
    "低于预期": 1.6,
    "解禁": 0.8,
    "召回": 1.0,
    "处罚决定": 1.2,
    "调查": 1.0,
    "立案告知": 1.6,
    "警示": 0.8,
    "承压": 0.8,
    "放缓": 0.8,
    "疲软": 1.0,
    "疲弱": 1.0,
    "担忧": 0.8,
    "不确定性": 0.6,
    "受限": 0.8,
    "ST": 0.8,
}

NEGATION_PREFIXES = ("未", "不", "无", "没有", "并未", "尚未", "未予", "不再", "并非", "终止", "停止")

EVENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("REGULATION_RISK", ("立案", "处罚", "罚款", "问询", "监管函", "警示函", "关注函", "诉讼", "仲裁", "退市", "违规", "冻结", "停产", "事故", "召回", "爆雷", "暴雷", "风险警示")),
    ("EARNINGS", ("业绩", "年报", "半年报", "季报", "预增", "预减", "净利润", "营收", "营业总收入", "扭亏", "预亏", "亏损")),
    ("DIVIDEND_BUYBACK", ("分红", "派息", "现金红利", "红利", "派发现金", "回购")),
    ("ORDER_CONTRACT", ("中标", "合同", "订单", "签署", "签订", "供货", "采购", "长单", "客户")),
    ("SHAREHOLDER", ("增持", "减持", "解禁", "股权激励", "员工持股", "控股股东")),
    ("FINANCING", ("定增", "非公开发行", "可转债", "配股", "并购", "收购", "重组", "发行股份", "募集资金")),
    ("CAPEX_CAPACITY", ("投产", "扩产", "产能", "项目建设", "开工", "募投", "技改", "生产线")),
    ("POLICY_INDUSTRY", ("政策", "指导意见", "补贴", "规划", "关税", "行业标准", "招标")),
    ("RESEARCH_RATING", ("研报", "评级", "目标价", "首次覆盖", "维持")),
]

EVENT_LABELS = {
    "EARNINGS": "业绩",
    "ORDER_CONTRACT": "订单合同",
    "CAPEX_CAPACITY": "产能项目",
    "FINANCING": "融资/资本运作",
    "SHAREHOLDER": "股东行为",
    "DIVIDEND_BUYBACK": "分红/回购",
    "REGULATION_RISK": "监管/风险",
    "POLICY_INDUSTRY": "政策/行业",
    "RESEARCH_RATING": "研报/评级",
    "OTHER": "其他",
}

EVENT_IMPACT = {
    "EARNINGS": 0.65,
    "ORDER_CONTRACT": 0.65,
    "CAPEX_CAPACITY": 0.50,
    "FINANCING": 0.50,
    "SHAREHOLDER": 0.50,
    "DIVIDEND_BUYBACK": 0.55,
    "REGULATION_RISK": 0.75,
    "POLICY_INDUSTRY": 0.45,
    "RESEARCH_RATING": 0.35,
    "OTHER": 0.25,
}

EVENT_HALF_LIFE = {
    "EARNINGS": 240.0,
    "ORDER_CONTRACT": 240.0,
    "CAPEX_CAPACITY": 168.0,
    "FINANCING": 240.0,
    "SHAREHOLDER": 168.0,
    "DIVIDEND_BUYBACK": 240.0,
    "REGULATION_RISK": 480.0,
    "POLICY_INDUSTRY": 168.0,
    "RESEARCH_RATING": 48.0,
}

SOURCE_HALF_LIFE = {"cninfo": 480.0, "eastmoney_news": 48.0, "eastmoney_search": 48.0, "tavily": 48.0}
KIND_CONFIDENCE = {"full_text": 0.85, "summary": 0.65, "search_snippet": 0.55}

_TERMS = sorted(
    [(term, weight, 1.0) for term, weight in POSITIVE_TERMS.items()]
    + [(term, weight, -1.0) for term, weight in NEGATIVE_TERMS.items()],
    key=lambda row: len(row[0]),
    reverse=True,
)

_MAGNITUDE_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|％|亿|万)")
_UNCERTAIN_WORDS = ("拟", "计划", "预计", "可能", "或将")
_STRONG_WORDS = ("重大", "首次", "历史", "全部", "实际控制人", "控股股东", "高管")


def _scan(text: str, multiplier: float = 1.0) -> list[dict[str, Any]]:
    """Find non-overlapping lexicon matches in ``text``."""
    used = [False] * len(text)
    matches: list[dict[str, Any]] = []
    lower = text
    for term, weight, polarity in _TERMS:
        start = 0
        while True:
            index = lower.find(term, start)
            if index < 0:
                break
            end = index + len(term)
            if any(used[index:end]):
                start = end
                continue
            prefix = lower[max(0, index - 4):index]
            negated = any(prefix.endswith(neg) or neg in prefix for neg in NEGATION_PREFIXES)
            for i in range(index, end):
                used[i] = True
            if not negated:
                matches.append(
                    {
                        "term": term,
                        "polarity": polarity,
                        "weight": weight * multiplier,
                        "start": index,
                        "end": end,
                    }
                )
            start = end
    return matches


def _event_type(text: str) -> str:
    for event, keywords in EVENT_RULES:
        if any(keyword in text for keyword in keywords):
            return event
    return "OTHER"


def _evidence(title: str, content: str, matches: list[dict[str, Any]], title_matches: list[dict[str, Any]]) -> str:
    if not matches and not title_matches:
        return title[:180]
    best_title = max(title_matches, key=lambda m: m["weight"], default=None)
    best_content = max(matches, key=lambda m: m["weight"], default=None)
    if best_title and (not best_content or best_title["weight"] >= best_content["weight"]):
        return title[:200]
    assert best_content is not None
    index = best_content["start"]
    starts = [content.rfind(ch, 0, index) for ch in "。！？!?;\n"]
    start = max(starts) + 1
    ends = [content.find(ch, index) for ch in "。！？!?;\n"]
    ends = [value for value in ends if value >= 0]
    end = min(ends) + 1 if ends else min(len(content), index + 160)
    snippet = content[start:end].strip()
    return (snippet or title)[:220]


def quantify_item(item: dict[str, Any]) -> dict[str, Any]:
    """Turn one intel record into the structured stage-4 text features."""
    title = str(item.get("title") or "").strip()
    content = str(item.get("clean_content") or item.get("raw_content") or "").strip()
    content = content[:8000]
    body = f"{title}\n{content}"
    title_matches = _scan(title, multiplier=1.5)
    content_matches = _scan(content, multiplier=1.0)
    matches = content_matches
    pos_sum = sum(m["weight"] for m in title_matches + content_matches if m["polarity"] > 0)
    neg_sum = sum(m["weight"] for m in title_matches + content_matches if m["polarity"] < 0)
    raw_score = pos_sum - neg_sum
    polarity_score = round(math.tanh(raw_score / 3.0), 4) if raw_score else 0.0

    event_type = _event_type(body)
    impact = EVENT_IMPACT.get(event_type, 0.25)
    if _MAGNITUDE_RE.search(body):
        impact += 0.10
    if any(word in body for word in _STRONG_WORDS):
        impact += 0.08
    if any(word in body for word in _UNCERTAIN_WORDS):
        impact -= 0.08
    if event_type == "REGULATION_RISK" and any(word in body for word in ("立案", "退市", "重大违法")):
        impact += 0.15
    if not raw_score:
        impact *= 0.5
    impact_intensity = round(min(1.0, max(0.05, impact)), 4)

    source = str(item.get("source") or "")
    content_kind = str(item.get("content_kind") or "")
    confidence = KIND_CONFIDENCE.get(content_kind, 0.55)
    if source == "cninfo" and content_kind == "full_text":
        confidence = 0.90
    if len(content) < 40:
        confidence -= 0.10
    if not raw_score:
        confidence -= 0.15
    if len(str(item.get("published_at") or "").strip()) <= 10:
        confidence -= 0.10
    confidence = round(min(0.95, max(0.20, confidence)), 4)

    half_life = EVENT_HALF_LIFE.get(event_type, SOURCE_HALF_LIFE.get(source, 48.0))
    evidence = _evidence(title, content, content_matches, title_matches)
    matched_terms = sorted({m["term"] for m in title_matches + content_matches})

    return {
        "content_hash": item.get("content_hash"),
        "source": source,
        "content_kind": content_kind,
        "event_type": event_type,
        "event_label": EVENT_LABELS.get(event_type, event_type),
        "polarity_score": polarity_score,
        "impact_intensity": impact_intensity,
        "confidence": confidence,
        "half_life_hours": half_life,
        "evidence_span": evidence,
        "matched_terms": matched_terms,
        "method": "rule-v1",
        "quant_version": QUANT_VERSION,
    }
