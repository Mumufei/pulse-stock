"""Pre-online Step 4 route-1 router. Not mounted in the live app."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.route1_preonline import make_report, route1_score

router = APIRouter(prefix="/api/step4", tags=["step4-preonline"])


class Route1Request(BaseModel):
    stock_code: str
    anchor_date: str
    kit_ret_mean: float
    kit_realized_vol: float
    kit_p_up: float = Field(ge=0, le=1)
    S_ext_model: float = 0
    I_ext_model: float = 0
    D_ext_model: float = 0
    kit_q05: Optional[float] = None
    kit_q25: Optional[float] = None
    kit_q50: Optional[float] = None
    kit_q75: Optional[float] = None
    kit_q95: Optional[float] = None
    model_event_EARNINGS: Optional[float] = None
    model_event_ORDER_CONTRACT: Optional[float] = None
    model_event_CAPEX_CAPACITY: Optional[float] = None
    model_event_FINANCING: Optional[float] = None
    model_event_SHAREHOLDER: Optional[float] = None
    model_event_DIVIDEND_BUYBACK: Optional[float] = None
    model_event_REGULATION_RISK: Optional[float] = None
    model_event_POLICY_INDUSTRY: Optional[float] = None
    model_event_RESEARCH_RATING: Optional[float] = None
    model_event_OTHER: Optional[float] = None
    train_vol_median: float = 0.005


@router.post("/route1/score")
def route1_api(request: Route1Request) -> dict:
    features = request.model_dump()
    score = route1_score(features, train_vol_median=request.train_vol_median)
    result = dict(score)
    result["report_md"] = make_report(features, score)
    return result
