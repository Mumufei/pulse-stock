from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.route1_preonline_api import router


def test_route1_api_not_mounted_by_default():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    response = client.post(
        "/api/step4/route1/score",
        json={
            "stock_code": "000063",
            "anchor_date": "2026-09-28",
            "kit_ret_mean": 0.01,
            "kit_realized_vol": 0.02,
            "kit_p_up": 0.6,
            "S_ext_model": 0.3,
            "I_ext_model": 0.5,
            "D_ext_model": 0.2,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["p_fusion"] <= 1.0
    assert "report_md" in body
