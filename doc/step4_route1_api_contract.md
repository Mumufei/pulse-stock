# Step 4 思路一：上线前接口约定（未接入）

> 状态：仅约定/离线模块；未挂载到线上 API，未切换线上。

## 评分入口（未来，不部署）

```text
POST /api/step4/route1/score
```

输入：

```json
{
  "stock_code": "000063",
  "anchor_date": "2026-09-28",
  "kit_ret_mean": 0.01,
  "kit_realized_vol": 0.02,
  "kit_p_up": 0.6,
  "kit_q05": -0.03,
  "kit_q25": -0.01,
  "kit_q50": 0.0,
  "kit_q75": 0.01,
  "kit_q95": 0.03,
  "S_ext_model": 0.3,
  "I_ext_model": 0.5,
  "D_ext_model": 0.2,
  "model_event_EARNINGS": 0.7
}
```

输出：

```json
{
  "z_in": 0.3186,
  "z_ext": 0.1,
  "vol_gate": 1.0,
  "z_total": 0.4186,
  "p_fusion": 0.6031,
  "p_calibrated": null,
  "report_md": "..."
}
```

## 约束

- 只能使用锚点前可见信息；
- 当前字段中 `kit_q25/kit_q75` 仍待补齐；
- 当前 `p_fusion` 未做样本外校准；
- 当前线上仍是 `rule-v1`，此接口不部署。

## 离线模块

`work/deepseek/amis/backend/app/route1_preonline.py`

- `route1_score(features, text_mode, train_vol_median, ...)`
- `apply_platt(p, intercept, coef)`
- `make_report(features, score)`
