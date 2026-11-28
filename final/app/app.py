"""모기 방역 주간 경보 결정 지원 (서울시 감염병관리과 업무를 가정한 연구용 시제품).

Run from the repository root:  streamlit run final/app/app.py

The user picks a decision Monday (t+1). The app shows what is known that day (counts up to collection t),
the frozen ensemble's risk index for collection t+2 being a high week, and the alert for the following
week. It uses the model frozen by scripts/freeze_model.py and evaluated in the paper; it never refits, and
every feature of a row depends only on data up to collection t. The index shown is the ensemble probability
x 100, floored, so that an index at or above the cut-off is exactly an alert; it is not a calibrated
probability, so the app shows the validation track record of the same index range next to it. The visual
style follows the colour and type tokens of the Korean government design system (KRDS); the app carries
no government identity.
"""
import json
import math
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import features as F  # noqa: E402
import final_model as fm  # noqa: E402
import model_val as mv  # noqa: E402

MODEL = ROOT / "final" / "model"
DAY = pd.Timedelta(days=1)
WEEKDAY = "월화수목금토일"
FROZEN_ON = "2026. 11. 28."  # date the model was frozen (final/numbers_freeze.txt)

# KRDS light-mode colour tokens (KRDS-uiux/krds-uiux, resources/css/token/krds_tokens.css)
C = {"primary": "#256ef4", "primary60": "#0b50d0", "primary5": "#ecf2fe",
     "g0": "#ffffff", "g5": "#f4f5f6", "g10": "#e6e8ea", "g20": "#cdd1d5", "g50": "#6d7882",
     "g70": "#464c53", "g90": "#1e2124",
     "danger5": "#fdefec", "danger50": "#de3412", "danger60": "#bd2c0f", "danger70": "#8a240f",
     "warn5": "#fff3db", "warn10": "#ffe0a3", "warn60": "#8a5c00",
     "ok5": "#eaf6ec", "ok60": "#267337", "info5": "#e7f4fe", "info60": "#096ab3"}

SVG = {
    "bell": '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 '
            '3-9"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/></svg>',
    "check": '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
             'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/>'
             '<path d="m8 12 3 3 5-6"/></svg>',
    "warn": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 '
            '0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>',
    "info": '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/>'
            '<path d="M12 16v-4"/><path d="M12 8h.01"/></svg>',
}
OUTCOME = {  # (label, tag class)
    "hit": ("적중", "hit"), "false": ("불필요 경보", "false"), "miss": ("놓침", "miss"), "ok": ("정상", "plain")}


def d_full(d):
    d = pd.Timestamp(d)
    return f"{d.year}. {d.month}. {d.day}.({WEEKDAY[d.weekday()]})"


def d_short(d):
    d = pd.Timestamp(d)
    return f"{d.month}. {d.day}.({WEEKDAY[d.weekday()]})"


def d_md(d):
    d = pd.Timestamp(d)
    return f"{d.month}. {d.day}."


def score(p):
    """Risk index 0-100: the ensemble probability x 100, floored (index >= cut-off exactly when it alerts)."""
    return int(math.floor(p * 100 + 1e-9))


def outcome(alert, high):
    return "hit" if alert and high else "false" if alert else "miss" if high else "ok"


def change_words(x):
    v = np.expm1(x) * 100
    if abs(v) < 0.5:
        return "변화 없음"
    return f"{'▲' if v > 0 else '▼'} {abs(v):.0f}% {'증가' if v > 0 else '감소'}"


CSS = f"""
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-gov-dynamic-subset.min.css">
<style>
html, body, .stApp, .stApp * {{
  font-family: "Pretendard GOV Variable", "Pretendard GOV", "Malgun Gothic", "Apple SD Gothic Neo", sans-serif;
  word-break: keep-all !important; overflow-wrap: break-word !important;
}}
[data-testid="stIconMaterial"], .material-symbols-rounded {{ font-family: "Material Symbols Rounded" !important; }}
.stApp {{ background: {C['g5']}; color: {C['g90']}; }}
.block-container {{ max-width: 1200px; padding-top: 24px; padding-bottom: 48px; }}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], .stDeployButton {{ display: none !important; }}
[data-testid="stSidebar"] {{ background: {C['g0']}; border-right: 1px solid {C['g10']}; min-width: 330px; max-width: 330px; }}
[data-testid="stSidebarHeader"] {{ display: none; }}
[data-testid="stSidebarUserContent"] {{ padding-top: 24px; }}
[data-testid="stSidebar"] label p, [data-testid="stSidebar"] .stMarkdown p {{ font-size: 16px !important; color: {C['g90']} !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * {{ font-size: 16px !important; color: {C['g70']} !important; line-height: 1.6; }}
label[data-baseweb="radio"] > div:first-child {{ border: 2px solid {C['g50']} !important; }}
.side-title {{ font-size: 21px !important; font-weight: 700; margin: 0 0 8px !important; }}
.stApp p, .stApp li {{ font-size: 17px; line-height: 1.6; }}
[data-baseweb="select"] > div {{ border: 1px solid {C['g50']} !important; border-radius: 6px !important; min-height: 44px; }}
[data-baseweb="radio"] div:first-child {{ border-color: {C['g50']} !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 8px; border-bottom: 1px solid {C['g20']}; }}
.stTabs button[data-baseweb="tab"] {{ min-height: 48px; padding: 12px 16px; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 17px !important; font-weight: 600; color: {C['g70']}; }}
.stTabs [aria-selected="true"] p {{ color: {C['primary60']} !important; font-weight: 700 !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {C['primary']}; height: 3px; }}
.card, [class*="st-key-card"] {{ background: {C['g0']} !important; border: 1px solid {C['g10']} !important;
  border-radius: 10px !important; padding: 24px !important; margin: 0 0 16px; }}
.svc-header {{ background: {C['g0']}; border: 1px solid {C['g10']}; border-radius: 10px; padding: 24px; margin-bottom: 8px; }}
.svc-org {{ font-size: 15px !important; color: {C['g70']}; margin: 0 0 6px !important; }}
.svc-row {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }}
.svc-title {{ font-size: 28px !important; font-weight: 700; line-height: 1.4 !important; margin: 0 !important; }}
.svc-note {{ font-size: 15px !important; color: {C['g70']}; margin: 8px 0 0 !important; }}
.tag {{ display: inline-flex; align-items: center; gap: 4px; font-size: 15px !important; font-weight: 700; border-radius: 4px;
  padding: 2px 8px; border: 1px solid; line-height: 1.5; white-space: nowrap; vertical-align: middle; }}
.tag.neutral {{ color: {C['g70']}; background: {C['g5']}; border-color: {C['g20']}; }}
.tag.alert {{ color: {C['danger70']}; background: {C['danger5']}; border-color: {C['danger50']}; }}
.tag.hit {{ color: {C['ok60']}; background: {C['ok5']}; border-color: {C['ok60']}; }}
.tag.false {{ color: {C['warn60']}; background: {C['warn5']}; border-color: {C['warn60']}; }}
.tag.miss {{ color: {C['danger70']}; background: {C['danger5']}; border-color: {C['danger50']}; }}
.tag.plain {{ color: {C['g70']}; background: {C['g0']}; border-color: {C['g20']}; }}
.tag.high {{ color: {C['danger70']}; background: {C['danger5']}; border-color: {C['danger50']}; }}
.tag.cur {{ color: {C['primary60']}; background: {C['primary5']}; border-color: {C['primary']}; }}
.muted {{ color: {C['g70']}; }}
.card-title {{ font-size: 21px !important; font-weight: 700; margin: 0 0 8px !important; line-height: 1.5 !important; }}
.card-desc {{ font-size: 16px !important; color: {C['g70']}; margin: 0 0 16px !important; }}
.decision {{ border-left: 6px solid; border-radius: 10px; padding: 24px 28px; margin: 8px 0 16px;
  display: grid; grid-template-columns: 1.35fr 1fr; gap: 32px; }}
.decision.alert {{ border-left-color: {C['danger50']}; background: {C['danger5']}; }}
.decision.calm {{ border: 1px solid {C['g20']}; border-left: 6px solid {C['ok60']}; background: {C['g0']}; }}
.d-eyebrow {{ font-size: 16px !important; font-weight: 700; margin: 0 0 6px !important; color: {C['g70']}; }}
.d-head {{ display: flex; align-items: flex-start; gap: 10px; font-size: 28px !important; font-weight: 700;
  line-height: 1.4 !important; margin: 0 0 14px !important; }}
.d-head svg {{ flex: 0 0 28px; margin-top: 5px; }}
.decision.alert .d-head {{ color: {C['danger60']}; }}
.decision.calm .d-head {{ color: {C['g90']}; }}
.decision.calm .d-head svg {{ color: {C['ok60']}; }}
.d-lines p {{ display: grid; grid-template-columns: 120px 1fr; gap: 8px; margin: 0 0 8px !important; font-size: 17px !important; color: {C['g90']}; }}
.d-lines b {{ color: {C['g70']}; font-weight: 700; }}
.strip {{ display: flex; gap: 8px; align-items: flex-start; border-radius: 6px; padding: 10px 12px; margin-top: 12px;
  font-size: 16px !important; line-height: 1.6; }}
.strip svg {{ flex: 0 0 20px; margin-top: 3px; }}
.strip.warn {{ background: {C['warn5']}; color: {C['warn60']}; border: 1px solid {C['warn10']}; }}
.strip.note {{ background: {C['g0']}; color: {C['g90']}; border: 1px solid {C['g20']}; }}
.strip.warn span, .strip.note span {{ color: {C['g90']}; }}
.strip.warn b {{ color: {C['warn60']}; }}
.p-label {{ font-size: 16px !important; font-weight: 700; color: {C['g70']}; margin: 0 !important; }}
.p-value {{ font-size: 32px !important; font-weight: 700; line-height: 1.3 !important; margin: 0 0 8px !important; color: {C['g90']}; }}
.p-value small {{ font-size: 17px; color: {C['g70']}; }}
.p-stat {{ font-size: 20px !important; font-weight: 700; line-height: 1.45 !important; margin: 0 !important; color: {C['g90']}; }}
.p-sub {{ font-size: 15px !important; color: {C['g70']}; margin: 2px 0 0 !important; }}
.bar {{ position: relative; height: 12px; background: {C['g10']}; border-radius: 6px; margin: 18px 0 30px; }}
.bar .band {{ position: absolute; top: 0; height: 12px; border-left: 1px dashed {C['warn60']}; border-right: 1px dashed {C['warn60']};
  background: repeating-linear-gradient(45deg, rgba(138,92,0,.4) 0 3px, {C['warn5']} 3px 7px); }}
.bar .fill {{ position: absolute; top: 2px; left: 0; height: 8px; border-radius: 4px; }}
.bar .cut {{ position: absolute; top: -5px; width: 3px; height: 22px; background: {C['g90']}; transform: translateX(-50%); }}
.bar .lab {{ position: absolute; top: 18px; transform: translateX(-50%); font-size: 14px; font-weight: 700; white-space: nowrap; }}
.kv {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 24px; }}
.kv .k {{ font-size: 16px !important; color: {C['g70']}; margin: 0 0 4px !important; }}
.kv .v {{ font-size: 26px !important; font-weight: 700; margin: 0 !important; line-height: 1.35 !important; }}
.kv .n {{ font-size: 15px !important; color: {C['g70']}; margin: 4px 0 0 !important; }}
.rule-row {{ margin-top: 20px; padding-top: 16px; border-top: 1px solid {C['g10']}; display: flex; gap: 8px;
  align-items: center; flex-wrap: wrap; font-size: 17px; line-height: 1.5; }}
.limline {{ margin: 0 0 16px 4px !important; }}
.limline li {{ font-size: 16px !important; color: {C['g70']}; margin-bottom: 2px; }}
.divider {{ display: flex; align-items: center; gap: 12px; color: {C['g70']}; font-size: 15px; font-weight: 700; margin: 24px 0 12px; }}
.divider::before, .divider::after {{ content: ""; flex: 1; border-top: 1px dashed {C['g20']}; }}
.review {{ background: {C['g5']}; border: 1px dashed {C['g50']}; border-radius: 10px; padding: 20px 24px; margin: 0 0 16px; }}
.review .tags {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }}
.summary {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin: 0 0 16px; font-size: 16px; }}
table.t {{ width: 100%; border-collapse: collapse; font-size: 16px; }}
table.t th {{ text-align: left; font-weight: 700; color: {C['g70']}; background: {C['g5']}; border-top: 2px solid {C['g90']};
  border-bottom: 1px solid {C['g20']}; padding: 10px 12px; font-size: 15px; white-space: nowrap; }}
table.t td {{ border-bottom: 1px solid {C['g10']}; padding: 10px 12px; vertical-align: middle; }}
table.t td.num, table.t th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
table.t tr.cur td {{ background: {C['g5']}; }}
table.t tr.cur td:first-child {{ box-shadow: inset 4px 0 0 {C['primary']}; }}
table.perf td:first-child {{ width: 170px; }}
table.perf td:nth-child(2) {{ width: 250px; }}
.callout {{ display: flex; gap: 12px; background: {C['info5']}; border: 1px solid {C['info60']}; border-radius: 10px;
  padding: 16px 20px; margin: 0 0 16px; }}
.callout svg {{ flex: 0 0 22px; color: {C['info60']}; margin-top: 3px; }}
.callout p {{ margin: 0 !important; color: {C['g90']}; }}
ul.lim {{ margin: 0; padding-left: 22px; }}
ul.lim li {{ margin-bottom: 8px; }}
[data-testid="stExpander"] details {{ background: {C['g0']}; border: 1px solid {C['g10']} !important; border-radius: 10px !important; }}
[data-testid="stExpander"] summary p {{ font-size: 17px !important; font-weight: 700; }}
.footer {{ font-size: 15px !important; color: {C['g70']}; border-top: 1px solid {C['g20']}; margin-top: 32px; padding-top: 16px; line-height: 1.7; }}
@media (max-width: 900px) {{ .decision {{ grid-template-columns: 1fr; }} .kv {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
"""


@st.cache_resource
def load_model():
    cfg = json.loads((MODEL / "frozen.json").read_text(encoding="utf-8"))
    return cfg, joblib.load(MODEL / "frozen.joblib")


@st.cache_data
def load_rows():
    """Every collection from 2011 with its features (also the latest ones, whose outcome is not known yet)."""
    m = F.count_features(F.load_counts(include_test=True))
    m = F.weather_features(m, F.load_daily())
    m = m[m.year >= 2011].copy()
    m["high"] = m.high.astype(int)
    m = mv.fill_first(m)
    cfg, models = load_model()
    pr = fm.predict(models, m)
    m["p_ens"] = pr["p_ens"]
    m["decision_day"] = m.date + pd.Timedelta(days=7)
    return m.reset_index(drop=True)


def header(rows, day):
    st.markdown(CSS, unsafe_allow_html=True)
    last = rows.decision_day.max()
    note = ("" if pd.Timestamp(day) >= last else
            '<p class="svc-note">선택한 결정일 시점에 알 수 있던 정보로 재현한 화면입니다.</p>')
    st.markdown(
        '<div class="svc-header">'
        f'<p class="svc-org">서울 열린데이터광장 공개 데이터 기반 · 채집 자료 {d_full(rows.date.max())}까지 · '
        '모델: 2011~2025년 자료로 학습·조정, 2026년 자료는 최종 평가에 1회만 사용</p>'
        '<div class="svc-row"><p class="svc-title">모기 방역 주간 경보 결정 지원</p>'
        f'<span class="tag neutral">연구용 시제품 (공식 시스템 아님)</span></div>{note}</div>', unsafe_allow_html=True)


def sidebar(rows, cfg):
    q = st.query_params
    with st.sidebar:
        st.markdown('<p class="side-title">조회 조건</p>', unsafe_allow_html=True)
        seasons = sorted(rows.year.unique(), reverse=True)
        season = st.selectbox("연도", seasons, format_func=lambda y: f"{y}년",
                              index=seasons.index(int(q["season"])) if q.get("season", "").isdigit()
                              and int(q["season"]) in seasons else 0)
        s = rows[rows.year == season]
        days = list(s.decision_day.dt.date)
        want = pd.to_datetime(q.get("day"), errors="coerce")
        di = days.index(want.date()) if pd.notna(want) and want.date() in days else len(days) - 1
        day = st.selectbox("결정일", days, index=di, format_func=d_full)
        st.caption("매주 월요일, 직전 월요일 채집 결과가 집계된 뒤 결정합니다.")
        base = f"기본(권장): {score(cfg['ens_cut'])}점 이상이면 경보"
        rule = st.radio("경보 기준", [base, "직접 설정(시험용): 놓침과 불필요 경보의 비용 비율로 기준 조정"],
                        help="기본 기준은 2023~2025년 검증과 2026년 최종 평가를 거친 기준입니다.")
        if rule == base:
            cut = cfg["ens_cut"]
        else:
            r_opts = [float(k) for k in cfg["ens_cost_cuts"]]
            r = st.select_slider("놓침 1주의 피해 = 불필요 경보 몇 주의 비용", options=r_opts, value=1.0,
                                 format_func=lambda x: f"{x:g}주")
            cut = cfg["ens_cost_cuts"][str(int(r)) if float(r).is_integer() else str(r)]
            st.caption(f"이 비율의 경보 기준은 {score(cut)}점입니다. 2023~2025년 자료로만 정했고 따로 검증하지 않았습니다.")
        review = st.toggle("사후 검토: 실제 결과 표시", value=q.get("review") == "1")
    return s, day, cut, review


def track_record(p, cfg):
    rel = next(b for b in cfg["inner_reliability"] if b["lo"] <= p <= b["hi"])
    k = int(round((rel["share_high"] or 0) * rel["n"]))
    rng = f"{rel['lo'] * 100:.0f}~{rel['hi'] * 100:.0f}점"
    if k:
        stat = f"과거 같은 점수대({rng}) {rel['n']}주 중 {k}주({k / rel['n']:.0%}) 고밀도"
    else:
        stat = f"과거 같은 점수대({rng}) {rel['n']}주 중 0주(0%) 고밀도"
    return stat, "2023~2025년 검증 자료 기준"


def decision_tab(s, row, day, cut, review, cfg):
    p = float(row.p_ens)
    sc, cs = score(p), score(cut)
    alert = p >= cut
    t, t2 = row.date, row.date + pd.Timedelta(days=14)
    y = t.year
    period = f"{d_short(t2)}~{d_short(t2 + 6 * DAY)}"
    border = abs(p - cut) < 0.10
    stat, sub = track_record(p, cfg)
    head = (f'{SVG["bell"]}<span>{period}<br>추가 방역 경보 발령 권고</span>' if alert else
            f'{SVG["check"]}<span>{period}<br>추가 방역 경보 불필요 (정기 방역 유지 권고)</span>')
    action = (f"{d_short(day)} 중 25개 자치구 보건소에 {d_md(t2)}~{d_md(t2 + 6 * DAY)} 방역 횟수 추가 요청" if alert
              else "자치구별 정기 방역 일정 유지")
    strips = ""
    if border:
        near = (f"와 직전 채집 수 {int(row.total):,}마리(기준 {row.thr:,.0f}마리)가 모두 기준에 가깝습니다"
                if abs(np.log(row.total / row.thr)) < 0.3 else "가 경보 기준에 가깝습니다")
        strips += (f'<div class="strip warn">{SVG["warn"]}<span><b>확신 낮음(경계 구간):</b> 위험 지수 {sc}(기준 {cs}){near}. '
                   f'자치구 현장 상황을 함께 확인하시기 바랍니다.</span></div>')
    if alert and row.high:
        strips += (f'<div class="strip note">{SVG["warn"]}<span>※ 직전 주가 이미 고밀도입니다. 고밀도 구간이 끝나는 주는 미리 '
                   '예측하지 못한 사례가 많습니다(2023~2026년 7회 중 0회). 따라서 이번 경보는 불필요 경보일 수 있습니다.'
                   '</span></div>')
    if t2.month >= 10:
        strips += (f'<div class="strip warn">{SVG["warn"]}<span><b>미검증 기간:</b> 10~11월은 2026년 최종 평가에 포함되지 '
                   '않았습니다. 권고는 참고용으로만 활용하시기 바랍니다.</span></div>')
    fill = C["danger50"] if alert else C["g50"]
    lo, hi = max(cut - 0.10, 0) * 100, min(cut + 0.10, 1) * 100
    st.markdown(
        f'<div class="decision {"alert" if alert else "calm"}"><div>'
        f'<p class="d-eyebrow">결정일 {d_full(day)}</p><p class="d-head">{head}</p><div class="d-lines">'
        f'<p><b>예측 대상</b><span>{d_short(t2)} 유문등 채집 수(서울시 25개 자치구 합계). 그 주 모기 밀도의 지표입니다.</span></p>'
        f'<p><b>조치</b><span>{action}</span></p></div>{strips}</div>'
        f'<div><p class="p-label" title="모델이 계산한 값을 0~100으로 나타낸 지수입니다. 확률이 아니므로 아래 과거 실적을 함께 '
        f'보십시오.">위험 지수 (0~100, 확률 아님)</p>'
        f'<p class="p-value">{sc}<small> / 기준 {cs} {"이상 → 경보" if alert else "미만 → 경보 없음"}</small></p>'
        f'<p class="p-stat">{stat}</p><p class="p-sub">{sub}</p>'
        f'<div class="bar"><div class="band" style="left:{lo:.1f}%;width:{hi - lo:.1f}%"></div>'
        f'<div class="fill" style="width:{p * 100:.1f}%;background:{fill}"></div>'
        f'<div class="cut" style="left:{cut * 100:.1f}%"></div>'
        f'<div class="lab" style="left:{min(max(p * 100, 3), 97):.1f}%;color:{C["danger70"] if alert else C["g70"]}">{sc}</div>'
        f'<div class="lab" style="left:{cut * 100:.1f}%;top:-24px;color:{C["g90"]}">기준 {cs}</div></div>'
        f'<p class="p-sub">빗금: 확신 낮음 구간({lo:.0f}~{hi:.0f})</p></div></div>', unsafe_allow_html=True)

    persist = "경보" if row.high else "경보 없음"
    sign = "≥" if row.high else "<"
    st.markdown(
        f'<div class="card"><p class="card-title">결정 근거: {d_short(day)} 현재 알려진 정보</p>'
        f'<p class="card-desc">{d_short(t)} 채집 결과까지 반영했습니다. {d_short(t + 7 * DAY)} 채집 결과는 아직 집계되지 '
        f'않았습니다. ※ 채집 결과가 1주 뒤 집계된다고 가정했으며, 실제로는 종 분류에 7~11일이 걸릴 수 있습니다(질병관리청).</p>'
        f'<div class="kv">'
        f'<div><p class="k">직전 채집 수 ({d_short(t)})</p><p class="v">{int(row.total):,}마리</p>'
        f'<p class="n">25개 자치구 유문등 합계</p></div>'
        f'<div><p class="k">고밀도 기준값</p><p class="v">{row.thr:,.0f}마리</p>'
        f'<p class="n">최근 3년({y - 3}~{y - 1}년) 주간 채집 수 상위 25% 경계. 이 값 이상이면 고밀도 주입니다.</p></div>'
        f'<div><p class="k">전주 대비</p><p class="v">{"첫 채집" if row.gap_prev == row.gap else change_words(row.delta)}</p>'
        f'<p class="n">{d_short(t - 7 * DAY)} 채집과 비교</p></div>'
        f'<div><p class="k">최근 3년 대비 (올해 누적)</p><p class="v">{change_words(row.level)}</p>'
        f'<p class="n">올해 지금까지의 채집 수를 최근 3년 같은 주 평균과 비교</p></div></div>'
        f'<div class="rule-row"><span>참고: 단순 비교 기준(직전 채집 수가 기준값 이상이면 경보)</span>'
        f'<span class="tag {"alert" if row.high else "plain"}">{persist}</span>'
        f'<span class="muted">{int(row.total):,}마리 {sign} {row.thr:,.0f}마리</span></div></div>'
        '<ul class="lim limline"><li>모델이 단순 비교 기준보다 낫다는 통계적 근거는 아직 없습니다.</li>'
        '<li>경보는 서울시 전체 단위입니다(자치구별 채집 수 미공개).</li>'
        '<li>10~11월 예측은 검증되지 않았습니다. 자세한 내용은 ‘신뢰도와 한계’ 탭을 참고하시기 바랍니다.</li></ul>', unsafe_allow_html=True)

    if alert:
        with st.expander("자치구 요청 문구 (복사용)"):
            st.code(f"{d_md(t2)}(월)~{d_md(t2 + 6 * DAY)}(일) 모기 고밀도 예상(위험 지수 {sc}, 기준 {cs}"
                    f"{', 확신 낮음' if border else ''})에 따라 해당 기간 방역 횟수 추가를 요청합니다.", language=None)

    if review:
        st.markdown('<div class="divider">결정 이후 확인된 결과</div>', unsafe_allow_html=True)
        nxt = s[s.date == t2]
        if len(nxt):
            n2 = int(nxt.total.iloc[0])
            hi_ = bool(n2 >= row.thr)
            om, op = OUTCOME[outcome(alert, hi_)], OUTCOME[outcome(bool(row.high), hi_)]
            st.markdown(
                f'<div class="review"><span class="tag neutral">사후 검토</span>'
                f'<p style="margin:10px 0 0 !important">{d_short(t2)} 실제 채집 수는 {n2:,}마리로 '
                f'{"고밀도 주였습니다" if hi_ else "고밀도 기준값 미만이었습니다"}.</p><div class="tags">'
                f'<span class="tag {om[1]}">모델({"경보 권고" if alert else "경보 없음"}): {om[0]}</span>'
                f'<span class="tag {op[1]}">단순 비교 기준({persist}): {op[0]}</span></div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="review"><span class="tag neutral">사후 검토</span>'
                        '<p style="margin:10px 0 0 !important">대상 주의 채집 결과가 아직 공개되지 않았습니다.</p></div>',
                        unsafe_allow_html=True)


def season_tab(s, row, day, review, cfg):
    t, t2 = row.date, row.date + pd.Timedelta(days=14)
    cut = cfg["ens_cut"]
    end = t2 if review else t
    hist = s[s.date <= t].copy()
    hist["tgt"] = hist.date + pd.Timedelta(days=14)
    hist["alert"] = hist.p_ens >= cut
    hist = hist.merge(s[["date", "total"]].rename(columns={"date": "tgt", "total": "tgt_total"}), on="tgt", how="left")
    known = s[s.date <= t][["date", "total"]].assign(구분="채집 수 (결정일까지 알려진 값)")
    pts = [known]
    if review:
        pts.append(s[(s.date > t) & (s.date <= t2)][["date", "total"]].assign(구분="실제 결과 (사후 검토)"))
    data = pd.concat(pts)
    data["날짜"] = data.date.map(d_full)
    lo_d, hi_d = s.date.min() - 4 * DAY, end + 5 * DAY
    ticks = [d.strftime("%Y-%m-%d") for d in s.date[(s.date >= lo_d) & (s.date <= hi_d)].iloc[::2]]
    bands = hist[hist.alert & (hist.tgt <= hi_d)][["tgt"]].assign(a=lambda d: d.tgt - 3 * DAY, b=lambda d: d.tgt + 3 * DAY)
    with st.container(border=True, key="card_chart"):
        st.markdown(f'<p class="card-title">{t.year}년 주간 채집 추이</p>'
                    '<p class="card-desc">실선은 결정일까지 알려진 채집 수입니다. 붉은 세로 띠는 모델이 경보를 권고한 대상 주입니다.'
                    + (' 사후 검토에서는 결정일 이후의 실제 결과(◇)도 함께 표시합니다.' if review else '') + '</p>',
                    unsafe_allow_html=True)
        domain = ["채집 수 (결정일까지 알려진 값)", "실제 결과 (사후 검토)"]
        x = alt.X("date:T", title=None, scale=alt.Scale(domain=[lo_d.isoformat(), hi_d.isoformat()]),
                  axis=alt.Axis(values=ticks, labelExpr="(month(datum.value) + 1) + '. ' + date(datum.value) + '.'"))
        y = alt.Y("total:Q", title="채집 수 (마리)", axis=alt.Axis(titleAngle=0, titleAlign="left", titleY=-14, titleX=0))
        tip = [alt.Tooltip("날짜:N", title="채집일"), alt.Tooltip("total:Q", title="채집 수", format=",")]
        band = alt.Chart(bands.assign(a=bands.a.astype(str), b=bands.b.astype(str))).mark_rect(
            color="#f6d0c8", opacity=1).encode(x="a:T", x2="b:T")
        line = alt.Chart(known).mark_line(color=C["primary60"], strokeWidth=2.5).encode(x=x, y=y)
        point = alt.Chart(data).mark_point(filled=False, strokeWidth=2, size=90).encode(
            x=x, y=y, color=alt.Color("구분:N", scale=alt.Scale(domain=domain, range=[C["primary60"], C["g70"]]),
                                      legend=alt.Legend(orient="bottom", title=None, labelFontSize=15, symbolSize=130,
                                                        labelLimit=0, columnPadding=20)),
            shape=alt.Shape("구분:N", scale=alt.Scale(domain=domain, range=["circle", "diamond"]), legend=None), tooltip=tip)
        thr = alt.Chart(pd.DataFrame({"y": [row.thr], "txt": [f"고밀도 기준값 {row.thr:,.0f}마리"]}))
        thr_rule = thr.mark_rule(color=C["g90"], strokeDash=[6, 4], strokeWidth=1.5).encode(y="y:Q")
        thr_txt = thr.mark_text(align="left", dx=6, dy=-10, color=C["g90"], fontSize=15, fontWeight="bold").encode(
            y="y:Q", x=alt.value(0), text="txt:N")
        dec = alt.Chart(pd.DataFrame({"x": [pd.Timestamp(day).isoformat()], "txt": [f"결정일 {d_short(day)}"]}))
        dec_rule = dec.mark_rule(color=C["g70"], strokeWidth=1.5).encode(x="x:T")
        dec_txt = dec.mark_text(align="right", dx=-6, y=10, color=C["g70"], fontSize=15, fontWeight="bold").encode(
            x="x:T", text="txt:N")
        chart = alt.layer(band, line, point, thr_rule, thr_txt, dec_rule, dec_txt).properties(height=340).configure(
            font="Pretendard GOV Variable").configure_view(strokeWidth=0).configure_axis(
            gridColor=C["g10"], domainColor=C["g50"], tickColor=C["g50"], labelColor=C["g70"], titleColor=C["g70"],
            labelFontSize=15, titleFontSize=15).configure_legend(labelColor=C["g70"])
        st.altair_chart(chart, width="stretch")
        al_t = hist[hist.alert].tgt
        st.markdown('<p class="card-desc" style="margin:0 !important">요약: '
                    + (f'{d_md(al_t.min())}~{d_md(al_t.max())} 대상 주에 경보 {len(al_t)}회 권고' if len(al_t) else '경보 권고 없음')
                    + f' · 결정일까지 채집 {len(known)}회, 최대 {int(known.total.max()):,}마리</p>', unsafe_allow_html=True)

    rows_html = []
    cnt = {"hit": 0, "false": 0, "miss": 0, "ok": 0}
    for _, h in hist.sort_values("date", ascending=False).iterrows():
        extra_cells = ""
        if review:
            if pd.isna(h.tgt_total):
                extra_cells = '<td class="muted">미공개</td><td></td>'
            else:
                hi_ = bool(h.tgt_total >= h.thr)
                o = outcome(bool(h.alert), hi_)
                cnt[o] += 1
                res = (f'<span class="tag high">고밀도 {int(h.tgt_total):,}마리</span>' if hi_ else
                       f'<span class="muted">{int(h.tgt_total):,}마리</span>')
                lab, cls = OUTCOME[o]
                extra_cells = f'<td>{res}</td><td>' + (f'<span class="tag {cls}">{lab}</span>' if o != "ok" else
                                                       '<span class="muted">정상</span>') + '</td>'
        cur = h.date == t
        rows_html.append(
            f'<tr{" class=cur" if cur else ""}><td>{d_short(h.decision_day)}'
            f'{" <span class=\"tag cur\">현재</span>" if cur else ""}</td><td>{d_short(h.tgt)}</td>'
            f'<td class="num">{int(h.total):,}</td><td class="num">{score(h.p_ens)}</td>'
            f'<td>{"<span class=\"tag alert\">경보</span>" if h.alert else "<span class=\"muted\">없음</span>"}</td>'
            f'<td>{"<span class=\"tag alert\">경보</span>" if h.high else "<span class=\"muted\">없음</span>"}</td>'
            f'{extra_cells}</tr>')
    extra = "<th>실제 결과</th><th>결과 구분</th>" if review else ""
    n_alert = int(hist.alert.sum())
    summary = f'<span><b>{t.year}년 경보 {n_alert}회</b> ({d_md(day)} 기준)</span>'
    if review:
        summary += (f'<span class="tag hit">적중 {cnt["hit"]}회</span><span class="tag false">불필요 경보 {cnt["false"]}회</span>'
                    f'<span class="tag miss">놓침 {cnt["miss"]}회</span>')
    with st.container(border=True, key="card_hist"):
        st.markdown(
            f'<p class="card-title">{t.year}년 결정 이력 (기본 기준, 경보 기준 {score(cut)}점)</p>'
            '<p class="card-desc">각 결정일에 그날 알려진 정보로만 계산한 결과입니다. ‘현재’ 표시가 있는 행이 선택한 결정일입니다.</p>'
            f'<div class="summary">{summary}</div>'
            '<table class="t"><thead><tr><th>결정일</th><th>예측 대상 주</th>'
            '<th class="num">직전 채집 수(마리)</th><th class="num">위험 지수</th><th>모델 권고</th>'
            f'<th>단순 비교 기준</th>{extra}</tr></thead><tbody>{"".join(rows_html)}</tbody></table>',
            unsafe_allow_html=True)


def limits_tab(cfg):
    st.markdown(
        f'<div class="callout">{SVG["info"]}<p>두 기간 모두 종합 점수 차이의 95% 신뢰구간에 0이 포함되어, 모델이 단순 비교 기준보다 '
        '낫다고 단정할 수 없습니다. 모델은 경보를 더 자주 내어 고밀도 주를 더 많이 잡는 대신, 불필요한 경보가 늘어납니다.</p></div>',
        unsafe_allow_html=True)
    with st.container(border=True, key="card_perf"):
        st.markdown(
            '<p class="card-title">성과 요약: 모델과 단순 비교 기준</p>'
            '<p class="card-desc">종합 점수(F1)는 고밀도 주 포착과 경보 적중을 함께 본 점수로, 1이 최고입니다. 괄호 안은 '
            '95% 신뢰구간이며, 구간이 넓을수록 불확실합니다.</p>'
            '<table class="t perf"><thead><tr><th>기간</th><th>항목</th><th class="num">모델</th><th class="num">단순 비교 기준</th>'
            '<th class="num">차이 (모델 − 단순 비교)</th></tr></thead><tbody>'
            '<tr><td rowspan="4">2023~2025년 검증<br><span class="muted">89주</span></td>'
            '<td>고밀도 주 포착<br><span class="muted">실제 고밀도 주 중 경보한 주</span></td>'
            '<td class="num">90% (36/40주)</td><td class="num">75% (30/40주)</td><td class="num">+15%p (+6주)</td></tr>'
            '<tr><td>경보 적중<br><span class="muted">경보한 주 중 실제 고밀도 주</span></td>'
            '<td class="num">80% (36/45주)</td><td class="num">86% (30/35주)</td><td class="num">−6%p</td></tr>'
            '<tr><td>연평균 경보 횟수</td><td class="num">15회</td><td class="num">12회</td><td class="num">+3회</td></tr>'
            '<tr><td><b>종합 점수 (F1)</b></td><td class="num"><b>0.85</b> (0.72~0.92)</td>'
            '<td class="num"><b>0.80</b> (0.64~0.88)</td><td class="num"><b>+0.05</b> (−0.02~+0.14)</td></tr>'
            '<tr><td rowspan="4">2026년 최종 평가<br><span class="muted">25주 · 모델 확정 후 1회 평가</span></td>'
            '<td>고밀도 주 포착</td><td class="num">88% (7/8주)</td><td class="num">50% (4/8주)</td>'
            '<td class="num">+38%p (+3주)</td></tr>'
            '<tr><td>경보 적중</td><td class="num">58% (7/12주)</td><td class="num">67% (4/6주)</td><td class="num">−8%p</td></tr>'
            '<tr><td>경보 횟수</td><td class="num">12회</td><td class="num">6회</td><td class="num">+6회</td></tr>'
            '<tr><td><b>종합 점수 (F1)</b></td><td class="num"><b>0.70</b> (0.22~0.88)</td>'
            '<td class="num"><b>0.57</b> (0.00~0.74)</td><td class="num"><b>+0.13</b> (−0.03~+0.42)</td></tr>'
            '</tbody></table>', unsafe_allow_html=True)
    with st.container(border=True, key="card_lim"):
        st.markdown(
            '<p class="card-title">알려진 한계</p><ul class="lim">'
            '<li>모델은 고밀도 구간이 시작되는 주를 단순 비교 기준보다 먼저 잡았지만, 구간이 끝나는 주는 한 번도 미리 예측하지 '
            '못했습니다(2023~2026년 고밀도 구간 종료 7회 중 0회). 따라서 구간이 끝난 뒤에도 1~2주 경보가 이어질 수 있습니다.</li>'
            '<li>놓침 1주의 피해가 불필요 경보 1주의 비용보다 크다고 볼 때 이 모델을 쓸 이득이 있습니다. 두 비용이 비슷하다면 '
            '단순 비교 기준과 성과가 거의 같습니다.</li>'
            '<li>위험 지수는 확률이 아닙니다(29점은 ‘29% 확률’이라는 뜻이 아닙니다). 판단할 때는 결정 화면의 ‘과거 같은 점수대 '
            '실적’을 함께 보시기 바랍니다.</li>'
            '<li>2026년 최종 평가 자료는 9월에 끝나므로 10~11월 예측은 검증되지 않았습니다.</li>'
            '<li>채집 결과가 1주 뒤에 집계된다고 가정합니다. 집계가 늦어지면 결정에 쓰는 정보도 늦어집니다.</li>'
            '<li>자치구별 채집 수가 공개되지 않아 경보는 서울시 전체 단위입니다.</li></ul>', unsafe_allow_html=True)
    with st.expander("모델 정보 (기술 상세)"):
        st.markdown(
            f'<p>로지스틱 회귀, 릿지 회귀, 부스팅 트리 세 모델이 낸 확률의 평균을 0~100으로 나타냅니다. 날짜가 정확히 '
            f'확인되는 시즌({", ".join(str(y) for y in cfg["train_seasons"])}년)의 {cfg["n_train"]}주로 학습했고, 경보 기준'
            f'({score(cfg["ens_cut"])}점)은 2023~2025년 자료로 정했습니다. 화면은 {FROZEN_ON}에 확정한 모델을 그대로 불러와 '
            f'쓰며 다시 학습하지 않습니다.</p>', unsafe_allow_html=True)


def footer():
    st.markdown(
        '<div class="footer">데이터 출처: 서울 열린데이터광장 — 서울시 감염병매개 모기 개체수 및 종별 분류 결과(OA-22301), '
        '서울시 강우량 정보(OA-1168), 스마트서울 도시데이터 센서(S-DoT) 환경정보(OA-15969), 서울시 모기예보제 정보(OA-13285)<br>'
        '대학 수업 프로젝트의 연구용 시제품이며 서울특별시의 공식 시스템이 아닙니다.</div>', unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="모기 방역 주간 경보 결정 지원", layout="wide", initial_sidebar_state="expanded")
    cfg, _ = load_model()
    rows = load_rows()
    s, day, cut, review = sidebar(rows, cfg)
    header(rows, day)
    row = s[s.decision_day.dt.date == day].iloc[0]
    t1, t2, t3 = st.tabs(["주간 결정", "연간 추이·이력", "신뢰도와 한계"])
    with t1:
        decision_tab(s, row, day, cut, review, cfg)
    with t2:
        season_tab(s, row, day, review, cfg)
    with t3:
        limits_tab(cfg)
    footer()


if __name__ == "__main__":
    main()
