"""모기 방역 주간 경보 결정 지원 (서울시 감염병관리과 업무를 가정한 연구용 시제품).

Run from the repository root:  streamlit run final/app/app.py

The user picks a decision Monday (t+1). The app shows what is known that day (counts up to collection t),
the frozen ensemble's risk index for collection t+2 being a high week, and the alert for the following
week. It uses the model frozen by scripts/freeze_model.py and evaluated in the paper; it never refits, and
every feature of a row depends only on data up to collection t. The index shown is the ensemble probability
x 100, floored, so that an index at or above the cut-off is exactly an alert; it is not a calibrated
probability, so the app shows the validation track record of the same index range next to it. Colours,
gradients and box shapes follow the look of the Seoul city portal, without any government identity (no
emblem, logo, slogan or official-site banner).
"""
import base64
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
REPO = "https://github.com/hiksh/seoul-mosquito-alert"
DATA_URL = "https://data.seoul.go.kr/dataList/OA-22301/F/1/datasetView.do"  # the light-trap counts the app forecasts
LOGO = "data:image/png;base64," + base64.b64encode((Path(__file__).parent / "mosquito.png").read_bytes()).decode()

# Colours sampled from the Seoul city portal (www.seoul.go.kr): accent red-orange, the orange tab gradient,
# the mint search band, cream and lavender section bands, teal keyword links, the dark related-sites bar.
C = {"primary": "#058e90", "primary60": "#04787a", "primary70": "#035f61", "primary5": "#e6f5f5", "primary10": "#c9ebeb",
     "accent": "#ff5034", "orange": "#ff970d", "orange_soft": "#ffe9c4",
     "tab_grad": "linear-gradient(135deg, #ffcf49 0%, #ffad3b 35%, #ff6b20 100%)",
     "line_grad": "linear-gradient(#fff, #fff) padding-box, linear-gradient(90deg, #ffcc60 0%, #ffa17b 100%) border-box",
     "mint_grad": "linear-gradient(90deg, #dcf0f2 0%, #ecf3f5 25%, #ecf3f5 30%, #d9eff2 100%)",
     "cream": "#fff5e3", "cream2": "#f9eadd", "lav": "#f3f1fd", "dark": "#363743",
     "g0": "#ffffff", "g5": "#fafafa", "g10": "#eeeeee", "g15": "#e1e3e8", "g20": "#dddddd", "g50": "#767676",
     "g70": "#555555", "g80": "#444444", "g90": "#222222",
     "danger5": "#fff0ec", "danger10": "#ffd9cf", "danger50": "#ff5034", "danger60": "#e03a1e", "danger70": "#b42a12",
     "warn5": "#fff6e0", "warn10": "#ffe0a3", "warn60": "#8a5c00",
     "ok5": "#e6f5f5", "ok10": "#c9ebeb", "ok60": "#047a7c", "link": "#0065ee"}


def icon(name, size=24, color="currentColor"):
    paths = {
        "mosquito": '<path d="m8 2 1.88 1.88"/><path d="M14.12 3.88 16 2"/><path d="M9 7.13v-1a3 3 0 1 1 6 0v1"/>'
                    '<path d="M12 20c-3.3 0-6-2.7-6-6v-3a4 4 0 0 1 4-4h4a4 4 0 0 1 4 4v3c0 3.3-2.7 6-6 6"/><path d="M12 20v-9"/>'
                    '<path d="M6.53 9C4.6 8.8 3 7.1 3 5"/><path d="M6 13H2"/><path d="M3 21c0-2.1 1.7-3.9 3.8-4"/>'
                    '<path d="M20.97 5c0 2.1-1.6 3.8-3.5 4"/><path d="M22 13h-4"/><path d="M17.2 17c2.1.1 3.8 1.9 3.8 4"/>',
        "bell": '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>',
        "check": '<circle cx="12" cy="12" r="10"/><path d="m8 12 3 3 5-6"/>',
        "warn": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/>'
                '<path d="M12 17h.01"/>',
        "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
        "count": '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/>',
        "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
        "trend": '<path d="m3 17 6-6 4 4 8-8"/><path d="M14 7h7v7"/>',
        "calendar": '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
        "scale": '<path d="M12 3v18M5 21h14"/><path d="m5 8-3 6a3 3 0 0 0 6 0z"/><path d="m19 8-3 6a3 3 0 0 0 6 0z"/>'
                 '<path d="M5 8h14"/>',
        "ext": '<path d="M7 17 17 7"/><path d="M8 7h9v9"/>',
    }
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{paths[name]}</svg>')


OUTCOME = {"hit": ("적중", "hit"), "false": ("불필요 경보", "false"), "miss": ("놓침", "miss"), "ok": ("정상", "plain")}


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


def gauge(p, cut, alert):
    """Speedometer of the risk index (0-100): colour zones, the cut-off mark and a needle at the index."""
    cx, cy, r, sw = 140, 136, 104, 20

    def pol(v, rad):
        a = math.pi * (1 - v)
        return cx + rad * math.cos(a), cy - rad * math.sin(a)

    def arc(v0, v1):
        (x0, y0), (x1, y1) = pol(v0, r), pol(v1, r)
        return f"M{x0:.1f},{y0:.1f} A{r},{r} 0 {1 if v1 - v0 > 0.5 else 0} 1 {x1:.1f},{y1:.1f}"

    v = max(min(p, 1), 0)
    lo, hi = max(cut - 0.10, 0), min(cut + 0.10, 1)
    zones = [(0, lo, "#bfe3e3"), (lo, hi, C["warn10"]), (hi, max(hi, 0.6), "#ffc6b8"), (max(hi, 0.6), 1, "#ff9a80")]
    out = [f'<svg viewBox="0 0 280 214" width="100%" style="max-width:340px" role="img" '
           f'aria-label="위험 지수 {score(p)}, 경보 기준 {score(cut)}">']
    out += [f'<path d="{arc(a, b)}" stroke="{col}" stroke-width="{sw}" fill="none"/>' for a, b, col in zones if b > a]
    for k in range(0, 101, 5):  # ticks inside the arc: long every 25, short every 5
        x0, y0 = pol(k / 100, r - sw / 2 - 2)
        x1, y1 = pol(k / 100, r - sw / 2 - (11 if k % 25 == 0 else 5))
        out.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{C["g50"]}" '
                   f'stroke-width="{1.6 if k % 25 == 0 else 1}"/>')
    for k in (0, 50, 100):
        x, y = pol(k / 100, r - sw / 2 - 24)
        out.append(f'<text x="{x:.1f}" y="{y + 4:.1f}" font-size="12" fill="{C["g70"]}" text-anchor="middle">{k}</text>')
    (ax, ay), (bx, by) = pol(cut, r - sw / 2 - 1), pol(cut, r + sw / 2 + 3)
    lx, ly = pol(cut, r + sw / 2 + 16)
    out.append(f'<line x1="{ax:.1f}" y1="{ay:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="{C["g90"]}" stroke-width="3"/>')
    out.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="13" font-weight="700" fill="{C["g90"]}" '
               f'text-anchor="middle">기준 {score(cut)}</text>')
    a = math.pi * (1 - v)  # needle: a thin triangle from the hub to the index
    tx, ty = pol(v, r - 4)
    nx, ny = -math.sin(a) * 5, -math.cos(a) * 5
    out.append(f'<polygon points="{cx + nx:.1f},{cy + ny:.1f} {tx:.1f},{ty:.1f} {cx - nx:.1f},{cy - ny:.1f}" '
               f'fill="{C["g90"]}"/>')
    out.append(f'<circle cx="{cx}" cy="{cy}" r="10" fill="{C["g90"]}"/><circle cx="{cx}" cy="{cy}" r="4" fill="#fff"/>')
    col = C["danger60"] if alert else C["ok60"]
    out.append(f'<text x="{cx}" y="{cy + 50}" font-size="42" font-weight="800" fill="{col}" '
               f'text-anchor="middle">{score(p)}</text>')
    out.append(f'<text x="{cx}" y="{cy + 72}" font-size="13" font-weight="600" fill="{C["g70"]}" '
               f'text-anchor="middle">/ 100 위험 지수</text></svg>')
    return "".join(out)


CSS = f"""
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css">
<style>
html, body, .stApp, .stApp * {{
  font-family: "Pretendard Variable", Pretendard, "Malgun Gothic", "Apple SD Gothic Neo", sans-serif;
  word-break: keep-all !important; overflow-wrap: break-word !important;
}}
[data-testid="stIconMaterial"], .material-symbols-rounded {{ font-family: "Material Symbols Rounded" !important; }}
.stApp {{ background: #fff; color: {C['g90']}; overflow-x: hidden; }}
.block-container {{ max-width: 1280px; padding: 0 16px 0; }}
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], .stDeployButton,
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{ display: none !important; }}
.stApp p, .stApp li {{ font-size: 17px; line-height: 1.6; }}
/* full-width bands behind centred content */
.band, [class*="st-key-hero"] {{ position: relative; isolation: isolate; }}
.band::before, [class*="st-key-hero"]::before {{ content: ""; position: absolute; z-index: -1; top: 0; bottom: -1rem;
  left: calc(50% - 50vw); right: calc(50% - 50vw); }}
.band.cream::before {{ background: linear-gradient(180deg, {C['cream']} 0%, {C['cream']} 60%, {C['cream2']} 100%); }}
.band.lav::before {{ background: {C['lav']}; }}
.band {{ padding: 44px 0 36px; }}
/* ---------- header ---------- */
.gnb {{ display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 26px 0; flex-wrap: wrap; }}
.brand, .brand * {{ text-decoration: none !important; }}
.brand {{ display: flex; align-items: center; gap: 12px; }}
.brand .logo {{ width: 56px; height: 56px; object-fit: contain; }}
.brand .name {{ font-size: 26px !important; font-weight: 700; color: {C['g90']}; margin: 0 !important; line-height: 1.2 !important; letter-spacing: -0.5px; }}
.brand .sub {{ font-size: 14px !important; color: {C['g70']}; margin: 3px 0 0 !important; line-height: 1.3 !important; }}
.gnb-right {{ display: flex; gap: 10px; flex-wrap: wrap; }}
.pill {{ display: inline-flex; align-items: center; gap: 6px; font-size: 18px; font-weight: 600; border-radius: 10px;
  padding: 10px 18px; background: #eef4f6; color: {C['g90']} !important; text-decoration: none !important; }}
.pill:hover {{ background: #e2edf0; }}
/* ---------- search band (hero) ---------- */
[class*="st-key-hero"] {{ padding: 40px 0 30px !important; border-top: 1px solid {C['g20']}; }}
[class*="st-key-hero"]::before {{ background: {C['mint_grad']}; bottom: 0; }}
.hero-kicker {{ font-size: 17px !important; font-weight: 600; color: {C['primary']}; margin: 0 0 4px !important; }}
.hero-title {{ font-size: 36px !important; font-weight: 700; line-height: 1.3 !important; margin: 0 0 6px !important; color: #000; letter-spacing: -0.8px; }}
.hero-title em {{ font-style: normal; color: {C['accent']}; }}
.hero-sub {{ font-size: 17px !important; color: {C['g70']}; margin: 0 0 20px !important; }}
/* "what is this?" explainer for readers without ML background */
.howto-title {{ font-size: 22px !important; font-weight: 700; margin: 22px 0 2px !important; color: {C['g90']}; }}
.howto-lead {{ font-size: 16px !important; color: {C['g70']}; margin: 0 0 14px !important; }}
.howto {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
.howto .step {{ position: relative; background: #fff; border-radius: 10px; padding: 20px 22px 18px; }}
.howto .num {{ position: absolute; top: 16px; right: 18px; font-size: 30px; font-weight: 800; color: {C['orange_soft']}; }}
.howto .ic {{ width: 52px; height: 52px; border-radius: 50%; display: grid; place-items: center; margin-bottom: 10px;
  background: {C['orange_soft']}; color: {C['orange']}; }}
.howto .h {{ font-size: 18px !important; font-weight: 700; margin: 0 0 4px !important; }}
.howto .b {{ font-size: 15px !important; color: {C['g70']}; margin: 0 !important; line-height: 1.6 !important; }}
.howto-foot {{ display: grid; grid-template-columns: 1fr; gap: 16px; margin-top: 14px; }}
.howto-foot p {{ background: rgba(255,255,255,.65); border-radius: 10px; padding: 12px 16px; margin: 0 !important;
  font-size: 15px !important; color: {C['g90']}; }}
/* actual outcome, right under the verdict */
.result {{ background: #fff; border-radius: 10px; padding: 18px 24px; margin-top: 14px; border: 1px solid {C['g15']}; }}
.result .r-h {{ display: flex; align-items: center; gap: 8px; font-size: 17px !important; font-weight: 700; margin: 0 0 4px !important;
  color: {C['primary']}; }}
.result .r-b {{ font-size: 16px !important; margin: 0 !important; }}
.result .row {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }}
[class*="st-key-query"] {{ background: {C['line_grad']} !important; border: 3px solid transparent !important; border-radius: 16px !important;
  padding: 14px 22px 6px !important; }}
[class*="st-key-query"] label p {{ font-size: 15px !important; font-weight: 600; color: {C['g70']} !important; }}
[data-baseweb="select"] > div {{ border: 1px solid {C['g20']} !important; border-radius: 8px !important; min-height: 46px; background: #fff !important; }}
.tags {{ display: flex; gap: 8px 26px; flex-wrap: wrap; justify-content: center; margin: 18px 0 0; }}
.tags a {{ font-size: 16px; color: {C['primary']} !important; text-decoration: underline; text-underline-offset: 4px; }}
.tags .meta {{ flex-basis: 100%; text-align: center; font-size: 14px; color: {C['g70']}; }}
/* ---------- tabs: the portal's white pill bar with the orange gradient ---------- */
[role="tablist"] {{ gap: 4px !important; background: #fff; border-radius: 30px; padding: 0 !important; border: 1px solid {C['g15']} !important;
  width: 100%; margin: 26px 0 4px; box-shadow: none !important; overflow-x: auto; display: flex; }}
[data-testid="stTab"] {{ flex: 1; justify-content: center; min-height: 54px; padding: 0 24px !important; border-radius: 30px; background: transparent;
  display: flex; align-items: center; cursor: pointer; white-space: nowrap; }}
[data-testid="stTab"] p {{ font-size: 20px !important; font-weight: 400; color: #504e45; margin: 0 !important; }}
[data-testid="stTab"][aria-selected="true"] {{ background: {C['tab_grad']} !important; }}
[data-testid="stTab"][aria-selected="true"] p {{ color: #fff !important; font-weight: 700; }}
.react-aria-SelectionIndicator {{ display: none !important; }}
/* ---------- section titles: black with a red-orange word ---------- */
.sec {{ font-size: 32px !important; font-weight: 700; margin: 0 0 20px !important; letter-spacing: -0.8px; line-height: 1.35 !important; color: #000; }}
.sec em {{ font-style: normal; color: {C['accent']}; }}
.sec small {{ font-size: 16px; font-weight: 400; color: {C['g70']}; margin-left: 12px; letter-spacing: 0; }}
.sec.plain {{ margin-top: 40px !important; }}
/* ---------- cards: white, 10px corners, thin grey line ---------- */
.card, [class*="st-key-card"] {{ background: #fff !important; border: 1px solid {C['g15']} !important;
  border-radius: 10px !important; padding: 26px 28px !important; margin: 0 0 16px; box-shadow: none !important; }}
.card-title {{ font-size: 22px !important; font-weight: 700; margin: 0 0 6px !important; line-height: 1.5 !important; }}
.card-desc {{ font-size: 16px !important; color: {C['g70']}; margin: 0 0 16px !important; }}
.muted {{ color: {C['g70']}; }}
/* decision */
.decision {{ background: #fff; border-radius: 10px; padding: 32px 36px; display: grid; grid-template-columns: 1.45fr 1fr; gap: 36px;
  border: 2px solid transparent; }}
.decision.alert {{ background: linear-gradient(#fff, #fff) padding-box, linear-gradient(135deg, #ffcf49 0%, #ff6b20 100%) border-box; }}
.decision.calm {{ background: linear-gradient(#fff, #fff) padding-box, linear-gradient(135deg, #7fd3d4 0%, {C['primary']} 100%) border-box; }}
.status {{ display: inline-flex; align-items: center; gap: 8px; font-size: 16px; font-weight: 700; border-radius: 6px;
  padding: 6px 14px; color: #fff; }}
.decision.alert .status {{ background: {C['accent']}; }}
.decision.calm .status {{ background: {C['primary']}; }}
.d-date {{ font-size: 16px !important; font-weight: 600; color: {C['g70']}; margin: 16px 0 2px !important; }}
.d-head {{ font-size: 34px !important; font-weight: 700; line-height: 1.32 !important; margin: 0 0 20px !important; letter-spacing: -0.3px; }}
.decision.alert .d-head {{ color: {C['danger60']}; }}
.decision.calm .d-head {{ color: {C['g90']}; }}
.d-lines p {{ display: grid; grid-template-columns: 96px 1fr; gap: 8px; margin: 0 0 8px !important; font-size: 17px !important; }}
.d-lines b {{ color: {C['g70']}; font-weight: 600; }}
.strip {{ display: flex; gap: 10px; align-items: flex-start; border-radius: 8px; padding: 12px 14px; margin-top: 14px;
  font-size: 16px !important; line-height: 1.6; }}
.strip svg {{ flex: 0 0 20px; margin-top: 3px; }}
.strip.warn {{ background: {C['warn5']}; color: {C['warn60']}; border: 1px solid {C['warn10']}; }}
.strip span {{ color: {C['g90']}; }}
.strip.warn b {{ color: {C['warn60']}; }}
.gauge-box {{ background: {C['g5']}; border-radius: 10px; padding: 20px 20px 18px; text-align: center; }}
.gauge-cap {{ font-size: 15px !important; font-weight: 600; color: {C['g70']}; margin: 0 0 4px !important; }}
.p-stat {{ font-size: 19px !important; font-weight: 700; line-height: 1.45 !important; margin: 8px 0 0 !important; }}
.p-sub {{ font-size: 15px !important; color: {C['g70']}; margin: 4px 0 0 !important; }}
/* evidence tiles: the portal's cream icon circles */
.tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 16px; }}
.tile {{ background: #fff; border-radius: 10px; padding: 24px 22px; text-align: center; border: 1px solid {C['g15']}; }}
.tile .ic {{ width: 64px; height: 64px; border-radius: 50%; display: grid; place-items: center; margin: 0 auto 12px;
  background: {C['orange_soft']}; color: {C['orange']}; }}
.tile .k {{ font-size: 17px !important; font-weight: 400; color: #3a3228; margin: 0 !important; }}
.tile .v {{ font-size: 28px !important; font-weight: 700; margin: 2px 0 4px !important; line-height: 1.3 !important; }}
.tile .n {{ font-size: 15px !important; color: {C['g70']}; margin: 0 !important; line-height: 1.5 !important; }}
.compare {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; background: {C['g5']}; border-radius: 10px;
  padding: 16px 22px; font-size: 17px; }}
.compare .ic {{ color: {C['g70']}; display: inline-flex; }}
/* tags */
.tag {{ display: inline-flex; align-items: center; gap: 4px; font-size: 15px !important; font-weight: 600; border-radius: 4px;
  padding: 2px 9px; border: 1px solid; line-height: 1.5; white-space: nowrap; vertical-align: middle; }}
.tag.neutral {{ color: {C['g70']}; background: {C['g5']}; border-color: {C['g20']}; }}
.tag.alert {{ color: {C['danger70']}; background: {C['danger5']}; border-color: {C['danger50']}; }}
.tag.hit {{ color: {C['ok60']}; background: {C['ok5']}; border-color: {C['ok60']}; }}
.tag.false {{ color: {C['warn60']}; background: {C['warn5']}; border-color: {C['warn60']}; }}
.tag.miss {{ color: {C['danger70']}; background: {C['danger5']}; border-color: {C['danger50']}; }}
.tag.plain {{ color: {C['g70']}; background: #fff; border-color: {C['g20']}; }}
.tag.high {{ color: {C['danger70']}; background: {C['danger5']}; border-color: {C['danger50']}; }}
.tag.cur {{ color: #fff; background: {C['accent']}; border-color: {C['accent']}; }}
.divider {{ display: flex; align-items: center; gap: 12px; color: {C['g70']}; font-size: 15px; font-weight: 600; margin: 28px 0 12px; }}
.divider::before, .divider::after {{ content: ""; flex: 1; border-top: 1px dashed {C['g20']}; }}
.review {{ background: {C['g5']}; border: 1px solid {C['g15']}; border-radius: 10px; padding: 22px 26px; margin: 0 0 16px; }}
.review .row {{ display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }}
.summary {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin: 0 0 16px; font-size: 16px; }}
/* tables: dark top rule, as on public boards */
table.t {{ width: 100%; border-collapse: collapse; font-size: 16px; border-top: 2px solid {C['g90']}; }}
table.t th {{ text-align: left; font-weight: 600; color: {C['g80']}; background: {C['g5']}; padding: 13px 14px; font-size: 15px;
  white-space: nowrap; border-bottom: 1px solid {C['g20']}; }}
table.t td {{ border-bottom: 1px solid {C['g10']}; padding: 12px 14px; vertical-align: middle; }}
table.t td.num, table.t th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
table.t tr.cur td {{ background: {C['cream']}; }}
table.perf td:first-child {{ width: 170px; border-right: 1px solid {C['g10']}; }}
table.perf td:nth-child(2) {{ width: 250px; }}
.lim-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }}
.lim-item {{ display: flex; gap: 14px; background: #fff; border: 1px solid {C['g15']}; border-radius: 10px; padding: 20px; }}
.lim-item .ic {{ flex: 0 0 48px; height: 48px; border-radius: 50%; display: grid; place-items: center; background: {C['orange_soft']}; color: {C['orange']}; }}
.lim-item p {{ margin: 0 !important; font-size: 16px !important; }}
.lim-item b {{ display: block; font-size: 17px; font-weight: 700; margin-bottom: 2px; }}
[data-testid="stExpander"] details {{ background: #fff; border: 1px solid {C['g15']} !important; border-radius: 10px !important; }}
[data-testid="stExpander"] summary p {{ font-size: 17px !important; font-weight: 600; }}
/* ---------- footer: dark related-sites bar, light grey base ---------- */
.footer {{ position: relative; isolation: isolate; margin-top: 56px; }}
.footer::before {{ content: ""; position: absolute; z-index: -1; top: 0; bottom: -40px; left: calc(50% - 50vw); right: calc(50% - 50vw);
  background: linear-gradient(180deg, {C['dark']} 0, {C['dark']} 52px, {C['g5']} 52px); }}
.footer .bar {{ height: 52px; display: flex; align-items: center; gap: 28px; color: #ddd; font-size: 16px; }}
.footer .bar a {{ color: #ddd !important; text-decoration: none; }}
.footer .base {{ padding: 26px 0 30px; }}
.footer .fname {{ font-size: 19px !important; font-weight: 700; color: {C['g90']}; margin: 0 0 8px !important; }}
.footer p {{ font-size: 15px !important; color: #636363; margin: 0 0 4px !important; line-height: 1.7 !important; }}
.footer .em {{ color: {C['link']} !important; font-weight: 700; }}
@media (max-width: 1000px) {{ .decision {{ grid-template-columns: 1fr; }} .tiles {{ grid-template-columns: repeat(2, 1fr); }}
  .howto, .howto-foot {{ grid-template-columns: 1fr; }}
  .lim-grid {{ grid-template-columns: 1fr; }} .hero-title {{ font-size: 30px !important; }} }}
@media (max-width: 640px) {{ .tiles {{ grid-template-columns: 1fr; }} .decision {{ padding: 24px 20px; }}
  .d-head {{ font-size: 28px !important; }} .hero-title {{ font-size: 26px !important; }} .sec {{ font-size: 26px !important; }}
  .card, [class*="st-key-card"] {{ padding: 20px !important; }} [data-testid="stTab"] {{ padding: 0 14px !important; }}
  [data-testid="stTab"] p {{ font-size: 17px !important; }} .gnb-right {{ display: none; }} }}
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


def gnb():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        f'<div class="gnb"><a class="brand" href="?" target="_self"><img class="logo" src="{LOGO}" alt="">'
        '<span><p class="name">모기 방역 경보 예측</p><p class="sub">주간 방역 결정 지원 · 연구용 시제품 (공식 시스템 아님)</p></span></a>'
        '<div class="gnb-right">'
        f'<a class="pill" href="{DATA_URL}" target="_blank">서울 열린데이터광장 {icon("ext", 16)}</a>'
        f'<a class="pill blue" href="{REPO}" target="_blank">GitHub {icon("ext", 16)}</a></div></div>',
        unsafe_allow_html=True)


def intro(rows, cfg):
    """The opening band: the question, and how the forecast works in plain words."""
    thr26 = rows[rows.year == rows.year.max()].thr.iloc[0]
    with st.container(key="hero_intro"):
        st.markdown(
            '<p class="hero-kicker">서울시 전체 유문등 채집 자료 기반</p>'
            '<p class="hero-title">이번 주 모기 방역, <em>추가 경보가 필요할까요?</em></p>'
            '<p class="howto-title">모기 방역 경보 예측이란?</p>'
            '<p class="howto-lead">다음 주에 모기가 특히 많을지 매주 월요일에 미리 알려 드리는 도구입니다.</p>'
            '<div class="howto">'
            f'<div class="step"><span class="num">1</span><span class="ic">{icon("count", 28)}</span>'
            '<p class="h">매주 모기를 셉니다</p><p class="b">월요일마다 서울시 전체 유문등(빛으로 모기를 모으는 '
            '채집기)에 하루 동안 잡힌 모기 수를 합칩니다. 종류를 가려 세는 데 1주쯤 걸립니다.</p></div>'
            f'<div class="step"><span class="num">2</span><span class="ic">{icon("trend", 28)}</span>'
            '<p class="h">과거와 비교해 점수를 냅니다</p><p class="b">저번주 모기 수가 늘고 있는지, 지난 몇 해 같은 '
            '시기에는 어땠는지를 컴퓨터가 과거 자료에서 배운 규칙으로 따져 위험 지수(0~100점)를 냅니다.</p></div>'
            f'<div class="step"><span class="num">3</span><span class="ic">{icon("bell", 28)}</span>'
            f'<p class="h">{score(cfg["ens_cut"])}점을 넘으면 알려 드립니다</p><p class="b">위험 지수가 '
            f'{score(cfg["ens_cut"])}점 이상이면 다음 주가 모기 대량 발생 주일 가능성이 높다고 보고, 서울시 전체에 추가 '
            '방역을 권고합니다.</p></div></div>'
            '<div class="howto-foot">'
            f'<p><b>모기 대량 발생 주란?</b> 그 주 채집 수가 방역 기준값(최근 3년 주간 채집 수의 상위 25% 경계, '
            f'{rows.year.max()}년 {thr26:,.0f}마리) 이상인 주입니다.</p>'
            '</div>',
            unsafe_allow_html=True)


def picker(rows, cfg):
    """Decision day and alert rule; opens on the latest decision day in the data."""
    q = st.query_params
    with st.container(key="hero_pick"):
        st.markdown('<p class="sec" style="margin-bottom:12px !important">다른 <em>결정일</em> 보기</p>',
                    unsafe_allow_html=True)
        with st.container(key="query"):
            c1, c2, c3 = st.columns([0.9, 1.3, 1.9], vertical_alignment="bottom")
            seasons = sorted(rows.year.unique(), reverse=True)
            season = c1.selectbox("연도", seasons, format_func=lambda y: f"{y}년",
                                  index=seasons.index(int(q["season"])) if q.get("season", "").isdigit()
                                  and int(q["season"]) in seasons else 0)
            s = rows[rows.year == season]
            days = list(s.decision_day.dt.date)
            want = pd.to_datetime(q.get("day"), errors="coerce")
            di = days.index(want.date()) if pd.notna(want) and want.date() in days else len(days) - 1
            day = c2.selectbox("결정일 (월요일)", days, index=di, format_func=d_full)
            base = f"기본 — {score(cfg['ens_cut'])}점 이상이면 경보 (권장)"
            rule = c3.selectbox("경보 기준", [base, "직접 설정 — 놓침과 불필요 경보의 비용 비율로 조정 (시험용)"])
            cut = cfg["ens_cut"]
            if rule != base:
                r_opts = [float(k) for k in cfg["ens_cost_cuts"]]
                r = st.select_slider("놓침 1주의 피해 = 불필요 경보 몇 주의 비용", options=r_opts, value=1.0,
                                     format_func=lambda x: f"{x:g}주")
                cut = cfg["ens_cost_cuts"][str(int(r)) if float(r).is_integer() else str(r)]
                st.caption(f"이 비율의 경보 기준은 {score(cut)}점입니다. 2023~2025년 자료로만 정했고 따로 검증하지 않았습니다.")
        st.markdown(
            '<div class="tags">'
            '<a href="?season=2026&day=2026-06-29" target="_self">#경보 권고 사례 6. 29.</a>'
            '<a href="?season=2026&day=2026-05-18" target="_self">#평상 사례 5. 18.</a>'
            '<a href="?season=2026&day=2026-07-20" target="_self">#구간 종료 직후 7. 20.</a>'
            '<a href="?season=2025&day=2025-08-04" target="_self">#저밀도 시즌 2025년</a>'
            f'<span class="meta">채집 자료 {d_full(rows.date.max())}까지 · 모델: 2011~2025년 자료로 학습·조정, 2026년은 최종 평가에 1회만 사용</span>'
            '</div>', unsafe_allow_html=True)
    return s, day, cut


def track_record(p, cfg):
    rel = next(b for b in cfg["inner_reliability"] if b["lo"] <= p <= b["hi"])
    k = int(round((rel["share_high"] or 0) * rel["n"]))
    rng = f"{rel['lo'] * 100:.0f}~{rel['hi'] * 100:.0f}점"
    return (f"과거 같은 점수대({rng}) {rel['n']}주 중 {k}주({k / rel['n']:.0%}) 대량 발생",
            "2023~2025년 검증 자료 기준")


def decision_section(s, row, day, cut, cfg, latest):
    """This week's verdict and, right below it, what actually happened (when it is published)."""
    p = float(row.p_ens)
    sc, cs = score(p), score(cut)
    alert = p >= cut
    t, t2 = row.date, row.date + pd.Timedelta(days=14)
    border = abs(p - cut) < 0.10
    stat, sub = track_record(p, cfg)
    status = (f'{icon("bell", 18, "#fff")}경보 권고' if alert else f'{icon("check", 18, "#fff")}경보 불필요')
    headline = (f'{d_short(t2)}~{d_short(t2 + 6 * DAY)}<br>추가 방역 경보 발령 권고' if alert else
                f'{d_short(t2)}~{d_short(t2 + 6 * DAY)}<br>정기 방역 유지 권고')
    action = (f"{d_short(day)} 중 서울시 전체 보건소에 {d_md(t2)}~{d_md(t2 + 6 * DAY)} 방역 횟수 추가 요청" if alert
              else "자치구별 정기 방역 일정 유지 (추가 경보 불필요)")
    strips = ""
    if border:
        near = (f"와 저번주 채집 수 {int(row.total):,}마리(기준 {row.thr:,.0f}마리)가 모두 기준에 가깝습니다"
                if abs(np.log(row.total / row.thr)) < 0.3 else "가 경보 기준에 가깝습니다")
        strips += (f'<div class="strip warn">{icon("warn", 20)}<span><b>확신 낮음(경계 구간):</b> 위험 지수 {sc}(기준 {cs}){near}. '
                   '자치구 현장 상황을 함께 확인하시기 바랍니다.</span></div>')
    persist = "경보" if row.high else "경보 없음"
    nxt = s[s.date == t2]
    if len(nxt):
        n2 = int(nxt.total.iloc[0])
        hi_ = bool(n2 >= row.thr)
        om, op = OUTCOME[outcome(alert, hi_)], OUTCOME[outcome(bool(row.high), hi_)]
        result = (f'<div class="result"><p class="r-h">{icon("check", 20)}<span>실제 결과</span></p>'
                  f'<p class="r-b">{d_short(t2)} 실제 채집 수는 <b>{n2:,}마리</b>로 '
                  f'{"방역 기준값 이상, 모기 대량 발생 주였습니다" if hi_ else "방역 기준값 미만이었습니다"} '
                  f'(기준 {row.thr:,.0f}마리).</p><div class="row">'
                  f'<span class="tag {om[1]}">모델({"경보 권고" if alert else "경보 없음"}): {om[0]}</span>'
                  f'<span class="tag {op[1]}">단순 비교 기준({persist}): {op[0]}</span></div></div>')
    else:
        result = (f'<div class="result"><p class="r-h">{icon("info", 20)}<span>실제 결과</span></p>'
                  f'<p class="r-b">{d_short(t2)} 채집 결과는 아직 공개되지 않았습니다 '
                  f'(공개 자료는 {d_full(latest)} 채집까지).</p></div>')
    st.markdown(
        f'<div class="band cream"><p class="sec">이번 주 <em>방역 판단</em><small>결정일 {d_full(day)}</small></p>'
        f'<div class="decision {"alert" if alert else "calm"}"><div>'
        f'<span class="status">{status}</span><p class="d-date">대상 기간</p><p class="d-head">{headline}</p>'
        f'<div class="d-lines"><p><b>예측 대상</b><span>{d_short(t2)} 유문등 채집 수(서울시 전체 합계). '
        f'그 주 모기 밀도의 지표입니다.</span></p><p><b>조치</b><span>{action}</span></p></div>{strips}</div>'
        f'<div class="gauge-box"><p class="gauge-cap">위험 지수 (0~100)</p>{gauge(p, cut, alert)}'
        f'<p class="p-stat">{stat}</p><p class="p-sub">{sub}</p>'
        f'<p class="p-sub">노란 구간: 확신 낮음({max(cs - 10, 0)}~{min(cs + 10, 100)}점)</p></div></div>'
        f'{result}</div>', unsafe_allow_html=True)


def evidence_tab(row, day, cut):
    p = float(row.p_ens)
    sc, cs = score(p), score(cut)
    alert = p >= cut
    t, t2 = row.date, row.date + pd.Timedelta(days=14)
    y = t.year
    border = abs(p - cut) < 0.10
    first = row.gap_prev == row.gap
    persist = "경보" if row.high else "경보 없음"
    st.markdown(
        f'<p class="sec plain">판단 <em>근거</em><small>{d_short(day)}에 알려진 정보 · {d_short(t)} 채집까지 반영</small></p>'
        '<div class="tiles">'
        f'<div class="tile"><span class="ic">{icon("count", 26)}</span><p class="k">저번주 채집 수 ({d_short(t)})</p>'
        f'<p class="v">{int(row.total):,}마리</p><p class="n">서울시 전체 유문등 합계</p></div>'
        f'<div class="tile"><span class="ic">{icon("target", 26)}</span><p class="k">방역 기준값</p>'
        f'<p class="v">{row.thr:,.0f}마리</p><p class="n">최근 3년({y - 3}~{y - 1}년) 주간 채집 수 상위 25% 경계</p></div>'
        f'<div class="tile"><span class="ic">{icon("trend", 26)}</span><p class="k">전주 대비</p>'
        f'<p class="v">{"첫 채집" if first else change_words(row.delta)}</p><p class="n">{d_short(t - 7 * DAY)} 채집과 비교</p></div>'
        f'<div class="tile"><span class="ic">{icon("calendar", 26)}</span><p class="k">최근 3년 대비 (올해 누적)</p>'
        f'<p class="v">{change_words(row.level)}</p><p class="n">올해 채집 수를 최근 3년 같은 주 평균과 비교</p></div></div>'
        f'<div class="compare"><span class="ic">{icon("scale", 24)}</span><b>참고: 단순 비교 기준</b>'
        '<span class="muted">저번주 채집 수가 방역 기준값 이상이면 경보</span>'
        f'<span class="tag {"alert" if row.high else "plain"}">{persist}</span>'
        f'<span class="muted">{int(row.total):,}마리 {"≥" if row.high else "<"} {row.thr:,.0f}마리</span></div>',
        unsafe_allow_html=True)
    if alert:
        st.write("")
        with st.expander("자치구 요청 문구 (복사용)"):
            st.code(f"{d_md(t2)}(월)~{d_md(t2 + 6 * DAY)}(일) 모기 대량 발생 예상(위험 지수 {sc}, 기준 {cs}"
                    f"{', 확신 낮음' if border else ''})에 따라 해당 기간 방역 횟수 추가를 요청합니다.", language=None)


def season_tab(s, row, day, cfg):
    t, t2 = row.date, row.date + pd.Timedelta(days=14)
    cut = cfg["ens_cut"]
    hist = s[s.date <= t].copy()
    hist["tgt"] = hist.date + pd.Timedelta(days=14)
    hist["alert"] = hist.p_ens >= cut
    hist = hist.merge(s[["date", "total"]].rename(columns={"date": "tgt", "total": "tgt_total"}), on="tgt", how="left")
    known = s[s.date <= t][["date", "total"]].assign(구분="채집 수 (결정일까지 알려진 값)")
    later = s[(s.date > t) & (s.date <= t2)][["date", "total"]].assign(구분="결정일 이후 실제 결과")
    data = pd.concat([known, later])
    data["날짜"] = data.date.map(d_full)
    lo_d, hi_d = s.date.min() - 4 * DAY, t2 + 5 * DAY
    ticks = [d.strftime("%Y-%m-%d") for d in s.date[(s.date >= lo_d) & (s.date <= hi_d)].iloc[::2]]
    bands = hist[hist.alert & (hist.tgt <= hi_d)][["tgt"]].assign(a=lambda d: d.tgt - 3 * DAY, b=lambda d: d.tgt + 3 * DAY)
    st.markdown(f'<p class="sec plain">{t.year}년 <em>추이와 이력</em><small>결정일 {d_full(day)} 기준</small></p>',
                unsafe_allow_html=True)
    with st.container(border=True, key="card_chart"):
        st.markdown('<p class="card-title">주간 채집 추이</p>'
                    '<p class="card-desc">실선은 결정일까지 알려진 채집 수, 붉은 세로 띠는 모델이 경보를 권고한 대상 주입니다. '
                    '결정일 이후의 실제 결과는 ◇로 표시합니다.</p>', unsafe_allow_html=True)
        domain = ["채집 수 (결정일까지 알려진 값)", "결정일 이후 실제 결과"]
        x = alt.X("date:T", title=None, scale=alt.Scale(domain=[lo_d.isoformat(), hi_d.isoformat()]),
                  axis=alt.Axis(values=ticks, labelExpr="(month(datum.value) + 1) + '. ' + date(datum.value) + '.'"))
        y = alt.Y("total:Q", title="채집 수 (마리)", axis=alt.Axis(titleAngle=0, titleAlign="left", titleY=-14, titleX=0))
        tip = [alt.Tooltip("날짜:N", title="채집일"), alt.Tooltip("total:Q", title="채집 수", format=",")]
        band = alt.Chart(bands.assign(a=bands.a.astype(str), b=bands.b.astype(str))).mark_rect(color="#ffd9cf").encode(
            x="a:T", x2="b:T")
        area = alt.Chart(known).mark_area(color=C["primary"], opacity=0.10).encode(x=x, y=y)
        line = alt.Chart(known).mark_line(color=C["primary60"], strokeWidth=3).encode(x=x, y=y)
        point = alt.Chart(data).mark_point(filled=True, size=70).encode(
            x=x, y=y, color=alt.Color("구분:N", scale=alt.Scale(domain=domain, range=[C["primary60"], C["g70"]]),
                                      legend=alt.Legend(orient="bottom", title=None, labelFontSize=15, symbolSize=130,
                                                        labelLimit=0, columnPadding=20)),
            shape=alt.Shape("구분:N", scale=alt.Scale(domain=domain, range=["circle", "diamond"]), legend=None), tooltip=tip)
        thr = alt.Chart(pd.DataFrame({"y": [row.thr], "txt": [f"방역 기준값 {row.thr:,.0f}마리"]}))
        thr_rule = thr.mark_rule(color=C["g90"], strokeDash=[6, 4], strokeWidth=1.5).encode(y="y:Q")
        thr_txt = thr.mark_text(align="left", dx=6, dy=-10, color=C["g90"], fontSize=15, fontWeight="bold").encode(
            y="y:Q", x=alt.value(0), text="txt:N")
        dec = alt.Chart(pd.DataFrame({"x": [pd.Timestamp(day).isoformat()], "txt": [f"결정일 {d_short(day)}"]}))
        dec_rule = dec.mark_rule(color=C["g70"], strokeWidth=1.5).encode(x="x:T")
        dec_txt = dec.mark_text(align="right", dx=-6, y=10, color=C["g70"], fontSize=15, fontWeight="bold").encode(
            x="x:T", text="txt:N")
        chart = alt.layer(band, area, line, point, thr_rule, thr_txt, dec_rule, dec_txt).properties(height=360).configure(
            font="Pretendard Variable").configure_view(strokeWidth=0).configure_axis(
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
        if pd.isna(h.tgt_total):
            extra_cells = '<td class="muted">미공개</td><td></td>'
        else:
            hi_ = bool(h.tgt_total >= h.thr)
            o = outcome(bool(h.alert), hi_)
            cnt[o] += 1
            res = (f'<span class="tag high">대량 발생 {int(h.tgt_total):,}마리</span>' if hi_ else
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
    summary = (f'<span><b>{t.year}년 경보 {int(hist.alert.sum())}회</b> ({d_md(day)} 기준)</span>'
               f'<span class="tag hit">적중 {cnt["hit"]}회</span><span class="tag false">불필요 경보 {cnt["false"]}회</span>'
               f'<span class="tag miss">놓침 {cnt["miss"]}회</span>')
    with st.container(border=True, key="card_hist"):
        st.markdown(
            f'<p class="card-title">결정 이력 (기본 기준, 경보 기준 {score(cut)}점)</p>'
            '<p class="card-desc">각 결정일에 그날 알려진 정보로만 계산한 결과입니다. ‘현재’ 표시가 있는 행이 선택한 결정일입니다.</p>'
            f'<div class="summary">{summary}</div>'
            '<table class="t"><thead><tr><th>결정일</th><th>예측 대상 주</th>'
            '<th class="num">저번주 채집 수(마리)</th><th class="num">위험 지수</th><th>모델 권고</th>'
            '<th>단순 비교 기준</th><th>실제 결과</th><th>결과 구분</th></tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody></table>', unsafe_allow_html=True)


def limits_tab(cfg):
    st.markdown('<p class="sec plain">신뢰도와 <em>한계</em><small>2023~2025년 검증 · 2026년 최종 평가</small></p>',
                unsafe_allow_html=True)
    with st.container(border=True, key="card_perf"):
        st.markdown(
            '<p class="card-title">성과 요약: 모델과 단순 비교 기준</p>'
            '<p class="card-desc">종합 점수(F1)는 대량 발생 주 포착과 경보 적중을 함께 본 점수로, 1이 최고입니다. 괄호 안은 '
            '95% 신뢰구간이며, 구간이 넓을수록 불확실합니다.</p>'
            '<table class="t perf"><thead><tr><th>기간</th><th>항목</th><th class="num">모델</th><th class="num">단순 비교 기준</th>'
            '<th class="num">차이 (모델 − 단순 비교)</th></tr></thead><tbody>'
            '<tr><td rowspan="4"><b>2023~2025년 검증</b><br><span class="muted">89주</span></td>'
            '<td>대량 발생 주 포착<br><span class="muted">실제 대량 발생 주 중 경보한 주</span></td>'
            '<td class="num">90% (36/40주)</td><td class="num">75% (30/40주)</td><td class="num">+15%p (+6주)</td></tr>'
            '<tr><td>경보 적중<br><span class="muted">경보한 주 중 실제 대량 발생 주</span></td>'
            '<td class="num">80% (36/45주)</td><td class="num">86% (30/35주)</td><td class="num">−6%p</td></tr>'
            '<tr><td>연평균 경보 횟수</td><td class="num">15회</td><td class="num">12회</td><td class="num">+3회</td></tr>'
            '<tr><td><b>종합 점수 (F1)</b></td><td class="num"><b>0.85</b> (0.72~0.92)</td>'
            '<td class="num"><b>0.80</b> (0.64~0.88)</td><td class="num"><b>+0.05</b> (−0.02~+0.14)</td></tr>'
            '<tr><td rowspan="4"><b>2026년 최종 평가</b><br><span class="muted">25주 · 모델 확정 후 1회 평가</span></td>'
            '<td>대량 발생 주 포착</td><td class="num">88% (7/8주)</td><td class="num">50% (4/8주)</td>'
            '<td class="num">+38%p (+3주)</td></tr>'
            '<tr><td>경보 적중</td><td class="num">58% (7/12주)</td><td class="num">67% (4/6주)</td><td class="num">−8%p</td></tr>'
            '<tr><td>경보 횟수</td><td class="num">12회</td><td class="num">6회</td><td class="num">+6회</td></tr>'
            '<tr><td><b>종합 점수 (F1)</b></td><td class="num"><b>0.70</b> (0.22~0.88)</td>'
            '<td class="num"><b>0.57</b> (0.00~0.74)</td><td class="num"><b>+0.13</b> (−0.03~+0.42)</td></tr>'
            '</tbody></table>', unsafe_allow_html=True)
    items = [
        ("구간이 끝나는 주는 예측하지 못함", "대량 발생 구간이 시작되는 주는 먼저 잡았지만, 끝나는 주는 한 번도 미리 예측하지 못했습니다"
         "(2023~2026년 7회 중 0회). 구간이 끝난 뒤에도 1~2주 경보가 이어질 수 있습니다."),
        ("비용 구조에 따라 이득이 달라짐", "놓침 1주의 피해가 불필요 경보 1주의 비용보다 크다고 볼 때 이득이 있습니다. "
         "두 비용이 비슷하다면 단순 비교 기준과 성과가 거의 같습니다."),
        ("위험 지수는 확률이 아님", "29점은 ‘29% 확률’이라는 뜻이 아닙니다. 결정 화면의 ‘과거 같은 점수대 실적’을 함께 보시기 바랍니다."),
        ("집계 시점 가정", "채집 결과가 1주 뒤 집계된다고 가정합니다. 늦어지면 결정에 쓰는 정보도 늦어집니다."),
        ("서울시 전체 단위", "자치구별 채집 수가 공개되지 않아 경보는 서울시 전체 단위입니다."),
    ]
    st.markdown('<p class="sec plain" style="font-size:26px !important">알려진 <em>한계</em></p><div class="lim-grid">'
                + "".join(f'<div class="lim-item"><span class="ic">{icon("warn", 22)}</span><p><b>{a}</b>{b}</p></div>'
                          for a, b in items) + '</div>', unsafe_allow_html=True)
    st.write("")
    with st.expander("모델 정보 (기술 상세)"):
        st.markdown(
            f'<p>로지스틱 회귀, 릿지 회귀, 부스팅 트리 세 모델이 낸 확률의 평균을 0~100으로 나타냅니다. 날짜가 정확히 '
            f'확인되는 시즌({", ".join(str(y) for y in cfg["train_seasons"])}년)의 {cfg["n_train"]}주로 학습했고, 경보 기준'
            f'({score(cfg["ens_cut"])}점)은 2023~2025년 자료로 정했습니다. 화면은 확정된 모델을 그대로 불러와 쓰며 다시 '
            f'학습하지 않습니다.</p>', unsafe_allow_html=True)


def footer():
    st.markdown(
        f'<div class="footer"><div class="bar"><a href="{DATA_URL}" target="_blank">서울 열린데이터광장</a>'
        f'<a href="{REPO}" target="_blank">GitHub</a></div><div class="base">'
        '<p class="fname">모기 방역 경보 예측 · 주간 방역 결정 지원</p>'
        '<p>데이터 출처: 서울 열린데이터광장 — 서울시 감염병매개 모기 개체수 및 종별 분류 결과(OA-22301), 서울시 강우량 '
        '정보(OA-1168), 스마트서울 도시데이터 센서(S-DoT) 환경정보(OA-15969)</p>'
        '<p><span class="em">연구용 시제품</span> · 대학 수업 프로젝트(KENTECH EL 2006)이며 서울특별시의 공식 시스템이 아닙니다.</p>'
        '</div></div>', unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="모기 방역 경보 예측 · 주간 방역 결정 지원", page_icon="🦟", layout="wide",
                       initial_sidebar_state="collapsed")
    cfg, _ = load_model()
    rows = load_rows()
    gnb()
    intro(rows, cfg)
    verdict = st.container()          # drawn above the picker, filled once the picker has run
    s, day, cut = picker(rows, cfg)
    row = s[s.decision_day.dt.date == day].iloc[0]
    with verdict:
        decision_section(s, row, day, cut, cfg, rows.date.max())
    t1, t2, t3 = st.tabs(["판단 근거", "연간 추이·이력", "신뢰도와 한계"])
    with t1:
        evidence_tab(row, day, cut)
    with t2:
        season_tab(s, row, day, cfg)
    with t3:
        limits_tab(cfg)
    footer()


if __name__ == "__main__":
    main()
