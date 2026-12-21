# -*- coding: utf-8 -*-
"""
price_alerts.py  -  Thesis 탭 기준 가격 알림 (AI 호출 없음)

역할
  - 구글 시트 'Thesis' 탭에서 종목별 알림 기준을 읽는다.
  - yfinance 일봉으로 고점 대비 하락, 5거래일 급등, 200일선 위치를 계산한다.
  - 기준에 '새로' 걸린 것만 메일로 보낸다 (같은 단계가 계속되면 다시 보내지 않음).
  - 마지막 알림 상태는 Thesis 탭의 LastAlert 열에 기록한다.

Thesis 탭 열 (이름은 대소문자·공백·밑줄 무시, 순서 무관)
  Ticker, Thesis, InvalidatedIf         <- 기존 열 (기존 리포트가 읽음, 건드리지 않음)
  WarnDrawdownPct, AlertDrawdownPct     <- 고점 대비 하락 '주의'/'점검' 기준 (양수, 예: 15, 25)
  WarnSurgePct, AlertSurgePct           <- 5거래일 급등 '주의'/'점검' 기준 (양수, 예: 15, 30)
  Sma200Alert                           <- Y 이면 200일선 점검 (근접=주의, 종가 이탈=점검)
  LastAlert                             <- 이 스크립트가 기록 (사람이 고치지 않음)
  빈 칸인 기준은 쓰지 않는다.
  메일에는 참고 정보로 RSI(14일), 50일선 대비 위치, 거래량 배수(직전 20거래일 평균 대비)가 함께 실린다.
  이 둘은 알림 조건이 아니라 판단 재료이며, 시트 설정은 필요 없다.

환경변수
  GSHEET_ID, GOOGLE_APPLICATION_CREDENTIALS            (시트)
  EMAIL_SENDER, EMAIL_PASSWORD, EMAIL_RECEIVER,
  SMTP_HOST(기본 smtp.gmail.com), SMTP_PORT(기본 587)  (메일)
  DRY_RUN=1        메일·시트 기록 없이 결과만 출력
  BASELINE_ONLY=1  메일은 보내지 않고 현재 단계만 LastAlert 에 기록 (처음 한 번 실행용)
  FORCE_RUN=1      주말에도 실행

중요: 이 알림은 '가격이 정해둔 기준에 걸렸다'는 사실만 알린다. 매수·매도 신호가 아니다.
"""
import html as _html
import os
import re
import smtplib
import sys
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

SHEET_NAME = os.environ.get("THESIS_SHEET", "Thesis")
BARS_52W = 252          # 52주 고점 계산에 쓰는 거래일 수 (기존 리포트의 기술지표와 같음)
SURGE_DAYS = 5          # 급등 판단 기간(거래일)
SMA_NEAR_PCT = 3.0      # 200일선 위로 이 % 이내면 '주의'
RSI_PERIOD = 14         # 참고용 RSI 기간 (기존 리포트의 기술지표와 같음)
VOL_WINDOW = 20         # 참고용 거래량 비교 기준: 직전 20거래일 평균
STALE_DAYS = 4          # 마지막 일봉이 이보다 오래되면 시세 갱신 지연으로 보고 건너뜀

KINDS = ("dd", "su", "sma")
KIND_LABEL = {"dd": "고점 대비 하락", "su": f"{SURGE_DAYS}거래일 급등", "sma": "200일선"}
LEVEL_LABEL = {1: "주의", 2: "점검"}
# 보유자 기준: 나쁜 소식(하락)=주황, 좋은 소식(급등)=초록. 색만으로 구분하지 않도록 ▲/▼도 함께 표시한다.
COLOR_BAD, COLOR_GOOD = "#e65100", "#2e7d32"
KIND_DIR = {"dd": ("▼", COLOR_BAD), "su": ("▲", COLOR_GOOD), "sma": ("▼", COLOR_BAD)}


# ---------------------------------------------------------------- 작은 유틸
def _norm_header(h):
    return re.sub(r"[\s_]+", "", str(h)).lower()


def parse_num(v):
    """'15', '15%', ' 25 ' -> float. 비었거나 숫자가 아니면 None."""
    s = str(v).strip().replace("%", "").replace(",", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_flag(v):
    return str(v).strip().lower() in ("y", "yes", "true", "1", "o", "ㅇ")


# ---------------------------------------------------------------- 계산
def rsi_wilder(closes, period=RSI_PERIOD):
    """Wilder 방식 RSI. 데이터가 period+1개 미만이면 None. (참고용 값, 알림 조건에는 쓰지 않음)"""
    if len(closes) < period + 1:
        return None
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
    if avg_l == 0:
        return 100.0
    rs = avg_g / avg_l
    return 100.0 - 100.0 / (1.0 + rs)


def volume_ratio(volumes, window=VOL_WINDOW):
    """마지막 날 거래량 / 직전 window일 평균 거래량. 계산 불가면 None. (참고용)"""
    if not volumes:
        return None
    v = []
    for x in volumes:
        try:
            f = float(x)
        except (TypeError, ValueError):
            continue
        v.append(f)
    if len(v) < window + 1:
        return None
    base = sum(v[-1 - window:-1]) / window
    if base <= 0:
        return None
    return v[-1] / base


def compute_signals(closes, volumes=None):
    """종가 리스트(오래된 것 -> 최근)로 지표 계산. 데이터가 너무 적으면 None."""
    c = []
    for x in closes:
        try:
            f = float(x)
        except (TypeError, ValueError):
            continue
        if f > 0:
            c.append(f)
    if len(c) < SURGE_DAYS + 2:
        return None
    last = c[-1]
    hi = max(c[-BARS_52W:])
    sig = {
        "last": last,
        "hi52": hi,
        "from_hi": (last / hi - 1.0) * 100.0,           # 음수 = 고점보다 낮음
        "surge": (last / c[-1 - SURGE_DAYS] - 1.0) * 100.0,
        "sma200": None,
        "vs_sma200": None,
        "sma50": None,
        "vs_sma50": None,
        "bars": len(c),
        "rsi": rsi_wilder(c),
        "vol_ratio": volume_ratio(volumes),
    }
    if len(c) >= 50:
        sma50 = sum(c[-50:]) / 50.0
        sig["sma50"] = sma50
        sig["vs_sma50"] = (last / sma50 - 1.0) * 100.0
    if len(c) >= 200:
        sma = sum(c[-200:]) / 200.0
        sig["sma200"] = sma
        sig["vs_sma200"] = (last / sma - 1.0) * 100.0
    return sig


def _level(value, warn, alert):
    """value가 warn/alert 이상이면 1/2. 기준이 None이면 그 단계는 쓰지 않는다."""
    if alert is not None and value >= alert:
        return 2
    if warn is not None and value >= warn:
        return 1
    return 0


def evaluate(rule, sig):
    """종목 한 줄의 기준과 지표로 단계(0 없음 / 1 주의 / 2 점검)를 계산한다."""
    lv = {"dd": 0, "su": 0, "sma": 0}
    lv["dd"] = _level(-sig["from_hi"], rule.get("warn_dd"), rule.get("alert_dd"))
    lv["su"] = _level(sig["surge"], rule.get("warn_su"), rule.get("alert_su"))
    if rule.get("sma_on") and sig.get("sma200") is not None:
        if sig["last"] < sig["sma200"]:
            lv["sma"] = 2
        elif sig["vs_sma200"] <= SMA_NEAR_PCT:
            lv["sma"] = 1
    return lv


# ---------------------------------------------------------------- 상태(LastAlert)
def parse_state(text):
    """'dd=2;su=0;sma=1;date=2026-12-21' -> ({'dd':2,'su':0,'sma':1}, '2026-12-21')"""
    lv = {k: 0 for k in KINDS}
    date = ""
    for part in str(text).split(";"):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k, v = k.strip().lower(), v.strip()
        if k in lv:
            try:
                lv[k] = max(0, min(2, int(v)))
            except ValueError:
                pass
        elif k == "date":
            date = v
    return lv, date


def format_state(levels, date):
    return ";".join(f"{k}={levels.get(k, 0)}" for k in KINDS) + f";date={date}"


def new_alerts(prev, cur):
    """이전 단계보다 '올라간' 종류만 알림 대상. 같거나 내려가면 알리지 않고 상태만 갱신한다."""
    return {k: cur[k] for k in KINDS if cur[k] > prev.get(k, 0)}


# ---------------------------------------------------------------- 시트 해석
def read_rules(values):
    """get_all_values() 결과 -> (규칙 목록, 열 위치 dict, 경고 목록)"""
    warns = []
    if not values:
        return [], {}, ["Thesis 탭이 비어 있습니다."]
    header = [_norm_header(h) for h in values[0]]
    col = {h: i for i, h in enumerate(header) if h}
    if "ticker" not in col:
        return [], col, ["Thesis 탭에 Ticker 열이 없습니다."]
    if "lastalert" not in col:
        return [], col, ["Thesis 탭에 LastAlert 열이 없어 중복 알림을 막을 수 없습니다. 열을 추가한 뒤 다시 실행하세요."]

    def cell(row, name):
        i = col.get(name)
        return row[i] if i is not None and i < len(row) else ""

    rules = []
    for row_no, row in enumerate(values[1:], start=2):
        t = str(cell(row, "ticker")).strip().upper()
        if not t:
            continue
        rule = {
            "ticker": t,
            "row": row_no,
            "warn_dd": parse_num(cell(row, "warndrawdownpct")),
            "alert_dd": parse_num(cell(row, "alertdrawdownpct")),
            "warn_su": parse_num(cell(row, "warnsurgepct")),
            "alert_su": parse_num(cell(row, "alertsurgepct")),
            "sma_on": parse_flag(cell(row, "sma200alert")),
            "state": cell(row, "lastalert"),
            "thesis": str(cell(row, "thesis")).strip(),
            "invalid": str(cell(row, "invalidatedif")).strip(),
        }
        if not any([rule["warn_dd"], rule["alert_dd"], rule["warn_su"], rule["alert_su"], rule["sma_on"]]):
            continue  # 기준이 하나도 없으면 건너뜀
        rules.append(rule)
    return rules, col, warns


def process(values, fetch_fn, today):
    """핵심 로직. 시트 값을 받아 (알림 목록, 상태 갱신 목록, 경고 목록)을 돌려준다.
    fetch_fn(ticker) -> (종가 리스트, 마지막 일봉 날짜[, 거래량 리스트])   예외를 던지면 그 종목만 건너뛴다."""
    rules, col, warns = read_rules(values)
    alerts, updates = [], []
    for r in rules:
        t = r["ticker"]
        try:
            got = fetch_fn(t)
            closes, last_date = got[0], got[1]
            volumes = got[2] if len(got) > 2 else None
        except Exception as e:  # noqa: BLE001  종목 하나의 실패가 전체를 막지 않게
            warns.append(f"{t}: 시세를 가져오지 못했습니다 ({type(e).__name__}).")
            continue
        if last_date is not None and (today - last_date).days > STALE_DAYS:
            warns.append(f"{t}: 마지막 일봉이 {last_date}라 시세 갱신 지연으로 보고 건너뜁니다.")
            continue
        sig = compute_signals(closes, volumes)
        if sig is None:
            warns.append(f"{t}: 일봉 데이터가 부족해 건너뜁니다.")
            continue
        if r["sma_on"] and sig["sma200"] is None:
            warns.append(f"{t}: 일봉이 200개 미만이라 200일선은 건너뜁니다.")
        cur = evaluate(r, sig)
        prev, _ = parse_state(r["state"])
        fired = new_alerts(prev, cur)
        updates.append((r["row"], col["lastalert"] + 1, format_state(cur, str(today))))
        for k, lvl in fired.items():
            alerts.append({"ticker": t, "kind": k, "level": lvl, "sig": sig,
                           "thesis": r["thesis"], "invalid": r["invalid"]})
    return alerts, updates, warns


# ---------------------------------------------------------------- 메일
def _detail(a):
    s, k, lvl = a["sig"], a["kind"], a["level"]
    if k == "dd":
        return f"52주 고점 {s['hi52']:,.2f} 대비 {s['from_hi']:.1f}% (현재가 {s['last']:,.2f})"
    if k == "su":
        return f"최근 {SURGE_DAYS}거래일 {s['surge']:+.1f}% (현재가 {s['last']:,.2f})"
    if lvl == 2:
        return f"종가 {s['last']:,.2f}가 200일선 {s['sma200']:,.2f} 아래 ({s['vs_sma200']:+.1f}%)"
    return f"종가 {s['last']:,.2f}가 200일선 {s['sma200']:,.2f}에 {s['vs_sma200']:.1f}% 이내로 접근"


SMA50_FLAT_PCT = 1.0    # 50일선과의 차이가 이 % 미만이면 '보합'으로 보고 긍정/부정을 매기지 않음 (임의 기준)
RSI_WEIGHT = 1          # RSI 과매수(70 이상) -점, 과매도(30 이하) +점. 0으로 두면 점수에서 제외 (전통적 해석을 따른 임의 기준)
VOL_HIGH = 2.0          # 거래량 배수가 이 이상이면 '많음' (이 스크립트의 임의 기준, 근거 있는 값 아님)
VOL_LOW = 0.7           # 이 이하이면 '적음' (동일)


COLOR_NEUTRAL = "#757575"


def _span(text, color=None, bold=False):
    style = []
    if color:
        style.append(f"color:{color}")
    if bold:
        style.append("font-weight:bold")
    t = _html.escape(text)
    return f"<span style='{';'.join(style)}'>{t}</span>" if style else t


def signal_score(sig, kinds):
    """종합 점수와 항목별 가감점. 반환: (합계, [(이름, 점수), ...]) - 점수가 0인 항목도 포함해 근거를 보여준다."""
    v50 = sig.get("vs_sma50")
    trend = 0 if (v50 is None or abs(v50) < SMA50_FLAT_PCT) else (1 if v50 > 0 else -1)
    direction = 0
    if kinds & {"dd", "sma"}:
        direction -= 1
    if "su" in kinds:
        direction += 1
    items = [("50일선", trend), ("알림", direction)]
    rsi = sig.get("rsi")
    rsi_pts = 0
    if rsi is not None and RSI_WEIGHT:
        if rsi >= 70:
            rsi_pts = -RSI_WEIGHT
        elif rsi <= 30:
            rsi_pts = RSI_WEIGHT
    items.append(("RSI", rsi_pts))
    vr = sig.get("vol_ratio")
    vol_pts = (direction or trend) if (vr is not None and vr >= VOL_HIGH) else 0
    items.append(("거래량", vol_pts))
    return sum(pt for _, pt in items), items


def signal_label(sig, kinds):
    """투자 입장에서 본 종합 신호: (라벨, 색, 설명). 규칙 기반이며 판단·추천이 아니다.
    점수 = 50일선 위(+1)/아래(-1) + 하락·200일선 알림(-1)/급등 알림(+1) + RSI 과매도(+1)/과매수(-1) + 거래량 많음(2배 이상)이면 같은 방향 가산.
    합계 +1 이상 긍정적, -1 이하 부정적, 0 혼조."""
    score, _ = signal_score(sig, kinds)
    if sig.get("vs_sma50") is None and not kinds:
        return "판단 보류", COLOR_NEUTRAL, "지표 데이터가 부족합니다"
    if score >= 1:
        return "긍정적", COLOR_GOOD, "강세 쪽 신호"
    if score <= -1:
        return "부정적", COLOR_BAD, "약세 쪽 신호"
    return "혼조", COLOR_NEUTRAL, "신호가 엇갈림"


def synthesize_html(sig, kinds):
    """참고 지표(RSI, 50일선, 거래량)와 알림 종류를 묶은 종합 칸의 HTML. 판단·추천이 아니라 지표 상태 요약이다."""
    label, color, desc = signal_label(sig, kinds)
    score, items = signal_score(sig, kinds)
    head = _span(f"● {label} ({desc}) 점수 {score:+d}", color, bold=True)
    breakdown = " ".join(f"{n} {pt:+d}" if pt else f"{n} 0" for n, pt in items)
    head += "<br>" + _span(f"점수 내역: {breakdown}", COLOR_NEUTRAL)
    parts = []
    rsi = sig.get("rsi")
    if rsi is not None:
        zone = "과매수" if rsi >= 70 else "과매도" if rsi <= 30 else "중립"
        parts.append(_span(f"RSI {rsi:.0f} {zone}", None, bold=(zone != "중립")))
    v50 = sig.get("vs_sma50")
    if v50 is not None:
        if abs(v50) < SMA50_FLAT_PCT:
            c, w = COLOR_NEUTRAL, "보합"
        else:
            c, w = (COLOR_GOOD, "긍정") if v50 > 0 else (COLOR_BAD, "부정")
        parts.append(_span(f"50일선 {'위' if v50 >= 0 else '아래'} {abs(v50):.1f}% ({w})", c, bold=True))
    vr = sig.get("vol_ratio")
    vtxt = None
    if vr is not None:
        vtxt = "많음" if vr >= VOL_HIGH else "적음" if vr <= VOL_LOW else "평소 수준"
        parts.append(_span(f"거래량 {vr:.1f}배({vtxt})"))
    down = bool(kinds & {"dd", "sma"})
    up = "su" in kinds
    notes = []
    if down and vtxt == "많음":
        notes.append("하락에 거래량이 실려 있어 매도세가 강했을 수 있습니다")
    elif down and vtxt == "적음":
        notes.append("거래량이 적어 하락의 강도는 약했을 수 있습니다")
    if up and vtxt == "많음":
        notes.append("상승에 거래량이 실려 있습니다")
    elif up and vtxt == "적음":
        notes.append("거래량이 적어 상승의 지속성은 확인이 필요합니다")
    if rsi is not None:
        if rsi >= 70:
            notes.append("RSI 과매수여도 강한 추세에서는 오래 유지될 수 있어 그것만으로 꺾임을 뜻하지는 않습니다")
        if rsi <= 30:
            notes.append("RSI 과매도여도 하락 추세에서는 오래 유지될 수 있어 그것만으로 반등을 뜻하지는 않습니다")
    if v50 is not None and down and v50 < 0:
        notes.append("중기 추세(50일선)도 아래에 있습니다")
    html = head
    if parts:
        html += "<br>" + " / ".join(parts)
    if notes:
        html += "<br>" + _html.escape(". ".join(notes) + ".")
    return html


def yahoo_url(ticker, page="chart"):
    """Yahoo Finance 링크. page: 'chart'(차트 화면) 또는 'quote'(시세·뉴스 화면)."""
    from urllib.parse import quote
    return f"https://finance.yahoo.com/{page}/{quote(str(ticker).strip(), safe='')}/"


def translated_url(ticker, page="quote", lang="ko"):
    """Google 번역 프록시(translate.goog)를 거쳐 한국어로 번역된 Yahoo Finance 주소.
    주의: 페이지가 자바스크립트로 그려지면 번역이 비어 보일 수 있다. 원래 링크는 그대로 함께 제공한다."""
    from urllib.parse import quote
    t = quote(str(ticker).strip(), safe="")
    return (f"https://finance-yahoo-com.translate.goog/{page}/{t}/"
            f"?_x_tr_sl=en&_x_tr_tl={lang}&_x_tr_hl={lang}&_x_tr_pto=wapp")


def build_email(alerts, warns, today, market=None):
    esc = _html.escape
    rows = ""
    for a in alerts:
        arrow, color = KIND_DIR[a["kind"]]
        rows += (
            "<tr>"
            f"<td style='padding:6px;border:1px solid #ddd;color:{color}'><b>{arrow} {esc(a['ticker'])}</b></td>"
            f"<td style='padding:6px;border:1px solid #ddd;color:{color}'>{esc(KIND_LABEL[a['kind']])}</td>"
            f"<td style='padding:6px;border:1px solid #ddd;color:{color}'><b>{LEVEL_LABEL[a['level']]}</b></td>"
            f"<td style='padding:6px;border:1px solid #ddd;color:{color}'>{esc(_detail(a))}</td>"
            f"<td style='padding:6px;border:1px solid #ddd'>{esc(a['invalid'] or '(미기재)')}</td>"
            "</tr>"
        )
    ref_rows = ""
    seen = set()
    kinds_by = {}
    for a in alerts:
        kinds_by.setdefault(a["ticker"], set()).add(a["kind"])
    for a in alerts:
        if a["ticker"] in seen:
            continue
        seen.add(a["ticker"])
        s = a["sig"]
        rsi = f"{s['rsi']:.0f}" if s.get("rsi") is not None else "계산 불가"
        vr = f"{s['vol_ratio']:.1f}배" if s.get("vol_ratio") is not None else "계산 불가"
        v50n = s.get("vs_sma50")
        v50 = "계산 불가" if v50n is None else f"{v50n:+.1f}%"
        v50c = (COLOR_NEUTRAL if (v50n is None or abs(v50n) < SMA50_FLAT_PCT)
                else (COLOR_GOOD if v50n > 0 else COLOR_BAD))
        ref_rows += (
            "<tr>"
            f"<td style='padding:6px;border:1px solid #ddd'><b>{esc(a['ticker'])}</b></td>"
            f"<td style='padding:6px;border:1px solid #ddd'>{rsi}</td>"
            f"<td style='padding:6px;border:1px solid #ddd'>{vr}</td>"
            f"<td style='padding:6px;border:1px solid #ddd;color:{v50c};font-weight:bold'>{v50}</td>"
            f"<td style='padding:6px;border:1px solid #ddd'>{synthesize_html(s, kinds_by[a['ticker']])}</td>"
            f"<td style='padding:6px;border:1px solid #ddd'><a href='{yahoo_url(a['ticker'], 'chart')}'>차트</a>"
            f" · <a href='{yahoo_url(a['ticker'], 'quote')}'>시세·뉴스</a>"
            f" · <a href='{translated_url(a['ticker'], 'quote')}'>시세·뉴스(번역)</a></td>"
            "</tr>"
        )
    ref_html = (
        "<p style='margin-bottom:4px'><b>참고 정보</b> (알림 조건이 아니라 판단 재료입니다)</p>"
        "<table style='border-collapse:collapse'>"
        "<tr style='background:#f5f5f5'><th style='padding:6px;border:1px solid #ddd'>종목</th>"
        f"<th style='padding:6px;border:1px solid #ddd'>RSI({RSI_PERIOD}일)</th>"
        f"<th style='padding:6px;border:1px solid #ddd'>거래량(직전 {VOL_WINDOW}일 평균 대비)</th>"
        "<th style='padding:6px;border:1px solid #ddd'>50일선 대비</th>"
        "<th style='padding:6px;border:1px solid #ddd'>종합 (자동 요약)</th>"
        "<th style='padding:6px;border:1px solid #ddd'>Yahoo Finance</th></tr>"
        f"{ref_rows}</table>"
    )
    market_html = ""
    if market:
        items = "".join(
            f"<li><b>{esc(k)}</b>: <span style='color:{c};font-weight:bold'>{esc(v)}</span></li>"
            for k, v, c in market)
        market_html = (
            "<p style='margin-bottom:4px'><b>시장 배경</b> (참고용, 종합 신호 점수에는 반영하지 않음)</p>"
            "<p style='margin:0 0 4px 0;color:#757575;font-size:12px'>색 기준(이 스크립트의 임의 기준): 지수는 이동평균 위 초록·아래 주황(차이 1% 미만 회색), VIX는 20 미만 초록·30 이상 주황, CAPE는 자료 평균 이하 초록·평균의 1.5배 이상 주황. 회색은 중립이거나 비교 기준이 없는 항목입니다.</p>"
            f"<ul style='margin-top:0'>{items}</ul>"
        )
    warn_html = ""
    if warns:
        warn_html = "<p style='color:#757575'>참고: " + esc(" / ".join(warns)) + "</p>"
    body = (
        "<div style='font-family:sans-serif;font-size:14px'>"
        f"<h3>가격 기준 알림 ({esc(str(today))})</h3>"
        "<table style='border-collapse:collapse'>"
        "<tr style='background:#f5f5f5'><th style='padding:6px;border:1px solid #ddd'>종목</th>"
        "<th style='padding:6px;border:1px solid #ddd'>종류</th>"
        "<th style='padding:6px;border:1px solid #ddd'>단계</th>"
        "<th style='padding:6px;border:1px solid #ddd'>수치</th>"
        "<th style='padding:6px;border:1px solid #ddd'>내가 적어둔 '틀렸다고 볼 조건'</th></tr>"
        f"{rows}</table>"
        f"{ref_html}"
        f"{market_html}"
        "<p><span style='color:#2e7d32'>초록 ▲</span>은 상승(좋은 변화), <span style='color:#e65100'>주황 ▼</span>은 하락(주의할 변화) 알림입니다.</p><p style='color:#757575'>종합 신호 규칙(이 스크립트의 임의 기준): 50일선 위 +1·아래 -1(차이 1% 미만은 보합 0), 하락·200일선 알림 -1·급등 알림 +1, RSI 과매도(30 이하) +1·과매수(70 이상) -1, 거래량 2배 이상이면 같은 방향으로 한 번 더 가산. 합계 +1 이상 긍정적, -1 이하 부정적, 0 혼조. RSI 70 이상 과매수, 30 이하 과매도(일반적 기준). 판단이나 추천이 아닙니다. 거래량 많음(2배 이상)·적음(0.7배 이하) 구분도 임의 기준입니다.</p><p>이 알림은 가격이 정해둔 기준에 걸렸다는 사실만 알립니다. 매수·매도 신호가 아닙니다. "
        "보유 이유(Thesis)가 아직 유효한지 뉴스·공시로 확인하는 계기로 쓰세요.</p>"
        f"{warn_html}</div>"
    )
    tickers = sorted({a["ticker"] for a in alerts})
    subject = f"[가격 알림] {tickers[0]}" + (f" 외 {len(tickers) - 1}종목" if len(tickers) > 1 else "")
    return subject, body


def send_email_html(subject, html_body):
    sender = os.environ.get("EMAIL_SENDER")
    password = os.environ.get("EMAIL_PASSWORD")
    receiver = os.environ.get("EMAIL_RECEIVER")
    host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    port = int(os.environ.get("SMTP_PORT", "587"))
    missing = [n for n, v in (("EMAIL_SENDER", sender), ("EMAIL_PASSWORD", password),
                              ("EMAIL_RECEIVER", receiver)) if not v]
    if missing:
        print("⚠️ 메일 설정이 비어 있어 보내지 않았습니다. 비어 있는 시크릿:", ", ".join(missing))
        return False
    msg = MIMEMultipart("alternative")
    msg["Subject"], msg["From"], msg["To"] = subject, sender, receiver
    msg.attach(MIMEText(html_body, "html", _charset="utf-8"))
    try:
        with smtplib.SMTP(host, port) as server:
            server.starttls()
            server.login(sender, password)
            server.sendmail(sender, receiver, msg.as_string())
        print("✅ 알림 메일 발송:", receiver)
        return True
    except Exception as e:  # noqa: BLE001
        print("❌ 메일 발송 실패:", type(e).__name__, str(e)[:200])
        return False



# ---------------------------------------------------------------- 시장 배경 (표시 전용, 종합 신호 점수에는 넣지 않음)
CAPE_CSV_URL = "https://datahub.io/core/s-and-p-500/_r/-/data/data.csv"   # 쉴러 데이터(월별). 컬럼 PE10 = CAPE


def _sma_pos(closes, n):
    if len(closes) < n:
        return None
    m = sum(closes[-n:]) / n
    return (closes[-1] / m - 1) * 100


def parse_cape_csv(text):
    """CSV 텍스트에서 (마지막 유효 CAPE, 날짜, 역대 평균). 0 또는 빈칸은 '값 없음'으로 보고 건너뛴다."""
    import csv
    import io
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return None
    head = [h.strip().lower() for h in rows[0]]
    if "pe10" not in head:
        return None
    ci = head.index("pe10")
    vals = []
    for r in rows[1:]:
        if len(r) <= ci:
            continue
        v = parse_num(r[ci])
        if v is not None and v > 0:
            vals.append((r[0].strip(), v))
    if not vals:
        return None
    avg = sum(v for _, v in vals) / len(vals)
    return vals[-1][1], vals[-1][0], avg


VIX_CALM = 20.0         # 이 값 미만이면 안정(초록), 이상 VIX_FEAR 미만이면 보통(회색) - 이 스크립트의 임의 기준
VIX_FEAR = 30.0         # 이 값 이상이면 불안(주황)
CAPE_HIGH_X = 1.5       # CAPE가 자료 평균의 이 배수 이상이면 높음(주황), 평균 이하면 낮음(초록)


def _pos_color(pct):
    """이동평균 대비 위치 색: 위 초록, 아래 주황, 1% 미만 차이는 회색."""
    if pct is None or abs(pct) < SMA50_FLAT_PCT:
        return COLOR_NEUTRAL
    return COLOR_GOOD if pct > 0 else COLOR_BAD


def _fetch_text(url, timeout=20):
    import urllib.request
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def market_context(fetch_fn=None, text_fn=None, info_fn=None):
    """시장 배경 줄 목록 [(라벨, 문장)]. 항목마다 따로 시도하고, 못 읽은 항목은 조용히 뺀다(로그에만 남김)."""
    fetch_fn = fetch_fn or fetch_closes
    text_fn = text_fn or _fetch_text
    out = []

    for name, tk in (("S&P 500", "^GSPC"), ("나스닥", "^IXIC")):
        try:
            closes = fetch_fn(tk)[0]
            p50, p200 = _sma_pos(closes, 50), _sma_pos(closes, 200)
            if p50 is None and p200 is None:
                raise ValueError("데이터 부족")
            parts = []
            if p50 is not None:
                parts.append(f"50일선 대비 {p50:+.1f}%")
            if p200 is not None:
                parts.append(f"200일선 대비 {p200:+.1f}%")
            ref = p200 if p200 is not None else p50      # 큰 추세(200일선)를 우선 색 기준으로
            tag = {COLOR_GOOD: "추세 위", COLOR_BAD: "추세 아래", COLOR_NEUTRAL: "추세 근처"}[_pos_color(ref)]
            out.append((name, f"{tag} - " + ", ".join(parts), _pos_color(ref)))
        except Exception as e:
            print(f"ℹ️ 시장 배경 {name} 생략: {type(e).__name__} {str(e)[:100]}")

    try:
        closes = fetch_fn("^VIX")[0]
        v = closes[-1]
        if v < VIX_CALM:
            tag, col = "안정", COLOR_GOOD
        elif v < VIX_FEAR:
            tag, col = "보통", COLOR_NEUTRAL
        else:
            tag, col = "불안", COLOR_BAD
        out.append(("VIX", f"{tag} - {v:.1f} (장기 평균은 대략 20 안팎으로 알려져 있음)", col))
    except Exception as e:
        print(f"ℹ️ 시장 배경 VIX 생략: {type(e).__name__} {str(e)[:100]}")

    try:
        closes = fetch_fn("^TNX")[0]
        out.append(("미 10년 금리", f"{closes[-1]:.2f}% (좋고 나쁨이 한쪽으로 정해지지 않아 색을 칠하지 않음)", COLOR_NEUTRAL))
    except Exception as e:
        print(f"ℹ️ 시장 배경 10년 금리 생략: {type(e).__name__} {str(e)[:100]}")

    try:
        got = parse_cape_csv(text_fn(CAPE_CSV_URL))
        if not got:
            raise ValueError("PE10 값을 찾지 못함")
        cur, date, avg = got
        x = cur / avg
        if x >= CAPE_HIGH_X:
            tag, col = "평균보다 높음", COLOR_BAD
        elif x <= 1.0:
            tag, col = "평균 이하", COLOR_GOOD
        else:
            tag, col = "평균보다 다소 높음", COLOR_NEUTRAL
        out.append(("쉴러 CAPE", f"{tag} - {cur:.1f} ({date} 기준 월별 자료, 이 자료 전체 기간 평균 {avg:.1f}의 {x:.2f}배)", col))
    except Exception as e:
        print(f"ℹ️ 시장 배경 CAPE 생략: {type(e).__name__} {str(e)[:100]}")

    try:
        if info_fn is None:
            import yfinance as yf
            info_fn = lambda: (yf.Ticker("SPY").info or {})
        info = info_fn()
        fpe, tpe = parse_num(info.get("forwardPE")), parse_num(info.get("trailingPE"))
        if fpe:
            out.append(("SPY 선행 P/E", f"{fpe:.1f} (야후 제공값, 출처마다 계산 방식이 달라 다른 사이트 수치와 직접 비교 불가. 비교할 과거 기준이 없어 색을 칠하지 않음)", COLOR_NEUTRAL))
        elif tpe:
            out.append(("SPY 후행 P/E", f"{tpe:.1f} (야후 제공값, 선행 P/E는 제공되지 않음. 비교할 과거 기준이 없어 색을 칠하지 않음)", COLOR_NEUTRAL))
        else:
            print("ℹ️ 시장 배경 SPY P/E 생략: 야후가 값을 주지 않음")
    except Exception as e:
        print(f"ℹ️ 시장 배경 SPY P/E 생략: {type(e).__name__} {str(e)[:100]}")
    return out


# ---------------------------------------------------------------- 외부 연결
def fetch_closes(ticker, period="2y"):
    import yfinance as yf
    df = yf.Ticker(ticker).history(period=period).dropna(subset=["Close"])
    if df.empty:
        raise ValueError("no data")
    vols = [float(x) for x in df["Volume"].fillna(0).tolist()] if "Volume" in df else None
    return [float(x) for x in df["Close"].tolist()], df.index[-1].date(), vols


def open_sheet():
    import gspread
    from oauth2client.service_account import ServiceAccountCredentials
    keyfile = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    gs_id = os.environ.get("GSHEET_ID")
    if not keyfile or not gs_id:
        raise EnvironmentError("GOOGLE_APPLICATION_CREDENTIALS 또는 GSHEET_ID 가 설정되어 있지 않습니다.")
    scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
    creds = ServiceAccountCredentials.from_json_keyfile_name(keyfile, scope)
    return gspread.authorize(creds).open_by_key(gs_id)


def main():
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("America/New_York"))
    today = now.date()
    dry = os.environ.get("DRY_RUN") == "1"
    baseline = os.environ.get("BASELINE_ONLY") == "1"
    if today.weekday() >= 5 and os.environ.get("FORCE_RUN") != "1":
        print("주말이라 건너뜁니다.")
        return 0

    ws = open_sheet().worksheet(SHEET_NAME)
    values = ws.get_all_values()
    alerts, updates, warns = process(values, fetch_closes, today)

    for w in warns:
        print("⚠️", w)
    print(f"점검한 종목 {len(updates)}개, 새 알림 {len(alerts)}건")

    mail_failed = False
    if not alerts:
        print("ℹ️ 새로 올라간 알림 단계가 없어 메일을 보내지 않았습니다.")
    elif baseline:
        print(f"ℹ️ BASELINE_ONLY=1 이라 메일을 보내지 않고 상태만 기록합니다. (새 알림 {len(alerts)}건 무시)")
    else:
        market = market_context()
        subject, body = build_email(alerts, warns, today, market)
        if dry:
            print("[DRY_RUN] 메일 제목:", subject)
            for a in alerts:
                print("  -", a["ticker"], KIND_LABEL[a["kind"]], LEVEL_LABEL[a["level"]], _detail(a))
        else:
            mail_failed = not send_email_html(subject, body)

    if not dry and not mail_failed:   # 메일이 실패하면 상태를 기록하지 않아 다음 실행에서 다시 시도한다
        for row, col, text in updates:
            ws.update_cell(row, col, text)
    if mail_failed:
        print("❌ 메일이 발송되지 않았습니다. 위 로그의 원인을 확인하세요. (상태를 기록하지 않았으므로 다음 실행에서 다시 시도합니다)")
        return 1
    # 점검 대상이 있는데 전부 실패했다면 워크플로가 실패로 보이게 한다.
    if warns and not updates and any("가져오지" in w for w in warns):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
