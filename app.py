import time as _time
_IMPORT_T0 = _time.monotonic()   # import 비용을 재려고 제일 먼저 잡는다

import csv
import datetime as dt
import json
import os
import re
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import ai_analysis
import analyst_digest
import analyst_targets
import contract_outlook
import disclosure
import financial_digest
import fnguide
import hbm
import signal_lab
import signal_ledger
import over_market as om
from bs4 import BeautifulSoup
from google import genai
from plotly.subplots import make_subplots
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
from wordcloud import WordCloud

import ai_inputs
import ai_report
from ai_inputs import (
    ADR_HOST_TICKER,
    ADR_SHARE_RATIO,
    BIGTECH_CIKS,
    CONSENSUS_LOG,
    DC_GALLERY_ID,
    DC_GALLERY_VIEW_URL,
    DC_HEADERS,
    DECLINE_DRAWDOWN_THRESHOLD,
    DECLINE_HORIZON,
    DECLINE_PATTERN_VOL_WINDOW,
    DECLINE_PATTERN_WINDOW,
    DEFAULT_COMMUNITY_POST_COUNT,
    DEFAULT_LOOKBACK_DAYS,
    DEFAULT_TICKER,
    FLOW_BACKTEST_DAYS,
    INVESTOR_COLUMNS,
    NEGATIVE_KEYWORDS,
    OVERHEAT_DEFAULT_HORIZON,
    OVERHEAT_DEFAULT_MA_WINDOW,
    OVERHEAT_DEFAULT_THRESHOLD,
    OVERHEAT_QUANTILES,
    overheat_summary_text,
    POSITIVE_KEYWORDS,
    RALLY_DRAWDOWN_THRESHOLD,
    RALLY_HORIZON,
    RALLY_PATTERN_VOL_WINDOW,
    RALLY_PATTERN_WINDOW,
    YAHOO_CHART_URL,
    YAHOO_SYMBOLS,
    backtest_flow_signal,
    backtest_signal,
    build_community_summary,
    build_composite_dataset,
    build_quant_signal_summary,
    calc_slope,
    classify_sentiment,
    compute_composite,
    compute_flow_signal,
    fetch_adr_baseline,
    fetch_adr_quote,
    fetch_analyst_reports,
    fetch_backtest_history,
    fetch_backtest_history_live,
    fetch_long_history_live,
    fetch_bigtech_capex,
    fetch_community_posts,
    fetch_current_price,
    fetch_daily_ohlcv,
    fetch_dc_gallery_posts,
    fetch_dram_chip_prices,
    fetch_dram_module_prices,
    fetch_fnguide_page,
    fetch_foreign_desk,
    fetch_holding_anchor,
    fetch_futures_foreign_history,
    fetch_futures_foreign_history_live,
    fetch_intraday_price,
    fetch_investor_daily_kis,
    fetch_investor_estimate,
    fetch_investor_netbuy,
    fetch_latest_bars,
    fetch_latest_futures_bars,
    fetch_short_balance,
    fetch_stock_snapshot,
    fetch_target_price_history,
    fetch_yahoo_history,
    forward_max_drawdown,
    forward_max_gain,
    load_over_market_ticks,
    run_futures_decline_backtest,
    two_proportion_ztest,
)
# 밑줄로 시작하는 이름은 from ... import *가 가져오지 않는다. 화면이 쓰는 것만 따로.
from ai_inputs import (  # noqa: F401
    _TAB_SUMMARY_UNSET,
    _call_gemini,
    _consensus_log,
    _fetch_adr_bars,
    _fetch_dram_soup,
    _fetch_trend_page,
    _korea_session_now,
    _level_slope,
    _rolling_slope,
    _signed_pct,
    _to_number,
)

# 장중 화면에 걸린 셋(intraday 10초 · market_flow 20초 · foreign_desk 20초)은
# 프래그먼트가 5초마다 다시 그리는 것과 짝을 이룬다. ttl이 그리기 주기보다 길면
# 화면만 다시 그려지고 값은 묵은 채로 남는다. 5초까지 더 낮추지 않은 이유는 이 출처들이
# 실제로 1~2분마다 갱신돼서, 더 자주 찔러도 새 값은 안 오고 네이버 요청 수만 는다.
# ai_inputs는 캐시를 걸지 않는다 — 수집기에서는 캐시가 의미가 없고, streamlit을
# import하지도 않기 때문이다. 화면 쪽 반응성은 여기서 같은 ttl로 다시 씌워 되살린다.
# 이 표의 ttl은 예전에 각 함수 위에 붙어 있던 데코레이터를 그대로 옮긴 것이다.
_CACHED = {
    '_fetch_board_page': dict(ttl=1800, show_spinner="불러오는 중..."),
    '_fetch_dram_soup': dict(ttl=3600, show_spinner="불러오는 중..."),
    # 시세·그래프 두 곳이 부르는 야후 분봉. 캐시가 없으면 5초 화면 조각이 돌 때마다
    # 새로 받았다. 90초면 프리/애프터장 움직임을 따라가기에 충분하다.
    '_fetch_adr_bars': dict(ttl=90, show_spinner=False),
    'fetch_adr_baseline': dict(ttl=3600, show_spinner=False),
    # 위 _fetch_adr_bars가 캐시되므로 이건 값 조립만 한다. 120초로 늘려도 체감 차이가 없다.
    'fetch_adr_quote': dict(ttl=120, show_spinner=False),
    'fetch_analyst_reports': dict(ttl=900, show_spinner="불러오는 중..."),
    'fetch_backtest_history': dict(ttl=24 * 3600, show_spinner="불러오는 중..."),
    'fetch_bigtech_capex': dict(ttl=24 * 3600, show_spinner="불러오는 중..."),
    'fetch_community_posts': dict(ttl=1800, show_spinner="불러오는 중..."),
    'fetch_current_price': dict(ttl=5, show_spinner="불러오는 중..."),
    'fetch_daily_ohlcv': dict(ttl=600, show_spinner=False),
    'fetch_dc_gallery_posts': dict(ttl=1800, show_spinner="불러오는 중..."),
    'fetch_disclosures': dict(ttl=1800, show_spinner="공시 수집 중..."),
    'fetch_dram_chip_prices': dict(ttl=3600, show_spinner="불러오는 중..."),
    'fetch_dram_module_prices': dict(ttl=3600, show_spinner="불러오는 중..."),
    'fetch_earnings_calendar': dict(ttl=6 * 3600, show_spinner=False),
    'fetch_fnguide_page': dict(ttl=6 * 3600, show_spinner="재무 데이터를 가져오는 중..."),
    'fetch_foreign_desk': dict(ttl=20, show_spinner=False),
    'fetch_foreign_hold_ratio': dict(ttl=600, show_spinner=False),
    # 외국인 보유율 장기 복원의 기준점(KIS 2회 호출). 하루에 몇 번 안 바뀌는 값이라 10분이면 넉넉하다.
    'fetch_holding_anchor': dict(ttl=600, show_spinner=False),
    # 코스피200 선물 외국인 이력. 티커와 무관한 시장 전체 지표라 하루 한 번이면 충분하다.
    'fetch_futures_foreign_history': dict(ttl=24 * 3600, show_spinner="불러오는 중..."),
    'fetch_intraday_price': dict(ttl=10, show_spinner="불러오는 중..."),
    # 한 번 그릴 때 수급 현황·가격 과열도 탭이 서로 다른 곳에서 3번쯤 부른다(호출당 0.3~0.5초: 파일 + 최근 봉 + KIS 확정 수급
    # 덧씌우기). 20초면 같은 렌더 안의 중복만 걷어내고, 새 값이 20초 넘게 묵지는 않는다. ai_inputs 쪽은 그대로 캐시 없음.
    'fetch_long_history_live': dict(ttl=20, show_spinner=False),
    # 아래 둘은 5초 프래그먼트 안에서 불린다. KIS는 초당 유량 제한이 있고 원자료도
    # 자주 안 바뀌므로(추정 가집계는 하루 몇 회, 일별 확정은 하루 한 번) 넉넉히 잡는다.
    'fetch_investor_estimate': dict(ttl=60, show_spinner=False),
    'fetch_investor_daily_kis': dict(ttl=300, show_spinner=False),
    # 예전엔 매번 네이버를 700일 규모로 직접 훑어서 무거웠기에 1시간을 줬다. 이제 내부가
    # daily_history 파일 우선(가벼움) + fetch_latest_bars(ttl=60)로 바뀌었는데, 이 캐시가
    # 1시간으로 남아 있으면 안쪽이 최신이어도 바깥이 최대 1시간 묵은 결과를 그대로 돌려준다
    # (오늘자 순매수가 몇 시간째 안 보인다는 신고의 원인이었다). 안쪽 최신성 한도(60초)에 맞춘다.
    'fetch_investor_netbuy': dict(ttl=60, show_spinner="불러오는 중..."),
    'fetch_latest_bars': dict(ttl=60, show_spinner="불러오는 중..."),
    # 장중 계속 바뀌는 선물 최근분. 위 fetch_futures_foreign_history와 같은 이유로 짧게.
    'fetch_latest_futures_bars': dict(ttl=60, show_spinner="불러오는 중..."),
    'fetch_macro_summary': dict(ttl=1800, show_spinner=False),
    'fetch_news_with_summary': dict(ttl=1800, show_spinner="불러오는 중..."),
    'fetch_sector_news': dict(ttl=1800, show_spinner="업종·매크로 뉴스 수집 중..."),
    'fetch_stock_snapshot': dict(ttl=1800, show_spinner="불러오는 중..."),
    'fetch_trendforce_news': dict(ttl=6 * 3600, show_spinner="불러오는 중..."),
    # SOX·DXY 야후 일봉. 통합 신호 탭이 쓴다. 값이 하루 단위라 24시간이면 충분하다.
    'fetch_yahoo_history': dict(ttl=24 * 3600, show_spinner="불러오는 중..."),
}
# ai_inputs는 서버 프로세스 안에서 리런 사이에 살아남는 모듈이다. 아래에서 모듈 속성을 캐시본으로 되써 두기 때문에, 리런마다
# 그 속성(이미 캐시본)을 다시 감싸면 래퍼가 리런 수만큼 쌓인다 — 1,000겹이 되는 순간 inspect.unwrap이 'wrapper loop'
# ValueError를 내고 **모든 접속의 화면이 안 그려졌다**(2026-11-22 11:20 KST, 컨테이너 시작 3일 만에. 4분마다 전체 스크립트를
# 돌리는 캐시 예열이 그 시점을 앞당겼다). 그래서 처음 본 원본 함수를 모듈에 보관해 두고 늘 그 원본을 한 번만 감싼다.
_RAW_FUNCS = ai_inputs.__dict__.setdefault("_STREAMLIT_RAW_FUNCS", {})
for _fn_name, _fn_kwargs in _CACHED.items():
    _raw_fn = _RAW_FUNCS.setdefault(_fn_name, getattr(ai_inputs, _fn_name))
    globals()[_fn_name] = st.cache_data(**_fn_kwargs)(_raw_fn)

# fetch_adr_quote는 ai_inputs 안에서 _fetch_adr_bars를 부른다 — 모듈 내부 참조라
# 위에서 씌운 캐시본이 아니라 원본을 탄다. 이 하나만 모듈 네임스페이스에 되써서
# 시세·그래프가 같은 캐시된 응답을 쓰게 한다(이 프로세스에만 적용, 수집기와 무관).
ai_inputs._fetch_adr_bars = globals()["_fetch_adr_bars"]
# 같은 이유로 셋 더: build_composite_dataset은 ai_inputs 안에서 fetch_yahoo_history를,
# fetch_futures_foreign_history_live는 ai_inputs 안에서 fetch_futures_foreign_history·
# fetch_latest_futures_bars를 모듈 내부 참조로 부른다.
ai_inputs.fetch_yahoo_history = globals()["fetch_yahoo_history"]
ai_inputs.fetch_futures_foreign_history = globals()["fetch_futures_foreign_history"]
ai_inputs.fetch_latest_futures_bars = globals()["fetch_latest_futures_bars"]


# ── 콜드 로드 프로파일 ──────────────────────────────────────────────────────
# 전체 스크립트가 처음부터 다시 도는 리런(첫 접속·사이드바 변경·자동 새로고침)마다
# 이 모듈이 위에서부터 재실행되므로, 여기서 잡는 시각이 그 리런의 시작점이다.
# BOOT_PROFILE=1 일 때만 단계별 경과를 stdout(=docker logs)에 남긴다.
_BOOT_T0 = _IMPORT_T0
_BOOT_PROFILE = os.environ.get("BOOT_PROFILE") == "1"


def _boot_lap(label: str) -> None:
    if _BOOT_PROFILE:
        print(f"[boot] +{time.monotonic() - _BOOT_T0:6.2f}s  {label}", flush=True)


_boot_lap(f"import 완료 (import에 {time.monotonic() - _IMPORT_T0:.2f}s)")


def _streamlit_pool(max_workers: int) -> ThreadPoolExecutor:
    """워커 스레드에도 Streamlit 실행 컨텍스트를 붙인 스레드풀.

    워커 안에서 @st.cache_data 함수를 부를 때 컨텍스트가 없으면 호출마다
    'missing ScriptRunContext' 경고가 쏟아지고 캐시 동작도 보장되지 않는다.
    순수 requests/pandas 작업만 던질 때는 굳이 필요 없다.
    """
    ctx = get_script_run_ctx()

    def _attach() -> None:
        add_script_run_ctx(threading.current_thread(), ctx)

    return ThreadPoolExecutor(max_workers=max_workers, initializer=_attach)

# 실시간 갱신 주기. 셋 다 5초다 — 새 값이 생기면 5초 안에 화면에 오른다.
# 셋을 각각 다른 프래그먼트로 둔 것은 주기를 다르게 하려는 게 아니라 **서로 기다리지
# 않게** 하려는 것이다. 한 덩어리였을 때는 차트 요청이 느린 순간 현재가 숫자까지 같이
# 멈췄고, 셋이 한꺼번에 리런되면서 화면 전체가 동시에 흐려졌다.
REFRESH_SEC = 5                 # 현재가 지표
INTRADAY_REFRESH_SEC = 5        # 장중 차트
MARKET_FLOW_REFRESH_SEC = 5     # 종목 투자자 동향(외국계 창구 + 추정·확정 수급)
DEFAULT_STOCK_NAME = "SK하이닉스"
NAVER_SEARCH_URL = "https://ac.stock.naver.com/ac"
MEMORY_SEMICONDUCTOR_TICKERS = {"000660": "SK하이닉스", "005930": "삼성전자"}

ALL_TAB_LABELS = [
    "매매 신호",
    "수급 현황",
    "가격 과열도",
    "선물 경보",
    "통합 신호",
    "수급 약화 경고",
    "수급 강세 신호",
    "DRAM 시세",
    "HBM",
    "빅테크 Capex",
    "재무 데이터",
    "공시",
    "애널리스트",
    "커뮤니티",
    "AI 분석",
]

KOREAN_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "C:/Windows/Fonts/malgun.ttf",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
]
KOREAN_STOPWORDS = {
    "그리고", "그런데", "그래서", "근데", "이거", "저거", "그거", "여기", "저기", "거기",
    "진짜", "완전", "이제", "오늘", "내일", "어제", "우리", "너네", "자기", "이번", "저번",
    "다음", "하고", "해서", "해도", "하지만", "그냥", "조금", "엄청", "너무", "정말",
    "이런", "저런", "그런", "이렇게", "저렇게", "그렇게", "때문", "지금", "아니", "근대",
    "뭐임", "뭐냐", "그럼", "이제는", "습니다", "합니다", "됩니다",
}


DRAM_HISTORY_FILE = os.environ.get("DRAM_HISTORY_FILE", "data/dram_spot_history.csv")



















def _md_safe(text: str) -> str:
    """st.markdown에 넘겨도 글자가 안 깨지게 만든다.

    st.markdown은 $...$ 사이를 LaTeX 수식으로 해석한다. DRAM 현물가를 '$227.500' 형식으로
    넘겨주다 보니 AI가 그대로 인용했고, 한 줄에 달러 기호가 두 번 나오는 순간
    '$227.500 (+1.11%), DDR5 RDIMM 32GB $' 가 통째로 수식으로 바뀌면서 글꼴이 달라지고
    달러 기호까지 사라졌다. 달러 기호를 escape 해서 그냥 글자로 남긴다.
    """
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def _md_stream_safe(partial: str) -> str:
    """스트리밍 도중의 조각용. 아직 안 닫힌 코드 표시가 뒷글을 통째로 먹지 않게 한다."""
    out = _md_safe(partial)
    if out.count("`") % 2:
        i = out.rfind("`")
        out = out[:i] + out[i + 1:]
    return out











def _subheader_with_help(title: str, help_text: str, key: str) -> None:
    """제목 바로 옆에 물음표 버튼을 두고, 클릭하면 설명이 열리고 바깥을 누르면 닫히게 한다.
    st.subheader(help=...)의 기본 툴팁은 마우스를 올려야만 열려서 모바일에서 쓰기 불편하다.
    두 칸의 실제 너비는 CSS(st-key-help_row_)에서 내용 크기에 맞게 다시 잡는다."""
    with st.container(key=f"help_row_{key}"):
        title_col, help_col = st.columns([0.9, 0.1], vertical_alignment="center")
        title_col.subheader(title)
        with help_col.popover("", icon=":material/help:"):
            st.markdown(help_text)


def _bold_label_with_help(label: str, help_text: str, key: str) -> None:
    """_subheader_with_help와 같은 구조를 굵은 소제목(st.markdown)에 적용한다."""
    with st.container(key=f"help_row_{key}"):
        title_col, help_col = st.columns([0.9, 0.1], vertical_alignment="center")
        title_col.markdown(f"**{label}**")
        with help_col.popover("", icon=":material/help:"):
            st.markdown(help_text)


def _metric_with_help(label: str, value, help_text: str, key: str, **metric_kwargs) -> None:
    """물음표를 눌러야 설명이 열리는 지표.

    st.metric(help=...)의 기본 물음표는 마우스를 올려야만 열린다. 화면 안에 클릭형(팝오버)과
    hover형이 섞여 있으면 어느 쪽인지 매번 헷갈리고, 모바일에서는 hover 자체가 안 된다.
    그래서 지표에도 팝오버를 붙이고, 위치는 CSS로 지표 칸 오른쪽 위에 고정한다
    (라벨 길이가 제각각이라 라벨 바로 옆에 붙이면 줄이 흔들린다).
    """
    with st.container(key=f"metric_help_{key}"):
        # 라벨과 물음표를 한 줄에 붙인다 ('장중 주가 추이'와 같은 방식).
        # 지표 칸 오른쪽 끝에 고정했더니 라벨이 짧을수록 멀리 떨어져 보였다.
        _bold_label_with_help(label, help_text, key=f"metric_{key}")
        # 라벨은 위에서 직접 그렸으므로 지표 자체의 라벨은 접는다
        st.metric(label, value, label_visibility="collapsed", **metric_kwargs)


# Plotly는 숨겨진 탭(display:none) 안에서 그려지면 컨테이너 폭을 못 재고 기본 700px로 그린다.
# 그리고 탭이 보이게 돼도 스스로 다시 계산하지 않는다. 데스크톱에서는 폭이 700 근처라 티가 안 났지만,
# 모바일 375px에서는 차트 절반이 잘려 나갔다(SVG width=700, 오른쪽 끝 716px).
# responsive를 켜면 컨테이너 크기 변화에 맞춰 다시 레이아웃한다.
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def _style_chart_mobile(fig, title: str | None = None, show_legend: bool = True) -> None:
    """모바일 화면에서 확대/축소 등 모드바 아이콘이 제목과 겹치지 않도록 제목을 왼쪽 정렬하고
    상단 여백을 확보하며, 범례를 그래프 위쪽 가로 방향으로 옮긴다. 모든 차트에 공통 적용한다."""
    layout_kwargs = dict(margin=dict(t=80 if show_legend else 50))
    if title is not None:
        layout_kwargs["title"] = dict(text=title, x=0.01, xanchor="left", y=0.98, yanchor="top")
    if show_legend:
        layout_kwargs["legend"] = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    else:
        layout_kwargs["showlegend"] = False
    fig.update_layout(**layout_kwargs)
    # 모바일에서 스크롤하다 그래프 위를 스치면 확대/축소로 인식되는 문제를 막기 위해 줌을 꺼둔다
    # (rangeslider가 있는 차트는 rangeslider 자체로 구간 조정이 가능하므로 영향 없음).
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)


@st.cache_data(ttl=3600, show_spinner="불러오는 중...")
def fetch_stock_search(query: str) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(NAVER_SEARCH_URL, params={"q": query, "target": "stock"}, headers=headers, timeout=10)
    resp.raise_for_status()
    items = resp.json().get("items", [])
    rows = [
        {"code": it["code"], "name": it["name"]}
        for it in items
        if it.get("typeCode") == "KOSPI" and it.get("code", "").isdigit() and len(it.get("code", "")) == 6
    ]
    return pd.DataFrame(rows)


if "ticker" not in st.session_state:
    st.session_state.ticker = DEFAULT_TICKER
    st.session_state.stock_name = DEFAULT_STOCK_NAME

st.set_page_config(page_title=f"{st.session_state.stock_name} 대시보드", layout="wide")

st.markdown(
    """
    <style>
    div[data-testid="stSpinner"] {
        display: none !important;
    }
    /* 리런 중인 요소를 흐리게 만드는 기본 효과(opacity 1s ease-in 0.5s)를 끈다.
       이 화면은 5초마다 스스로 갱신하므로 그 표시가 멈추지 않고 되풀이돼서,
       값이 바뀌는 것보다 흐려졌다 진해지는 것이 먼저 눈에 들어왔다.
       진행 중이라는 신호는 오른쪽 위 'Running' 표시와, 오래 걸리는 작업의 진행 막대가
       따로 맡는다. 여기서는 값만 조용히 바뀌게 둔다. */
    .stElementContainer[data-stale="true"],
    div[data-stale="true"] {
        opacity: 1 !important;
        transition: none !important;
    }
    /* DRAM 추이 차트의 품목 선택 드롭다운(Plotly updatemenu)만 겨냥한다. 처음엔
       `.js-plotly-plot`으로 걸었는데, 이 클래스는 페이지의 모든 Plotly 차트가
       공유한다 — 그래서 본주/ADR(SKHY) 전환 버튼(장중 주가 추이 차트)까지 이 규칙을
       맞고, 원래 파란 글자(#4a8ec2)가 검게 덮어써져 다크 배경에서 안 보이게 됐다.
       Streamlit이 `key=`를 준 요소에 `st-key-<key>` 클래스를 붙여 주므로, DRAM
       차트 두 개(`chart_dram_chip`/`chart_dram_module`)의 감싸는 div로 범위를
       좁힌다. */
    /* 검정+흰색 윤곽선은 화면 전체 톤(#0e1117, 옅은 회색 글자)에 비해 너무 튀고,
       글자 자체에 얇은 외곽선을 덧그리는 처리(paint-order)가 작은 크기에서 오히려
       한 겹 더 그린 것처럼 깨져 보인다는 지적을 받았다. 상자를 페이지 배경보다
       살짝만 밝게 띄우고, 테두리는 이 앱이 실제로 쓰는 링크색(#3d9df3, Streamlit
       기본 다크 테마 링크 색과 같다)을 옅게 둘러 "여기 누를 수 있다"는 신호만
       준다. 글자는 순백 대신 옅은 회색으로 낮추고 굵기·외곽선 없이 그대로
       둔다 — 대비를 확 낮추면 애초에 번짐(halation)이 생길 여지가 없다. */
    /* 배경색 덮어쓰기는 **품목 드롭다운에만** 건다. 기간 버튼(.updatemenu-button-group)
       까지 걸면 Plotly가 활성 버튼에 칠하는 activecolor를 !important가 이겨 버려서,
       지금 '최근 30일'인지 '전체'인지 구분이 안 된다. 기간 버튼 색은 Python 쪽
       bgcolor/activecolor로 직접 준다. */
    div[class*="st-key-chart_dram_"] .updatemenu-header .updatemenu-item-rect,
    div[class*="st-key-chart_dram_"] .updatemenu-dropdown-button-group .updatemenu-item-rect {
        /* 예전엔 옅은 파랑 1px 테두리를 둘렀는데, 옆의 기간 버튼과 나란히 놓고 보니
           그 외곽선만 도드라져 "깨져 보인다 / 안 어울린다"는 지적을 받았다. 두 컨트롤
           모두 테두리 없이 **칠만으로** 존재를 알리는 쪽으로 통일한다(기간 버튼과 같은
           #232833). 드롭다운은 ▼ 화살표가 따로 있어 테두리 없이도 눌리는 게 읽힌다. */
        fill: #232833 !important;
        fill-opacity: 1 !important;
        stroke-width: 0 !important;
        rx: 6px;                      /* SVG rect 모서리 둥글리기 */
    }
    /* 기간 버튼(g.updatemenu-button). Plotly.js는 활성 버튼 배경을 하드코딩된
       흰빛(#F4FAFF)으로 칠하는데(버전에 activecolor 속성이 없다), 우리 글자색은
       옅은 회색이라 그대로 두면 활성 버튼 글자가 안 보인다. 인라인 style에 박히는
       그 색을 속성 선택자로 집어 어두운 파랑으로 바꾼다 — 이러면 비활성(#1c1f26)과
       활성(#2b5c86)이 같은 옅은 글자색으로 둘 다 읽힌다. */
    /* 기간 버튼은 **테두리를 아예 안 그린다**(Python 쪽 borderwidth=0).
       1px 외곽선은 버튼 위치가 반픽셀에 걸리면 변마다 굵기가 달라 보여서
       "윤곽선이 깨진다"는 지적을 받았다 — 드롭다운처럼 옅게 낮춰도 남는 문제다.
       칠(채움)만으로 켜짐/꺼짐을 가르면 그 artifact 자체가 사라지고, 세그먼티드
       컨트롤처럼 읽혀 차트와도 조용히 어울린다. §5의 "대비를 낮춰라"와 같은 결. */
    div[class*="st-key-chart_dram_"] g.updatemenu-button .updatemenu-item-rect {
        rx: 6px;
    }
    div[class*="st-key-chart_dram_"] g.updatemenu-button rect[style*="244, 250, 255"] {
        fill: #2b5c86 !important;
    }
    div[class*="st-key-chart_dram_"] text.updatemenu-item-text {
        fill: #e3e6ea !important;
        fill-opacity: 1 !important;
        font-weight: 400 !important;
    }
    div[class*="st-key-chart_dram_"] .updatemenu-header:hover .updatemenu-item-rect,
    div[class*="st-key-chart_dram_"] .updatemenu-dropdown-button-group .updatemenu-item-rect:hover {
        fill: #2f3644 !important;     /* 테두리 대신 한 단계 더 밝혀 눌리는 걸 알린다 */
    }
    div[class*="st-key-chart_dram_"] text.updatemenu-header-arrow {
        fill: #8a939c !important;
    }
    div[class*="st-key-metric_small_"] [data-testid="stMetricValue"] {
        font-size: 1.1rem !important;
    }
    div[class*="st-key-metric_small_"] [data-testid="stMetricLabel"] {
        font-size: 0.75rem !important;
    }
    div[data-testid="stTable"] {
        overflow-x: auto !important;
    }
    /* 코스피 전체 수급: 순매수는 초록, 순매도는 빨강. 화면의 다른 상승/하락 색과 같은 톤이다.
       st.metric은 delta에만 색을 주므로, 숫자(값)까지 칠하려면 이렇게 직접 지정해야 한다. */
    div[class*="st-key-metric_small_flow_buy_"] [data-testid="stMetricValue"],
    div[class*="st-key-metric_small_flow_buy_"] [data-testid="stMetricDelta"],
    div[class*="st-key-metric_small_flow_buy_"] [data-testid="stMetricDelta"] svg {
        color: #1a9e5f !important;
        fill: #1a9e5f !important;
    }
    div[class*="st-key-metric_small_flow_sell_"] [data-testid="stMetricValue"],
    div[class*="st-key-metric_small_flow_sell_"] [data-testid="stMetricDelta"],
    div[class*="st-key-metric_small_flow_sell_"] [data-testid="stMetricDelta"] svg {
        color: #e04b4b !important;
        fill: #e04b4b !important;
    }
    /* 제목 + 물음표 버튼은 모바일에서도 한 줄에 붙어 있어야 한다 (기본은 세로로 쌓임).
       제목 칸을 글자 너비에 맞게 줄여서 물음표가 제목 바로 옆에 오도록 한다. */
    div[class*="st-key-help_row_"] div[data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap !important;
        align-items: center !important;
        gap: 0 !important;
    }
    div[class*="st-key-help_row_"] div[data-testid="stColumn"] {
        min-width: 0 !important;
    }
    div[class*="st-key-help_row_"] div[data-testid="stColumn"]:first-child {
        flex: 0 1 auto !important;
        width: auto !important;
    }
    div[class*="st-key-help_row_"] div[data-testid="stColumn"]:last-child {
        flex: 0 0 auto !important;
        width: auto !important;
    }
    div[class*="st-key-help_row_"] button {
        background: none !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 0 0 0 0.35rem !important;
        min-height: 0 !important;
        height: auto !important;
        opacity: 0.55;
    }
    div[class*="st-key-help_row_"] button:hover {
        opacity: 1;
    }
    /* 팝오버 기본 화살표(expand_more)는 물음표 아이콘만 남기기 위해 숨긴다 */
    div[class*="st-key-help_row_"] button div[aria-hidden="true"] {
        display: none !important;
    }
    /* 버튼에 라벨 없이 아이콘만 두므로, 아이콘 크기와 여백을 직접 잡아준다 */
    div[class*="st-key-help_row_"] button [data-testid="stIconMaterial"] {
        font-size: 1.05rem !important;
        width: 1.05rem !important;
        height: 1.05rem !important;
        margin: 0 !important;
    }
    div[class*="st-key-help_row_"] button > div {
        gap: 0 !important;
    }
    /* 지표에 붙는 물음표는 help_row_ 구조를 그대로 쓴다(라벨 바로 옆). 다만 지표 라벨은
       제목이 아니라 값의 설명이므로, 굵은 제목 톤 대신 Streamlit 기본 지표 라벨 톤으로 낮춘다. */
    div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"] p {
        font-size: 0.875rem !important;
        font-weight: 400 !important;
        opacity: 0.7;
        margin-bottom: 0 !important;
        /* 일반 지표 라벨(<p>)은 line-height가 normal이다. 여기만 1.6배(22.4px)로 커서
           같은 줄에서 라벨 글자 윗선이 혼자 아래로 내려가 있었다. */
        line-height: normal !important;
    }
    /* 물음표형 지표는 라벨 줄을 직접 그리고 st.metric의 라벨은 접는다. 그래서 이 줄의
       상자를 일반 지표의 라벨 상자와 똑같이 만들어야 같은 줄에서 값·등락률이 맞는다.
       일반 지표는 '라벨 상자 24px → 곧바로 값'이다. 여기서는 컨테이너가 flex(gap 16px)라
       라벨 줄과 값 사이가 벌어지므로, gap을 없애고 라벨 줄 높이를 24px로 못박는다.
       예전엔 margin-bottom 음수값(-0.85rem)으로 당겼는데, 값이 4px씩 어긋난 채로 남아
       고칠 때마다 다시 재야 했다. 높이를 직접 정하면 계산이 한 번에 끝난다. */
    div[class*="st-key-metric_help_"] {
        gap: 0 !important;
    }
    /* 라벨 줄 상자는 일반 라벨과 같은 24px가 최소값이고, 라벨이 두 줄로 넘치면 같이
       자란다(높이를 못박으면 넘친 글자가 값 위에 겹친다). 그 상태에서 이 블록이
       기본 줄높이(25.6px) 때문에 글자(20px)보다 5.6px 큰데, 그만큼만 당겨서
       '라벨 24px → 곧바로 값'이 되게 한다. */
    div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"] {
        margin-bottom: -0.35rem !important;
    }
    div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"]
        div[data-testid="stHorizontalBlock"] {
        min-height: 24px !important;
    }
    /* st.columns(vertical_alignment="center")는 칸을 가운데로 내리려고 margin-top을
       직접 계산해 박는데, 그 기준이 되는 칸 상자가 4px로 접혀 있어서 라벨 글자가
       옆 칸의 일반 지표 라벨보다 9px쯤 아래에서 시작했다. 그 값을 직접 잡아
       글자 윗선을 일반 라벨과 같게 둔다(일반 라벨은 24px 상자 안에서 가운데 정렬이라
       글자 크기에 따라 위 여백이 달라진다 — 모바일 값은 미디어쿼리에서 따로 준다).
       칸을 flex로 바꿔 가운데 정렬시키는 방법도 해봤는데, 물음표 버튼이 라벨 위로
       10px 튀어 올라가서 안 된다. */
    div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"]
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child {
        margin-top: 2px !important;
    }
    div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"]
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child {
        margin-top: 4px !important;
    }
    div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"] button {
        opacity: 0.45;
    }
    div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"] button:hover {
        opacity: 1;
    }
    div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"] button [data-testid="stIconMaterial"] {
        font-size: 0.95rem !important;
        width: 0.95rem !important;
        height: 0.95rem !important;
    }
    div[data-baseweb="tooltip"] {
        max-width: min(85vw, 320px) !important;
    }
    div[data-testid="stTooltipContent"] {
        max-width: min(85vw, 320px) !important;
        white-space: normal !important;
        word-wrap: break-word !important;
    }
    @media (max-width: 640px) {
        /* 현재가 주변의 지표 줄들은 좁은 화면에서 2열로 접는다.
           안 접으면 Streamlit 기본값대로 한 칸씩 전체 폭을 먹고 세로로 쌓여서,
           숫자 네 개에 화면 한 판을 다 쓰게 된다.
           컨테이너 이름을 하나씩 적는 대신 st-key-price_row_ 접두어로 한 번에 잡는다.
           예전에 개별 나열식이라, 새로 추가한 줄(코스피 전체 수급)이 목록에서 빠져
           혼자만 세로로 늘어지는 일이 있었다. */
        div[class*="st-key-price_row_"] div[data-testid="stHorizontalBlock"] {
            flex-direction: row !important;
            flex-wrap: wrap !important;
            gap: 0.25rem !important;
        }
        div[class*="st-key-price_row_"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            flex: 1 1 47% !important;
            width: 47% !important;
            min-width: 47% !important;
        }
        /* 현재가 줄이 5칸(현재가·애프터장·시가·고가·저가)일 때만 첫 칸(현재가)이 한 줄을
           다 쓴다. 그래야 남는 넷이 2+2로 딱 떨어진다. 애프터장이 없어 네 칸일 때는 이
           규칙을 걸지 않아야 현재가+시가 / 고가+저가로 역시 2+2가 된다 — 어느 쪽이든
           혼자 남는 칸이 없다.
           선택자는 아래 괴리율 줄과 같은 이유로 stLayoutWrapper까지 `>`로 꽉 채운다
           (공백 후손 선택자를 쓰면 각 지표 안쪽 라벨+물음표 줄까지 잡힌다). */
        div[class*="st-key-price_row_columns"]:has(
            > div[data-testid="stLayoutWrapper"] > div[data-testid="stHorizontalBlock"]
                > div[data-testid="stColumn"]:nth-child(5)
        ) > div[data-testid="stLayoutWrapper"] > div[data-testid="stHorizontalBlock"]
            > div[data-testid="stColumn"]:first-child {
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
        }
        /* 80일선 괴리율 + SKHY 본장·마감·본주환산·ADR괴리율이 5칸으로 평평하게 나열되는 줄
           (SKHY가 프리장·애프터장이라 본장을 나란히 보여줄 때만 5칸이 된다. 정규장 중이거나
           다른 종목이면 4칸 그대로라 이 규칙이 걸리지 않는다 — :has(:nth-child(5))로 '5칸일
           때만' 확인한다). 첫 칸(80일선 괴리율)만 한 줄을 다 쓰게 해서, 남는 SKHY 본장·마감
           두 칸이 그 아래 줄에서 둘이 짝지어 47%씩 나눠 갖는다 — 안 그러면 5칸이 2-2-1로
           접히면서 본장과 마감이 서로 다른 줄로 갈라진다.
           선택자는 stLayoutWrapper까지 `>`로 꽉 채워 정확한 경로만 잡는다 — 후손
           선택자(공백)를 쓰면 각 지표 안쪽의 라벨+물음표 줄(그 자체도 stHorizontalBlock이다)
           까지 잡혀서, 그쪽의 '한 줄 유지' 규칙을 이 규칙이 덮어써 물음표가 라벨 아래로
           떨어지는 사고가 났었다. */
        div[class*="st-key-price_row_deviation"]:has(
            > div[data-testid="stLayoutWrapper"] > div[data-testid="stHorizontalBlock"]
                > div[data-testid="stColumn"]:nth-child(5)
        ) > div[data-testid="stLayoutWrapper"] > div[data-testid="stHorizontalBlock"]
            > div[data-testid="stColumn"]:first-child {
            flex: 1 1 100% !important;
            width: 100% !important;
            min-width: 100% !important;
        }
        /* 위 47% 규칙은 price_row_ 안에 '중첩된' 칸까지 잡는다. 라벨+물음표 줄이 그 안에 있어서
           라벨 칸이 47%로 늘어나면 물음표가 멀리 밀린다. 라벨 줄은 글자 너비에 맞춰 되돌린다. */
        div[class*="st-key-help_row_"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child {
            flex: 0 1 auto !important;
            width: auto !important;
            min-width: 0 !important;
        }
        div[class*="st-key-help_row_"] div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child {
            flex: 0 0 auto !important;
            width: auto !important;
            min-width: 0 !important;
        }
        /* 라벨이 길어(예: "80일선 괴리율 (현재가 기준)") 두 줄로 넘어가도 값이 밀리지 않게.
           안쪽 <p>까지 같이 줄여야 한다 — 바깥 상자에만 걸면 Streamlit이 <p>에 직접 준
           14px가 이겨서, 물음표형 라벨(0.68rem)과 일반 라벨(14px)이 한 줄에서 서로
           다른 크기로 보였다. 상자 높이는 물음표형 라벨 줄과 같은 24px로 맞춰 둔다. */
        div[class*="st-key-metric_small_"] [data-testid="stMetricLabel"],
        div[class*="st-key-metric_small_"] [data-testid="stMetricLabel"] p {
            font-size: 0.68rem !important;
            line-height: 1.25 !important;
        }
        div[class*="st-key-metric_small_"] [data-testid="stMetricLabel"] {
            min-height: 24px !important;
        }
        /* 물음표가 붙은 지표는 라벨을 직접 그리므로 그쪽도 같은 크기로 줄인다 */
        div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"] p {
            font-size: 0.68rem !important;
            line-height: 1.25 !important;
        }
        /* 라벨 글자가 작아진 만큼(20px -> 13.6px) 24px 상자 안에서 가운데가 내려간다.
           일반 라벨과 글자 윗선을 맞추려면 데스크톱(2px)보다 더 내려야 한다. */
        div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"]
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:first-child {
            margin-top: 4px !important;
        }
        div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"]
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"]:last-child {
            margin-top: 3px !important;
        }
        /* 라벨 줄 상자가 데스크톱(29.6px)보다 낮은 28.6px이라, 일반 라벨 상자(24px)에
           맞추려면 당기는 양도 그만큼 줄어야 한다(-5.6px -> -4.6px). 안 줄이면 값이
           옆 칸보다 1px 올라앉는다. */
        div[class*="st-key-metric_help_"] div[class*="st-key-help_row_metric_"] {
            margin-bottom: -4.6px !important;
        }
        div[class*="st-key-metric_small_"] [data-testid="stMetricValue"] {
            font-size: 0.95rem !important;
        }
        div[class*="st-key-metric_small_"] [data-testid="stMetricDelta"] {
            font-size: 0.7rem !important;
        }
        /* 모바일에서 표가 화면을 넘칠 때 가로 스크롤 되게 (AI 분석 탭의 비교표 등) */
        div[data-testid="stTable"] table,
        div[data-testid="stDataFrame"] {
            font-size: 0.8rem !important;
        }
        /* 글자만 줄여서는 부족하다. TrendForce 표는 그래도 제 칸을 9px 넘겨서 오른쪽이 잘렸다.
           표를 칸 너비에 묶고 넘치는 만큼은 표 안에서 굴리게 한다. */
        div[data-testid="stDataFrame"] {
            width: 100% !important;
            max-width: 100% !important;
            overflow-x: auto !important;
        }
        /* AI 분석의 '원본 데이터 보기'는 st.text로 긴 줄을 그대로 뿌린다. <pre>는 줄바꿈이
           없어서 한 줄이 화면을 넘기면 블록마다 가로 스크롤이 생긴다. 접어서 보여준다. */
        div[data-testid="stText"], div[data-testid="stText"] pre {
            white-space: pre-wrap !important;
            word-break: break-word !important;
            font-size: 0.75rem !important;
        }
        /* 분석 본문의 표(강세/약세 비교 등)도 넘치면 가로로 굴린다 */
        div[data-testid="stMarkdown"] table {
            display: block !important;
            overflow-x: auto !important;
            width: 100% !important;
        }
        /* 물음표 설명은 글이 길다. 기본 팝오버 폭(약 400px)이 화면보다 넓어 오른쪽이 잘린다. */
        div[data-testid="stPopoverBody"] {
            max-width: 88vw !important;
            font-size: 0.85rem !important;
        }
        /* 탭 이름이 많아 한 줄을 넘칠 때 가로 스크롤 */
        div[data-testid="stTabs"] div[role="tablist"] {
            overflow-x: auto !important;
            scrollbar-width: none;
        }
        div[data-testid="stTabs"] div[role="tablist"]::-webkit-scrollbar {
            display: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("종목 검색 (코스피)")
    search_query = st.text_input("종목명 검색", placeholder="예: 삼성전자")
    if search_query:
        search_results = fetch_stock_search(search_query)
        if search_results.empty:
            st.caption("검색 결과가 없습니다.")
        else:
            options = [f"{row['name']} ({row['code']})" for _, row in search_results.iterrows()]
            choice = st.selectbox("검색 결과", options)
            if st.button("이 종목으로 변경"):
                idx = options.index(choice)
                st.session_state.ticker = search_results.iloc[idx]["code"]
                st.session_state.stock_name = search_results.iloc[idx]["name"]
                st.session_state.pop("ai_analysis", None)
                st.rerun()
    st.caption(f"현재 선택: {st.session_state.stock_name} ({st.session_state.ticker})")

    st.divider()
    st.header("설정")
    # 매매 신호: 하이닉스 10년 백테스트는 강했지만 다른 20종목에서 재현되지 않아(예측력 평균 –0)
    # 기본으로 숨긴다. 참고 지표로 보고 싶을 때만 켜서 쓴다.
    # 커뮤니티 탭은 잘 안 보게 돼서 기본으로 숨긴다. 매 렌더마다 네이버 종목토론방(0.7초)과
    # 디시 갤러리(0.9초)를 훑어서 콜드 로딩의 4분의 1쯤을 차지했다.
    # 여론 자체는 AI 분석에 build_community_summary()로 계속 들어간다.
    DEFAULT_HIDDEN_TAB_LABELS = {"매매 신호", "선물 경보", "통합 신호",
                                 "수급 약화 경고", "수급 강세 신호", "커뮤니티"}
    with st.expander("표시할 탭 선택"):
        visible_tab_labels = [
            label for label in ALL_TAB_LABELS
            if st.checkbox(label, value=label not in DEFAULT_HIDDEN_TAB_LABELS, key=f"show_tab_{label}")
        ]

TICKER = st.session_state.ticker
STOCK_NAME = st.session_state.stock_name

st.title(STOCK_NAME)




























# 국내 증권사가 파는 '미국주식 주간거래(데이장)'는 Blue Ocean ATS의 오버나이트 세션
# (미국 동부 20:00–04:00 = 한국 09:00–17:00)이다. 브로커 앱에서는 이 시간에 SKHY 값이
# 움직이는데 대시보드는 '마감'으로 뜨니, 왜 다른지 화면에서 바로 알 수 있게 적어둔다.
# 2026-08-21 한국 10:24(세션 진행 중)에 확인: 야후 1분봉은 이 구간 봉이 0개이고,
# 네이버 해외주식도 marketStatus=CLOSE / overMarketPriceInfo=null 이었다.
def _us_session_kst() -> dict:
    """미국 세션 경계를 지금 시점의 한국시간으로 바꾼다.

    '17:00' 같은 한국시간을 글자로 박아두면 서머타임이 끝나는 11월(2026-11-01)부터 한 시간
    틀어진다 — 미국 동부 시각을 기준으로 두고 한국시간으로 환산해야 항상 맞다.
    """
    now_et = dt.datetime.now(ZoneInfo("America/New_York"))

    def kst(h: int, m: int = 0) -> str:
        t = dt.datetime.combine(now_et.date(), dt.time(h, m), tzinfo=now_et.tzinfo)
        return t.astimezone(om.KST).strftime("%H:%M")

    return {
        "pre": kst(4), "open": kst(9, 30), "close": kst(16), "after_end": kst(20),
        "basis": "서머타임" if now_et.dst() else "표준시",
    }


def _adr_day_session_note() -> str:
    s = _us_session_kst()
    return (
        f"**국내 증권사 '주간거래(데이장)'와 다를 수 있습니다.** 주간거래는 한국 {s['after_end']}–{s['pre']}에 "
        "돌아가는 미국 오버나이트 세션(Blue Ocean ATS)인데, 그 체결가는 증권사 유료 시세라 "
        "무료 공개 경로(야후·네이버)에 나오지 않습니다. 이 화면은 미국 프리장–정규장–애프터장만 "
        "반영하므로, 한국 낮 시간에는 값이 멈춰 있는 게 맞습니다."
    )








@st.cache_data(ttl=60, show_spinner=False)
def fetch_adr_intraday() -> pd.DataFrame:
    """SKHY의 가장 최근 하루치 1분봉을 프리장–애프터장 전 구간(04:00–20:00 ET) 가져온다.

    미국 거래시간을 한국시간으로 바꾸면 17:00 – 익일 09:00(서머타임 기준)이라 자정을 넘는다.
    그래도 '하루 흐름'으로 이어 보는 게 목적이므로 그대로 시계열로 둔다.

    range=1d로 받으면 안 되는 이유: 미국 애프터장이 끝나는 20:00 ET(한국 09:00)부터
    다음 프리장이 열리는 04:00 ET(한국 17:00)까지 야후가 '오늘'을 아직 시작 안 한 날로 잡아
    빈 응답을 준다. 그러면 한국 낮 시간 내내 ADR 그래프가 통째로 사라진다.
    2일치를 받아서 데이터가 있는 마지막 미국 거래일만 잘라 쓴다.
    """
    bars = _fetch_adr_bars()
    if bars.empty:
        return pd.DataFrame({"시각": pd.Series(dtype="datetime64[ns]"),
                             "가격": pd.Series(dtype="float64"),
                             "세션": pd.Series(dtype="object")})
    latest = bars[bars["거래일"] == bars["거래일"].max()]
    return latest.drop(columns="거래일").reset_index(drop=True)


















# ── 외국계 창구 추정 순매수 (장중) ──────────────────────────────────────────────
# 종목별 투자자 3분류(외국인/기관/개인)는 장중에 공개되지 않는다. 무료 경로뿐 아니라
# 증권사 공식 API도 '종목별 투자자매매동향(일별)'만 있고, 장중은 '회원사 실시간 매매동향(틱)'
# 즉 거래원 기준뿐이다. 거래소가 그렇게 공개하기 때문이지 출처를 못 찾아서가 아니다.
#
# 다만 네이버 종목 페이지의 거래원 표에는 '외국계추정합'이 있고 이건 장중에 갱신된다.
# 외국계 증권사 창구를 거친 거래만 합산한 추정치라 확정 수급과 다르고 외국인만 잡히지만,
# '오늘 외국인이 사는 쪽인가 파는 쪽인가'의 방향은 장중에 볼 수 있는 유일한 값이다.
FOREIGN_DESK_NOTE = (
    "외국계 증권사 창구를 거친 거래만 합산한 **추정치**입니다. 국내 증권사로 주문한 외국인은 "
    "빠지고, 외국계 창구를 쓴 내국인은 섞입니다. 마감 후 확정 수급과 다릅니다."
)




def _render_foreign_desk_line() -> None:
    """이 종목의 장중 외국계 추정 순매수를 한 줄로. 현재가 fragment 안이라 자동 갱신된다."""
    if not ai_inputs.FOREIGN_DESK_ENABLED:
        # 네이버가 이 값을 주던 종목 페이지를 2026-09-10 저녁에 표 없는 새 SPA로 바꿔서
        # 대체 출처가 없다(모바일 API 212개를 훑어도 없었다 — CONTEXT.md §5). 줄이 그냥
        # 사라지면 고장으로 보이므로 사유를 짧게 남긴다.
        st.caption("외국계 창구 추정 순매수: 네이버 개편으로 당분간 볼 수 없습니다.")
        return
    try:
        d = fetch_foreign_desk(TICKER)
    except Exception:
        return
    if not d:
        return
    net = d["순매수"]
    color = "green" if net > 0 else ("red" if net < 0 else "gray")
    word = "순매수" if net > 0 else ("순매도" if net < 0 else "보합")
    stamp = f" · {d['기준']} 집계" if d.get("기준") else ""

    # 표시된 '기준' 시각은 조회 시각이 아니라 KIS가 준 그 줄의 집계 시각이다. 정규장
    # 중인데 이 시각이 15분 넘게 과거면, 어쩌다 거래가 뜸해서가 아니라 이 KIS 경로
    # (frgnmem-pchs-trend)만 조용히 멈춘 것이다 — 실측(2026-10-01)으로 같은 시각
    # investor_estimate·investor_daily_kis 등 다른 KIS 경로는 멀쩡히 갱신되고 있었다.
    # 경고 없이 묵은 값을 계속 보여주면 '방금 조회'로 착각하게 되므로 여기서 알린다.
    stale_note = ""
    if d.get("기준") and _korea_session_now() == "정규장":
        try:
            now_kst = dt.datetime.now(om.KST)
            stamp_dt = now_kst.replace(
                hour=int(d["기준"][:2]), minute=int(d["기준"][3:5]), second=0, microsecond=0,
            )
            gap_min = (now_kst - stamp_dt).total_seconds() / 60
            if gap_min > 15:
                stale_note = f" :red[(※ {gap_min:.0f}분째 갱신 안 됨 — 이 경로만 멈춘 것으로 보입니다)]"
        except (ValueError, TypeError):
            pass

    _bold_label_with_help(
        f"외국계 창구 추정 {word} :{color}[{abs(net):,.0f}주]{stamp}{stale_note}",
        "거래원(증권사 창구) 기준으로 외국계 창구를 합산한 값입니다. "
        f"{FOREIGN_DESK_NOTE}\n\n"
        "**기관·개인은 여기에 없습니다.** 갱신 간격은 45초~6분으로 일정하지 않고, "
        "표시된 시각은 조회한 시각이 아니라 KIS가 준 가장 최근 집계 시각입니다.\n\n"
        "정규장 중 이 시각이 15분 넘게 과거면 거래가 뜸해서가 아니라 이 경로 자체가 "
        "멈춘 것입니다(다른 KIS 수급 경로는 별개로 정상 갱신될 수 있습니다) — 빨간 경고가 그 신호입니다.\n\n"
        "바로 아래 '이 종목 투자자 동향'은 집계 방식이 다른 별개 값입니다 — 그쪽은 "
        "외국인·기관 구분이고, 이쪽은 창구(증권사) 기준이라 숫자가 서로 다릅니다.",
        key="foreign_desk",
    )
































@st.cache_data(ttl=1800, show_spinner="AI가 분류하는 중...")
def classify_sentiment_ai(titles: tuple[str, ...]) -> list[str]:
    """제목을 AI에 보내 긍정/부정/중립으로 분류한다. 키워드 매칭과 달리 반어법·비꼬는 말투·문맥을 고려할 수 있다.
    분류 결과는 제목 목록(titles) 기준으로 캐시하므로, 같은 게시글에 대해 재실행 시 API를 다시 호출하지 않는다."""
    numbered = "\n".join(f"{i}|{t}" for i, t in enumerate(titles))
    prompt = f"""다음은 주식 종목토론방 게시글 제목 목록입니다. 번호와 제목이 '|'로 구분되어 있습니다.
각 제목이 그 종목에 대해 긍정적(주가 상승 기대/호재)인지, 부정적(주가 하락 우려/악재)인지, 중립(감정이 뚜렷하지 않거나 판단하기 어려움)인지 분류해줘.
반어법이나 비꼬는 말투도 문맥을 보고 판단해줘 (예: "가즈아 220만원 ㅋㅋ 꿈 깨라"는 반어적 부정, "물렸다 ㅋㅋ 그래도 존버"는 부정).

{numbered}

아래 형식을 정확히 지켜서, 위 목록의 모든 번호에 대해 빠짐없이 한 줄씩 답변해줘 (다른 설명 없이):
번호|긍정 또는 부정 또는 중립"""
    raw_text, _ = _call_gemini(prompt)

    labels: dict[int, str] = {}
    for line in raw_text.strip().splitlines():
        m = re.match(r"\s*(\d+)\s*\|\s*(긍정|부정|중립)", line)
        if m:
            labels[int(m.group(1))] = m.group(2)
    return [labels.get(i, "중립") for i in range(len(titles))]




def _fetch_dc_post_content(post_no: str) -> str:
    resp = requests.get(DC_GALLERY_VIEW_URL, params={"id": DC_GALLERY_ID, "no": post_no}, headers=DC_HEADERS, timeout=10)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    content = soup.find("div", class_="write_div")
    return content.get_text(" ", strip=True) if content else ""


def _find_korean_font() -> str | None:
    for path in KOREAN_FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def extract_korean_word_freq(texts: list[str], min_len: int = 2) -> Counter:
    combined = re.sub(r"http\S+", " ", " ".join(texts))
    tokens = re.findall(r"[가-힣]{%d,}" % min_len, combined)
    return Counter(t for t in tokens if t not in KOREAN_STOPWORDS)


def _wordcloud_sentiment_color(word, font_size, position, orientation, random_state=None, **kwargs):
    if any(kw in word for kw in POSITIVE_KEYWORDS):
        return "green"
    if any(kw in word for kw in NEGATIVE_KEYWORDS):
        return "red"
    return "gray"


def render_wordcloud_image(word_freq: Counter, max_words: int = 80):
    """단어 크기는 언급 빈도에 비례하고(WordCloud 기본 동작), 호재 키워드가 포함된 단어는 초록색,
    악재 키워드가 포함된 단어는 빨간색, 나머지는 회색으로 칠한다."""
    font_path = _find_korean_font()
    if font_path is None or not word_freq:
        return None
    wc = WordCloud(
        font_path=font_path, width=900, height=450, background_color="white",
        max_words=max_words, color_func=_wordcloud_sentiment_color,
    ).generate_from_frequencies(word_freq)
    return wc.to_image()


def curate_good_dc_posts(posts_df: pd.DataFrame, stock_name: str, max_posts: int = 20) -> tuple[str, list[dict]]:
    """게시글 본문을 가져와 감정적 비방·잡담이 아닌 근거 기반 분석글을 AI가 추려낸다."""
    subset = posts_df.head(max_posts)
    items = []
    for _, row in subset.iterrows():
        try:
            content = _fetch_dc_post_content(row["번호"])
        except requests.RequestException:
            content = ""
        items.append(f"[글번호 {row['번호']}] 제목: {row['제목']}\n내용: {content[:400] if content else '(내용 없음)'}")
    prompt = f"""다음은 디시인사이드 주식갤러리(krstock)에서 '{stock_name}' 관련 검색으로 찾은 게시글 목록입니다.
이 갤러리는 욕설·비방·밈·단순 잡담 비중이 매우 높으니 그런 글은 반드시 제외하고,
실제 데이터나 근거를 바탕으로 {stock_name}에 대한 분석이나 의견을 제시하는 게시글만 최대 5개 골라줘.

{chr(10).join(f"{chr(10)}{item}" for item in items)}

아래 형식을 정확히 지켜서, 한 줄에 하나씩 답변해줘 (다른 설명 없이):
글번호|이유
해당하는 게시글이 하나도 없으면 "없음" 한 단어만 답해줘."""
    raw_text, _ = _call_gemini(prompt)

    picks = []
    for line in raw_text.strip().splitlines():
        m = re.match(r"\s*(\d+)\s*\|\s*(.+)", line)
        if not m:
            continue
        post_no, reason = m.group(1), m.group(2).strip()
        match_row = subset[subset["번호"] == post_no]
        if match_row.empty:
            continue
        row = match_row.iloc[0]
        picks.append({"제목": row["제목"], "url": row["url"], "이유": reason})
    return raw_text, picks














# 상승/하락 글자색. 밝은 테마와 다크 모드 양쪽에서 읽히는 톤으로 고른다.
_UP_COLOR = "#1a9e5f"
_DOWN_COLOR = "#e04b4b"


def _pct_text_color(value: object) -> str:
    """'+1.90%' / '-0.64%' 형태 문자열을 보고 글자색 CSS를 돌려준다 (0.00%·N/A는 기본색)."""
    if isinstance(value, str):
        if value.startswith("+"):
            return f"color: {_UP_COLOR}"
        if value.startswith("-"):
            return f"color: {_DOWN_COLOR}"
    return ""


def _stale_note(last_update: str | None, warn_days: int = 8) -> str:
    """사이트 기준일이 오래됐으면 그 사실을 한 마디로. 표의 'N일 전 대비'는 이 기준일
    시점에서 센 값이라, 기준일이 밀리면 라벨과 실제가 어긋난다(모듈은 원래 주 1회 갱신인데
    2026-08-24 이후 2주간 멈춰 있었다). 숫자만 보고 오늘 오른 것으로 읽지 않게 알린다."""
    if not last_update:
        return ""
    try:
        d = dt.datetime.strptime(str(last_update)[:10], "%Y-%m-%d").date()
    except Exception:
        return ""
    days = (dt.datetime.now(om.KST).date() - d).days
    if days < warn_days:
        return ""
    return (f"  ⚠️ {days}일째 갱신이 없습니다. 아래 변동률은 모두 이 기준일 시점에서 센 값이라 "
            "오늘까지의 변화가 아닙니다.")


def _render_dram_price_table(display_df: pd.DataFrame, pct_cols: list[str]) -> None:
    """변동률 열을 상승=초록 / 하락=빨강으로 칠해서 표를 그린다."""
    styler = display_df.style.map(_pct_text_color, subset=pct_cols)
    st.table(styler, width="stretch", hide_index=True)


def _sentiment_text_color(value: object) -> str:
    """'긍정'/'부정' 글자를 각각 초록/빨강으로 칠한다 ('중립'은 기본색)."""
    if value == "긍정":
        return f"color: {_UP_COLOR}"
    if value == "부정":
        return f"color: {_DOWN_COLOR}"
    return ""


def _period_change_pct(history: pd.DataFrame, item: str, days: int) -> float | None:
    """history에 쌓인 이력에서 해당 품목의 가장 최근 값과, days일 이전 시점에서 가장 가까운(그 이전) 값을
    비교한 변동률(%)을 계산한다. days일보다 오래된 기록이 없으면 None을 반환한다."""
    item_hist = history[history["품목"] == item].sort_values("날짜")
    if item_hist.empty:
        return None
    latest_row = item_hist.iloc[-1]
    cutoff = latest_row["날짜"] - pd.Timedelta(days=days)
    past_candidates = item_hist[item_hist["날짜"] <= cutoff]
    if past_candidates.empty:
        return None
    past_price = past_candidates.iloc[-1]["평균가(USD)"]
    if not past_price:
        return None
    return (latest_row["평균가(USD)"] / past_price - 1) * 100


def save_dram_snapshot(
    module_df: pd.DataFrame, module_last_update: str | None,
    chip_df: pd.DataFrame, chip_last_update: str | None,
) -> pd.DataFrame:
    """모듈가/칩가 표는 DRAMeXchange에서 서로 다른 시각에 갱신되므로, 각각 사이트에 표시된
    'Last Update' 시각을 '날짜'로 기록한다. 이 값이 이전 기록과 같으면(=사이트가 아직 안 바뀌었으면)
    drop_duplicates에서 그대로 덮어써져 이력에 새 행이 늘지 않으므로, 결과적으로 사이트의
    Last Update가 실제로 바뀔 때만 새 데이터 포인트가 쌓인다."""
    fallback = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    snapshots = []
    if not module_df.empty:
        snap = module_df.copy()
        snap.insert(0, "날짜", module_last_update or fallback)
        snapshots.append(snap)
    if not chip_df.empty:
        snap = chip_df.copy()
        snap.insert(0, "날짜", chip_last_update or fallback)
        snapshots.append(snap)

    if not snapshots:
        return pd.DataFrame(columns=["날짜", "품목", "평균가(USD)", "변동률(%)", "방향"])
    snapshot = pd.concat(snapshots, ignore_index=True)
    snapshot["날짜"] = pd.to_datetime(snapshot["날짜"])

    os.makedirs(os.path.dirname(DRAM_HISTORY_FILE) or ".", exist_ok=True)
    try:
        if os.path.exists(DRAM_HISTORY_FILE):
            history = pd.read_csv(DRAM_HISTORY_FILE, parse_dates=["날짜"])
            history = pd.concat([history, snapshot], ignore_index=True)
            history = history.drop_duplicates(subset=["날짜", "품목"], keep="last")
        else:
            history = snapshot
        history = history.sort_values("날짜")
        history.to_csv(DRAM_HISTORY_FILE, index=False)
        return history
    except OSError:
        return snapshot


# 회사별 고정 색상. px.bar에 color_discrete_map으로 그대로 넘겨 그래프 색을 고정하고,
# "표시 기업" 체크박스 라벨에도 같은 색의 사각형 이모지를 붙여 한눈에 매칭되게 한다.
CAPEX_COMPANY_COLORS = {
    "Alphabet(Google)": "#2ca02c",
    "Amazon": "#ff7f0e",
    "Meta": "#9467bd",
    "Microsoft": "#1f77b4",
}
CAPEX_COMPANY_EMOJI = {
    "Alphabet(Google)": "🟩",
    "Amazon": "🟧",
    "Meta": "🟪",
    "Microsoft": "🟦",
}




# ── FnGuide 재무 데이터 ────────────────────────────────────────────────────────
# 파싱은 fnguide.py에 있다. 수집기(collector.py)도 같은 코드를 써야 해서 밖으로 뺐다.
# 여기서는 캐시만 씌운다.




def fetch_financials(ticker: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        return fnguide.financial_frames(fetch_fnguide_page(ticker))
    except Exception:
        return pd.DataFrame(), pd.DataFrame()









# ── AI 분석에 넘길 추가 재료 ──────────────────────────────────────────────────


# Capex 그래프 보기 방식. 순서가 화면 라디오 버튼 순서이자 아래 분기 조건의 기준이다.
# '연도별 누적(YTD)'도 있었는데 뺐다. TTM과 같은 말(투자가 가속 중)을 할 뿐인데
# 1월이 되면 3개월치로 쪼그라들어 그때는 못 쓰고, 날짜 축에 그리면 해마다 0으로 떨어지는
# 톱니가 되어 '작년 같은 분기와 비교'라는 원래 목적도 눈으로 할 수 없었다.
CAPEX_VIEW_MODES = ("분기별", "최근 4분기 합(TTM)", "전체 누적")


def _capex_accumulate(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """기업별로 누적 방식을 적용한 표를 돌려준다.

    그냥 처음부터 더하기만 하는 '전체 누적'은 시작점이 데이터를 어디부터 받아왔는지로
    정해질 뿐이라 정보량이 적다. 추세를 보려면 TTM(최근 4분기 합)을 쓴다.
    """
    out = []
    for company, g in df.sort_values("분기말").groupby("기업"):
        g = g.copy()
        if mode == CAPEX_VIEW_MODES[1]:          # TTM
            g["capex_B"] = g["capex_B"].rolling(4).sum()
        else:                                    # 전체 누적
            g["capex_B"] = g["capex_B"].cumsum()
        out.append(g)
    if not out:
        return df
    return pd.concat(out, ignore_index=True).dropna(subset=["capex_B"])


















def record_consensus_snapshot(ticker: str, snapshot: dict) -> None:
    """하루 한 번 컨센서스를 파일에 남긴다. 같은 날 중복 기록은 하지 않는다."""
    target = _to_number(snapshot.get("목표주가"))
    opinion = _to_number(snapshot.get("투자의견"))
    if not target:
        return
    today = dt.datetime.now(om.KST).date().isoformat()
    try:
        os.makedirs(os.path.dirname(CONSENSUS_LOG) or ".", exist_ok=True)
        # '파일이 있나'가 아니라 '내용이 있나'로 판단한다. 빈 파일이 한 번 생기면
        # (쓰는 도중 프로세스가 죽으면 그렇게 된다) read_csv가 EmptyDataError를 내는데,
        # 예전 코드는 그 예외를 통째로 삼켜서 그 뒤로 영원히 기록이 안 됐다.
        has_rows = os.path.exists(CONSENSUS_LOG) and os.path.getsize(CONSENSUS_LOG) > 0
        if has_rows and not _consensus_log(ticker).empty:
            if today in set(_consensus_log(ticker)["날짜"].astype(str)):
                return
        with open(CONSENSUS_LOG, "a", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            if not has_rows:
                w.writerow(["날짜", "종목", "목표주가", "투자의견"])
            w.writerow([today, ticker, f"{target:.0f}", f"{opinion:.2f}" if opinion else ""])
    except Exception:
        pass          # 기록 실패로 분석이 멈추면 안 된다


















def missing_tab_summaries() -> list[str]:
    """AI가 못 받은 항목. 화면에서 사용자에게 알려주려고 쓴다.

    통합 신호·선물 경보는 애초에 프롬프트에 안 넣으므로 여기서도 세지 않는다.
    """
    pairs = ((overheat_summary, "가격 과열도"),)
    return [name for value, name in pairs
            if not value or any(k in value for k in _TAB_SUMMARY_UNSET)]




def _live_deviation(live_price: float, ma_window: int) -> tuple[float | None, float | None]:
    """장중 현재가를 시계열의 마지막 값으로 놓고 이동평균 대비 괴리율을 계산한다.
    가격 과열도 탭은 확정된 종가로 계산하므로, 장중에는 이 값이 그쪽보다 앞서 움직인다.
    과거 괴리율 분포에서의 백분위(상위 N%)도 함께 돌려준다."""
    # 250일이면 MA(최대 120)와 백분위 분포에 충분하다. 이 함수는 화면 상단 조각에서
    # 불리는데, 700일(네이버 ~35페이지, 5~7초)을 받으면 첫 화면이 그만큼 늦게 뜬다.
    # 700일 전체는 가격 과열도 탭이 따로 받는다(그쪽은 지연 렌더라 첫 화면을 안 막는다).
    hist = fetch_backtest_history_live(TICKER, target_days=250)
    if hist.empty or len(hist) < ma_window:
        return None, None
    closes = hist["종가"].astype(float).reset_index(drop=True)
    dates = pd.to_datetime(hist["날짜"]).reset_index(drop=True)
    # 오늘자 행이 이미 있으면 그 종가를 현재가로 갈아끼우고, 없으면(장 시작 직후 등) 뒤에 붙인다.
    if len(dates) > 0 and dates.iloc[-1].date() == dt.date.today():
        closes.iloc[-1] = live_price
    else:
        closes = pd.concat([closes, pd.Series([float(live_price)])], ignore_index=True)

    deviation = (closes / closes.rolling(ma_window).mean() - 1).dropna()
    if deviation.empty:
        return None, None
    current = float(deviation.iloc[-1])
    percentile = float((deviation >= current).mean())
    return current, percentile




def _note_optional_failure(what: str, exc: Exception) -> None:
    """현재가 화면의 '있으면 좋은' 부품이 실패했을 때 쓰는 처리.

    조용히 넘기면(except: pass) 화면에서 그 부분만 소리 없이 사라져서, 실제로
    장중 그래프가 통째로 없어진 걸 한참 뒤에야 알아챈 적이 두 번 있었다
    (빈 DataFrame dtype 문제, plotly 5.x가 모르는 속성 문제).
    나머지 화면은 그대로 두되 무엇이 왜 빠졌는지는 반드시 남긴다."""
    # 예외 종류와 메시지만으로는 어느 줄에서 났는지 못 찾는다. 실제로 '.dt accessor' 오류가
    # 났을 때 후보 줄을 하나씩 눌러보느라 시간을 버렸다. 트레이스백까지 남긴다.
    print(f"[render_current_price] {what} 실패: {type(exc).__name__}: {exc}", flush=True)
    print("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)), flush=True)
    st.caption(f":gray[{what}를 표시하지 못했습니다 ({type(exc).__name__}).]")


# 시간외 시세 관련 로직은 over_market.py에 모아두고, 화면에서는 얇게 감싸서 쓴다.
# 실제 수집은 collector.py(별도 컨테이너)가 화면 접속과 무관하게 상시로 돌린다.
save_over_market_tick = om.save_tick
_parse_price_number = om.parse_price_number
_OVER_SESSION_LABELS = om.SESSION_LABELS
OVER_MARKET_COLLECT_TICKERS = om.COLLECT_TICKERS


@st.fragment(run_every=REFRESH_SEC)
def render_current_price():
    """현재가·시가·고가·저가·거래량과 프리장·ADR 지표. 5초마다 돈다.

    장중 차트와 코스피 수급은 여기 있었지만 갱신 주기가 달라 따로 뺐다.
    한 덩어리로 5초마다 다시 그리면 분봉 차트까지 매번 새로 그려서, 화면이
    쉬지 않고 흐려졌다 진해졌다 했다.
    """
    try:
        data = fetch_current_price(TICKER)
        close_price = int(data["closePriceRaw"])
        change = int(data["compareToPreviousClosePriceRaw"])
        change_pct = float(data["fluctuationsRatioRaw"])
        market_status = data["marketStatus"]
        try:
            updated_at = pd.to_datetime(data["localTradedAt"]).strftime("%Y-%m-%d %H:%M:%S")
        except (ValueError, TypeError):
            updated_at = data["localTradedAt"]

        price_info = data.get("integratedPriceInfo", {})
        open_p = price_info.get("openPrice", "-")
        high_p = price_info.get("highPrice", "-")
        low_p = price_info.get("lowPrice", "-")

        # 프리장/애프터장(NXT) 실시간 시세. 정규장이 닫혀 있어도 이 구간에는 값이 움직인다.
        # 기준가는 '직전 정규장 종가'로 잡는다 — 프리장이면 전 거래일 종가, 애프터장이면 당일 종가라
        # 어느 쪽이든 '정규장 대비 지금 얼마나 움직였나'가 된다.
        # 현재가 줄에 나란히 넣을지부터 먼저 정해야 하므로, 시가·고가 등을 그리기 전에 계산한다.
        over = data.get("overMarketPriceInfo") or {}
        over_price = _parse_price_number(over.get("overPrice"))
        over_volume = None
        status_label = "실시간"
        if over.get("overMarketStatus") == "OPEN" and over_price is not None:
            session_label = _OVER_SESSION_LABELS.get(over.get("tradingSessionType"), "시간외")
            over_volume = over.get("accumulatedTradingVolume", "-")
            try:
                over_at = pd.to_datetime(over.get("localTradedAt")).strftime("%H:%M:%S")
            except (ValueError, TypeError):
                over_at = None
            # 백그라운드 수집기가 기본 종목만 담당하므로, 다른 종목을 보고 있을 때는 화면에서도 기록한다
            if TICKER not in OVER_MARKET_COLLECT_TICKERS:
                save_over_market_tick(TICKER, over_price, over.get("localTradedAt"), session_label)
        else:
            # 시간외 장이 막 끝났을 수 있다. overMarketStatus가 OPEN이 아니게 되는 순간
            # 값이 통째로 사라져서 애프터장이 없었던 것처럼 보였다. 정규장도 안 돌고 있을 때만
            # (정규장이 열려 있으면 굳이 지난 시간외 기록을 보여줄 필요가 없다) 수집기가 20초
            # 간격으로 남긴 가장 최근 기록을 대신 보여준다. 애프터장은 자정을 넘겨서까지 이어질
            # 수 있으므로 '오늘'로만 좁히지 않고 최근 7일 중 가장 최근 것을 찾는다.
            over_price = session_label = over_at = None
            if str(market_status).upper() != "OPEN":
                today_kst = dt.datetime.now(om.KST).date()
                recent_over = load_over_market_ticks(TICKER, today_kst - dt.timedelta(days=7))
                if not recent_over.empty:
                    last_tick = recent_over.iloc[-1]
                    session_label = last_tick["세션"]
                    over_price = float(last_tick["가격"])
                    over_at = (
                        last_tick["시각"].strftime("%H:%M:%S")
                        if last_tick["시각"].date() == today_kst
                        else last_tick["시각"].strftime("%m-%d %H:%M:%S")
                    )
                    status_label = "마감"
        show_over = over_price is not None and bool(session_label)

        with st.container(key="price_row_columns"):
            # 시가총액 대신 애프터장(있을 때만) 가격을 현재가 바로 옆에 둔다 — 정규장이
            # 끝난 시간엔 애프터장 움직임이 시가총액보다 훨씬 자주 확인하는 값이다.
            # 거래량은 뺐다. 다섯 칸(애프터장 없으면 네 칸)이라야 모바일 2열에서
            # 혼자 남는 칸 없이 딱 떨어진다 — 거래량 추이는 아래 차트에 따로 있다.
            if show_over:
                price_col, over_col, open_col, high_col, low_col = st.columns(5)
            else:
                price_col, open_col, high_col, low_col = st.columns(4)
            # 현재가도 다른 지표와 같은 크기로 둔다(metric_small_). 예전엔 이 지표만
            # 기본 크기라 혼자 두 배쯤 커서, 같은 줄의 글자 기준선이 서로 안 맞았다.
            with price_col.container(key="metric_small_price"):
                st.metric(
                    label="현재가 (시세 지연)",
                    value=f"{close_price:,}원",
                    delta=f"{change:+,}원 ({change_pct:+.2f}%)",
                    delta_color="normal",
                )
            if show_over:
                over_diff = over_price - close_price
                over_pct = (over_diff / close_price * 100) if close_price else 0.0
                with over_col.container(key="metric_small_over_price"):
                    _metric_with_help(
                        f"{session_label} (NXT) {status_label}",
                        f"{over_price:,.0f}원",
                        "정규장 종가 대비 변동입니다. 프리장은 전 거래일 종가, 애프터장은 당일 종가가 기준입니다.",
                        key="over_price",
                        delta=f"{over_diff:+,.0f}원 ({over_pct:+.2f}%)",
                        delta_color="normal",
                    )
            for col, label, value, key in [
                (open_col, "시가", open_p, "open"),
                (high_col, "고가", high_p, "high"),
                (low_col, "저가", low_p, "low"),
            ]:
                with col.container(key=f"metric_small_{key}"):
                    st.metric(label, value)
        if show_over and over_at:
            # 실시간 시간외 거래량이 있으면(장 마감 후 남은 기록엔 없다) 시각 옆에 같이 적는다 —
            # 칸을 하나 더 쓰는 대신 캡션 한 줄로 충분하다.
            vol_txt = f" · 거래량 {over_volume}" if over_volume is not None else ""
            st.caption(f"{session_label} {status_label} 시각: {over_at}{vol_txt}")
        try:
            ma_window = int(st.session_state.get("overheat_ma_window", OVERHEAT_DEFAULT_MA_WINDOW))
            deviation, percentile = _live_deviation(close_price, ma_window)
            if deviation is not None:
                # 이 영역은 5초마다 다시 그려져서 팝오버를 열어둬도 곧 닫히므로, 설명은
                # 가격 과열도 탭의 ❓ 버튼에 모아두고 여기서는 라벨만으로 뜻이 통하게 둔다.
                with st.container(key="price_row_deviation"):
                    # SKHY 본장·마감을 나란히 보여줘야 하는지(프리장·애프터장 + 기준값 있음)를
                    # 칸을 나누기 전에 먼저 정한다. 4칸을 만들어 놓고 그 중 한 칸 안에서
                    # 다시 2칸으로 쪼개면, 그 두 지표만 나머지 형제 지표 폭의 절반이 돼서
                    # 간격이 제각각으로 보인다. 처음부터 5칸으로 평평하게 만들면 다섯 지표가
                    # 다 같은 폭·같은 간격을 갖는다.
                    adr = None
                    baseline = None
                    is_split = False
                    if TICKER == ADR_HOST_TICKER:
                        adr = fetch_adr_quote()
                        baseline = fetch_adr_baseline()
                        if adr:
                            is_split = adr["session"] != "정규장" and adr.get("prev_close") is not None

                    if is_split:
                        dev_col, adr_host_col, adr_session_col, adr_krw_col, adr_gap_col = st.columns(5)
                    else:
                        dev_col, adr_col, adr_krw_col, adr_gap_col = st.columns(4)
                    with dev_col.container(key="metric_small_deviation"):
                        st.metric(
                            f"{ma_window}일선 괴리율 (현재가 기준)",
                            f"{deviation:+.1%} (상위 {percentile:.0%})",
                        )
                    # 나스닥 상장 SK하이닉스(SKHY). 프리장·애프터장 체결까지 반영한다.
                    if TICKER == ADR_HOST_TICKER and adr:
                        adr_krw = adr["price"] * adr["fx"]
                        prev = adr.get("prev_close")
                        adr_delta = (
                            f"{(adr['price'] / prev - 1) * 100:+.2f}%" if prev else None
                        )
                        # 등락률이 무엇 대비인지 헷갈리지 않게 기준값을 그대로 적어준다
                        basis = (
                            "당일 정규장 종가" if adr["session"] == "애프터장" else "직전 거래일 종가"
                        )
                        basis_help = (
                            f"등락률은 {basis} ${prev:,.2f} 대비입니다."
                            if prev else "등락률 기준값을 구하지 못했습니다."
                        )
                        # 장이 닫혀 있으면 값이 안 움직이는 게 정상이라는 걸 라벨에서 바로 알 수 있게 한다
                        if adr.get("is_open"):
                            adr_label = f"SKHY ({adr['session']})"
                            # 본장과 나란히 좁은 칸에 넣을 때는 괄호가 있으면 한 줄에 안 들어가
                            # 줄바꿈되면서 값 위치가 옆 지표보다 아래로 밀린다. 괄호를 뺀 짧은 버전.
                            adr_label_compact = f"SKHY {adr['session']}"
                            adr_help = (
                                f"나스닥 상장 SK하이닉스. 마지막 체결 {adr['time'] or '-'} KST "
                                f"(환율 {adr['fx']:,.1f}원). 미국 프리장·애프터장 체결도 반영합니다.\n\n"
                                f"{basis_help}"
                            )
                        else:
                            adr_label = "SKHY (미국장 마감)"
                            adr_label_compact = "SKHY 마감"
                            us = _us_session_kst()
                            adr_help = (
                                f"미국장이 닫혀 있어 값이 멈춰 있는 게 정상입니다.\n\n"
                                f"마지막 체결: {adr['time'] or '-'} KST ({adr['session']})\n\n"
                                f"다음 프리장 개장: {adr['next_open'] or '-'} KST\n\n"
                                f"미국 거래시간(KST): 프리장 {us['pre']}–{us['open']}, 정규장 {us['open']}–익일 {us['close']}, "
                                f"애프터장 –익일 {us['after_end']} ({us['basis']} 기준)\n\n"
                                f"{_adr_day_session_note()}\n\n"
                                f"{basis_help}"
                            )
                        if is_split:
                            # 프리장·애프터장 체결가만 보이면 오늘 본장 종가가 얼마였는지
                            # 화면에서 사라진다. 등락률 기준값(prev)이 곧 그 본장 종가이므로
                            # 나란히 같이 보여준다.
                            host_prev = adr.get("host_prev_close")
                            host_delta = (
                                f"{(prev / host_prev - 1) * 100:+.2f}%" if host_prev else None
                            )
                            with adr_host_col.container(key="metric_small_adr_host"):
                                _metric_with_help(
                                    "SKHY 본장", f"${prev:,.2f}",
                                    "SKHY의 직전 정규장(본장) 종가입니다. "
                                    "프리장·애프터장 등락률은 이 값을 기준으로 계산합니다.\n\n"
                                    + (
                                        f"등락률은 그 전 정규장 종가 ${host_prev:,.2f} 대비입니다."
                                        if host_prev else "등락률 기준값을 구하지 못했습니다."
                                    ),
                                    key="adr_host",
                                    delta=host_delta, delta_color="normal",
                                )
                            with adr_session_col.container(key="metric_small_adr_session"):
                                _metric_with_help(
                                    adr_label_compact, f"${adr['price']:,.2f}", adr_help, key="adr",
                                    delta=adr_delta, delta_color="normal",
                                )
                        else:
                            with adr_col.container(key="metric_small_adr"):
                                _metric_with_help(
                                    adr_label, f"${adr['price']:,.2f}", adr_help, key="adr",
                                    delta=adr_delta, delta_color="normal",
                                )
                        # ADR 1주는 본주 0.1주에 해당하므로, 본주 환산가로 되돌려 비교한다
                        adr_per_share = adr_krw / ADR_SHARE_RATIO
                        with adr_krw_col.container(key="metric_small_adr_krw"):
                            _metric_with_help(
                                "SKHY 본주환산", f"{adr_per_share:,.0f}원",
                                f"ADR ${adr['price']:,.2f} × 환율 {adr['fx']:,.1f} = {adr_krw:,.0f}원 "
                                f"(ADR 1주). 공식 비율 1 ADR = 본주 {ADR_SHARE_RATIO}주로 나눠 "
                                "본주 1주 기준으로 환산한 금액입니다.",
                                key="adr_krw",
                            )
                        with adr_gap_col.container(key="metric_small_adr_gap"):
                            gap = (adr_per_share / close_price - 1) * 100
                            delta = None
                            if baseline:
                                base_gap = (baseline / ADR_SHARE_RATIO - 1) * 100
                                delta = f"{gap - base_gap:+.1f}%p vs 최근평균"
                            _metric_with_help(
                                "ADR 괴리율", f"{gap:+.1f}%",
                                f"공식 비율 1 ADR = 본주 {ADR_SHARE_RATIO}주 기준으로, ADR이 본주보다 "
                                "얼마나 비싸게 거래되는지입니다.\n\n"
                                "이 종목은 평소에도 30–40%대 프리미엄이 붙어 있어서, 절대값보다 "
                                "'최근 평균 대비 얼마나 벌어졌나'(아래 숫자)가 더 의미 있습니다.\n\n"
                                "한국 종가와 미국 시세는 최대 13시간 차이가 나므로, 이 값에는 "
                                "그 사이의 시장 변화가 섞여 있습니다. 차익거래 기회가 아니라 "
                                "미국 쪽 평가를 보는 선행 지표로 읽으세요.",
                                key="adr_gap",
                                delta=delta, delta_color="off",
                            )
        except Exception as exc:
            # 괴리율·ADR은 부가 정보라 현재가 표시는 그대로 두되, 사라진 이유는 남긴다.
            _note_optional_failure("괴리율·ADR", exc)

        st.caption(f"시장상태: {market_status} · 갱신시각: {updated_at}")
        # 장중에도 '종가'라고 적어 넘기는 바람에 AI가 진행 중인 가격을 확정 종가로 말했다.
        # 네이버가 필드 이름을 closePrice로 쓸 뿐 장중에는 현재가다. 상태에 맞는 말로 넘긴다.
        is_open = str(market_status).upper() == "OPEN"
        st.session_state["market_is_open"] = is_open
        st.session_state["market_status_raw"] = market_status
        st.session_state["price_updated_at"] = updated_at
        if is_open:
            _label, _state = "현재가", f"{_korea_session_now() or '정규장'} 진행 중 · {updated_at} 체결"
        else:
            _label, _state = "종가", f"정규장 마감 · {updated_at} 확정"
        st.session_state["current_price_summary"] = (
            f"{_label} {close_price:,}원, 전일대비 {change:+,}원 ({change_pct:+.2f}%) ({_state})")
        # AI 분석 탭에서 컨센서스 목표주가 대비 상승여력을 계산할 때 쓴다
        st.session_state["current_price_value"] = close_price
    except Exception as e:
        st.error(f"현재가 조회에 실패했습니다: {e}")
        st.session_state["current_price_summary"] = "현재가 데이터를 가져오지 못함"


@st.fragment(run_every=INTRADAY_REFRESH_SEC)
def render_intraday_chart():
    """장중 주가 추이. 분봉이라 1분에 한 번이면 충분하다.

    현재가 지표와 같은 5초로 돌리면 같은 그림을 12번 다시 그리게 되는데,
    이 차트가 화면에서 가장 큰 요소라 그 깜빡임이 제일 눈에 띄었다.
    """
    try:
        # 기준선을 그리는 데만 쓴다. fetch_current_price는 ttl=5로 캐시돼 있어서
        # 지표 쪽이 방금 받아 온 값을 그대로 재사용한다(추가 요청 없음).
        _quote = fetch_current_price(TICKER)
        close_price = int(_quote["closePriceRaw"])
        change = int(_quote["compareToPreviousClosePriceRaw"])
        intraday_df = fetch_intraday_price(TICKER)
        today_kst = dt.datetime.now(om.KST).date()

        # 본주 파트와 ADR 파트를 한 그림에 쌓고, 마지막에 버튼으로 묶는다.
        # 예전에는 분봉이 있을 때만 ADR을 붙여서, 분봉이 아직 없는 아침(프리장)에는
        # ADR 그래프가 통째로 사라졌다. 이제 어느 한쪽만 있어도 그 쪽을 보여준다.
        # 애프터장 색. 네이버 분봉이 이제 정규장 마감 이후(NXT) 체결까지 함께 주기
        # 시작해서(2026-09-16 확인), 그 구간을 정규장(빨강)과 구분해서 표시한다.
        POST_MARKET_COLOR = "#ff7f0e"
        fig_intraday = go.Figure()
        host_traces = 0
        host_shapes: list[dict] = []
        host_title = None
        x_start = x_end = None
        has_over = False
        # 화면에 그린 본주 데이터가 '오늘 것'인지. 휴장일에는 직전 거래일 분봉이 실려서
        # 시간만 보면 장중인 줄 알게 되므로, 기본 화면을 고를 때 같이 본다.
        host_is_today = False
        help_lines: list[str] = []

        # 프리장(08:00–09:00)에는 당일 분봉이 아직 없어 intraday_df가 비어 있다.
        # 이때는 정규장 선 없이 시간외 기록만으로 그린다.
        if intraday_df.empty:
            # 네이버 분봉은 자정을 넘기면 빈 배열이 된다. 그래서 밤에는 오늘 기록도,
            # 어제 분봉도 없어서 본주 쪽이 통째로 사라지고 전환 버튼까지 없어졌다.
            # 다행히 수집기가 08:00–20:00을 20초 간격으로 찍어두므로, 오늘 기록이 없으면
            # 틱 파일에 남아 있는 가장 최근 거래일로 본주 화면을 그려준다.
            over_all = load_over_market_ticks(TICKER, today_kst - dt.timedelta(days=7))
            over_only = over_all[over_all["시각"].dt.date == today_kst]
            fallback_day = None
            if over_only.empty and not over_all.empty:
                fallback_day = over_all["시각"].max().date()
                over_only = over_all[over_all["시각"].dt.date == fallback_day]

            if not over_only.empty:
                day = fallback_day or today_kst
                open_t = dt.datetime.combine(day, dt.time(9, 0))
                close_t = dt.datetime.combine(day, dt.time(15, 30))
                # 네이버는 정규장 시간대의 NXT 체결도 'OVER_MARKET'으로 준다. 라벨을 그대로
                # 믿으면 한낮 체결이 회색으로 칠해지므로, 색은 라벨이 아니라 시각으로 나눈다.
                segments = [
                    ("프리장", over_only[over_only["시각"] < open_t], "#7f7f7f"),
                    ("정규장", over_only[(over_only["시각"] >= open_t)
                                       & (over_only["시각"] <= close_t)], "#d62728"),
                    ("애프터장", over_only[over_only["시각"] > close_t], POST_MARKET_COLOR),
                ]
                for label, seg, color in segments:
                    if seg.empty:
                        continue
                    fig_intraday.add_trace(go.Scatter(
                        x=seg["시각"], y=seg["가격"],
                        # 개장 직후엔 점이 1–2개뿐이라 선만으로는 아무것도 안 보인다.
                        # 마커를 같이 찍어 초반에도 보이게 한다.
                        mode="lines+markers" if len(seg) < 10 else "lines",
                        line=dict(color=color), marker=dict(size=4), name=label,
                        hovertemplate="%{x|%H:%M}  %{y:,.0f}원<extra>" + label + "</extra>",
                    ))
                    host_traces += 1
                has_over = True
                host_is_today = fallback_day is None

                x_start = min(over_only["시각"].min().to_pydatetime(),
                              dt.datetime.combine(day, dt.time(8, 0)))
                x_end = max(over_only["시각"].max().to_pydatetime(),
                            dt.datetime.combine(day, dt.time(9, 0)))
                # 오늘 프리장만 그릴 때는 아직 정규장 전이라 기준선이 '직전 종가'(=close_price).
                # 지난 거래일을 되살려 그릴 때는 그 날의 종가가 close_price이므로 전일 종가로.
                base_price = close_price if host_is_today else close_price - change
                # add_hline(도형)이 아니라 트레이스로 그려야 ADR로 전환할 때 같이 숨는다.
                fig_intraday.add_trace(go.Scatter(
                    x=[x_start, x_end], y=[base_price, base_price], mode="lines",
                    line=dict(color="gray", dash="dash", width=1), opacity=0.6,
                    name="기준 종가", hoverinfo="skip", showlegend=False,
                ))
                host_traces += 1

                if host_is_today:
                    host_title = f"프리장 ({day})"
                    help_lines.append(
                        f"점선은 직전 정규장 종가({base_price:,}원) 기준선입니다. "
                        "09:00에 정규장이 열리면 본장 그래프에 이어붙습니다."
                    )
                else:
                    host_title = f"본주 ({day})"
                    # 정규장 시작·종료 세로선은 아래 공통 코드가 host_shapes로 그린다
                    for boundary in (open_t, close_t):
                        host_shapes.append(dict(
                            type="line", x0=boundary, x1=boundary, yref="paper", y0=0, y1=1,
                            line=dict(color="gray", dash="dot", width=1), opacity=0.35,
                        ))
                    help_lines.append(
                        f"네이버 분봉이 자정에 초기화돼서, 서버가 20초마다 직접 기록한 값으로 "
                        f"{day} 하루치를 그렸습니다(08:00–20:00). 점선은 전 거래일 종가"
                        f"({base_price:,}원) 기준선이고, 세로 점선은 정규장 시작·종료 시각입니다."
                    )
        else:
            trade_date = intraday_df["시각"].iloc[-1].date()
            x_start = dt.datetime.combine(trade_date, dt.time(9, 0))
            x_end = dt.datetime.combine(trade_date, dt.time(15, 30))
            prev_close = close_price - change

            # 네이버 분봉이 2026-09-16부터 정규장 마감(15:30) 이후 시간외(NXT) 체결까지
            # 같은 API로 함께 준다. 그 구간을 정규장과 갈라 애프터장(주황)으로 따로 그린다 —
            # 안 그러면 정규장 빨간 선이 마감 이후에도 계속 늘어나서, 아래서 덧그리는
            # 직접 수집 데이터(예전 방식)와 같은 구간에 두 겹으로 겹쳐 보였다.
            regular_df = intraday_df[intraday_df["시각"] <= x_end]
            naver_post_df = intraday_df[intraday_df["시각"] > x_end]

            # 직접 쌓아둔 시간외 체결가. 프리장은 네이버 분봉에 여전히 없어서 이걸로 채운다.
            # 애프터장은 네이버 분봉이 비어 있을 때만(개편 이전으로 되돌아가는 경우 대비)
            # 폴백으로 쓴다 — naver_post_df와 동시에 그리면 다시 겹친다.
            over_ticks = load_over_market_ticks(TICKER, trade_date)
            chart_date = trade_date
            if not over_ticks.empty:
                chart_date = max(trade_date, over_ticks["시각"].max().date())
            # 프리장 = 화면 기준일의 정규장 개장 전
            pre_ticks = over_ticks[
                (over_ticks["시각"].dt.date == chart_date)
                & (over_ticks["시각"] < dt.datetime.combine(chart_date, dt.time(9, 0)))
            ]
            post_ticks = pd.DataFrame() if not naver_post_df.empty else over_ticks[
                (over_ticks["시각"].dt.date == trade_date) & (over_ticks["시각"] > x_end)
            ]
            post_from_naver = not naver_post_df.empty
            if not pre_ticks.empty:
                x_start = min(x_start, pre_ticks["시각"].min().to_pydatetime())
            if post_from_naver:
                x_end = max(x_end, naver_post_df["시각"].max().to_pydatetime())
            elif not post_ticks.empty:
                x_end = max(x_end, post_ticks["시각"].max().to_pydatetime())
            if not pre_ticks.empty and chart_date > trade_date:
                # 전 거래일 정규장 + 어젯밤 애프터장 + 오늘 아침 프리장을 한 흐름으로 보여준다
                x_end = max(x_end, pre_ticks["시각"].max().to_pydatetime())

            # --- 본주 트레이스 (기본 표시) ---
            # 범례 순서를 ADR(SKHY) 쪽과 맞추기 위해 프리장 -> 정규장 -> 애프터장 순으로 추가한다.
            host_traces = 0
            if not pre_ticks.empty:
                fig_intraday.add_trace(go.Scatter(
                    x=pre_ticks["시각"], y=pre_ticks["가격"],
                    mode="lines", line=dict(color="#7f7f7f"), name="프리장",
                    hovertemplate="%{x|%H:%M}  %{y:,.0f}원<extra>프리장</extra>",
                ))
                host_traces += 1
            fig_intraday.add_trace(go.Scatter(
                x=regular_df["시각"], y=regular_df["현재가"],
                mode="lines", line=dict(color="#d62728"), name="정규장",
                hovertemplate="%{x|%H:%M}  %{y:,.0f}원<extra>정규장</extra>",
            ))
            host_traces += 1
            post_df = naver_post_df if post_from_naver else post_ticks
            post_y_col = "현재가" if post_from_naver else "가격"
            if not post_df.empty:
                fig_intraday.add_trace(go.Scatter(
                    x=post_df["시각"], y=post_df[post_y_col],
                    mode="lines", line=dict(color=POST_MARKET_COLOR), name="애프터장",
                    hovertemplate="%{x|%H:%M}  %{y:,.0f}원<extra>애프터장</extra>",
                ))
                host_traces += 1
            has_over = not pre_ticks.empty or not post_df.empty

            # 전일 종가 기준선을 도형(shape)이 아니라 트레이스로 그린다.
            # 그래야 아래 버튼으로 본주/ADR을 바꿀 때 같이 숨겨진다.
            fig_intraday.add_trace(go.Scatter(
                x=[x_start, x_end], y=[prev_close, prev_close], mode="lines",
                line=dict(color="gray", dash="dash", width=1), opacity=0.6,
                name="전일 종가", hoverinfo="skip", showlegend=False,
            ))
            host_traces += 1

            host_is_today = chart_date == today_kst
            title_date = f"{trade_date}" if chart_date == trade_date else f"{trade_date} – {chart_date}"
            # 큰 제목은 그래프 위 Streamlit 헤더가 맡고, 그래프 안 제목은 '지금 무엇을 보는지'만 표시한다
            host_title = f"본주 ({title_date})"

            # 정규장 시작·종료 세로선. 본주 볼 때만 필요하므로 버튼에서 같이 켜고 끈다.
            if has_over:
                for boundary in (dt.datetime.combine(trade_date, dt.time(9, 0)),
                                 dt.datetime.combine(trade_date, dt.time(15, 30))):
                    host_shapes.append(dict(
                        type="line", x0=boundary, x1=boundary, yref="paper", y0=0, y1=1,
                        line=dict(color="gray", dash="dot", width=1), opacity=0.35,
                    ))
                help_lines.append(
                    "회색 선은 프리장(08:00부터, 네이버 분봉에 없어 서버가 20초마다 직접 기록한 "
                    "값입니다 — 서버가 꺼져 있던 시간대는 비어 있습니다)이고, "
                    "주황 선은 정규장 마감(15:30) 이후 시간외(NXT) 체결입니다"
                    + (" — 네이버가 분봉으로 같이 주기 시작해서 정규장(빨강)과 색으로만 구분했습니다."
                       if post_from_naver else
                       "(네이버 분봉에 없어 서버가 직접 기록한 값입니다).")
                    + "\n\n세로 점선은 정규장 시작·종료 시각입니다."
                )
            else:
                help_lines.append(
                    "점선은 전일 종가 기준선입니다. "
                    "장 마감 후에는 마지막 거래일의 09:00–15:30 데이터가 표시됩니다."
                )

        # --- ADR(SKHY) 트레이스: 미국 프리장–애프터장 전 구간 ---
        # 본주 파트가 비어 있어도 붙인다. 한국 분봉이 없는 아침에도 ADR은 볼 수 있어야 한다.
        host_available = host_traces > 0
        adr_df = fetch_adr_intraday() if TICKER == ADR_HOST_TICKER else pd.DataFrame()
        adr_quote = fetch_adr_quote() if not adr_df.empty else None
        adr_shapes: list[dict] = []
        adr_start = adr_end = adr_day = None

        # 어느 쪽을 먼저 보여줄지: 한국장이 실제로 돌아가는 시간이면 본주, 아니면 ADR.
        # 한국이 닫혀 있는 동안 움직이는 건 미국 쪽이라, 멈춘 본주 그래프를 띄워두는 것보다
        # 지금 값이 변하는 화면을 먼저 보여주는 게 맞다. 버튼으로 언제든 되돌릴 수 있다.
        korea_session = _korea_session_now()
        korea_live = korea_session is not None and host_is_today
        show_host_first = host_available and (korea_live or adr_df.empty)

        if not adr_df.empty:
                adr_visible = not show_host_first
                # 본주 그래프와 같은 색 규칙: 정규장 빨강, 프리장 회색, 애프터장 주황.
                # 범례 이름도 본주와 통일(프리장/정규장/애프터장) — "(ADR)"을 붙이면
                # 모바일 폭에서 줄바꿈이 일어나 본주 범례와 어긋나 보였다. 호스트/ADR
                # 트레이스는 visible 토글로 항상 한쪽만 화면에 보이니 이름이 겹쳐도 안전하다.
                # 구간이 끊겨 보이지 않게, 이어지는 지점 한 점씩 겹쳐서 선을 붙인다.
                for label, color in (("프리장", "#7f7f7f"), ("정규장", "#d62728"), ("애프터장", POST_MARKET_COLOR)):
                    seg = adr_df[adr_df["세션"] == label]
                    if seg.empty:
                        continue
                    idx = seg.index
                    lo = max(idx.min() - 1, 0)
                    hi = min(idx.max() + 2, len(adr_df))
                    seg = adr_df.iloc[lo:hi] if label != "프리장" else adr_df.iloc[idx.min():hi]
                    fig_intraday.add_trace(go.Scatter(
                        x=seg["시각"], y=seg["가격"], mode="lines",
                        line=dict(color=color), name=label, visible=adr_visible,
                        hovertemplate="%{x|%H:%M}  $%{y:,.2f}<extra>" + label + "</extra>",
                    ))
                # 하루 전체를 그리는 그래프라 기준선은 세션과 무관하게 '직전 거래일 종가'다
                adr_prev = (adr_quote or {}).get("prev_day_close")
                if adr_prev:
                    fig_intraday.add_trace(go.Scatter(
                        x=[adr_df["시각"].min(), adr_df["시각"].max()], y=[adr_prev, adr_prev],
                        mode="lines", line=dict(color="gray", dash="dash", width=1), opacity=0.6,
                        name="전일 종가(ADR)", hoverinfo="skip", showlegend=False, visible=adr_visible,
                    ))
                # 미국 정규장 시작·종료(한국시간)에도 본주와 똑같이 세로 점선을 넣는다
                reg = adr_df[adr_df["세션"] == "정규장"]
                if not reg.empty:
                    for boundary in (reg["시각"].min().to_pydatetime(), reg["시각"].max().to_pydatetime()):
                        adr_shapes.append(dict(
                            type="line", x0=boundary, x1=boundary, yref="paper", y0=0, y1=1,
                            line=dict(color="gray", dash="dot", width=1), opacity=0.35,
                        ))
                adr_start = adr_df["시각"].min().to_pydatetime()
                adr_end = adr_df["시각"].max().to_pydatetime()
                adr_day = adr_df["시각"].max().date()

        # 어느 쪽을 먼저 보여주든, 반대쪽은 반드시 숨겨야 한다.
        # ADR 트레이스에만 visible을 주고 본주는 기본값(보임)으로 두면, 본주가 안 숨어서
        # 원(150만)과 달러(160) 두 선이 한 y축에 같이 그려진다.
        if host_available and not adr_df.empty:
            for i, trace in enumerate(fig_intraday.data):
                trace.visible = (i < host_traces) == show_host_first

        if not host_available and adr_df.empty:
            # 한국 분봉도 시간외 기록도 ADR도 없는 시간대(휴장일 새벽 등).
            # 예전에는 아무것도 그리지 않고 조용히 넘어가서, 그래프가 사라진 건지
            # 원래 데이터가 없는 건지 구분이 안 됐다.
            st.caption(":gray[장중 주가 추이: 아직 오늘 체결 기록이 없습니다.]")
        else:
            # 처음 보여줄 쪽 (show_host_first에서 이미 정해졌다)
            if show_host_first:
                view_title, view_range = host_title, [x_start, x_end]
                view_ytitle, view_shapes = "현재가(원)", host_shapes
            else:
                view_title, view_range = f"SKHY ({adr_day})", [adr_start, adr_end]
                view_ytitle, view_shapes = "SKHY($)", adr_shapes
            # ADR 화면은 정규장(빨강)/시간외(회색)를 색으로 구분하므로 범례가 있어야 읽힌다
            _style_chart_mobile(fig_intraday, title=view_title,
                                show_legend=has_over or not adr_df.empty)
            fig_intraday.update_xaxes(range=view_range, tickformat="%H:%M")
            fig_intraday.update_yaxes(title_text=view_ytitle)
            fig_intraday.update_layout(shapes=view_shapes)

            # 전환 버튼은 양쪽 다 있을 때만 의미가 있다
            if host_available and not adr_df.empty:
                total = len(fig_intraday.data)
                host_vis = [i < host_traces for i in range(total)]
                adr_vis = [i >= host_traces for i in range(total)]
                # updatemenus는 브라우저에서 바로 처리돼 Streamlit 재실행이 없다.
                # 그래서 전환이 끊기지 않고 부드럽게 이어진다.
                # 버튼은 제목과 같은 줄의 오른쪽 끝에 둔다.
                # 범례는 왼쪽(x=0, y=1.02)에 깔리므로, 오른쪽 위로 빼야 서로 안 가린다.
                # updatemenus는 xref/yref를 지원하지 않아(plotly 5.x) paper 좌표로만 잡는다.
                fig_intraday.update_layout(margin=dict(t=88))
                fig_intraday.update_layout(
                    updatemenus=[dict(
                        type="buttons", direction="right",
                        x=1.0, xanchor="right", y=1.28, yanchor="top",
                        # 박스 없이 글자만. 선택 표시(showactive)를 끄면 배경 하이라이트도 없어진다.
                        # 지금 어느 쪽을 보고 있는지는 제목이 바뀌어서 알 수 있다.
                        # (plotly 5.x의 Updatemenu에는 activecolor 속성이 없다)
                        showactive=False, pad=dict(t=0, b=0, l=0, r=0),
                        bgcolor="rgba(0,0,0,0)",
                        bordercolor="rgba(0,0,0,0)", borderwidth=0,
                        font=dict(size=12, color="#4a8ec2"),
                        buttons=[
                            dict(label="본주", method="update",
                                 args=[{"visible": host_vis},
                                       {"title.text": host_title,
                                        "xaxis.range": [x_start, x_end],
                                        "xaxis.tickformat": "%H:%M",
                                        "yaxis.title.text": "현재가(원)",
                                        "shapes": host_shapes,
                                        "transition": {"duration": 350, "easing": "cubic-in-out"}}]),
                            dict(label="ADR(SKHY)", method="update",
                                 args=[{"visible": adr_vis},
                                       # 제목이 길면 좁은 화면에서 전환 버튼과 겹친다.
                                       # 한국시간이라는 설명은 ? 도움말에 들어 있으므로 여기서는 뺀다.
                                       {"title.text": f"SKHY ({adr_day})",
                                        "xaxis.range": [adr_start, adr_end],
                                        "xaxis.tickformat": "%H:%M",
                                        "yaxis.title.text": "SKHY($)",
                                        "shapes": adr_shapes,
                                        "transition": {"duration": 350, "easing": "cubic-in-out"}}]),
                        ],
                    )],
                )

            # 긴 설명은 화면을 어지럽히므로 제목 옆 ? 버튼 안으로 넣는다
            # (본주 쪽 설명은 위에서 이미 help_lines에 담아뒀다)
            adr_range_txt = (
                f"(프리장 04:00 – 애프터장 20:00 ET, 한국시간 {adr_start:%H:%M}–{adr_end:%H:%M})"
                if adr_start else ""
            )
            if not adr_df.empty:
                if show_host_first:
                    help_lines.append(
                        f"**ADR(SKHY) 버튼**을 누르면 나스닥 상장분의 하루치가 같은 자리에 나옵니다 "
                        f"{adr_range_txt}.\n\n"
                        "ADR 화면도 본주와 같은 색 규칙입니다. 정규장은 빨간색, 프리장·애프터장은 회색.\n\n"
                        f"{_adr_day_session_note()}"
                    )
                elif host_available:
                    # 한국장이 닫혀 있어 ADR을 먼저 띄운 경우
                    help_lines.append(
                        f"지금은 한국 시장(프리장 08:00–09:00 · 정규장 09:00–15:30 · 애프터장 15:40–20:00)이 "
                        f"열려 있지 않아, 값이 계속 움직이는 나스닥 상장분(SKHY) {adr_day} 하루치를 "
                        f"먼저 보여줍니다 {adr_range_txt}.\n\n"
                        "**본주 버튼**을 누르면 국내 그래프로 돌아갑니다. "
                        "한국장이 열리면 자동으로 본주가 기본 화면이 됩니다."
                    )
                else:
                    help_lines.append(
                        f"한국 분봉이 아직 없어 나스닥 상장분(SKHY) {adr_day} 하루치를 먼저 보여줍니다 "
                        f"{adr_range_txt}. 정규장은 빨간색, 프리장·애프터장은 회색입니다.\n\n"
                        "오늘 국내 체결이 쌓이면 **본주 / ADR 전환 버튼**이 생깁니다."
                    )
            _bold_label_with_help("장중 주가 추이", "\n\n".join(help_lines), key="intraday")
            st.plotly_chart(fig_intraday, width="stretch", key="chart_intraday_price", config=PLOTLY_CONFIG)
            # 야후 분봉이 거래 시간 중에 멈추면 ai_inputs가 네이버 최신 체결가 몇 점을 이어 붙인다(출처 열). 그 사실을 숨기면
            # 직선 구간을 실제 흐름으로 읽게 되므로 ADR 화면일 때 밝힌다.
            if not show_host_first and not adr_df.empty and "출처" in adr_df.columns:
                from_naver = adr_df[adr_df["출처"] == "네이버"]
                if not from_naver.empty:
                    yahoo_last = adr_df[(adr_df["출처"] != "네이버") & (adr_df["시각"] < from_naver["시각"].min())]["시각"].max()
                    st.caption(
                        f":orange[야후 분봉이 {yahoo_last:%m-%d %H:%M}(KST) 이후 비어 있어, 네이버 체결가 "
                        f"{len(from_naver)}점을 이어 붙였습니다. 점 사이의 직선은 실제 흐름이 아닙니다.]")
    except Exception as exc:
        _note_optional_failure("장중 주가 추이", exc)


def _flow_metric_row(items: list[tuple[str, float | None]], row_key: str) -> None:
    """순매수=초록 / 순매도=빨강으로 칠한 지표 줄. st.metric은 delta만 색을 입히고
    값에는 못 입혀서, 컨테이너 key에 buy/sell을 넣고 CSS로 숫자까지 칠한다."""
    with st.container(key=row_key):
        cols = st.columns(len(items))
        for col, (label, value) in zip(cols, items):
            if value is not None and not np.isfinite(value):
                value = None            # NaN이 f-string에 들어가면 'nan주'로 찍힌다
            side = "none" if not value else ("buy" if value > 0 else "sell")
            with col.container(key=f"metric_small_flow_{side}_{label}"):
                st.metric(
                    label,
                    f"{value:+,.0f}주" if value is not None else "N/A",
                    delta={"buy": "순매수", "sell": "순매도"}.get(side),
                    delta_color="off",
                )


@st.fragment(run_every=MARKET_FLOW_REFRESH_SEC)
def render_stock_investor_flow():
    """이 종목의 투자자별 수급. 장중엔 KIS 추정 가집계, 마감 뒤엔 당일 확정치.

    예전엔 이 자리가 '코스피 전체 수급'(네이버 sise/investorDealTrendDay.naver)이었는데
    그 페이지가 410으로 사라졌다(CONTEXT.md §5). 어차피 '이 종목 얘기가 아니다'라는
    단서를 계속 달아야 하던 지표라, 같은 자리를 종목별 값으로 바꿔 채운다.
    """
    try:
        # 외국계 창구 줄은 예전에 코스피 수급 블록 '안'에 있었다. 그래서 네이버가 죽자
        # 멀쩡한 이 줄까지 같이 사라졌다. 이제 바깥에서 독립적으로 그린다.
        _render_foreign_desk_line()

        try:
            daily = fetch_investor_daily_kis(TICKER)
        except Exception:
            daily = pd.DataFrame()
        confirmed = None
        if not daily.empty:
            last = daily.iloc[-1]
            # 세 값이 다 0이면 아직 집계 전이다(마감 직후 잠깐 그렇다).
            if any(abs(float(last[c] or 0)) > 0 for c in INVESTOR_COLUMNS):
                confirmed = last

        intraday = _korea_session_now() == "정규장"
        today = dt.date.today()
        has_today = confirmed is not None and confirmed["날짜"].date() == today

        if intraday or not has_today:
            # 장중이면 확정치가 아직 없거나 있어도 진행 중이다. 추정 가집계를 쓴다.
            est = fetch_investor_estimate(TICKER) if intraday else {}
            if est:
                foreign, inst = est.get("외국인"), est.get("기관")
                _bold_label_with_help(
                    f"이 종목 투자자 동향 (장중 추정 · {est['차수']}/{est['집계수']}차 집계)",
                    "**증권사가 장중에 집계하는 추정치입니다(한국투자증권 Open API).** "
                    "거래소 확정 수급은 마감 뒤에야 나오는데, 그 사이를 메워 줍니다.\n\n"
                    "**개인은 여기에 없습니다.** 외국인·기관 두 분류만 제공되고, 합계에서 빼서 "
                    "개인을 유도하면 기타법인이 섞여 실제와 어긋납니다.\n\n"
                    "하루 몇 차례 갱신되는 누적값이라 분 단위로 움직이지는 않습니다. "
                    "추정치이므로 마감 후 확정치와 차이가 납니다 — 실측 예로 추정 +483천주 vs "
                    "확정 +716천주였습니다. 방향(사는 날/파는 날)을 보는 용도로 쓰세요.\n\n"
                    "일별 확정 수급의 긴 추이는 **수급 현황** 탭에 있습니다.",
                    key="stock_investor_est",
                )
                _flow_metric_row(
                    [("외국인", foreign), ("기관", inst),
                     ("외국인+기관", None if foreign is None or inst is None else foreign + inst)],
                    "price_row_stock_investor",
                )
                return
            if confirmed is None:
                return

        # 마감 뒤(또는 장중 추정이 없을 때): 가장 최근 거래일 확정치
        if confirmed is None:
            return
        stamp = f"{confirmed['날짜']:%m-%d}"
        _bold_label_with_help(
            f"이 종목 투자자 동향 ({stamp} 확정)",
            "거래소 확정 수급입니다(한국투자증권 Open API). **마감 12분 뒤면 이미 나옵니다** — "
            "네이버 일별 수급이 18시를 넘겨야 올라오는 것보다 두세 시간 빠릅니다.\n\n"
            "장중에는 이 자리에 증권사 추정 가집계(외국인·기관)가 대신 표시됩니다.\n\n"
            "일별 확정 수급의 긴 추이는 **수급 현황** 탭에 있습니다.",
            key="stock_investor_confirmed",
        )
        _flow_metric_row(
            [(c, float(confirmed[c]) if confirmed[c] is not None else None)
             for c in INVESTOR_COLUMNS],
            "price_row_stock_investor",
        )
    except Exception as exc:
        _note_optional_failure("종목 투자자 동향", exc)

_boot_lap("상단(사이드바·타이틀·CSS) 완료")


def _prefetch_slow_caches(ticker: str) -> None:
    """탭이 곧 부를 느린 외부 조회를 병렬로 미리 받아 캐시에 채운다.

    첫 렌더(캐시가 빈 상태)는 탭을 위에서부터 하나씩 그리며 외부 조회를 순서대로 기다려서 12초 넘게 걸렸다
    (2026-11-18 실측: DRAM 2.2초·과열도 3.9초·수급 2.1초 …). 이 조회들은 서로 독립이라 한꺼번에 던지면
    위쪽 현재가·장중 차트를 그리는 동안 뒤에서 끝난다. 탭이 같은 인자로 부르면 캐시 적중이고, 아직 도는 중이면
    그 호출을 기다릴 뿐 결과는 같다. **인자는 탭이 부르는 것과 정확히 같아야 캐시 키가 맞는다.**
    화면에 안 보이는 탭의 조회는 던지지 않는다(아무도 안 보는 데이터로 외부 요청만 늘리지 않으려고).
    """
    shown = set(globals().get("visible_tab_labels") or ALL_TAB_LABELS)
    jobs = [lambda: fetch_long_history_live(ticker, years=25)]     # 수급 현황·가격 과열도가 공유
    jobs.append(lambda: fetch_investor_daily_kis(ticker))          # 상단 '종목 투자자 동향'이 곧 부른다
    if "수급 현황" in shown:
        lookback = st.session_state.get("lookback_days_slider", DEFAULT_LOOKBACK_DAYS)   # 탭이 읽는 것과 같은 값
        jobs += [lambda: fetch_investor_netbuy(ticker, lookback), lambda: fetch_daily_ohlcv(ticker, lookback),
                 lambda: fetch_holding_anchor(ticker)]
    if any(lbl.startswith("DRAM") for lbl in shown):
        jobs += [fetch_dram_module_prices, fetch_dram_chip_prices]
    if "가격 과열도" in shown:
        jobs.append(lambda: ai_inputs.fetch_us_daily("%5ESOX"))
    if "빅테크 Capex" in shown:
        jobs.append(fetch_bigtech_capex)
    if "애널리스트" in shown:
        jobs.append(lambda: fetch_analyst_reports(ticker, count=40))
    if shown & {"재무 데이터", "애널리스트", "AI 분석"}:
        jobs.append(lambda: fetch_stock_snapshot(ticker))
    if "재무 데이터" in shown:
        jobs.append(lambda: fetch_fnguide_page(ticker))

    def _run(job) -> None:
        try:
            job()
        except Exception:
            pass     # 여기서 실패해도 탭이 자기 자리에서 다시 부르고 자기 방식으로 오류를 보인다

    pool = _streamlit_pool(len(jobs))
    for job in jobs:
        pool.submit(_run, job)
    pool.shutdown(wait=False)      # 기다리지 않는다 — 화면 그리기와 겹쳐서 도는 게 목적


_prefetch_slow_caches(TICKER)

# 셋을 따로 부른다. 각자 자기 주기로 돌고, 하나가 갱신돼도 나머지는 그대로 있는다.
_lf_t = time.monotonic()
render_current_price()
if _BOOT_PROFILE:
    print(f"[boot]   현재가 지표 {time.monotonic() - _lf_t:.2f}s", flush=True)
_lf_t = time.monotonic()
render_intraday_chart()
if _BOOT_PROFILE:
    print(f"[boot]   장중 차트 {time.monotonic() - _lf_t:.2f}s", flush=True)
_lf_t = time.monotonic()
render_stock_investor_flow()
if _BOOT_PROFILE:
    print(f"[boot]   종목 투자자 동향 {time.monotonic() - _lf_t:.2f}s", flush=True)

_boot_lap("현재가·장중차트·종목수급 완료")

st.divider()

REFRESH_CHECK_INTERVAL_SEC = 60  # 예약된 시각이 지났는지 확인하는 주기

# 탭마다 데이터 성격이 달라 자동 새로고침 시각을 그룹별로 따로 둔다.
MARKET_DATA_REFRESH_HOURS = [16, 17, 18, 19]  # 수급현황·가격과열도·선물경보·통합신호·조기신호(종가/수급 기반)
DRAM_REFRESH_HOURS = [13, 16, 20]
BIGTECH_CAPEX_REFRESH_HOURS = [16]
# AI 분석: 장 전(8시) · 장중 매시(9~15) · 마감 후 확정판(16시). 하루 9번.
# 무료 등급이 모델당 하루 20회쯤이고 리포트·공시·재무 요약이 0~5번을 쓰므로 여유가 있다.
# AI 분석의 예약 생성은 수집기(ai_report.tick)가 맡는다. 화면은 저장된 것을 읽기만
# 한다. 양쪽이 다 만들면 브라우저를 열어 둔 날 하루 26회가 되어 무료 한도(모델당 20회)를
# 넘기고, 그 시점부터 폴백 모델로 떨어져 품질이 그날 통째로 내려앉는다.
# 예약 시각은 ai_report.REFRESH_HOURS에 있다.


# 선물·통합 신호 계열 탭이 쓰는 데이터. 코스피200 선물 이력은 페이지마다 다음 조회 날짜가
# 앞 응답에서 나와서 병렬로 못 받고, 700일을 채우는 데 8초 넘게 걸린다.
# 이 탭들은 기본으로 꺼져 있으므로, 켜져 있을 때만 미리 데워둔다.
_FUTURES_TAB_LABELS = {"선물 경보", "통합 신호", "수급 약화 경고", "수급 강세 신호", "매매 신호"}


def _refresh_market_data_caches() -> None:
    """수급현황·가격과열도·선물경보·통합신호·하락·상승 조기신호 탭이 공유하는 종가/수급 기반 캐시."""
    fetch_investor_netbuy.clear()
    fetch_backtest_history.clear()
    fetch_latest_bars.clear()
    fetch_yahoo_history.clear()
    fetch_investor_netbuy(TICKER, DEFAULT_LOOKBACK_DAYS)
    fetch_backtest_history(TICKER, target_days=700)
    fetch_latest_bars(TICKER)
    fetch_yahoo_history("SOX")
    fetch_yahoo_history("DXY")

    # 선물 이력은 화면에 쓰는 탭이 켜져 있을 때만. 꺼져 있는데 데워두면 아무도 안 보는
    # 데이터를 받느라 예약 새로고침이 8초 넘게 멈춘다.
    # (사이드바에서 만들어지는 visible_tab_labels를 쓴다. _visible_tab_labels는 탭을
    #  실제로 그리는 시점에야 생기는데, 이 함수는 그보다 먼저 불릴 수 있다.)
    if _FUTURES_TAB_LABELS & set(globals().get("visible_tab_labels") or ALL_TAB_LABELS):
        fetch_futures_foreign_history.clear()
        fetch_latest_futures_bars.clear()
        fetch_futures_foreign_history(target_days=700)
        fetch_latest_futures_bars()


def _refresh_dram_caches() -> None:
    _fetch_dram_soup.clear()
    fetch_dram_module_prices.clear()
    fetch_dram_chip_prices.clear()
    fetch_dram_module_prices()
    fetch_dram_chip_prices()


def _refresh_bigtech_capex_cache() -> None:
    fetch_bigtech_capex.clear()
    fetch_bigtech_capex()


def _mark_ai_analysis_due() -> None:
    """여기서 바로 만들지 않고 '만들어야 함' 표시만 남긴다.

    이 함수가 불리는 시점은 탭이 그려지기 **전**이다. 과열도·DRAM 요약은 그 탭이
    그려질 때 전역 변수에 채워지므로, 여기서 만들면 그 둘이 '계산되지 않음'으로 빠진다.
    실제 생성은 파일 맨 끝(탭을 다 그린 뒤)에서 한다.
    """
    st.session_state["_ai_refresh_pending"] = True


REFRESH_GROUPS = [
    ("market_data", "수급 현황 / 가격 과열도", MARKET_DATA_REFRESH_HOURS, _refresh_market_data_caches),
    ("dram", "DRAM 시세", DRAM_REFRESH_HOURS, _refresh_dram_caches),
    ("bigtech_capex", "빅테크 Capex", BIGTECH_CAPEX_REFRESH_HOURS, _refresh_bigtech_capex_cache),
]


def _refresh_all_indicator_caches(progress_bar=None) -> None:
    """'지표 새로고침' 버튼용: 예약된 자동 새로고침 대상 전체를 한 번에 갱신한다."""
    steps = [(label, fn) for _, label, _, fn in REFRESH_GROUPS]
    # 디시 갤러리는 커뮤니티 탭이 켜져 있을 때만. 꺼놓고도 매번 긁으면
    # 아무도 안 보는 데이터를 받느라 새로고침이 1초 가까이 길어진다.
    if "커뮤니티" in (globals().get("visible_tab_labels") or ALL_TAB_LABELS):
        fetch_dc_gallery_posts.clear()
        steps.append(("디시인사이드 주식갤러리",
                      lambda: fetch_dc_gallery_posts(STOCK_NAME, DEFAULT_COMMUNITY_POST_COUNT)))
    for i, (label, fetch_fn) in enumerate(steps):
        if progress_bar is not None:
            progress_bar.progress(i / len(steps), text=f"{label} 수집 중... ({i + 1}/{len(steps)})")
        try:
            fetch_fn()
        except Exception:
            pass  # 개별 항목이 실패해도 새로고침은 계속 진행하고, 각 탭에서 자체적으로 에러를 표시한다.
    if progress_bar is not None:
        progress_bar.progress(1.0, text="완료! 화면을 갱신합니다...")


def _last_passed_schedule_slot(hours: list[int], now: dt.datetime) -> dt.datetime:
    """hours(0–23) 중 now 이전에 지난 가장 최근 시각을 반환한다.
    오늘의 첫 시각도 아직 안 지났다면 어제의 마지막 시각을 반환한다."""
    today_slots = sorted(now.replace(hour=h, minute=0, second=0, microsecond=0) for h in hours)
    passed_today = [s for s in today_slots if s <= now]
    if passed_today:
        return passed_today[-1]
    return (now - dt.timedelta(days=1)).replace(hour=max(hours), minute=0, second=0, microsecond=0)


def _next_schedule_slot(hours: list[int], now: dt.datetime) -> dt.datetime:
    today_slots = sorted(now.replace(hour=h, minute=0, second=0, microsecond=0) for h in hours)
    upcoming_today = [s for s in today_slots if s > now]
    if upcoming_today:
        return upcoming_today[0]
    return (now + dt.timedelta(days=1)).replace(hour=min(hours), minute=0, second=0, microsecond=0)


@st.cache_resource(show_spinner="불러오는 중...")
def _get_global_refresh_state_store() -> dict:
    """세션마다 따로 있는 st.session_state와 달리, 서버 전체에서 공유되는 새로고침 상태 저장소.
    브라우저를 새로고침하거나 새 세션이 열려도 그룹별 '진짜 마지막 데이터 갱신 시각'을 그대로 유지한다.
    market_data는 티커별로 분리해야, 서로 다른 종목을 보는 세션들이 이 상태를 공유하면서 한쪽 종목이
    예약 새로고침을 가로채 다른 종목은 갱신되지 않는 문제가 생기지 않는다."""
    return {}


def _group_state_key(name: str) -> str:
    return f"{name}:{TICKER}" if name == "market_data" else name


def _get_group_refresh_state(group_key: str, hours: list[int]) -> dict:
    store = _get_global_refresh_state_store()
    if group_key not in store:
        now = dt.datetime.now()
        store[group_key] = {"last_slot": _last_passed_schedule_slot(hours, now), "last_time": now}
    return store[group_key]


# 장 마감 후 수급 확정치를 기다리는 구간. 고정 시각표(16·17·18·19시)만 쓰면
# 네이버가 그 사이에 올릴 때 최대 한 시간을 그냥 기다리게 된다.
# 이 구간에는 1페이지만 싸게 찔러보고(약 0.15초), 오늘 날짜가 뜨는 즉시 받아온다.
POST_CLOSE_WATCH_FROM = dt.time(15, 40)
POST_CLOSE_WATCH_TO = dt.time(20, 0)
POST_CLOSE_PROBE_SEC = 300


def _today_flow_published(ticker: str) -> bool:
    """오늘자 투자자 수급이 네이버에 올라왔는지 한 묶음만 받아 확인한다."""
    try:
        page = _fetch_trend_page(ticker)
    except Exception:
        return False
    if page.empty:
        return False
    return page["날짜"].max().date() == dt.datetime.now(om.KST).date()


def _post_close_catch_up(now: dt.datetime, store: dict) -> bool:
    """마감 후 구간에서 오늘치가 올라왔으면 즉시 갱신한다. 하루 한 번만 돈다."""
    if now.weekday() >= 5 or not (POST_CLOSE_WATCH_FROM <= now.time() <= POST_CLOSE_WATCH_TO):
        return False
    today = now.date()
    done_key = f"post_close_done:{TICKER}"
    if store.get(done_key) == today:
        return False
    # 브라우저 세션마다 이 조각이 돌기 때문에, 탐침 간격은 서버 전체에서 공유되는
    # 저장소로 묶는다. 창을 여러 개 열어놔도 5분에 한 번만 찔러본다.
    probe_key = f"post_close_probe:{TICKER}"
    last_probe = store.get(probe_key)
    if last_probe and (now - last_probe).total_seconds() < POST_CLOSE_PROBE_SEC:
        return False
    store[probe_key] = now
    if not _today_flow_published(TICKER):
        return False
    _refresh_market_data_caches()
    store[done_key] = today
    return True


@st.fragment(run_every=REFRESH_CHECK_INTERVAL_SEC)
def _auto_refresh_indicators():
    now = dt.datetime.now()
    any_refreshed = False
    store = _get_global_refresh_state_store()
    for name, _label, hours, refresh_fn in REFRESH_GROUPS:
        state = _get_group_refresh_state(_group_state_key(name), hours)
        latest_slot = _last_passed_schedule_slot(hours, now)
        if latest_slot > state["last_slot"]:
            refresh_fn()
            state["last_slot"] = latest_slot
            state["last_time"] = now
            any_refreshed = True

    # 시각표와 별개로, 마감 후에는 공개되는 즉시 따라잡는다
    try:
        if _post_close_catch_up(now, store):
            state = _get_group_refresh_state(_group_state_key("market_data"), MARKET_DATA_REFRESH_HOURS)
            state["last_time"] = now
            any_refreshed = True
    except Exception:
        pass  # 탐침 실패가 나머지 새로고침을 막지 않게 한다

    if any_refreshed:
        st.rerun(scope="app")


_auto_refresh_indicators()
_boot_lap("자동 새로고침 체크 완료")

_now = dt.datetime.now()
_stalled_groups = []
_status_parts = []
for _name, _label, _hours, _ in REFRESH_GROUPS:
    _state = _get_group_refresh_state(_group_state_key(_name), _hours)
    _due_slot = _last_passed_schedule_slot(_hours, _now)
    _in_post_close_watch = (
        _name == "market_data" and _now.weekday() < 5
        and POST_CLOSE_WATCH_FROM <= _now.time() <= POST_CLOSE_WATCH_TO
    )
    if (not _in_post_close_watch and _due_slot > _state["last_slot"]
            and _now >= _due_slot + dt.timedelta(seconds=REFRESH_CHECK_INTERVAL_SEC * 3)):
        _stalled_groups.append(f"{_label}(**{_due_slot:%H:%M}**)")
    # 마감 후 감시 구간에는 시각표가 아니라 '올라오는 즉시'가 실제 동작이라 그렇게 적는다
    if (_name == "market_data" and _now.weekday() < 5
            and POST_CLOSE_WATCH_FROM <= _now.time() <= POST_CLOSE_WATCH_TO
            and _get_global_refresh_state_store().get(f"post_close_done:{TICKER}") != _now.date()):
        _status_parts.append(f"{_label} **공개되는 즉시** (5분마다 확인)")
    else:
        _status_parts.append(f"{_label} 다음 **{_next_schedule_slot(_hours, _now):%H:%M}**")

# 색을 직접 지정하지 않고 기본 본문 색을 그대로 쓴다. 밝은 테마에선 검정, 다크 모드에선 흰색으로
# 자동으로 바뀌어 시가·고가 같은 지표 글자와 같은 톤이 된다.
_REFRESH_LABEL_STYLE = "font-size:0.875rem;"
_REFRESH_DETAIL_STYLE = "font-size:0.875rem; opacity:0.65;"

if _stalled_groups:
    st.markdown(
        f'<span style="{_REFRESH_LABEL_STYLE}">⏳ 자동 새로고침 반영 대기 중</span> : '
        f'<span style="{_REFRESH_DETAIL_STYLE}">{", ".join(_stalled_groups)} 예정 시각이 지났지만 아직 반영 전입니다. '
        "대시보드를 열어둔 세션이 있으면 곧 반영되고, 아무도 열어두지 않았다면 다음 접속 시 바로 반영됩니다 "
        '(자동 새로고침은 브라우저 세션이 연결돼 있어야 동작합니다).</span>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<span style="{_REFRESH_LABEL_STYLE}">🟢 자동 새로고침 정상 작동 중</span> : '
        f'<span style="{_REFRESH_DETAIL_STYLE}">{" · ".join(_status_parts)}</span>',
        unsafe_allow_html=True,
    )

_last_time_parts = [
    f"{_label} **{_get_group_refresh_state(_group_state_key(_name), _hours)['last_time']:%m-%d %H:%M}**"
    for _name, _label, _hours, _ in REFRESH_GROUPS
]
st.markdown(
    f'<span style="{_REFRESH_LABEL_STYLE}">🕒 마지막 새로고침</span> : '
    f'<span style="{_REFRESH_DETAIL_STYLE}">{" · ".join(_last_time_parts)}</span>',
    unsafe_allow_html=True,
)

refresh_clicked = st.button("🔄 지표 새로고침")

if refresh_clicked:
    _click_now = dt.datetime.now()
    for _name, _label, _hours, _ in REFRESH_GROUPS:
        _state = _get_group_refresh_state(_group_state_key(_name), _hours)
        _state["last_slot"] = _last_passed_schedule_slot(_hours, _click_now)
        _state["last_time"] = _click_now
    progress_bar = st.progress(0, text="새로고침 준비 중...")
    _refresh_all_indicator_caches(progress_bar)
    # 버튼은 예약 시각과 달리 지금 보겠다는 뜻이므로 분석도 새로 만든다.
    _mark_ai_analysis_due()
    st.rerun()

st.divider()


def _add_regime_shading(fig, dates: pd.Series, is_active: pd.Series, color: str, opacity: float = 0.08) -> None:
    """is_active가 True인 연속 구간들을 색상 음영으로 표시한다."""
    dates = dates.reset_index(drop=True)
    is_active = is_active.fillna(False).reset_index(drop=True)
    start = None
    for i in range(len(dates)):
        if is_active.iloc[i] and start is None:
            start = dates.iloc[i]
        elif not is_active.iloc[i] and start is not None:
            fig.add_vrect(x0=start, x1=dates.iloc[i], fillcolor=color, opacity=opacity, line_width=0, layer="below")
            start = None
    if start is not None:
        fig.add_vrect(x0=start, x1=dates.iloc[len(dates) - 1], fillcolor=color, opacity=opacity, line_width=0, layer="below")


def _add_downtrend_shading(fig, dates: pd.Series, window_decline: pd.Series, threshold: float) -> None:
    """직전 DOWNTREND_WINDOW일 대비 하락률(window_decline)이 threshold보다 더 떨어진 구간(하락장)을 음영 처리한다.
    단순 기울기 부호(<0)만 쓰면 횡보장의 미세한 노이즈도 하락장으로 잡히므로, 하락 '강도'를 threshold로 걸러낸다."""
    _add_regime_shading(fig, dates, window_decline < threshold, "red", opacity=0.08)


def _window_decline(price: pd.Series, window: int) -> pd.Series:
    return price / price.shift(window) - 1


def _short_item_labels(items: list[str]) -> list[str]:
    """품목 이름에서 **모든** 항목이 공유하는 토큰을 떼어 낸다.

    드롭다운 상자는 가장 긴 라벨에 맞춰 커진다. 'DDR5 16Gb (2Gx8) 4800/5600'처럼
    26자가 들어가면 상자가 차트 폭의 절반(209px/458px)을 먹고, 그 안의 SVG 글자가
    뭉개져 읽기 힘들었다. 네 항목이 전부 '16Gb (2Gx8)'을 달고 있으면 그 부분은
    구분에 아무 도움이 안 되므로 뗀다.

      DDR5 16Gb (2Gx8) 4800/5600 -> DDR5 4800/5600
      DDR5 UDIMM 16GB 4800/5600  -> UDIMM 16GB

    전체 이름은 바로 위 표와 차트 hover에 그대로 있으니 뜻이 사라지지 않는다.
    """
    if len(items) < 2:
        return list(items)
    token_lists = [item.split() for item in items]
    common = set(token_lists[0])
    for tokens in token_lists[1:]:
        common &= set(tokens)
    short = [" ".join(t for t in tokens if t not in common) for tokens in token_lists]
    # 다 떼고 나면 빈 이름이 되거나 서로 같아질 수 있다(예: 토큰이 하나뿐인 품목).
    # 그럴 땐 줄이지 않는다 — 짧은 것보다 구분되는 게 먼저다.
    if any(not label for label in short) or len(set(short)) != len(items):
        return list(items)
    return short


DRAM_CHART_DEFAULT_DAYS = 30


def _render_dram_trend_chart(history: pd.DataFrame, items: list[str], key_prefix: str, chart_key: str,
                              default_days: int = DRAM_CHART_DEFAULT_DAYS) -> None:
    """가격대가 서로 다른 여러 품목을 한 그래프에 겹쳐 그리면 스케일 차이로 잘 안 보이므로,
    한 번에 한 품목만 보이게 하고 나머지는 숨긴다.

    품목 전환은 Plotly 드롭다운(updatemenus)으로 처리한다 — 클릭이 브라우저 안에서
    trace 가시성만 바꾸므로 서버로 왕복하지 않는다. 예전에는 st.radio라서 클릭 한 번에
    이 탭 프래그먼트가 통째로 다시 돌았고(CSV 재기록·표 2개·차트 2개 재렌더) 4초 가까이
    걸렸다. 이제는 사실상 즉시다.

    기간 전환도 같은 이유로 updatemenus를 쓰는데, 방식이 다르다. 품목은 `visible`만
    토글하면 되지만 기간은 **trace의 데이터 자체를 갈아끼운다**(restyle의 x·y에
    trace당 배열을 하나씩 넘긴다). 데이터가 바뀌면 Plotly가 y축을 다시 잡아 주므로,
    "기간을 좁혀도 y축이 그대로라 선이 납작하게 눌려 보이던" 문제가 같이 풀린다
    (rangeslider로 x만 좁히던 예전 방식은 y를 건드리지 않아 그게 안 됐다).

    `default_days`는 "최근 N일" 버튼의 N이다. 위쪽 "변동률 비교 기간" 슬라이더와
    같은 값을 넘겨받아, 표의 'N일 전 대비'와 그래프의 기본 구간이 같은 숫자를
    보게 한다 — 둘이 따로 놀면 표는 7일인데 그래프는 30일을 보여주는 식으로 어긋난다.
    """
    n = len(items)
    labels = _short_item_labels(items)

    # 같은 날 11:00·14:40·18:10 세 번 기록된다. 대부분 값이 같은데도 점만 세 배로
    # 늘어 x축이 빽빽해진다. 날짜별 마지막 값 하나로 접는다(그 날 확정된 값).
    daily = history.copy()
    daily["일자"] = pd.to_datetime(daily["날짜"]).dt.normalize()
    daily = daily.sort_values("날짜").groupby(["품목", "일자"], as_index=False).last()
    cutoff = daily["일자"].max() - pd.Timedelta(days=default_days)

    # updatemenus의 args는 plotly의 날짜 변환을 안 타므로 문자열로 넘긴다.
    def _dates(series) -> list[str]:
        return [d.strftime("%Y-%m-%d") for d in series]

    per_item = []
    for item in items:
        hist = daily[daily["품목"] == item].sort_values("일자")
        per_item.append((hist, hist[hist["일자"] >= cutoff]))

    # 기간 버튼은 **쪼갤 만큼 점이 있을 때만** 단다. 모듈 현물가는 2~3주에 한 번꼴로만
    # 올라와서(실측 11건/2.5개월) 최근 30일을 잘라내면 점 두어 개짜리 빈 차트가 된다.
    # 그럴 땐 버튼 없이 전체만 보여주는 게 맞다. 칩 현물가는 평일마다 들어와서 해당 없음.
    dense = per_item and min(len(recent) for _, recent in per_item) >= 5
    split = dense and any(len(hist) > len(recent) for hist, recent in per_item)

    fig = go.Figure()
    x_recent, y_recent, x_all, y_all = [], [], [], []
    for i, (hist, recent) in enumerate(per_item):
        shown = recent if split else hist
        x_all.append(_dates(hist["일자"]))
        y_all.append(list(hist["평균가(USD)"]))
        x_recent.append(_dates(recent["일자"]))
        y_recent.append(list(recent["평균가(USD)"]))
        fig.add_trace(go.Scatter(
            x=_dates(shown["일자"]), y=list(shown["평균가(USD)"]), name=items[i],
            # 점이 드문 품목은 선만으로는 값이 언제 찍혔는지 안 보인다(한 건짜리는 아예
            # 선이 안 그려진다). 마커를 같이 찍어 둔다.
            mode="lines+markers", marker=dict(size=4), visible=(i == 0),
            hovertemplate="%{x|%m-%d} · $%{y:,.3f}<extra></extra>",
        ))

    menus = []
    if n > 1:
        # 각 버튼은 자기 trace만 보이게 한다. Plotly가 가시성 변화에 맞춰 y축을 알아서
        # 다시 잡으므로(품목마다 가격대가 다르다) 여기서 yaxis.autorange를 넘기지 않는다 —
        # fixedrange가 걸린 축에 relayout으로 autorange를 함께 주면 "axis scaling" 오류가 난다.
        # 고른 품목 이름은 드롭다운 자신이 보여주므로 제목을 따로 바꾸지 않는다.
        buttons = [
            dict(label=label, method="update",
                 args=[{"visible": [j == i for j in range(n)]}])
            for i, label in enumerate(labels)
        ]
        # 플롯 **위쪽 여백**에 오른쪽 정렬로 둔다. 섹션 제목이 왼쪽에 있으므로
        # 제목-왼쪽 / 선택-오른쪽으로 한 줄처럼 읽힌다.
        #
        # 왼쪽 정렬은 쓸 수 없다: updatemenus의 x=0은 그림 왼쪽이 아니라 **플롯 영역**
        # 왼쪽(= 그림 왼쪽 + margin.l)이라 제목보다 항상 여백만큼 들여쓰기된다.
        # 이걸 음수 x로 당기려면 보정값이 폭마다 달라진다(458px에서 -0.12, 343px에서
        # -0.17). 오른쪽 정렬은 margin.r만큼만 떨어지므로 폭과 무관하게 가장자리에 붙는다.
        menus.append(dict(
            type="dropdown", direction="down", active=0,
            buttons=buttons, showactive=True,
            x=1, xanchor="right", y=1.0, yanchor="bottom",
            pad=dict(t=0, b=8, l=0, r=0),
            bgcolor="#1c1f26", bordercolor="#3d9df3", borderwidth=1,
            font=dict(color="#e3e6ea", size=15),
        ))

    # 기간 버튼은 왼쪽 위. 여기는 x=0이 플롯 영역 왼쪽(=y축 눈금 위)이라 축과 세로로
    # 맞아떨어진다. 지금 어느 기간인지는 Plotly가 활성 버튼에만 칠하는 색으로 보인다
    # (그래서 위 CSS의 `fill !important`는 드롭다운 쪽에만 걸어 뒀다).
    if split:
        menus.append(dict(
            type="buttons", direction="right", active=0, showactive=True,
            buttons=[
                dict(label=f"최근 {default_days}일", method="restyle",
                     args=[{"x": x_recent, "y": y_recent}]),
                dict(label="전체", method="restyle",
                     args=[{"x": x_all, "y": y_all}]),
            ],
            x=0, xanchor="left", y=1.0, yanchor="bottom",
            pad=dict(t=0, b=8, l=0, r=0),
            # 테두리 없이 칠로만 구분한다(위 CSS 주석 참고). 꺼진 버튼은 페이지
            # 배경보다 한 단계만 밝은 회색, 켜진 버튼은 CSS가 파랑으로 덮는다.
            bgcolor="#232833", borderwidth=0,
            font=dict(color="#e3e6ea", size=13),
        ))
    fig.update_layout(updatemenus=menus)

    # 제목은 없앤다 — 드롭다운이 그 자리에서 같은 일을 한다.
    _style_chart_mobile(fig, title=None, show_legend=False)
    # 위 여백은 메뉴가 앉을 자리(기본 50은 모자라 선 위로 겹친다).
    # 왼쪽 여백을 좁히는 이유: updatemenus의 x=0은 그림 왼쪽이 아니라 **플롯 영역**
    # 왼쪽이라, 기본 여백(80px)이면 메뉴가 위의 섹션 제목보다 안쪽으로 들여쓰기돼
    # 혼자 떠 있는 것처럼 보인다. 축 눈금(두세 자리 숫자)에는 48px이면 넉넉하다.
    fig.update_layout(margin=dict(t=58, l=48, r=16))
    # _style_chart_mobile은 모든 축에 fixedrange=True를 건다. 그 상태로 품목을 바꾸면
    # (visible 토글) Plotly가 잠긴 y축을 autorange하려다 "axis scaling" 오류를 낸다.
    # y축만 풀어 준다 — 세로 줌이 열리고, 기간 버튼이 데이터를 갈아끼울 때도 여기서
    # 다시 잡힌다. 가로 줌은 스크롤 오작동 때문에 x축에 그대로 잠가 둔다.
    fig.update_yaxes(fixedrange=False, autorange=True)
    # 현물가는 평일에만 나온다. 날짜 축을 그대로 쓰면 토·일 이틀이 빈칸으로 남아
    # 가로가 1.4배로 늘어나고 선이 주마다 끊겨 보인다. 주말을 축에서 아예 뺀다.
    fig.update_xaxes(type="date", rangebreaks=[dict(bounds=["sat", "mon"])])
    st.plotly_chart(fig, width="stretch", key=chart_key, config=PLOTLY_CONFIG)
    caption = "오른쪽 위에서 품목을 고릅니다(이름은 위 표 기준으로 줄여 적었습니다). " if n > 1 else ""
    if split:
        caption += (f"왼쪽 위에서 기간(최근 {default_days}일 / 전체)을 바꿀 수 있고, "
                    "기간을 바꾸면 세로 축도 그 구간에 맞춰 다시 잡힙니다. 위 '변동률 비교 기간'을 "
                    "바꾸면 이 기본 구간도 같이 바뀝니다. ")
    st.caption(caption + "하루에 여러 번 들어오는 값 중 그 날 마지막 값만 찍고, 시세가 없는 주말은 축에서 뺐습니다.")


DOWNTREND_WINDOW = 20


_visible_tab_labels = [label for label in ALL_TAB_LABELS if label in visible_tab_labels] or ALL_TAB_LABELS
tabs = st.tabs(_visible_tab_labels)
_tab_map = dict(zip(_visible_tab_labels, tabs))
_boot_lap("탭 컨테이너 생성 완료 (렌더 직전)")

# Plotly는 숨겨진 탭(display:none) 안에서 그려질 때 컨테이너 폭을 못 재고 기본 700px로 그린다.
# 탭이 보이게 돼도 스스로 다시 재지 않아서, 모바일 375px에서는 차트 오른쪽 절반이 잘려 나갔다
# (SVG width=700, 오른쪽 끝 716px). config의 responsive는 window resize를 듣고 다시 그리므로,
# 탭을 누른 뒤 resize를 한 번 쏴 주면 제 폭을 찾는다(실측 700 -> 343).
# 리런마다 이 iframe이 새로 생기므로, 부모 창에 표시를 남겨 리스너가 겹쳐 붙지 않게 한다.
st.iframe(
    """
    <script>
    (function () {
      const w = window.parent, d = w.document;
      if (w.__plotlyResizeHooked) return;
      w.__plotlyResizeHooked = true;
      const kick = () => setTimeout(() => w.dispatchEvent(new Event('resize')), 150);
      d.addEventListener('click', (e) => {
        if (e.target.closest && e.target.closest('[role="tab"]')) kick();
      }, true);
      kick();
    })();
    </script>
    """,
    height=1,   # st.iframe은 0을 안 받는다(양의 정수만). 1px은 눈에 띄지 않는다.
)

# 각 탭의 렌더링 코드는 아래에서 함수로 정의되고, 파일 맨 끝의 디스패치 루프에서
# 사용자가 사이드바에서 선택한(숨기지 않은) 탭만 실제로 호출된다.

# AI 분석 탭에서 참고하는 다른 탭들의 요약값. 해당 탭이 숨겨져 호출되지 않는 경우에도
# NameError가 나지 않도록 기본값을 미리 준비해둔다.
investor_df = pd.DataFrame()
overheat_summary = "가격 과열도 백테스트 미실행"
futures_summary = "코스피200 선물 하락 신호 백테스트 미실행"
composite_summary = "통합 신호 미실행"
dram_summary = "해당 없음 (메모리 반도체 관련주가 아니라 DRAM 시세를 표시하지 않음)"
community_summary = "커뮤니티 심리 데이터를 가져오지 못함"

# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_holding_ratio_section() -> None:
    """투자자별 보유 비율(추정). 외국인은 보유율을 21년치로 복원하고, 기관·개인은 순매수 누적이 상장주식수의
    몇 %p인지(변화)만 보인다. 2026-11-09 검증에서 이 값은 저평가·고평가를 예측하지 못했으므로 참고용이다."""
    try:
        hist = fetch_long_history_live(TICKER, years=25)
        anchor = fetch_holding_anchor(TICKER)
    except Exception:
        return
    if hist is None or len(hist) < 700 or not anchor:
        return
    try:
        ratio = signal_lab.reconstruct_foreign_holding(
            hist, anchor["shares"], anchor["ratio_by_date"], anchor.get("scale", 1.0))
        ratio = ratio[ratio.index >= signal_lab.HOLDING_SHARES_RELIABLE_FROM]
        if len(ratio) < 500:
            return
        chg = signal_lab.net_buy_share_change(hist, anchor["shares"])
    except Exception:
        return

    st.divider()
    _subheader_with_help(
        "투자자별 보유 비율(추정) — 참고용",
        "**외국인**: 일별 보유율은 최근 30~60일만 공개돼서, 지금의 보유율을 기준점으로 21년치 일별 외국인 순매수를 더하고 빼 "
        "거꾸로 복원했습니다(최근 16거래일 KIS 실제 값과 0.1%p 이내). 2013년 이전은 상장주식수 변화가 커서 뺐습니다. "
        "상장주식수가 줄거나 느는 날(소각·증자)에는 보유율이 하루에 계단처럼 움직입니다(2026-11-17: 47.95% → 49.39%, 거래 때문이 아니라 분모가 바뀐 것). "
        "이 창(최근 30일) 밖의 옛 주식수 변경은 반영하지 못합니다.\n\n"
        "**기관·개인**: 일별 보유 비율은 공개되지 않습니다. 순매수 누적이 상장주식수의 몇 %p인지(= 보유 비율의 *변화*)만 알 수 있고 "
        "*수준*은 모릅니다. 개인·기관·외국인 외에 법인·국가 등이 있어 세 값의 합은 0이 아닙니다.\n\n"
        "**한계**: 이 수치로 저평가·고평가를 판단할 수는 없었습니다(아래 '검증 결과').",
        key="holding",
    )
    cur, last_day = float(ratio.iloc[-1]), ratio.index[-1]

    def _lag(n: int) -> float | None:
        return cur - float(ratio.iloc[-1 - n]) if len(ratio) > n else None

    d60, d250 = _lag(60), _lag(250)
    pos = float((ratio.iloc[:-1] < cur).mean())
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric(f"외국인 보유율 ({last_day:%m-%d})", f"{cur:.2f}%",
               delta=f"60거래일 {d60:+.2f}%p" if d60 is not None else None, delta_color="off")
    mc2.metric("250거래일 변화", f"{d250:+.2f}%p" if d250 is not None else "-")
    mc3.metric("2013년 이후 위치", f"{pos * 100:.0f}백분위",
               help="2013년 이후 일별 보유율 중 지금보다 낮았던 날의 비율입니다. 낮을수록 외국인이 평소보다 적게 들고 있다는 뜻일 뿐, 싸다는 뜻이 아닙니다.")

    price = hist.assign(날짜=pd.to_datetime(hist["날짜"])).set_index("날짜")["종가"]
    price = price[price.index >= ratio.index[0]]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=ratio.index, y=ratio.values, name="외국인 보유율", line=dict(color="#1f77b4"),
                             hovertemplate="%{x|%Y-%m-%d}  %{y:.2f}%<extra>보유율</extra>"), secondary_y=False)
    fig.add_trace(go.Scatter(x=price.index, y=price.values, name="종가", line=dict(color="#d62728", width=1),
                             opacity=0.55, hovertemplate="%{x|%Y-%m-%d}  %{y:,.0f}원<extra>종가</extra>"), secondary_y=True)
    _style_chart_mobile(fig, title="외국인 보유율(복원) vs 종가")
    fig.update_yaxes(title_text="보유율(%)", ticksuffix="%", secondary_y=False)
    fig.update_yaxes(title_text="종가(원)", type="log", secondary_y=True)
    st.plotly_chart(fig, width="stretch", key="chart_foreign_hold", config=PLOTLY_CONFIG)

    show = pd.DataFrame({"투자자": chg["투자자"]})
    for w in (60, 250):
        show[f"최근 {w}일 순매수(주식수 대비)"] = chg[f"{w}일 변화(%p)"].map(lambda v: f"{v:+.2f}%p" if pd.notna(v) else "-")
    show["250일 기준 위치(2013년~)"] = chg["250일 백분위"].map(lambda v: f"{v * 100:.0f}백분위" if pd.notna(v) else "-")
    st.dataframe(show, hide_index=True, width="stretch")
    st.caption("순매수 누적을 상장주식수로 나눈 값입니다. 양수 = 그 기간에 그만큼 더 들고 갔다는 뜻(추정).")

    with st.expander("검증 결과 — 이 수치로 저평가를 알 수 있나? (SK하이닉스, 2026-11-09)"):
        st.markdown(
            "**아니요.** 결과를 보기 전에 정한 방식으로 검증했습니다.\n\n"
            "- 외국인 보유율 수준, 외국인·기관·개인의 60/250일 순매수 비중 등 7개 지표 × 이후 60·120·250일 수익을 21년 이력으로 "
            "검증했으나 전체 기준 **p=0.21**로 통과하지 못했습니다(개별 최고 p=0.025도 전체로 보정하면 우연 수준).\n"
            "- 국내 대형주 22종목에 같은 지표를 적용하면 평균 상관이 0 근처이고, 하이닉스와 부호가 같은 비율은 41~59%(동전 던지기 수준)였습니다.\n"
            "- 외국인이 많이 사면 오른다는 가설과 **반대 방향**(통계적으로는 우연)이었습니다.\n"
            "- 지금 값은 \"외국인이 평소보다 적게 들고 있고 최근 많이 팔았다\"는 **현황**일 뿐, 쌀 때인지 비쌀 때인지는 알려주지 않습니다.\n"
            "- 싼지 여부는 이익 전망에 달려 있습니다. **재무 데이터** 탭의 선행 PER·PBR을 보되, 컨센서스 이익 한 숫자에 좌우되고 "
            "사이클 정점의 낮은 PER는 함정일 수 있습니다."
        )


def _render_tab_supply():
    global investor_df

    investor_df = pd.DataFrame()

    lookback_days = st.session_state.get("lookback_days_slider", DEFAULT_LOOKBACK_DAYS)
    _subheader_with_help(
        f"최근 {lookback_days}일 투자자별 순매수 거래량",
        "개인·기관·외국인의 일별 순매수와 그 누적 추세입니다. 표의 기울기는 하루 평균이고 "
        "양수면 매수 우위입니다.",
        key="supply",
    )
    lookback_days = st.slider(
        "수급 분석 기간(일)", min_value=10, max_value=180, value=DEFAULT_LOOKBACK_DAYS, step=10,
        key="lookback_days_slider",
    )

    try:
        df = fetch_investor_netbuy(TICKER, lookback_days)
        investor_df = df
        if df.empty:
            st.warning("투자자 수급 데이터를 가져오지 못했습니다. 잠시 후 다시 시도해 주세요.")
        else:
            flows = df[list(INVESTOR_COLUMNS)]
            df_long = flows.reset_index().melt(id_vars="날짜", var_name="투자자", value_name="순매수")
            fig_bar = px.bar(df_long, x="날짜", y="순매수", color="투자자", barmode="group")
            _style_chart_mobile(fig_bar, title="일별 순매수 거래량(주)")
            st.plotly_chart(fig_bar, width="stretch", key="chart_investor_bar", config=PLOTLY_CONFIG)

            # 절대 거래량. 순매수는 '누가 샀나'만 말해줄 뿐 그 날 얼마나 활발했는지는 안 보인다.
            # 같은 순매수라도 거래량이 평소의 3배인 날과 절반인 날은 의미가 다르다.
            #
            # 거래량은 수급표(frgn.naver)가 아니라 일봉 경로에서 따로 받는다. 같은 네이버인데도
            # 공개 시점이 다르다 - 15:51에 재보니 일봉은 이미 당일치(종가 1,730,000 /
            # 거래량 4,247,406)가 있는데 수급 페이지는 아직 전 거래일까지였다.
            # 한 소스에 묶어두면 이미 나와 있는 오늘 거래량을 몇 시간씩 못 보게 된다.
            try:
                ohlcv = fetch_daily_ohlcv(TICKER, lookback_days)
            except Exception:
                ohlcv = pd.DataFrame()
            vol_src = ohlcv if not ohlcv.empty else df
            if "거래량" in vol_src.columns and vol_src["거래량"].notna().any():
                vol = vol_src["거래량"].astype(float)
                # 상승 마감이면 초록, 하락이면 빨강 (화면의 다른 색 규칙과 동일)
                direction = vol_src["종가"].astype(float).diff()
                colors = [_DOWN_COLOR if d < 0 else _UP_COLOR for d in direction.fillna(0)]
                avg_window = min(20, max(len(vol) // 3, 2))
                vol_avg = vol.rolling(avg_window, min_periods=1).mean()

                fig_vol = go.Figure()
                fig_vol.add_trace(go.Bar(
                    x=vol_src.index, y=vol, marker_color=colors, name="거래량",
                    hovertemplate="%{x|%m-%d}  %{y:,.0f}주<extra>거래량</extra>",
                ))
                fig_vol.add_trace(go.Scatter(
                    x=vol_src.index, y=vol_avg, mode="lines", name=f"{avg_window}일 평균",
                    line=dict(color="#7f7f7f", width=1.5),
                    hovertemplate="%{x|%m-%d}  %{y:,.0f}주<extra>" + f"{avg_window}일 평균</extra>",
                ))
                # 설명은 제목 옆 ? 안으로. 그래프 아래 캡션으로 길게 깔면 화면이 어수선해진다.
                _bold_label_with_help(
                    "일별 거래량(주)",
                    f"막대 색은 그 날 등락, 회색 선은 {avg_window}일 이동평균입니다.\n\n"
                    "거래량은 마감 직후 바로 들어오지만 위 순매수는 18시가 넘어야 채워져서, "
                    "마감 직후에는 하루 앞서 있을 수 있습니다. 거래량 자체에 방향 예측력은 없었습니다.",
                    key="volume",
                )
                _style_chart_mobile(fig_vol)
                fig_vol.update_yaxes(title_text="거래량(주)")
                st.plotly_chart(fig_vol, width="stretch", key="chart_volume",
                                config=PLOTLY_CONFIG)

                latest_vol = float(vol.iloc[-1])
                base_vol = float(vol_avg.iloc[-1])
                vcol1, vcol2, vcol3 = st.columns(3)
                with vcol1.container(key="metric_small_vol_last"):
                    # 이 표는 장 마감 후 확정되는 값이라 오늘치가 아니다. 화면 위쪽 현재가의
                    # 실시간 거래량과 다른 날짜라서, 날짜를 라벨에 박아 헷갈리지 않게 한다.
                    st.metric(f"{vol.index[-1]:%m-%d} 거래량", f"{latest_vol:,.0f}주",
                              delta=f"{avg_window}일 평균 대비 {latest_vol / base_vol - 1:+.0%}"
                              if base_vol else None, delta_color="off")
                with vcol2.container(key="metric_small_vol_avg"):
                    st.metric(f"{avg_window}일 평균 거래량", f"{base_vol:,.0f}주")
                with vcol3.container(key="metric_small_vol_max"):
                    peak_day = vol.idxmax()
                    st.metric("기간 내 최대", f"{vol.max():,.0f}주",
                              delta=f"{peak_day:%m-%d}", delta_color="off")

            df_cum = flows.cumsum()
            df_cum_long = df_cum.reset_index().melt(id_vars="날짜", var_name="투자자", value_name="누적 순매수")
            fig_line = px.line(df_cum_long, x="날짜", y="누적 순매수", color="투자자")
            _style_chart_mobile(fig_line, title="누적 순매수 추세")
            st.plotly_chart(fig_line, width="stretch", key="chart_investor_line", config=PLOTLY_CONFIG)

            slopes = {col: calc_slope(df_cum[col]) for col in df_cum.columns}
            slope_df = pd.DataFrame(
                {
                    "투자자": list(slopes.keys()),
                    "일평균 추세(기울기, 주/일)": [f"{v:,.0f}" for v in slopes.values()],
                    "방향": [
                        "매수 우위" if v > 0 else ("매도 우위" if v < 0 else "중립")
                        for v in slopes.values()
                    ],
                }
            )
            st.table(slope_df, width="stretch", hide_index=True)
    except Exception as e:
        st.error(f"투자자 수급 데이터 조회에 실패했습니다: {e}")

    _render_holding_ratio_section()

# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
@st.cache_data(ttl=900, show_spinner=False)
def _cached_overheat_results(hist: pd.DataFrame, ma: int, horizon: int, thr: float, pit: bool) -> tuple[dict, dict]:
    """순열검정이라 8번 합쳐 1초쯤 걸린다. 같은 이력·조건이면 15분간 재사용한다."""
    high = {q: signal_lab.run_overheat_pit(hist, "종가", ma, horizon, quantile=q, drawdown_threshold=thr, side="high",
                                           point_in_time=pit) for q in OVERHEAT_QUANTILES}
    low = {q: signal_lab.run_overheat_pit(hist, "종가", ma, horizon, quantile=q, drawdown_threshold=thr, side="low",
                                          point_in_time=pit) for q in OVERHEAT_QUANTILES}
    return high, low


@st.cache_data(ttl=900, show_spinner=False)
def _cached_dev_robustness(hist: pd.DataFrame, ma: int, horizon: int, thr: float) -> pd.DataFrame:
    return signal_lab.deviation_robustness(hist, ma_window=ma, horizon=horizon, thr=thr)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_overheat_summary(hist: pd.DataFrame, ma: int, horizon: int, thr: float, ticker: str) -> str:
    return overheat_summary_text(hist, ma, horizon, thr, ticker=ticker)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_situation(hist: pd.DataFrame, ma: int, horizon: int, thr: float) -> dict:
    """지표 7개의 점-시점 백분위와 정확 순열검정. 5천 행이면 1초쯤 걸려 15분간 재사용한다."""
    return signal_lab.situation_report(hist, ma_window=ma, horizon=horizon, thr=thr)


def _fmt_indicator_value(key: str, v) -> str:
    if v is None:
        return "N/A"
    if key in ("retail", "inst", "frgn"):
        return f"거래량의 {v:+.1%}"
    if key == "inst_slope":
        return f"거래량의 {v:+.2%}/일"
    if key == "dev":
        return f"{v:+.1%}"
    if key == "vol":
        return f"일 {v:.1%}"
    return f"{v:.2f}"


def _pct_pos_text(pct) -> str:
    return "N/A" if pct is None else f"과거 분포 {pct * 100:.0f}백분위"


def _rho_text(rho, p) -> str:
    if rho is None:
        return "N/A"
    return f"{rho:+.2f} (p{_pv_text(p) if _pv_text(p).startswith('<') else '=' + _pv_text(p)})"


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _cached_us_daily(symbol: str) -> pd.DataFrame:
    return ai_inputs.fetch_us_daily(symbol)


@st.cache_data(ttl=900, show_spinner=False)
def _cached_risk_report(hist: pd.DataFrame, sox: pd.DataFrame) -> dict:
    rep = signal_lab.risk_rules_report(hist, sox)
    rep.pop("weights", None)               # 캐시에 큰 배열을 들고 있지 않는다
    return rep


def _render_overheat_situation(hist_full: pd.DataFrame, ma_window: int, horizon: int, thr: float) -> dict | None:
    """'지금 상황': 상승 확률(기관 수급)·변동성(위험 크기)·괴리율. 하락 확률 지표는 매도 근거로 약해 상세 expander로 내렸다."""
    # '분석 기간'은 탭 맨 위 조작 줄(_render_tab_overheat)에서 고른다. 괴리율 구간 분석도 같은 값을 따른다.
    years_opt = st.session_state.get("overheat_situation_period", "최근 10년")
    hist_c =signal_lab.drop_incomplete_last_row(hist_full)
    if years_opt.startswith("최근"):
        hist_c = hist_c.tail(2520)
    rep = _cached_situation(hist_c.reset_index(drop=True), ma_window, horizon, thr)
    if not rep.get("ok"):
        st.warning("지표를 계산할 이력이 부족합니다.")
        return None
    base = rep["base"]
    st.markdown(f"#### 지금 상황 — {rep['asof']:%Y-%m-%d} 확정 종가·수급 기준")
    hu = rep.get("headline_up")
    vol_ind = next((d for d in rep["indicators"] if d["key"] == "vol"), None)
    c1, c2, c3 = st.columns(3)
    if hu:
        lo, hi = hu["ci"] if hu["ci"] else (None, None)
        c1.metric(f"{horizon}거래일 내 +{thr:.0%} 상승 확률", f"{hu['rate']:.1%}",
                  delta=f"평균 {base['up']:.1%} 대비 {hu['rate'] - base['up']:+.1%}p", delta_color="normal",
                  help=f"근거: 기관이 20일간 {hu['state']}일 때의 실제 비율입니다(표본 {hu['n']:,}일, 95% 구간 {lo:.0%}~{hi:.0%}). "
                       f"같은 상태에서 하락 확률은 {hu['dn_rate']:.1%}였습니다. 신호 다음 날 매수 시 이후 10일 평균 수익은 +2.7%로 전체 평균(+1.2%)보다 높았습니다.")
    if vol_ind and vol_ind["bucket"]:
        row = vol_ind["table"][vol_ind["table"]["분위"] == vol_ind["bucket"]].iloc[0]
        c2.metric("변동성 (20일) 위치", f"{vol_ind['bucket']}/5분위",
                  help=f"일간 수익률 20일 표준편차 {vol_ind['raw']:.1%}. 이 위치에서 {horizon}거래일 내 -{thr:.0%} 하락 {row['하락']:.0%} / "
                       f"+{thr:.0%} 상승 {row['상승']:.0%}입니다. **방향이 아니라 움직임의 크기**를 알려줍니다(둘 다 커짐). 비중 조절 참고용입니다.")
        c2.caption(f"하락 {row['하락']:.0%} · 상승 {row['상승']:.0%} (방향 없음)")
    cur_dev = hist_full["종가"].iloc[-1] / hist_full["종가"].rolling(ma_window).mean().iloc[-1] - 1
    c3.metric(f"현재 괴리율 ({ma_window}일선, 장중 포함)", f"{cur_dev:+.1%}",
              help="마지막 종가(장중이면 현재가) 기준입니다. 괴리율 구간별 하락 확률은 아래 '이동평균 괴리율 구간 분석'에서 봅니다.")
    st.caption(
        "하락 확률 카드는 뺐습니다: 수급 과열 점수가 높은 날 팔아도 이후 10일 평균 수익이 +0.6%(전체 +1.3%)로 안 떨어졌고 "
        "차이도 유의하지 않았습니다(p=0.19). 상승 확률은 확률이 평균보다 몇 %p 높은 수준이라 확정적 신호가 아닙니다."
    )

    with st.expander("지표별 경향성 상세 (참고 — 하락 확률 지표는 매도 근거로 약함)"):
        rows = []
        for d in rep["indicators"]:
            tbl = d["table"]
            cur = tbl[tbl["분위"] == d["bucket"]].iloc[0] if d["bucket"] else None
            note = "" if d["directional"] else "방향 없음 — 하락·상승 둘 다 커짐"
            if d["key"] == "dev":
                note = "최근 10년은 정비례, 21년으로 늘리면 U자형"
            if d["key"] == "flow_heat":
                note = "하락과 경향은 뚜렷하나 매도 성과는 미미(위 설명)"
            rows.append({
                "지표": d["name"],
                "현재 값": _fmt_indicator_value(d["key"], d["raw"]),
                "현재 위치": f"{d['bucket']}/5분위" if d["bucket"] else "N/A",
                "이 위치의 하락 확률": f"{cur['하락']:.0%}" if cur is not None else "N/A",
                "이 위치의 상승 확률": f"{cur['상승']:.0%}" if cur is not None else "N/A",
                "하락 경향 (순위상관, p)": _rho_text(d["rho_dn"], d["p_dn"]),
                "상승 경향 (순위상관, p)": _rho_text(d["rho_up"], d["p_up"]),
                "비고": note,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("순위상관 + = 지표가 클수록 확률 증가. p는 신호 군집을 보존한 정확 순열검정(양측).")

        names = [d["name"] for d in rep["indicators"]]
        default_ix = names.index("기관 20일 순매수 기울기") if "기관 20일 순매수 기울기" in names else 0
        pick = st.selectbox("5분위별 확률 보기", names, index=default_ix, key="overheat_indicator_pick")
        d = next(x for x in rep["indicators"] if x["name"] == pick)
        t = d["table"]
        st.caption(d["desc"] + " · 분위는 각 날짜 이전의 분포로만 정했습니다(1=가장 낮음, 5=가장 높음).")
        fig = go.Figure()
        xs = [f"{q}분위" for q in t["분위"]]
        fig.add_trace(go.Bar(x=xs, y=t["하락"], name=f"-{thr:.0%} 하락", marker_color="#d62728",
                             customdata=t["표본"], hovertemplate="%{x}<br>하락 확률 %{y:.1%}<br>표본 %{customdata:,}일<extra></extra>"))
        fig.add_trace(go.Bar(x=xs, y=t["상승"], name=f"+{thr:.0%} 상승", marker_color="#2ca02c",
                             customdata=t["표본"], hovertemplate="%{x}<br>상승 확률 %{y:.1%}<br>표본 %{customdata:,}일<extra></extra>"))
        fig.add_hline(y=base["dn"], line_dash="dot", line_color="#d62728", opacity=0.6, annotation_text="평균 하락", annotation_position="top left")
        fig.add_hline(y=base["up"], line_dash="dot", line_color="#2ca02c", opacity=0.6, annotation_text="평균 상승", annotation_position="bottom left")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text=f"{horizon}거래일 내 확률", tickformat=".0%")
        if d["bucket"]:
            fig.add_vrect(x0=d["bucket"] - 1.5, x1=d["bucket"] - 0.5, fillcolor="gray", opacity=0.12, line_width=0,
                          annotation_text="현재", annotation_position="top")
        _style_chart_mobile(fig, title=f"{pick} 5분위별 이후 {horizon}거래일 하락·상승 확률")
        st.plotly_chart(fig, width="stretch", key="chart_overheat_indicator", config=PLOTLY_CONFIG)

        g = rep["grid"]
        labels_dev = ["괴리율 낮음(~33%)", "괴리율 중간", "괴리율 높음(67%~)"]
        labels_flow = ["수급 냉각", "수급 중립", "수급 과열"]
        grid_df = pd.DataFrame(
            [[("N/A" if np.isnan(g["rate"][i, j]) else f"{g['rate'][i, j]:.0%}  (n={g['n'][i, j]:,})")
              + (" ◀ 현재" if g["current"] == (i, j) else "") for j in range(3)] for i in range(3)],
            index=labels_dev, columns=labels_flow)
        st.markdown(f"**괴리율 × 수급 과열 — {horizon}거래일 내 -{thr:.0%} 하락 확률**")
        st.dataframe(grid_df, width="stretch")
    return rep


def _rule_state_text(w) -> str:
    if w is None:
        return "N/A"
    return "보유" if w >= 0.999 else ("현금" if w <= 0.001 else f"비중 {w:.0%}")


def _render_risk_rules_section(hist_full: pd.DataFrame) -> None:
    """낙폭 관리 규칙 4개의 현재 상태와 과거 성적. SK하이닉스에서만 보여준다(다른 종목에서 재현되지 않았다)."""
    _subheader_with_help(
        "낙폭 관리 규칙 (SK하이닉스 한정 · 참고)",
        "2026-10-16에 후보 32개(가격 추세·수급·외국인 보유율·코스피·SOX·마이크론·환율·변동성·조합)를 사전에 정한 기준으로 평가해 "
        "SK하이닉스에서 통과한 규칙 4개입니다. 기준: ① 켜진 날 다음 20일 수익이 꺼진 날보다 높고 p<0.05 ② 켜졌을 때만 보유한 샤프가 "
        "21년·10년 모두 단순 보유보다 높음 ③ 4개 하위기간 중 3개 이상에서 승. 체결은 신호 다음 날 종가, 편도 비용 0.15%.\n\n"
        "**중요한 한계**: 같은 규칙을 삼성전자에 옮기면 4개 모두 단순 보유보다 못했고, 국내 대형주 26종목에서는 샤프가 좋아진 종목이 "
        "12~27%뿐이었으며 마이크론에서도 효과가 없었습니다. 하이닉스는 이 탐색이 시작된 종목이라 선택 편향이 있습니다. "
        "최대 낙폭이 줄어든 것은 시장에 덜 들어가 있었기 때문이기도 합니다. **수익을 늘리는 신호가 아니라 낙폭을 줄이는 위험 관리 참고**이고, "
        "아래 '전향 검증 장부'에서 앞으로의 실제 결과를 기록해 판정합니다.",
        key="risk_rules",
    )
    if TICKER != DEFAULT_TICKER:
        st.caption("이 규칙은 SK하이닉스에서만 골랐고 다른 종목에서는 재현되지 않아 SK하이닉스에서만 표시합니다.")
        return
    try:
        sox = _cached_us_daily("%5ESOX")
    except Exception as exc:
        sox = None
        st.caption(f":orange[SOX 시세를 받지 못해 C2 규칙은 건너뜁니다 ({type(exc).__name__}).]")
    rep = _cached_risk_report(signal_lab.drop_incomplete_last_row(hist_full).reset_index(drop=True),
                              sox if sox is not None else pd.DataFrame(columns=["날짜", "close"]))
    if not rep.get("ok"):
        st.caption("규칙을 계산할 이력이 부족합니다.")
        return
    bh_a, bh_t = rep["bh_all"], rep["bh_ten"]
    rows = []
    for r in rep["rules"]:
        a, t = r["all"], r["ten"]
        rows.append({
            "규칙": f"{r['key']} {r['name']}",
            f"지금 상태 ({rep['asof']:%m-%d} 종가)": _rule_state_text(r["weight_now"]),
            "샤프 21년": f"{a['sharpe']:.2f}" if a else "N/A",
            "샤프 10년": f"{t['sharpe']:.2f}" if t else "N/A",
            "최대낙폭 21년": f"{a['mdd']:.0%}" if a else "N/A",
            "최대낙폭 10년": f"{t['mdd']:.0%}" if t else "N/A",
            "시장 노출(21년)": f"{a['exposure']:.0%}" if a else "N/A",
            "규칙 설명": r["desc"],
        })
    rows.append({
        "규칙": "단순 보유 (비교 기준)", f"지금 상태 ({rep['asof']:%m-%d} 종가)": "보유",
        "샤프 21년": f"{bh_a['sharpe']:.2f}", "샤프 10년": f"{bh_t['sharpe']:.2f}",
        "최대낙폭 21년": f"{bh_a['mdd']:.0%}", "최대낙폭 10년": f"{bh_t['mdd']:.0%}", "시장 노출(21년)": "100%", "규칙 설명": "",
    })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    states = [r["weight_now"] for r in rep["rules"] if r["weight_now"] is not None]
    if states and (max(states) >= 0.999) and (min(states) <= 0.001):
        st.info("규칙들이 서로 다른 상태를 가리킵니다(예: 기관 수급·SOX는 보유, 80일선 밴드는 현금). 규칙마다 보는 것이 달라서 생기는 일이며, "
                "어느 쪽이 맞는지는 아래 전향 검증 장부로 앞으로 확인합니다.")
    st.caption("샤프·최대낙폭은 위 가정(다음 날 종가 체결, 편도 0.15%)의 과거 결과이며 미래를 보장하지 않습니다.")


def _render_ledger_deviation(led: pd.DataFrame, hist_full: pd.DataFrame) -> None:
    """장부에 기록된 괴리율(80일선) 구간별로 이후 15거래일 결과를 센다 — 옛 괴리율 그래프를 표본외로 검증하는 표."""
    st.markdown("**괴리율 구간별 이후 결과 — 장부 기록 vs 과거 10년**")
    st.caption(
        f"구간(고정): {' · '.join(signal_ledger.DEV_LABELS)}. 결과 = 기록한 날부터 {signal_ledger.DEV_HORIZON}거래일 안에 "
        f"종가가 -{signal_ledger.DEV_THR:.0%} 이하로 내려간 비율(하락) / +{signal_ledger.DEV_THR:.0%} 이상 오른 비율(상승). "
        "뒤에 15거래일이 더 쌓인 기록만 셉니다. 구간과 기준은 바꾸지 않습니다(바꾸면 사후 선택이 됩니다)."
    )
    p = hist_full["종가"].astype(float).reset_index(drop=True)
    dev_hist = (p / p.rolling(80).mean() - 1).to_numpy()[-2520:]
    hist_tbl = signal_ledger.bin_outcomes(p.to_numpy()[-2520:], dev_hist)
    led_tbl = signal_ledger.deviation_table(led) if not led.empty else signal_ledger.bin_outcomes([], [])
    mn = signal_ledger.DEV_MIN_PER_BIN

    def cell(n, v):
        return "-" if (n < mn or v is None) else f"{v:.0%}"

    rows = []
    for i in range(len(led_tbl)):
        a, b = led_tbl.iloc[i], hist_tbl.iloc[i]
        rows.append({"괴리율 구간": a["구간"],
                     "장부: 확정 기록": f"{int(a['n'])}일", "장부: 하락": cell(int(a["n"]), a["하락"]), "장부: 상승": cell(int(a["n"]), a["상승"]),
                     "과거 10년: 일수": f"{int(b['n']):,}일", "과거 10년: 하락": cell(int(b["n"]), b["하락"]), "과거 10년: 상승": cell(int(b["n"]), b["상승"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    resolved = int(led_tbl["n"].sum())
    enough = led_tbl[led_tbl["n"] >= mn]
    if resolved == 0:
        st.caption("아직 결과가 확정된 기록이 없습니다 — 첫 기록 후 15거래일이 지나야 첫 칸이 채워집니다. 구간당 "
                   f"{mn}일 이상 쌓여야 비율을 표시합니다.")
    elif len(enough) < 3:
        st.caption(f"결과가 확정된 기록 {resolved}일 — 구간당 {mn}일 이상인 구간이 {len(enough)}개뿐이라 정비례 여부는 판단하지 않습니다.")
    else:
        from scipy.stats import spearmanr
        rho = spearmanr(np.arange(len(enough)), enough["하락"])[0]
        st.caption(f"{len(enough)}개 구간 기준 괴리율↑ vs 하락 확률 순위상관 {rho:+.2f} (참고). 구간 수가 적고 같은 시기의 기록이 겹쳐 있어 "
                   f"{signal_ledger.MIN_DAYS_TO_JUDGE}거래일 전에는 우열 판단에 쓰지 마세요.")


def _render_ledger_section(hist_full: pd.DataFrame) -> None:
    """전향 검증 장부: 수집기가 마감 뒤 규칙 비중을 한 줄씩 기록한다. 수정·백필 금지(signal_ledger 모듈 설명)."""
    _subheader_with_help(
        "전향 검증 장부 (실제 기록)",
        "낙폭 관리 규칙 4개는 과거 데이터에서 골라서, 과거 백테스트는 더 이상 증거가 못 됩니다. 그래서 **매일 장 마감 뒤 규칙의 목표 비중을 "
        "한 줄씩 기록**하고 있습니다. 한 번 기록한 줄은 고치지 않고 과거를 채워 넣지도 않습니다. 성적은 기록된 비중을 다음 날 종가에 "
        "체결했다고 가정(편도 0.15%)해 단순 보유와 비교합니다. 규칙은 바꾸지 않습니다(바꾸려면 새 장부로 시작). "
        f"**기록이 {signal_ledger.MIN_DAYS_TO_JUDGE}거래일(약 6개월) 쌓이기 전에는 판단을 보류**합니다.\n\n"
        "**괴리율 표**: 위 괴리율 구간 분석의 정비례(괴리율이 클수록 하락 확률 증가)는 과거 10년에서만 성립했고 독립 사건이 9~15번뿐이라, "
        "장부에 기록되는 괴리율로 앞으로도 이어지는지 따로 셉니다. 구간과 기준은 고정입니다.",
        key="ledger",
    )
    if TICKER != DEFAULT_TICKER:
        st.caption("장부는 SK하이닉스만 기록합니다.")
        return
    led = signal_ledger.load()
    if led.empty:
        st.caption("아직 기록이 없습니다. 오늘 장 마감 후(16:30 이후 확정 수급이 들어오면) 첫 줄이 기록됩니다.")
        _render_ledger_deviation(led, hist_full)
        return
    ev = signal_ledger.evaluate(led)
    n = len(led)
    st.markdown(f"**기록 {n}거래일** — {led['날짜'].iloc[0]:%Y-%m-%d} ~ {led['날짜'].iloc[-1]:%Y-%m-%d}")
    if n < signal_ledger.MIN_DAYS_TO_JUDGE:
        st.info(f"판단하기엔 이릅니다 — {signal_ledger.MIN_DAYS_TO_JUDGE}거래일이 필요한데 지금 {n}일째입니다. "
                "그 전의 수익률은 우연의 영향이 커서 규칙의 우열로 읽지 마세요.")
    last = led.iloc[-1]
    names = {"C2": "C2 기관 우위 + SOX 200일선", "P6": "P6 80일선 ±3% 밴드", "R3": "R3 변동성 목표 × 기관", "R2": "R2 변동성 목표"}
    if ev.get("ok"):
        rows = []
        bh = ev["buy_hold"]
        rows.append({"규칙": "단순 보유", "마지막 기록 비중": "100%", "기록 이후 누적 수익": f"{bh['total']:+.1%}", "최대낙폭": f"{bh['mdd']:.1%}", "시장 노출": "100%"})
        for k, nm in names.items():
            r = ev["rules"].get(k)
            if r:
                rows.append({"규칙": nm, "마지막 기록 비중": f"{last[f'비중_{k}']:.0%}", "기록 이후 누적 수익": f"{r['total']:+.1%}",
                             "최대낙폭": f"{r['mdd']:.1%}", "시장 노출": f"{r['exposure']:.0%}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("누적 수익은 기록 3번째 날부터(첫 신호의 체결 다음 날) 계산합니다. 단순 보유도 같은 구간으로 비교합니다.")
    else:
        st.caption("성적은 기록이 5일 이상 쌓이면 계산합니다.")
    _render_ledger_deviation(led, hist_full)
    with st.expander("최근 기록 보기"):
        show = led.tail(20).copy()
        show["날짜"] = show["날짜"].dt.strftime("%Y-%m-%d")
        st.dataframe(show.iloc[::-1], hide_index=True, width="stretch")


# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_overheat():
    global overheat_summary

    # 분위 구간은 ai_inputs에서 가져온다. 화면과 AI 재료가 같은 구간을 봐야
    # 탭에 적힌 확률과 분석에 인용된 확률이 어긋나지 않는다.
    overheat_summary = "가격 과열도 백테스트 미실행"

    _subheader_with_help(
        "가격 과열도 — 지금 상황과 낙폭 관리",
        "**지금 상황**에서는 기관 수급으로 본 상승 확률, 변동성 위치(움직임의 크기), 괴리율을 보여줍니다. 확률은 같은 상태였던 과거 날짜들에서 "
        "이후 하락·상승이 실제로 얼마나 있었는지의 비율입니다.\n\n"
        "**무엇이 남았나**(SK하이닉스 21년·10년 검증): 기관이 20일간 사 모으는 중이면 상승 확률이 높았고 신호 다음 날 매수한 수익도 "
        "전체 평균보다 높았습니다. 반면 **하락 확률 쪽은 매도 근거로 약했습니다** — 개인 매수 과열·수급 과열 점수가 높은 날 팔아도 이후 평균 수익이 "
        "마이너스로 돌아서지 않았습니다(p=0.19). **이동평균 괴리율**은 '괴리율 구간' 탭에서 따로 다룹니다. "
        "외국인 보유율(수준·변화)은 검증했지만 예측력이 약해 뺐습니다.\n\n"
        "**점-시점 분위**: 각 날짜의 위치는 그날 이전 분포만으로 정합니다(전체 분포를 쓰면 미래 정보가 섞여 효과가 부풀려집니다). "
        "p값은 신호 군집을 보존한 정확 순열검정이며, 연속한 날짜를 독립 표본으로 세는 z검정은 p를 크게 과소평가해 쓰지 않습니다.\n\n"
        "**한계**: 한 종목에 독립 사건이 수십 건이라 예측력은 확률이 몇 %p 움직이는 수준입니다. 개별 시점의 정답이 아니고 "
        "매매 신호가 아닙니다.",
        key="overheat",
    )

    st.warning(
        "**SK하이닉스 한정 · 참고용.** 삼성전자·국내 대형주·마이크론에서는 대부분 재현되지 않았고, "
        "확률은 평균보다 몇 %p 높고 낮은 수준이라 매매 신호가 아닙니다."
    )
    # 분석에 쓰는 조작은 여기 한 줄로 모은다. 아래 '지금 상황'과 '괴리율 구간'이 같은 값을 따른다.
    ctl_period, ctl_boundary = st.columns(2)
    ctl_period.radio(
        "분석 기간", ["전체 (약 21년)", "최근 10년"], index=1, horizontal=True, key="overheat_situation_period",
        help="기본은 최근 10년입니다. 괴리율 그래프의 정비례는 2016년 이후에서 성립하고 2005~2015년을 포함하면 깨집니다"
             "('괴리율 구간' 탭의 '기간을 바꿔 보면' 표). 전체로 늘리면 표본이 많아 확률은 안정적이지만 시대가 섞입니다.",
    )
    ctl_boundary.radio(
        "구간 경계 방식 (괴리율 구간)", ["전체 분포 (옛 방식, 기본)", "점-시점 (엄격: 그날까지의 분포만)"], index=0,
        horizontal=True, key="overheat_boundary_mode",
        help="전체 분포는 구간 경계를 선택한 기간 전체로 정해 미래 정보가 섞인 낙관적 방식이고, 점-시점은 그날까지의 분포만 씁니다.",
    )
    with st.expander("백테스트 조건 조정"):
        param_col1, param_col2, param_col3 = st.columns(3)
        OVERHEAT_MA_WINDOW = param_col1.slider(
            "이동평균 기간 (일)", min_value=10, max_value=120, value=OVERHEAT_DEFAULT_MA_WINDOW, step=5,
            key="overheat_ma_window",
        )
        OVERHEAT_HORIZON = param_col2.slider(
            "예측 기간 (거래일) — 괴리율 구간 분석용", min_value=5, max_value=40, value=OVERHEAT_DEFAULT_HORIZON, step=1,
            key="overheat_horizon",
            help="'지금 상황'의 확률은 10거래일·±7%로 고정(검증 기준)이고, 이 슬라이더는 아래 괴리율 구간 분석에만 적용됩니다.",
        )
        OVERHEAT_DRAWDOWN_THRESHOLD = param_col3.slider(
            "하락·상승 기준 (%)", min_value=3, max_value=20, value=int(OVERHEAT_DEFAULT_THRESHOLD * 100), step=1,
            key="overheat_threshold",
        ) / 100

    try:
        _ov_t = time.monotonic()
        hist_full = fetch_long_history_live(TICKER, years=25)
        if _BOOT_PROFILE:
            print(f"[boot]     과열도: 장기 이력 fetch {time.monotonic() - _ov_t:.2f}s", flush=True)
        if len(hist_full) < 700:
            st.warning("백테스트에 충분한 과거 데이터가 없습니다.")
            return
        if len(hist_full) < 2000:
            st.caption(":orange[장기 이력 파일(KIS)이 없는 종목이거나 아직 만드는 중이라 최근 700거래일로 계산했습니다 — "
                       "결과가 21년·10년 기준과 다를 수 있습니다.]")
        tab_now, tab_dev, tab_strat = st.tabs(["지금 상황", "괴리율 구간", "전략·장부"])
        with tab_now:
            rep = _render_overheat_situation(hist_full, OVERHEAT_MA_WINDOW, signal_lab.HORIZON, signal_lab.THRESHOLD)
            st.divider()
            _render_risk_rules_section(hist_full)
        # 괴리율 구간 분석도 위 '분석 기간' 선택을 따른다(둘이 다른 표본을 보면 숫자가 어긋난다).
        recent_only = str(st.session_state.get("overheat_situation_period", "")).startswith("최근")
        period_label = "최근 10년" if recent_only else "전체 약 21년"
        overheat_hist = (hist_full.tail(2520) if recent_only else hist_full).reset_index(drop=True)

        with tab_dev:
            _subheader_with_help(
                "이동평균 괴리율 구간 분석",
                "괴리율을 8개 구간(하위 5·10·15·20%, 상위 20·15·10·5%)으로 나누고 구간별 하락·상승 확률과 이후 평균 수익을 봅니다. "
                "예전 탭의 그래프와 같은 방식입니다.\n\n"
                "**최근 10년에서는 괴리율이 클수록 하락 확률이 늘어나는 정비례가 나옵니다**(하위 5% 6.6% → 상위 5% 33.6%). 700일 때 보였던 "
                "정비례(3% → 63%)가 분석 기간을 5년·7년·10년으로 늘려도 유지됩니다. 다만 ① 기간이 길수록 기울기가 완만해지고(상위 5%: 63% → 49% → "
                "42% → 33%) ② **독립 사건이 적어** 통계적 근거가 약하며(상위 5% 구간은 700일에서 2번, 10년에서 9번 나타난 사건) ③ "
                "**2016년 이전을 포함하면 깨집니다** — 15년에서는 약해지고 21년에서는 U자형이 됩니다(2008년 위기 때 괴리율이 낮을수록 더 크게 하락). "
                "어느 기간까지 성립하는지는 아래 '기간을 바꿔 보면'에서 확인하세요.\n\n"
                "**읽을 때 주의**: 기본 방식(전체 분포)은 구간 경계를 선택한 기간 전체의 분포로 정해 미래 정보가 섞인 낙관적 방식입니다. "
                "'점-시점(엄격)'으로 바꾸면 그날까지의 분포만 써서 상위 구간의 정비례가 거의 사라집니다(상위 5% 21% vs 나머지 18%). "
                "p값은 하락 가설(상위=더 많이, 하위=더 적게)의 단측 순열검정입니다. 상승 확률도 같이 커지므로 매도 신호가 아닙니다.",
                key="overheat_dev",
            )
            boundary = st.session_state.get("overheat_boundary_mode", "전체 분포 (옛 방식, 기본)")
            use_pit = boundary.startswith("점-시점")
            overheat_results, overheat_results_low = _cached_overheat_results(
                overheat_hist, OVERHEAT_MA_WINDOW, OVERHEAT_HORIZON, OVERHEAT_DRAWDOWN_THRESHOLD, use_pit)
            overheat_result = overheat_results[OVERHEAT_QUANTILES[0]]
            if overheat_result["n"] < 30:
                st.warning("백테스트에 충분한 표본이 없습니다.")
            else:
                current_deviation = overheat_result["current_deviation"]
                matched_quantile = None
                for q in sorted(OVERHEAT_QUANTILES):
                    cutoff = overheat_results[q]["hi_cutoff"]
                    if cutoff is not None and current_deviation is not None and current_deviation >= cutoff:
                        matched_quantile = q
                        break
                matched_quantile_low = None
                for q in sorted(OVERHEAT_QUANTILES):
                    cutoff = overheat_results_low[q]["hi_cutoff"]
                    if cutoff is not None and current_deviation is not None and current_deviation <= cutoff:
                        matched_quantile_low = q
                        break
                if matched_quantile is not None:
                    current_regime_label = f"상위 {matched_quantile:.0%} 구간(과열)"
                elif matched_quantile_low is not None:
                    current_regime_label = f"하위 {matched_quantile_low:.0%} 구간(침체)"
                else:
                    current_regime_label = "평상시"
                deviation_series = (overheat_hist["종가"] / overheat_hist["종가"].rolling(OVERHEAT_MA_WINDOW).mean() - 1).dropna()
                current_rank = (
                    float((deviation_series < current_deviation).mean())
                    if len(deviation_series) > 0 and current_deviation is not None else None
                )
                st.caption(
                    f"현재 괴리율 {current_deviation:+.1%} — {current_regime_label}"
                    + (f" ({period_label} 분포의 {current_rank * 100:.0f}백분위)" if current_rank is not None else "")
                    + f" · 표본 {overheat_result['n']:,}일 · 기저 하락 확률 {overheat_result['base_rate']:.1%} · 기저 상승 확률 {overheat_result['base_up_rate']:.1%}"
                )

                def _row(label, r):
                    return {
                        "과열 구간": label,
                        "괴리율": r["hi_cutoff"],
                        "표본 수": r["hi_n"],
                        "독립 사건": r["hi_events"],
                        "하락 확률": r["hi_rate"],
                        "p-value(하락)": r["p_value"],
                        "상승 확률": r["hi_up_rate"],
                        f"이후 {OVERHEAT_HORIZON}일 평균수익": r["hi_ret"],
                    }

                breakdown_rows = [
                    _row(f"하위 {q:.0%}", overheat_results_low[q]) for q in sorted(OVERHEAT_QUANTILES)
                ] + [
                    _row(f"상위 {q:.0%}", overheat_results[q]) for q in sorted(OVERHEAT_QUANTILES, reverse=True)
                ]
                breakdown_df = pd.DataFrame(breakdown_rows).dropna(subset=["괴리율"]).sort_values("괴리율").reset_index(drop=True)
                ret_col = f"이후 {OVERHEAT_HORIZON}일 평균수익"

                fig_breakdown = go.Figure()
                fig_breakdown.add_trace(go.Scatter(
                    x=breakdown_df["괴리율"], y=breakdown_df["하락 확률"], name="하락 확률",
                    mode="lines+markers", line=dict(color="#d62728"), marker=dict(size=8),
                    customdata=breakdown_df[["과열 구간", "표본 수", "p-value(하락)", "독립 사건"]],
                    hovertemplate="%{customdata[0]} (경계 %{x:.1%})<br>하락 확률 %{y:.1%}<br>표본 %{customdata[1]}일 · 독립 사건 %{customdata[3]}번 · p-value %{customdata[2]:.2f}<extra></extra>",
                ))
                fig_breakdown.add_trace(go.Scatter(
                    x=breakdown_df["괴리율"], y=breakdown_df["상승 확률"], name="상승 확률",
                    mode="lines+markers", line=dict(color="#2ca02c"), marker=dict(size=8),
                    customdata=breakdown_df[["과열 구간", "표본 수", ret_col]],
                    hovertemplate="%{customdata[0]} (경계 %{x:.1%})<br>상승 확률 %{y:.1%}<br>이후 평균수익 %{customdata[2]:+.1%}<extra></extra>",
                ))
                fig_breakdown.add_hline(
                    y=overheat_result["base_rate"], line_dash="dash", line_color="#d62728", opacity=0.5,
                    annotation_text="기저 하락 확률", annotation_position="bottom right",
                )
                fig_breakdown.add_hline(
                    y=overheat_result["base_up_rate"], line_dash="dash", line_color="#2ca02c", opacity=0.5,
                    annotation_text="기저 상승 확률", annotation_position="top right",
                )
                if current_deviation is not None:
                    fig_breakdown.add_vline(
                        x=current_deviation, line_dash="dot", line_color="gray",
                        annotation_text="현재 괴리율", annotation_position="bottom",
                    )
                fig_breakdown.update_xaxes(title_text="괴리율 경계", tickformat=".0%")
                fig_breakdown.update_yaxes(title_text=f"{OVERHEAT_HORIZON}거래일 내 확률", tickformat=".0%")
                _style_chart_mobile(fig_breakdown, title=f"괴리율 구간별 하락·상승 확률 ({period_label}, {'점-시점' if use_pit else '전체 분포'} 경계)")
                st.plotly_chart(fig_breakdown, width="stretch", key="chart_overheat_breakdown", config=PLOTLY_CONFIG)

                shown = breakdown_df.copy()
                shown["괴리율"] = shown["괴리율"].map(lambda v: f"{v:+.1%}")
                shown["표본 수"] = shown["표본 수"].map(lambda v: f"{v:,}일")
                shown["독립 사건"] = shown["독립 사건"].map(lambda v: f"{v}번")
                shown["하락 확률"] = shown["하락 확률"].map(lambda v: f"{v:.1%}" if pd.notna(v) else "N/A")
                shown["상승 확률"] = shown["상승 확률"].map(lambda v: f"{v:.1%}" if pd.notna(v) else "N/A")
                shown["p-value(하락)"] = shown["p-value(하락)"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "-")
                shown[ret_col] = shown[ret_col].map(lambda v: f"{v:+.1%}" if pd.notna(v) else "N/A")
                core_cols = ["과열 구간", "괴리율", "하락 확률", "상승 확률", "독립 사건"]
                st.dataframe(shown[core_cols], hide_index=True, width="stretch")
                st.caption("독립 사건 = 그 구간이 5거래일 넘게 끊겨 따로 나타난 횟수. 표본 수(일)가 아니라 이 숫자가 실제 근거의 개수입니다.")
                with st.expander("표본 수·p-value·평균수익까지 보기"):
                    st.dataframe(shown, hide_index=True, width="stretch")
                    st.caption("p-value(하락)는 순열검정 단측: 상위=하락이 더 많다 / 하위=하락이 더 적다는 가설.")
                with st.expander("기간을 바꿔 보면 — 이 정비례는 어디까지 성립하나"):
                    rb = _cached_dev_robustness(hist_full, OVERHEAT_MA_WINDOW, OVERHEAT_HORIZON, OVERHEAT_DRAWDOWN_THRESHOLD)
                    if rb.empty:
                        st.caption("계산할 이력이 부족합니다.")
                    else:
                        fmt = rb.copy()
                        for c in ["기저 하락", "하위5%", "하위10%", "하위15%", "하위20%", "상위20%", "상위15%", "상위10%", "상위5%"]:
                            fmt[c] = fmt[c].map(lambda v: f"{v:.0%}")
                        fmt["순위상관"] = fmt["순위상관"].map(lambda v: f"{v:+.2f}")
                        fmt["상위5% 독립사건"] = fmt["상위5% 독립사건"].map(lambda v: f"{v}번")
                        st.dataframe(fmt, hide_index=True, width="stretch")
                        st.caption("각 줄은 그 기간 안에서 구간 경계를 다시 정해 8구간 하락 확률을 구한 것이고, 순위상관 +1.00은 괴리율이 클수록 하락 확률이 "
                                   "빠짐없이 늘어났다는 뜻입니다. 최근 700일~10년은 +1.00으로 유지되지만 2005~2015년에는 음수입니다(위기 때 괴리율이 낮을수록 "
                                   "더 크게 하락). 2016~2020년과 2021~2026년을 따로 보면 둘 다 양수이고, 2016~2020년 경계를 2021~2026년에 그대로 적용해도 "
                                   "하위5% 8% · 하위10% 13% · 나머지 20% · 상위10% 23% · 상위5% 25%로 이어졌습니다. 즉 2016년 이후에 한해 성립한 규칙입니다.")

                overheat_hist_ma = overheat_hist.copy()
                overheat_hist_ma["MA"] = overheat_hist_ma["종가"].rolling(OVERHEAT_MA_WINDOW).mean()
                overheat_hist_ma["괴리율"] = overheat_hist_ma["종가"] / overheat_hist_ma["MA"] - 1
                overheat_chart_df = overheat_hist_ma.dropna(subset=["괴리율"])

                fig_overheat = make_subplots(specs=[[{"secondary_y": True}]])
                fig_overheat.add_trace(
                    go.Scatter(x=overheat_chart_df["날짜"], y=overheat_chart_df["괴리율"], name=f"종가/{OVERHEAT_MA_WINDOW}일선 괴리율", line=dict(color="#1f77b4")),
                    secondary_y=False,
                )
                fig_overheat.add_trace(
                    go.Scatter(x=overheat_chart_df["날짜"], y=overheat_chart_df["종가"], name="종가", line=dict(color="#d62728")),
                    secondary_y=True,
                )
                fig_overheat.add_hline(y=0, line_dash="dash", line_color="gray", secondary_y=False)
                if len(overheat_chart_df) > 0:
                    band_cutoffs = {q: float(overheat_chart_df["괴리율"].quantile(1 - q)) for q in OVERHEAT_QUANTILES}
                    for q in sorted(OVERHEAT_QUANTILES)[:2]:  # 상위 5·10%만. 4개를 다 그리면 점선과 글자가 겹친다
                        fig_overheat.add_hline(
                            y=band_cutoffs[q], line_dash="dot", line_color="orange", secondary_y=False,
                            annotation_text=f"상위 {q:.0%}", annotation_position="top right",
                        )
                _style_chart_mobile(fig_overheat, title=f"종가/{OVERHEAT_MA_WINDOW}일 이동평균 괴리율 vs 주가")
                fig_overheat.update_yaxes(title_text="괴리율", tickformat=".0%", secondary_y=False)
                fig_overheat.update_yaxes(title_text="종가(원)", type="log", secondary_y=True)
                fig_overheat.update_xaxes(rangeslider_visible=True)
                st.plotly_chart(fig_overheat, width="stretch", key="chart_overheat", config=PLOTLY_CONFIG)
                st.caption("차트 하단 슬라이더를 드래그하면 보고 싶은 기간만 확대해서 볼 수 있습니다. 종가 축은 로그 눈금입니다.")

        overheat_summary = _cached_overheat_summary(
            hist_full, OVERHEAT_MA_WINDOW, OVERHEAT_HORIZON, OVERHEAT_DRAWDOWN_THRESHOLD, TICKER)

        with tab_strat:
            _render_overheat_strategy(hist_full, OVERHEAT_MA_WINDOW)
            st.divider()
            _render_ledger_section(hist_full)
    except Exception as e:
        st.error(f"가격 과열도 백테스트에 실패했습니다: {e}")


def _render_overheat_strategy(hist: pd.DataFrame, ma_window: int) -> None:
    """이동평균 추세추종 전략 백테스트. 옛 화면은 당일 종가 판정·당일 체결·비용 0%·최근 6개월이라 낙관적이었다."""
    _subheader_with_help(
        "이동평균 추세추종 전략 백테스트 (참고용)",
        f"주가가 {ma_window}일 이동평균선 위(괴리율 ≥ +밴드)로 올라오면 사고, 아래(< -밴드)로 내려가면 파는 전략입니다. "
        "**밴드**는 이동평균선 근처에서 사고팔기를 반복하는 휩쏘를 줄입니다 — 80일선에서 ±3%를 넣으면 21년 중 "
        "5개 하위기간 모두에서 샤프가 좋아졌고(21년 0.65→0.84, 10년 0.88→1.10) 연 거래가 6.3회에서 1.8회로 줄었습니다. "
        "120일·200일선에서는 개선이 불안정해 80일선 전제로만 말할 수 있습니다.\n\n"
        "**현실성**: 체결은 기본적으로 신호 다음 날 종가, 왕복 비용 0.3%(매도세·수수료·슬리피지)를 뺍니다. "
        "옛 화면은 당일 종가에 체결하고 비용이 0이어서 실제보다 좋게 나왔습니다. 세금·환율 영향은 여전히 빠져 있습니다.\n\n"
        "**결과 해석**: 10년에서는 단순 보유와 연 수익이 같고(둘 다 약 41%) 최대 낙폭만 조금 줄었습니다(-48% vs -57%). "
        "21년에서는 낙폭이 크게 줄지만(-53% vs -85%) 샤프는 비슷합니다. 하락장이 길었던 구간(2005~09, 2020~22)에서만 "
        "단순 보유를 이겼고 상승장에서는 졌습니다. 낙폭 방어 수단이지 수익을 늘리는 수단은 아닙니다. 매매 신호가 아닙니다.",
        key="strategy",
    )
    c1, c2, c3, c4 = st.columns(4)
    years_opt = c1.selectbox("백테스트 기간", ["최근 1년", "최근 3년", "최근 5년", "최근 10년", "전체"], index=3,
                             key="overheat_strategy_years")
    band_pct = c2.slider("밴드 (±%)", min_value=0, max_value=6, value=3, step=1, key="overheat_strategy_band")
    lag_opt = c3.selectbox("체결 시점", ["다음 날 종가 (권장)", "신호 당일 종가 (옛 방식)"], index=0,
                           key="overheat_strategy_lag")
    cost_pct = c4.slider("왕복 비용 (%)", min_value=0.0, max_value=1.0, value=0.3, step=0.1, key="overheat_strategy_cost")
    years = {"최근 1년": 1, "최근 3년": 3, "최근 5년": 5, "최근 10년": 10}.get(years_opt)
    last_date = hist["날짜"].max()
    period_start = hist["날짜"].min() if years is None else last_date - pd.Timedelta(days=years * 365.25)
    res = signal_lab.run_ma_strategy(
        hist, ma_window, period_start, band=band_pct / 100, lag=0 if lag_opt.startswith("신호") else 1,
        cost=cost_pct / 100)
    if res["strategy"] is None or res["n_days"] < 30:
        st.warning("선택한 기간에 데이터가 부족합니다.")
        return
    s, b = res["strategy"], res["buy_hold"]
    sc1, sc2, sc3, sc4 = st.columns(4)
    sc1.metric("연 수익률(CAGR) 전략 / 보유", f"{s['cagr']:+.1%} / {b['cagr']:+.1%}")
    sc2.metric("최대 낙폭 전략 / 보유", f"{s['mdd']:.0%} / {b['mdd']:.0%}")
    sc3.metric("샤프 전략 / 보유", f"{s['sharpe']:.2f} / {b['sharpe']:.2f}")
    sc4.metric("거래 횟수", f"{len(res['trades'])}회", delta=f"연 {res['trades_per_year']:.1f}회", delta_color="off")
    dev_now = res["current_deviation"]
    state_txt = f"현재 상태: **{res['state']}** (괴리율 {dev_now:+.1%}, 밴드 ±{band_pct}%)" if dev_now is not None else f"현재 상태: **{res['state']}**"
    if res["pending"]:
        kind, when = res["pending"]
        state_txt += f" · {pd.Timestamp(when):%Y-%m-%d} 신호로 다음 거래일 종가에 {'매수' if kind == 'buy' else '매도'} 예정"
    st.markdown(state_txt)
    st.caption(
        f"기간: {res['period_start']:%Y-%m-%d} – {res['period_end']:%Y-%m-%d} ({res['years']:.1f}년)"
        + (f" · 마지막 매수 포지션 미청산, 평가손익 {res['unrealized_return']:+.1%} 포함" if res["still_open"] and res["unrealized_return"] is not None else "")
    )
    if res["trades"]:
        trades_df = pd.DataFrame(res["trades"])
        show = trades_df.assign(
            매수일=trades_df["buy_date"].dt.strftime("%Y-%m-%d"), 매도일=trades_df["sell_date"].dt.strftime("%Y-%m-%d"),
            매수가=trades_df["buy_price"].map(lambda v: f"{v:,.0f}"), 매도가=trades_df["sell_price"].map(lambda v: f"{v:,.0f}"),
            수익률=trades_df["ret"].map(lambda v: f"{v:+.1%}"),
        )[["매수일", "매수가", "매도일", "매도가", "수익률"]]
        with st.expander(f"거래 내역 ({len(show)}건, 비용 반영)"):
            st.dataframe(show, hide_index=True, width="stretch")
    eq, bh = res["equity_curve"], res["bh_curve"]
    fig_strategy = go.Figure()
    fig_strategy.add_trace(go.Scatter(x=eq["날짜"], y=eq["자산가치"], name="전략", line=dict(color="#2ca02c")))
    fig_strategy.add_trace(go.Scatter(x=bh["날짜"], y=bh["자산가치"], name="buy & hold", line=dict(color="#888888", dash="dot")))
    _style_chart_mobile(fig_strategy, title="전략 vs buy & hold 자산가치 (시작=1, 로그 눈금)")
    fig_strategy.update_yaxes(title_text="자산가치(배)", type="log")
    st.plotly_chart(fig_strategy, width="stretch", key="chart_overheat_strategy", config=PLOTLY_CONFIG)


# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_futures():
    global futures_summary

    FUTURES_WINDOW = 15
    FUTURES_HORIZON = 10
    FUTURES_DRAWDOWN_THRESHOLD = 0.07
    FUTURES_QUANTILES = [0.20, 0.15, 0.10, 0.05]

    futures_summary = "코스피200 선물 하락 신호 백테스트 미실행"

    _subheader_with_help(
        "코스피200 선물 외국인 순매도 백테스트",
        f"코스피200 선물 외국인 {FUTURES_WINDOW}일 누적 순매수 기울기(매도 강도)별로 향후 {FUTURES_HORIZON}거래일 내 "
        f"{FUTURES_DRAWDOWN_THRESHOLD:.0%} 이상 하락·상승 확률을 비교한 참고용 통계이며, 매도가 강할수록 방향성보다 "
        "변동성 확대 경보로 해석하는 게 적절합니다 (매매 신호 아님).",
        key="futures",
    )
    try:
        futures_hynix_hist = fetch_backtest_history_live(TICKER, target_days=700)
        futures_hist = fetch_futures_foreign_history_live(target_days=700)
        if len(futures_hynix_hist) < 80 or len(futures_hist) < 80:
            st.warning("백테스트에 충분한 과거 데이터가 없습니다.")
        else:
            futures_flow_aligned = futures_hist.set_index("날짜")["선물외국인"].reindex(futures_hynix_hist["날짜"]).reset_index(drop=True)
            futures_results = {
                q: run_futures_decline_backtest(
                    futures_hynix_hist["종가"], futures_hynix_hist["날짜"], futures_flow_aligned,
                    FUTURES_WINDOW, FUTURES_HORIZON, quantile=q, drawdown_threshold=FUTURES_DRAWDOWN_THRESHOLD,
                )
                for q in FUTURES_QUANTILES
            }
            futures_result = futures_results[FUTURES_QUANTILES[0]]

            if futures_result["n"] < 30:
                st.warning("백테스트에 충분한 표본이 없습니다.")
            else:
                current_slope = futures_result["current_slope"]
                matched_quantile = None
                for q in sorted(FUTURES_QUANTILES):
                    cutoff = futures_results[q]["lo_cutoff"]
                    if cutoff is not None and current_slope is not None and current_slope <= cutoff:
                        matched_quantile = q
                        break

                if matched_quantile is not None:
                    current_regime_label = f"강한 매도 경고 (하위 {matched_quantile:.0%})"
                    current_down_rate = futures_results[matched_quantile]["lo_rate"]
                    current_up_rate = futures_results[matched_quantile]["lo_up_rate"]
                else:
                    current_regime_label = "평상시"
                    widest_q = max(FUTURES_QUANTILES)
                    current_down_rate = futures_results[widest_q]["rest_rate"]
                    current_up_rate = futures_results[widest_q]["rest_up_rate"]

                slope_series = _rolling_slope(futures_flow_aligned, FUTURES_WINDOW).dropna()
                current_percentile = (
                    float((slope_series <= current_slope).mean())
                    if len(slope_series) > 0 and current_slope is not None
                    else None
                )

                metric_col1, metric_col2, metric_col3 = st.columns(3)
                metric_col1.metric(
                    "현재 매도 강도",
                    f"기울기 {current_slope:,.0f} (하위 {current_percentile:.0%})"
                    if current_slope is not None and current_percentile is not None else "N/A",
                )
                metric_col2.metric(
                    f"현재 구간의 {FUTURES_HORIZON}거래일 내 하락 확률",
                    f"{current_down_rate:.1%}" if current_down_rate is not None else "N/A",
                )
                metric_col3.metric(
                    f"현재 구간의 {FUTURES_HORIZON}거래일 내 상승 확률",
                    f"{current_up_rate:.1%}" if current_up_rate is not None else "N/A",
                )
                st.caption(
                    f"현재 상태: {current_regime_label} · 표본 {futures_result['n']}일 · "
                    f"전체 기간 기저 하락 확률 {futures_result['base_rate']:.1%} "
                    f"· 기저 상승 확률 {futures_result['base_up_rate']:.1%}"
                )

                futures_breakdown_rows = [
                    {
                        "매도 강도": f"하위 {q:.0%}",
                        "기울기": futures_results[q]["lo_cutoff"],
                        "표본 수": futures_results[q]["lo_n"],
                        "하락 확률": futures_results[q]["lo_rate"],
                        "p-value(하락)": futures_results[q]["p_value"],
                        "상승 확률": futures_results[q]["lo_up_rate"],
                        "p-value(상승)": futures_results[q]["up_p_value"],
                    }
                    for q in sorted(FUTURES_QUANTILES)
                ]
                futures_breakdown_df = pd.DataFrame(futures_breakdown_rows).dropna(subset=["기울기"]).sort_values("기울기").reset_index(drop=True)

                fig_futures_breakdown = go.Figure()
                fig_futures_breakdown.add_trace(go.Scatter(
                    x=futures_breakdown_df["기울기"], y=futures_breakdown_df["하락 확률"], name="하락 확률",
                    mode="lines+markers", line=dict(color="#d62728"), marker=dict(size=8),
                    customdata=futures_breakdown_df[["매도 강도", "표본 수", "p-value(하락)"]],
                    hovertemplate="%{customdata[0]} (기울기 %{x:,.0f})<br>하락 확률 %{y:.1%}<br>표본 %{customdata[1]}일 · p-value %{customdata[2]:.4f}<extra></extra>",
                ))
                fig_futures_breakdown.add_trace(go.Scatter(
                    x=futures_breakdown_df["기울기"], y=futures_breakdown_df["상승 확률"], name="상승 확률",
                    mode="lines+markers", line=dict(color="#1f77b4"), marker=dict(size=8),
                    customdata=futures_breakdown_df[["매도 강도", "표본 수", "p-value(상승)"]],
                    hovertemplate="%{customdata[0]} (기울기 %{x:,.0f})<br>상승 확률 %{y:.1%}<br>표본 %{customdata[1]}일 · p-value %{customdata[2]:.4f}<extra></extra>",
                ))
                fig_futures_breakdown.add_hline(
                    y=futures_result["base_rate"], line_dash="dash", line_color="#d62728", opacity=0.5,
                    annotation_text="기저 하락 확률", annotation_position="bottom right",
                )
                fig_futures_breakdown.add_hline(
                    y=futures_result["base_up_rate"], line_dash="dash", line_color="#1f77b4", opacity=0.5,
                    annotation_text="기저 상승 확률", annotation_position="top right",
                )
                if current_slope is not None:
                    fig_futures_breakdown.add_vline(
                        x=current_slope, line_dash="dot", line_color="gray",
                        annotation_text="현재 기울기", annotation_position="bottom",
                    )
                fig_futures_breakdown.update_xaxes(title_text="기울기")
                fig_futures_breakdown.update_yaxes(title_text=f"{FUTURES_HORIZON}거래일 내 확률", tickformat=".0%")
                _style_chart_mobile(fig_futures_breakdown)
                st.plotly_chart(fig_futures_breakdown, width="stretch", key="chart_futures_breakdown", config=PLOTLY_CONFIG)

                futures_chart_df = pd.DataFrame(
                    {
                        "날짜": futures_hynix_hist["날짜"],
                        "기울기": _rolling_slope(futures_flow_aligned, FUTURES_WINDOW),
                        "종가": futures_hynix_hist["종가"],
                    }
                ).dropna(subset=["기울기"])

                fig_futures = make_subplots(specs=[[{"secondary_y": True}]])
                fig_futures.add_trace(
                    go.Scatter(x=futures_chart_df["날짜"], y=futures_chart_df["기울기"], name="선물 외국인 순매수 기울기", line=dict(color="#1f77b4")),
                    secondary_y=False,
                )
                fig_futures.add_trace(
                    go.Scatter(x=futures_chart_df["날짜"], y=futures_chart_df["종가"], name="종가", line=dict(color="#d62728")),
                    secondary_y=True,
                )
                fig_futures.add_hline(y=0, line_dash="dash", line_color="gray", secondary_y=False)
                for q in FUTURES_QUANTILES:
                    if futures_results[q]["lo_cutoff"] is not None:
                        fig_futures.add_hline(
                            y=futures_results[q]["lo_cutoff"], line_dash="dot", line_color="orange", secondary_y=False,
                            annotation_text=f"하위 {q:.0%}", annotation_position="bottom right",
                        )
                _style_chart_mobile(fig_futures, title=f"코스피200 선물 외국인 {FUTURES_WINDOW}일 누적 순매수 기울기 vs 주가")
                fig_futures.update_yaxes(title_text="기울기", secondary_y=False)
                fig_futures.update_yaxes(title_text="종가(원)", secondary_y=True)
                fig_futures.update_xaxes(rangeslider_visible=True)
                st.plotly_chart(fig_futures, width="stretch", key="chart_futures", config=PLOTLY_CONFIG)
                st.caption("차트 하단 슬라이더를 드래그하면 보고 싶은 기간만 확대해서 볼 수 있습니다.")

                futures_down_parts = [
                    f"하위 {row['매도 강도'][3:]}: {row['하락 확률']:.1%}" if pd.notna(row["하락 확률"]) else f"{row['매도 강도']}: N/A"
                    for row in futures_breakdown_rows
                ]
                futures_up_parts = [
                    f"하위 {row['매도 강도'][3:]}: {row['상승 확률']:.1%}" if pd.notna(row["상승 확률"]) else f"{row['매도 강도']}: N/A"
                    for row in futures_breakdown_rows
                ]
                futures_summary = (
                    f"코스피200 선물 외국인 순매도 백테스트(표본 {futures_result['n']}일, "
                    f"기저 하락 확률 {futures_result['base_rate']:.1%}, 기저 상승 확률 {futures_result['base_up_rate']:.1%}): "
                    f"매도 강도별 {FUTURES_HORIZON}거래일 내 {FUTURES_DRAWDOWN_THRESHOLD:.0%} 이상 하락 확률"
                    f"({', '.join(futures_down_parts)}), 상승 확률({', '.join(futures_up_parts)})은 "
                    "매도가 강할수록 하락과 상승 확률이 함께 높아지는(변동성 확대) 경향을 보임. "
                    f"현재 상태: {current_regime_label} (기울기 {current_slope:,.0f}). (경보 참고용, 매매 신호 아님)"
                )
    except Exception as e:
        st.error(f"코스피200 선물 하락 신호 백테스트에 실패했습니다: {e}")

# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_composite():
    global composite_summary

    COMPOSITE_HORIZON = 10
    COMPOSITE_SIGNAL_LABELS = {
        "기관_기울기": "기관 수급",
        "SOX_기울기": "미국 반도체지수(SOX)",
        "DXY_기울기": "달러인덱스(DXY)",
    }

    composite_summary = "통합 신호 미실행"

    _subheader_with_help(
        "통합 매수/매도 신호 (실험적)",
        "기관 수급·SOX·달러인덱스를 유의성에 따라 가중합산한 실험적 신호입니다.\n\n"
        "**하락 경보로는 근거가 있지만 상승 예측으로는 못 씁니다.** 검증 결과 하락 확률 차이만 "
        "유의했고(p<0.01) 상승은 아니었습니다(p=0.14–0.95). 매매 신호가 아닙니다.",
        key="composite",
    )

    try:
        dataset = build_composite_dataset(TICKER)
        signal_cols = list(COMPOSITE_SIGNAL_LABELS.keys())
        results = {col: backtest_signal(dataset, col, COMPOSITE_HORIZON) for col in signal_cols}
        composite_series, weights = compute_composite(dataset, signal_cols, results)
        dataset["composite"] = composite_series
        composite_result = backtest_signal(dataset, "composite", COMPOSITE_HORIZON)
        composite_df = dataset[["날짜", "composite", "종가"]].dropna()

        rows = [
            {
                "지표": label,
                "상관계수": f"{results[col]['corr']:.3f}" if results[col]["corr"] is not None else "N/A",
                "p-value": f"{results[col]['p_value']:.4f}" if results[col]["p_value"] is not None else "N/A",
                "가중치": f"{weights.get(col, 0):.0%}",
                "현재 상태": results[col]["current_regime"] or "N/A",
            }
            for col, label in COMPOSITE_SIGNAL_LABELS.items()
        ]
        st.table(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.markdown("**종합 신호 (통계적 유의성 기반 가중합산, 자체 백테스트 검증)**")

        regime_label = "매수 우위" if (composite_result["current_value"] or 0) > 0 else "매도 우위"
        if regime_label == "매수 우위":
            current_down_rate = composite_result["pos_down_rate"]
            current_up_rate = composite_result["pos_up_rate"]
        else:
            current_down_rate = composite_result["neg_down_rate"]
            current_up_rate = composite_result["neg_up_rate"]

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric(
            "종합 점수", f"{composite_result['current_value']:+.2f}" if composite_result["current_value"] is not None else "N/A"
        )
        metric_col2.metric(
            f"현재 방향({regime_label})의 {COMPOSITE_HORIZON}거래일 내 하락 확률",
            f"{current_down_rate:.1%}" if current_down_rate is not None else "N/A",
        )
        metric_col3.metric(
            f"현재 방향({regime_label})의 {COMPOSITE_HORIZON}거래일 내 상승 확률",
            f"{current_up_rate:.1%}" if current_up_rate is not None else "N/A",
        )
        st.caption(
            f"표본 {composite_result['n']}일 · 전체 기간 기저 하락 확률 {composite_result['base_down_rate']:.1%} "
            f"· 기저 상승 확률 {composite_result['base_up_rate']:.1%}"
        )

        composite_breakdown_rows = [
            {
                "종합 신호 방향": "매도 우위 (음수)",
                "표본 수": composite_result["neg_n"],
                "하락 확률": composite_result["neg_down_rate"],
                "p-value(하락)": composite_result["down_p_value"],
                "상승 확률": composite_result["neg_up_rate"],
                "p-value(상승)": composite_result["up_p_value"],
            },
            {
                "종합 신호 방향": "매수 우위 (양수)",
                "표본 수": composite_result["pos_n"],
                "하락 확률": composite_result["pos_down_rate"],
                "p-value(하락)": composite_result["down_p_value"],
                "상승 확률": composite_result["pos_up_rate"],
                "p-value(상승)": composite_result["up_p_value"],
            },
        ]
        composite_breakdown_df = pd.DataFrame(composite_breakdown_rows)
        composite_breakdown_display = composite_breakdown_df.copy()
        composite_breakdown_display["표본 수"] = composite_breakdown_display["표본 수"].map(lambda v: f"{v}일")
        for col in ["하락 확률", "상승 확률"]:
            composite_breakdown_display[col] = composite_breakdown_display[col].map(
                lambda v: f"{v:.1%}" if pd.notna(v) else "N/A"
            )
        for col in ["p-value(하락)", "p-value(상승)"]:
            composite_breakdown_display[col] = composite_breakdown_display[col].map(
                lambda v: f"{v:.4f}" if pd.notna(v) else "N/A"
            )
        st.table(composite_breakdown_display, width="stretch", hide_index=True)

        if len(composite_df) > 0:
            show_downtrend_composite = st.checkbox(
                "하락장 구간 음영 표시", value=True, key="show_downtrend_composite"
            )
            downtrend_pct_composite = st.slider(
                f"하락장 판단 기준 (최근 {DOWNTREND_WINDOW}일간 하락률)",
                min_value=1, max_value=20, value=5, step=1, format="%d%%",
                key="downtrend_pct_composite", disabled=not show_downtrend_composite,
            )
            fig_composite = make_subplots(specs=[[{"secondary_y": True}]])
            fig_composite.add_trace(
                go.Scatter(x=composite_df["날짜"], y=composite_df["composite"], name="종합 신호", line=dict(color="#1f77b4")),
                secondary_y=False,
            )
            fig_composite.add_trace(
                go.Scatter(x=composite_df["날짜"], y=composite_df["종가"], name="종가", line=dict(color="#d62728")),
                secondary_y=True,
            )
            fig_composite.add_hline(y=0, line_dash="dash", line_color="gray", secondary_y=False)
            if show_downtrend_composite:
                decline = _window_decline(composite_df["종가"], DOWNTREND_WINDOW)
                _add_downtrend_shading(fig_composite, composite_df["날짜"], decline, -downtrend_pct_composite / 100)
            _style_chart_mobile(fig_composite, title="종합 매수/매도 신호 vs 주가")
            fig_composite.update_yaxes(title_text="종합 신호", secondary_y=False)
            fig_composite.update_yaxes(title_text="종가(원)", secondary_y=True)
            fig_composite.update_xaxes(rangeslider_visible=True)
            st.plotly_chart(fig_composite, width="stretch", key="chart_composite", config=PLOTLY_CONFIG)
            composite_caption = "차트 하단 슬라이더를 드래그하면 보고 싶은 기간만 확대해서 볼 수 있습니다."
            if show_downtrend_composite:
                composite_caption += f" 빨간 음영 구간은 주가가 최근 {DOWNTREND_WINDOW}일간 {downtrend_pct_composite}% 이상 하락한 하락장 구간입니다."
            st.caption(composite_caption)

        if composite_result["p_value"] is not None:
            composite_summary = (
                f"통합 신호(기관 수급+미국 반도체지수 SOX, 유의성 가중합산, 표본 {composite_result['n']}일, "
                f"기저 하락 확률 {composite_result['base_down_rate']:.1%}, 기저 상승 확률 {composite_result['base_up_rate']:.1%}): "
                f"매도 우위일 때 하락 확률 {composite_result['neg_down_rate']:.1%}·상승 확률 {composite_result['neg_up_rate']:.1%}, "
                f"매수 우위일 때 하락 확률 {composite_result['pos_down_rate']:.1%}·상승 확률 {composite_result['pos_up_rate']:.1%}. "
                "단, 검증 구간을 나눠 확인하면 하락 예측력은 유지되나 상승 예측력은 크게 약해지므로 하락 경보 위주로 참고. "
                f"현재 상태: {regime_label} (종합 점수 {composite_result['current_value']:+.2f}). (인-샘플 결과, 매매 신호 아님)"
            )
        else:
            composite_summary = "통합 신호 표본 부족으로 계산되지 않음"
    except Exception as e:
        st.error(f"통합 신호 백테스트에 실패했습니다: {e}")


# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_signal():
    _subheader_with_help(
        "매매 신호 (기관 수급 기반)",
        "기관 순매수를 거래량으로 나눠 20일 누적한 값이 양수면 '보유', 음수면 '현금'입니다. "
        "후보 지표 19종 중 10년 검증을 통과한 유일한 지표로, 실은 글로벌 반도체 업황의 선행 지표입니다.\n\n"
        "백테스트일 뿐입니다. 아래 '검증 상세와 한계'를 읽으세요.",
        key="flow_signal",
    )

    try:
        hist = fetch_backtest_history_live(TICKER, target_days=FLOW_BACKTEST_DAYS)
        if hist.empty or "기관" not in hist.columns:
            st.warning("수급 이력을 가져오지 못해 신호를 계산할 수 없습니다.")
            return

        slippage = st.select_slider(
            "슬리피지 가정 (편도)", options=[0.0005, 0.0010, 0.0020, 0.0030, 0.0050],
            value=0.0010, format_func=lambda v: f"{v:.2%}", key="flow_slippage",
        )
        result = backtest_flow_signal(hist, slippage=slippage)
        if not result["ok"]:
            st.warning(f"신호를 계산하기에 이력이 부족합니다 (현재 {result['n']}일).")
            return

        signal_series = result["신호"]
        current = result["현재신호"]
        is_buy = current > 0

        # 현재 상태가 며칠째 이어지고 있는지 (부호가 바뀔 때마다 새 구간으로 세고, 마지막 구간의 길이를 센다)
        run_id = ((signal_series > 0) != (signal_series > 0).shift()).cumsum()
        streak = int((run_id == run_id.iloc[-1]).sum())

        col1, col2, col3 = st.columns(3)
        col1.metric("현재 판정", "매수 · 보유" if is_buy else "매도 · 현금")
        with col2.container(key="metric_small_signal_value"):
            _metric_with_help(
                "신호값", f"{current:+.2f}",
                "0보다 크면 기관 순매수 우위. 0에서 멀수록 강한 신호입니다.",
                key="signal_value",
            )
        col3.metric("현재 판정 지속", f"{streak}거래일")

        if is_buy:
            st.success("기관이 최근 20거래일 동안 순매수 우위입니다. 백테스트 기준으로는 보유 구간입니다.")
        else:
            st.warning("기관이 최근 20거래일 동안 순매도 우위입니다. 백테스트 기준으로는 현금 구간입니다.")
        st.caption(
            "기관 순매수는 장 마감 후 공시되므로, 오늘 신호는 다음 거래일부터 실행 가능한 것으로 계산했습니다."
        )

        st.divider()

        start, end = result["기간"]
        st.markdown(f"**이 종목 최근 구간 백테스트** ({start.date()} – {end.date()}, {result['n']}거래일)")
        strat, hold = result["전략"], result["보유"]
        compare_df = pd.DataFrame([
            {
                "구분": "이 신호대로 매매", "누적수익": f"{strat['총수익']:+.1%}", "연환산(CAGR)": f"{strat['CAGR']:+.1%}",
                "최대낙폭(MDD)": f"{strat['MDD']:.1%}", "Sharpe": f"{strat['Sharpe']:.2f}",
                "시장 노출": f"{result['노출']:.0%}", "매매 횟수": f"{result['거래횟수']}회",
            },
            {
                "구분": "그냥 계속 보유", "누적수익": f"{hold['총수익']:+.1%}", "연환산(CAGR)": f"{hold['CAGR']:+.1%}",
                "최대낙폭(MDD)": f"{hold['MDD']:.1%}", "Sharpe": f"{hold['Sharpe']:.2f}",
                "시장 노출": "100%", "매매 횟수": "1회",
            },
        ])
        st.table(compare_df, width="stretch", hide_index=True)
        st.caption(
            f"비용 가정: 매수 {0.00015 + slippage:.3%} / 매도 {0.00015 + 0.0015 + slippage:.3%}"
            " (위탁수수료 + 증권거래세·농특세 0.15% + 슬리피지). 배당은 양쪽 모두 제외했습니다."
        )

        fig_equity = go.Figure()
        fig_equity.add_trace(go.Scatter(
            x=result["날짜"], y=strat["equity"], name="이 신호대로 매매", line=dict(color=_UP_COLOR),
        ))
        fig_equity.add_trace(go.Scatter(
            x=result["날짜"], y=hold["equity"], name="그냥 계속 보유", line=dict(color="#888888"),
        ))
        _style_chart_mobile(fig_equity, title="원금 1로 놓았을 때의 자산 곡선")
        fig_equity.update_yaxes(title_text="자산 배수", type="log")
        st.plotly_chart(fig_equity, width="stretch", key="chart_flow_equity", config=PLOTLY_CONFIG)
        st.caption("세로축은 로그 눈금입니다. 같은 간격이 같은 배수를 뜻합니다.")

        fig_signal = make_subplots(specs=[[{"secondary_y": True}]])
        fig_signal.add_trace(
            go.Scatter(x=result["날짜"], y=signal_series, name="기관 수급 신호", line=dict(color="#1f77b4")),
            secondary_y=False,
        )
        fig_signal.add_trace(
            go.Scatter(x=result["날짜"], y=result["종가"], name="종가", line=dict(color="#d62728")),
            secondary_y=True,
        )
        fig_signal.add_hline(y=0, line_dash="dash", line_color="gray", secondary_y=False)
        _style_chart_mobile(fig_signal, title="기관 수급 신호 vs 주가")
        fig_signal.update_yaxes(title_text="신호값", secondary_y=False)
        fig_signal.update_yaxes(title_text="종가(원)", secondary_y=True)
        fig_signal.update_xaxes(rangeslider_visible=True)
        st.plotly_chart(fig_signal, width="stretch", key="chart_flow_signal", config=PLOTLY_CONFIG)
        st.caption("파란 선이 0 위로 올라오면 보유, 아래로 내려가면 현금 구간입니다.")

        with st.expander("검증 상세와 한계 (실제 매매 전에 꼭 읽어주세요)"):
            st.markdown(
                "#### 이 지표를 어떻게 골랐나\n"
                "SK하이닉스 2016-01 – 2026-08 (2,599거래일)에서 후보 지표 19종 × 예측기간 3종을 검증했습니다. "
                "지표 선택은 앞 70% 구간만 보고 했고, 뒤 30%는 마지막에 한 번만 확인했습니다.\n\n"
                "#### 통과한 검증\n"
                "- **공시 지연 반영**: 기관 수급은 장 마감 후 공시되므로 신호를 2일 밀어 계산해도 예측력 유지 (IC +0.21)\n"
                "- **중첩 표본 보정**: 겹치지 않는 표본 p=0.006, 블록 부트스트랩 p=0.0035\n"
                "- **다중검정 보정**: 19개 지표를 뒤진 대가를 지불해도 family-wise p=0.016(10일)/0.043(20일)\n"
                "- **시기별 안정성**: 2016–2017부터 2026까지 2년 단위 6개 구간 모두 상관계수 양수\n"
                "- **모멘텀과 구별됨**: 모멘텀 상/중/하 어느 구간에서도 이 신호의 상·하위 향후 20일 수익 차이가 "
                "+5.5–6.4%p (모두 p<0.001). 단순히 '오른 주식 사기'가 아닙니다\n"
                "- **운이 아님**: 같은 노출·매매횟수로 시점만 무작위로 고른 1,000회 대조군의 CAGR 중앙값 18.9%, "
                "95분위 33.6% (전략 66.1%, p<0.001)\n"
                "- **되돌아보기 창**: 매년 과거 데이터만 보고 다시 골라도 항상 20일이 선택됨\n"
                "- **비용 내성**: 편도 슬리피지를 0.5%까지 올려도 단순보유를 앞섬\n\n"
                "- **데이터 문제 아님**: 네이버 원본 종가 대신 야후의 배당·분할 조정가로 다시 돌려도 "
                "결과가 그대로였습니다 (CAGR 68.2% vs 단순보유 48.4%, Sharpe 1.66 vs 1.08)\n\n"
                "#### 이 신호가 진짜인 결정적 근거 — 해외에서도 통한다\n"
                "하이닉스 기관 신호로 **해외 종목**의 향후 20일 수익을 예측해봤습니다 "
                "(신호 2일 지연, 중첩 보정 블록 부트스트랩).\n\n"
                "| 그룹 | 예측력(IC) 평균 | 결과 |\n"
                "|---|---|---|\n"
                "| 메모리 6종목 (마이크론·난야·윈본드·매크로닉스·WDC·씨게이트) | **+0.200** | 6/6 양수, 전부 유의 |\n"
                "| 반도체 장비·파운드리 6종목 (TSMC·도쿄일렉트론·어드반테스트·ASML·AMAT·엔비디아) | **+0.203** | 6/6 양수 |\n"
                "| 무관 대조군 5종목 (코카콜라·J&J·엑슨모빌·JP모건·도요타) | **+0.049** | 유의한 종목 없음, 0/5 단순보유에 패 |\n\n"
                "반도체 그룹과 무관 대조군의 차이는 통계적으로 유의합니다(p=0.0022). "
                "만약 이 신호가 그냥 '시장 전체 타이밍'을 맞히는 것이었다면 JP모건이나 도요타도 맞혔어야 합니다. "
                "그러지 못했다는 점이 **반도체 업황에 한정된 진짜 정보**라는 근거입니다.\n\n"
                "마이크론에서는 예측력이 +0.241로 하이닉스 자신(+0.207)보다도 높았습니다. "
                "하이닉스 주가 흐름에 과최적화된 결과라면 다른 나라 종목에서 이런 값이 나올 수 없습니다.\n\n"
                "섹터 모멘텀이 아닌 것도 확인했습니다. SOX 모멘텀을 제거한 편상관에서도 "
                "하이닉스 신호 → 마이크론은 +0.247(p<0.0001)로 유지된 반면, "
                "신호를 제거한 SOX 모멘텀 → 마이크론은 -0.023(p=0.26)으로 사라졌습니다.\n\n"
                "#### 통과하지 못한 검증\n"
                "'**각 종목의 자기 기관 수급으로 그 종목을 예측**'하는 방식은 통하지 않습니다. "
                "KOSPI 대형주 12종목·반도체 8종목에 각자의 기관 수급을 적용하면 예측력 평균이 0이었습니다. "
                "즉 정보를 가진 것은 **하이닉스에 들어오는 기관 자금**이지, 아무 종목의 기관 수급이 아닙니다.\n\n"
                "#### 실전에서 견뎌야 하는 것 (10.3년 백테스트 기준)\n"
                "- 최대 낙폭 -27.3% (2020년 코로나 급락). 고점을 회복하기까지 8.2개월\n"
                "- 매매 74건, 승률 62%, 연속으로 잃은 최장 기록 4건\n"
                "- 1년 단위로 끊어보면 손실인 구간이 전체의 2% (단순보유는 25%)\n"
                "- 다만 수익의 상당 부분이 길게 끌고 간 소수의 큰 상승장에서 나왔습니다. "
                "큰 추세가 없는 장에서는 잦은 매매 비용만 나갈 수 있습니다\n\n"
                "#### 그래도 남아 있는 위험\n"
                "- **반도체 종목들은 서로 강하게 같이 움직입니다.** 12종목이 이겼다고 해서 독립적인 검증 12번은 "
                "아닙니다. 실질적으로는 그보다 훨씬 적은 수의 베팅이라고 봐야 합니다\n"
                "- **'45번 뽑기의 최댓값'일 가능성이 남아 있습니다.** 한국 45종목에 각자의 기관 수급을 적용해 "
                "예측력 분포를 만들어보면 하이닉스가 1위(+0.299)인데, 이는 평균에서 +2.66 표준편차입니다. "
                "45번 뽑았을 때 우연히 기대되는 최댓값이 +2.02 표준편차이므로, 특별하긴 하지만 압도적이지는 "
                "않습니다\n"
                "- **작동 원리를 찾지 못했습니다.** '기관이 거래를 많이 차지하는 종목일수록 잘 통한다'면 "
                "메커니즘이 있는 것인데, 실제로는 기관 거래 비중과 예측력이 무관했습니다(ρ=-0.159, p=0.30). "
                "왜 하필 하이닉스인지를 설명하지 못한다는 뜻입니다\n"
                "- **대만 기관은 같은 일을 못 합니다.** 대만 증권거래소의 일별 법인 매매로 대만 메모리 4사를 "
                "예측해보면 예측력이 +0.02로 사실상 0입니다. 같은 기간 같은 종목을 하이닉스 신호로 예측하면 "
                "+0.18로 4/4 모두 앞섭니다. 즉 '메모리주의 기관 수급'이라는 일반 현상이 아니라 "
                "'한국 기관의 하이닉스 수급'에만 있는 현상이라, 오히려 설명이 더 어려워졌습니다\n"
                "- **최근 4.6년만 떼어 보면 개별 종목에서는 통계적으로 유의하지 않습니다**(p=0.06–0.32). "
                "평균은 살아 있지만 검정력이 부족합니다\n"
                "- **최근 구간이 가장 약합니다.** 마이크론 기준 2년 단위 예측력이 2016–2017 +0.36에서 "
                "2026년 +0.05까지 내려왔습니다. 알려진 신호는 닳습니다\n"
                "- **해외주식은 세금이 다릅니다.** 양도소득세 22%(연 250만원 공제)를 자주 실현하면, "
                "매매를 미루는 단순보유 대비 불리합니다. 백테스트에는 이 세금이 빠져 있습니다\n"
                "- 환율 변동(원/달러)도 백테스트에 없습니다\n"
                "- 10.3년 백테스트에서 매매는 148회(연 14회), 보유 구간의 절반이 6거래일 이하로 짧습니다\n\n"
                "#### 결론\n"
                "처음 검증에서는 '하이닉스에서만 통하는 우연'으로 보였지만, 해외까지 넓혀 보니 "
                "**글로벌 반도체 업황을 앞서 반영하는 신호**에 가깝다는 쪽으로 근거가 기울었습니다. "
                "반도체 12종목은 맞히고 무관한 5종목은 못 맞힌다는 구별이 가장 강한 근거입니다.\n\n"
                "다만 왜 하필 하이닉스인지는 설명하지 못했고, 45종목 중 1위라는 사실은 우연으로도 "
                "일부 설명됩니다. 근거가 기울었을 뿐 증명된 것은 아닙니다.\n\n"
                "이건 여전히 과거 데이터에 대한 백테스트입니다. 미래를 보장하지 않고, 위 위험들이 남아 있습니다. "
                "전 재산을 거는 기계적 매매 규칙이 아니라, **비중을 조절하는 근거 중 하나**로 쓰는 걸 권합니다."
            )
    except Exception as e:
        st.error(f"매매 신호 계산에 실패했습니다: {e}")


@st.cache_data(ttl=900, show_spinner=False)
def _cached_early_report(hist: pd.DataFrame) -> dict:
    """순열검정이 들어 있어 0.4초쯤 걸린다. 같은 이력으로는 15분간 다시 계산하지 않는다."""
    return signal_lab.early_signal_report(hist)


def _pv_text(p) -> str:
    return "-" if p is None else ("<0.01" if p < 0.01 else f"{p:.2f}")


def _rate_cell(d: dict) -> str:
    if d["sig"] is None or d["rest"] is None:
        return "N/A"
    pt = _pv_text(d["p"])
    return f"{d['sig']:.0%} vs {d['rest']:.0%} (p{pt if pt.startswith('<') else '=' + pt})"


_FLOW_SIGNAL_COMMON_LIMITS = (
    "**한계**: 한 종목에 독립 사건이 수십 건뿐이라 확률이 몇 %p 움직이는 정도이고, 개별 시점의 정답은 주지 못합니다. "
    "기울기 창은 20~40일만 유효했고 5·10일은 효과가 없었습니다. 조건을 더 찾아 다듬는 것은 과적합이라 하지 않습니다"
    "(13개 변수 조합을 훈련으로 고르고 다음 해에 평가했더니 이점이 사라졌습니다). 매매 신호가 아닙니다."
)


def _render_flow_signal_tab(mode: str) -> None:
    """수급 강세 신호(mode='up') / 수급 약화 경고(mode='down'). 둘 다 기관 20일 누적 순매수 기울기를 본다.

    2026-10-16 SK하이닉스 10년·21년 검증: 옛 하락 신호(외국인 순매도 + 거래량 증가)는 예측력이 없었고
    (AUC≈0.50), 옛 상승 신호(기관 매수 + 개인 매도 + 거래량)는 기관 기울기 하나보다 약했다.
    """
    up = mode == "up"
    if up:
        _subheader_with_help(
            "수급 강세 신호 (SK하이닉스 전용, 참고용)",
            "**기관 20일 누적 순매수 기울기**가 플러스(기관이 20일 동안 사 모으는 중)인지 봅니다. "
            "SK하이닉스 10년(2016-10~) 검증에서 기울기>0일 때 이후 10거래일 안에 +7% 이상 오른 비율이 "
            "42%로 아닐 때(23%)보다 높았고(순열검정 p<0.01), 11개 해 중 9개에서 같은 방향이었습니다. "
            "가격이 60일선 위든 아래든 유지돼 단순한 추세 편승은 아니었습니다.\n\n"
            "**옛 신호와 달라진 점**: '개인 순매도'는 기관과 겹쳐 정보를 깎았고 '거래량 증가'는 방향 정보가 없어 뺐습니다"
            "(표의 '참고' 행에서 옛 신호의 성적을 볼 수 있습니다). 외국인 기울기는 21년 내내 예측력이 없었습니다.\n\n"
            + _FLOW_SIGNAL_COMMON_LIMITS,
            key="rally",
        )
    else:
        _subheader_with_help(
            "수급 약화 경고 (SK하이닉스 전용, 참고용)",
            "**기관 20일 누적 순매수 기울기**가 마이너스(기관이 20일 동안 팔고 있음)인지 봅니다. 10년 검증에서 "
            "변동성 대비 큰 하락(이후 10거래일 내 낙폭이 일간 변동성×√10 이상)이 23% vs 14%(순열검정 p=0.01), "
            "고정 -7% 하락도 25% vs 18%(p=0.04)로 높았습니다. 5년만 봤을 때는 약했던 근거가 10년에서 확인됐습니다.\n\n"
            "**옛 하락 신호(외국인 순매도 + 거래량 증가)는 폐기했습니다.** 10년·21년 모두 예측력이 없었고(AUC≈0.50), "
            "거래량 증가는 하락이 아니라 변동폭 확대 신호였습니다(상승 확률도 같이 높아짐). 표의 '참고' 행에 성적을 남겼습니다. "
            "큰 하락을 정확히 예고하는 신호가 아니라 '수급이 약해진 상태'를 알리는 경고입니다.\n\n"
            + _FLOW_SIGNAL_COMMON_LIMITS,
            key="decline",
        )
    if TICKER != DEFAULT_TICKER:
        st.caption("이 지표는 SK하이닉스에서만 검증되어 SK하이닉스에서만 표시됩니다 (다른 종목에는 일반화되지 않는 것으로 자체 검증됨).")
        return
    try:
        hist = fetch_long_history_live(TICKER, years=10)
        if len(hist) < 400:
            st.warning("데이터가 부족합니다.")
            return
        rep = _cached_early_report(hist)
        if not rep.get("ok"):
            st.warning("백테스트에 충분한 표본이 없습니다.")
            return
        if rep["n"] < 2000:
            st.caption(":orange[장기 이력 파일(KIS)이 아직 없어 최근 700거래일로 계산했습니다 — 10년 기준 결과와 다를 수 있습니다.]")

        cur, base, h, thr = rep["current"], rep["base"], rep["horizon"], rep["threshold"]
        rules = rep["rules"]
        main = rules[0] if up else rules[3]
        now_flag = main["now"]
        cur_up = main["up"]["sig"] if now_flag else main["up"]["rest"]
        cur_dn = main["dn"]["sig"] if now_flag else main["dn"]["rest"]
        inst_buying = cur["inst_slope"] > 0

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"기관 {signal_lab.SIGNAL_WINDOW}일 누적 순매수 기울기", f"{cur['inst_slope']:,.0f}주/일",
                  delta="순매수 우위" if inst_buying else "순매도 우위",
                  delta_color="normal" if inst_buying else "inverse")
        m2.metric("과거 분포 속 위치", f"{cur['bucket']}/5분위" if cur["bucket"] else "N/A",
                  help="오늘 이전의 기관 기울기 분포만으로 정한 5분위입니다(1=가장 매도 우위, 5=가장 매수 우위).")
        m3.metric(f"현재 상태의 {h}거래일 내 +{thr:.0%} 상승 확률", f"{cur_up:.1%}" if cur_up is not None else "N/A",
                  delta=f"전체 평균 {base['up']:.1%}", delta_color="off")
        m4.metric(f"현재 상태의 {h}거래일 내 -{thr:.0%} 하락 확률", f"{cur_dn:.1%}" if cur_dn is not None else "N/A",
                  delta=f"전체 평균 {base['dn']:.1%}", delta_color="off")

        if up:
            if now_flag:
                st.success("기관이 최근 20일 동안 순매수 우위입니다. 과거에 이 상태에서 상승 확률이 높았지만, "
                           "확정적 신호가 아니라 참고용입니다.")
            else:
                st.info("현재는 기관이 순매도 우위라 수급 강세 조건에 해당하지 않습니다. (참고용)")
        else:
            if now_flag:
                st.warning("기관이 최근 20일 동안 순매도 우위입니다. 과거에 이 상태에서 큰 하락 확률이 높았지만, "
                           "확정적 신호가 아니라 참고용입니다.")
            else:
                st.info("현재는 기관이 순매수 우위라 수급 약화 경고에 해당하지 않습니다. (참고용)")
        st.caption(
            f"표본 {rep['n']:,}거래일 ({rep['start']:%Y-%m-%d} ~ {rep['end']:%Y-%m-%d}). "
            "p값은 신호의 군집을 보존한 원형 이동 순열검정이며, 가설 방향(상승 신호는 상승↑·하락↓)의 단측 검정입니다."
        )

        table_rows = []
        for r in rules:
            if r["expect"] != mode:
                continue
            rc = r.get("recent") or {}
            table_rows.append({
                "조건": ("★ " if r is main else "") + r["name"],
                "구분": "권장" if r["kind"] != "참고" else "참고(옛 신호)",
                "신호일(사건)": f"{r['n_days']:,}일 ({r['n_events']})",
                f"+{thr:.0%} 상승": _rate_cell(r["up"]),
                f"-{thr:.0%} 하락": _rate_cell(r["dn"]),
                "변동성 대비 큰 하락": _rate_cell(r["dnz"]),
                "최근 5년 p": _pv_text(rc.get("p")) if rc else "-",
            })
        st.markdown("**조건별 검증 (신호일 vs 나머지 날)**")
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

        q = rep["quintiles"]
        st.markdown("**기관 기울기 5분위별 이후 성적** (각 날짜의 분위를 그날까지의 과거 분포로만 정함)")
        q_show = q.assign(
            분위=q["분위"].map(lambda v: f"{v}분위" + (" (최대 매도)" if v == 1 else " (최대 매수)" if v == 5 else "")),
            표본=q["표본"].map(lambda v: f"{v:,}일"),
            상승=q["상승"].map(lambda v: f"{v:.0%}" if pd.notna(v) else "N/A"),
            하락=q["하락"].map(lambda v: f"{v:.0%}" if pd.notna(v) else "N/A"),
            변동성대비하락=q["변동성대비하락"].map(lambda v: f"{v:.0%}" if pd.notna(v) else "N/A"),
            평균수익=q["평균수익"].map(lambda v: f"{v:+.1%}" if pd.notna(v) else "N/A"),
        ).rename(columns={"상승": f"+{thr:.0%} 상승", "하락": f"-{thr:.0%} 하락", "평균수익": f"{h}일 평균수익"})
        st.dataframe(q_show, hide_index=True, width="stretch")

        fig_q = go.Figure()
        fig_q.add_trace(go.Bar(x=q["분위"].map(lambda v: f"{v}분위"), y=q["상승"], name=f"+{thr:.0%} 상승", marker_color="#2ca02c"))
        fig_q.add_trace(go.Bar(x=q["분위"].map(lambda v: f"{v}분위"), y=q["하락"], name=f"-{thr:.0%} 하락", marker_color="#d62728"))
        fig_q.add_hline(y=base["up"], line_dash="dot", line_color="#2ca02c", opacity=0.6,
                        annotation_text="평균 상승 확률", annotation_position="top left")
        fig_q.add_hline(y=base["dn"], line_dash="dot", line_color="#d62728", opacity=0.6,
                        annotation_text="평균 하락 확률", annotation_position="bottom left")
        fig_q.update_layout(barmode="group")
        fig_q.update_yaxes(title_text=f"{h}거래일 내 확률", tickformat=".0%")
        _style_chart_mobile(fig_q, title="기관 기울기 분위별 상승·하락 확률")
        st.plotly_chart(fig_q, width="stretch", key=f"chart_flow_quintile_{mode}", config=PLOTLY_CONFIG)

        frame = rep["frame"]
        fig_f = make_subplots(specs=[[{"secondary_y": True}]])
        fig_f.add_trace(go.Scatter(x=frame["날짜"], y=frame["inst_slope"], name="기관 순매수 기울기", line=dict(color="#1f77b4")),
                        secondary_y=False)
        fig_f.add_trace(go.Scatter(x=frame["날짜"], y=frame["종가"], name="종가", line=dict(color="#d62728")),
                        secondary_y=True)
        fig_f.add_hline(y=0, line_dash="dash", line_color="gray", secondary_y=False)
        _style_chart_mobile(fig_f, title=f"기관 {signal_lab.SIGNAL_WINDOW}일 누적 순매수 기울기 vs 주가")
        fig_f.update_yaxes(title_text="기울기(주/일)", secondary_y=False)
        fig_f.update_yaxes(title_text="종가(원)", type="log", secondary_y=True)
        fig_f.update_xaxes(rangeslider_visible=True)
        st.plotly_chart(fig_f, width="stretch", key=f"chart_flow_slope_{mode}", config=PLOTLY_CONFIG)
        st.caption("차트 하단 슬라이더를 드래그하면 보고 싶은 기간만 확대해서 볼 수 있습니다. 종가 축은 로그 눈금입니다(10년간 주가가 크게 올라 선형으로는 과거가 눌립니다).")
    except Exception as e:
        st.error(f"수급 조기신호 조회에 실패했습니다: {e}")


# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯을 건드리면 이 탭만 다시 그린다.
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_decline():
    _render_flow_signal_tab("down")


@st.fragment
def _render_tab_rally():
    _render_flow_signal_tab("up")


# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
def _co_range_text(f: dict) -> str:
    if f["low"] is None:
        return "-"
    if f["high"] is None:
        return f">{f['low']:g}%"
    return f"{f['low']:g}%" if f["low"] == f["high"] else f"{f['low']:g}~{f['high']:g}%"


_SPOT_SHORT = contract_outlook.SPOT_SHORT


def _render_dram_change_bars(history: pd.DataFrame, items: list[str]) -> None:
    """현물가 탭: 품목별 7·30·90일 변화율을 한 번에 비교하는 막대."""
    rows = []
    for item in items:
        for days in (7, 30, 90):
            pct = _period_change_pct(history, item, days)
            if pct is not None:
                rows.append({"품목": _SPOT_SHORT.get(item, item), "기간": f"{days}일 전 대비", "변화율(%)": pct})
    if not rows:
        return
    st.divider()
    _bold_label_with_help(
        "품목별 기간 변화율",
        "이 대시보드가 쌓은 현물가 이력으로 계산한 7·30·90일 전 대비 변화율입니다. "
        "이력이 그 기간만큼 쌓이지 않은 품목은 해당 막대가 없습니다.",
        key="dram_change_bars",
    )
    fig = px.bar(pd.DataFrame(rows), x="품목", y="변화율(%)", color="기간", barmode="group",
                 category_orders={"기간": ["7일 전 대비", "30일 전 대비", "90일 전 대비"]})
    fig.update_traces(hovertemplate="%{x}<br>%{y:+.1f}%<extra>%{fullData.name}</extra>")
    _style_chart_mobile(fig, title="현물가 기간 변화율")
    st.plotly_chart(fig, width="stretch", key="chart_dram_change_bars", config=PLOTLY_CONFIG)


def _render_dram_compare_tab() -> None:
    """현물가 vs 고정가 탭. 분기별 현물가 변화율과 같은 분기 고정가 전망을 나란히 놓는다.
    계산은 전부 contract_outlook이 한다(AI가 아니다)."""
    _subheader_with_help(
        "현물가 변화 vs 고정가 전망 (분기)",
        "같은 분기에 **현물가가 실제로 얼마나 움직였는지**와 TrendForce의 **고정가 전망**을 나란히 봅니다. "
        "현물가는 고정가보다 먼저 움직이는 경향이 있어, 현물가가 꺾이는지는 고정가 전망이 바뀔 신호로 참고합니다.\n\n"
        "**읽는 법**: 분기 변화율은 '직전 분기말 값 대비 분기말(진행 중이면 오늘) 값'입니다. 진행 중인 분기는 전망이 분기 전체 기준이라 "
        "경과일만큼 덜 오른 게 정상입니다. '모멘텀'은 최근 4주 변화율을 그 직전 4주와 비교한 것으로, 1%p 이상 차이면 가속/둔화입니다.\n\n"
        "**한계**: 현물가는 대표 규격 하나이고 고정가 전망은 품목 믹스 전체의 평균이라 같은 물건이 아닙니다. "
        "칩·UDIMM은 범용 DRAM, RDIMM은 서버 DRAM 전망과 짝지었습니다. DDR5와 DDR4는 방향이 반대일 수 있어 평균 내지 않고 품목별로 봅니다. "
        "현물가 이력이 6월부터라 완결된 분기는 3분기 하나뿐이고, 선행성을 통계로 검증하기엔 이릅니다.",
        key="contract_spot_cmp",
    )
    store = contract_outlook.load()
    forecasts = contract_outlook.flat_forecasts(store)
    table = contract_outlook.latest_table(forecasts) if forecasts else {}
    today = dt.datetime.now(om.KST).date()
    if not forecasts:
        st.caption("고정가 전망이 아직 없어 현물가 쪽만 보여줍니다.")
    try:
        hist = pd.read_csv(DRAM_HISTORY_FILE, parse_dates=["날짜"]) if os.path.exists(DRAM_HISTORY_FILE) else pd.DataFrame()
    except Exception:
        hist = pd.DataFrame()
    if hist.empty:
        st.caption("현물가 이력이 아직 없어 비교할 수 없습니다.")
        return
    cmp = contract_outlook.compare_spot(hist, table, today)
    if not cmp["rows"]:
        st.caption("비교할 현물가 품목이 이력에 없습니다.")
        return
    if cmp["latest_spot_date"] and (today - cmp["latest_spot_date"]).days > 4:
        st.caption(f":red[현물가 이력의 마지막 기록이 {cmp['latest_spot_date']}로 {(today - cmp['latest_spot_date']).days}일 묵었습니다.]")

    periods = [p for p in cmp["periods"] if any(r["quarters"][p]["spot_pct"] is not None for r in cmp["rows"])]
    label_of = {i["item"]: i["label"] for v in cmp["verdicts"] for i in v["items"]}
    rows = []
    for r in cmp["rows"]:
        row = {"현물가 품목": _SPOT_SHORT.get(r["item"], r["item"]), "짝지은 전망": r["category"]}
        for p in periods:
            q = r["quarters"][p]
            spot = "-" if q["spot_pct"] is None else f"{q['spot_pct']:+.1f}%" + (f" ({q['elapsed_days']}일째)" if q["partial"] else "")
            row[f"{p} 현물가"] = spot
            row[f"{p} 고정가 전망"] = "-" if q["contract"] is None else _co_range_text(q["contract"])
        row["최근 4주"] = "-" if r["recent4"] is None else f"{r['recent4']:+.1f}%"
        row["직전 4주"] = "-" if r["prior4"] is None else f"{r['prior4']:+.1f}%"
        row["모멘텀"] = label_of.get(r["item"], "-")
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    for v in cmp["verdicts"]:
        labels = " · ".join(f"{_SPOT_SHORT.get(i['item'], i['item'])} {i['label']}" for i in v["items"])
        pace = v["pace"]
        if pace:
            st.markdown(_md_safe(
                f"- **{v['category']}**: 고정가 전망은 **{pace['label']}**({pace['from']} {pace['from_mid']:g}% → {pace['to']} {pace['to_mid']:g}%). "
                f"현물가 모멘텀은 {labels} → **{v['n_items']}개 중 {v['match']}개**가 같은 방향입니다."))
        else:
            st.markdown(_md_safe(f"- **{v['category']}**: 연속한 두 분기 전망이 없어 고정가 쪽 속도는 비교할 수 없습니다. 현물가 모멘텀은 {labels}입니다."))

    # ── 그래프 1: 완결 분기의 현물가 변화율 vs 같은 분기 고정가 전망 범위 ──
    done = [p for p in cmp["periods"]
            if any(r["quarters"][p]["spot_pct"] is not None and not r["quarters"][p]["partial"] for r in cmp["rows"])]
    if done:
        p = done[-1]
        names, spots, mids, plus, minus, mid_x = [], [], [], [], [], []
        for r in cmp["rows"]:
            q = r["quarters"][p]
            if q["spot_pct"] is None:
                continue
            name = _SPOT_SHORT.get(r["item"], r["item"])
            names.append(name)
            spots.append(q["spot_pct"])
            c = q["contract"]
            if c is not None:
                m = contract_outlook.mid_of(c)
                mid_x.append(name)
                mids.append(m)
                plus.append(c["high"] - m)
                minus.append(m - c["low"])
        fig_q = go.Figure()
        fig_q.add_trace(go.Bar(x=names, y=spots, name=f"{p} 현물가 변화율", marker_color="#4c78a8",
                               hovertemplate="%{x}<br>현물가 %{y:+.1f}%<extra></extra>"))
        if mids:
            fig_q.add_trace(go.Scatter(x=mid_x, y=mids, mode="markers", name=f"{p} 고정가 전망(중간값·범위)",
                                       marker=dict(symbol="diamond", size=11, color="#d62728"),
                                       error_y=dict(type="data", array=plus, arrayminus=minus, color="#d62728"),
                                       hovertemplate="%{x}<br>전망 중간 %{y:.1f}%<extra></extra>"))
        fig_q.update_layout(yaxis_title="QoQ 변화율(%)")
        _style_chart_mobile(fig_q, title=f"{p} 현물가 변화율 vs 고정가 전망 범위")
        st.plotly_chart(fig_q, width="stretch", key="chart_cmp_quarter", config=PLOTLY_CONFIG)

    # ── 그래프 2: 모멘텀(최근 4주 vs 직전 4주) ──
    mom = [r for r in cmp["rows"] if r["recent4"] is not None and r["prior4"] is not None]
    if mom:
        names = [_SPOT_SHORT.get(r["item"], r["item"]) for r in mom]
        fig_m = go.Figure()
        fig_m.add_trace(go.Bar(x=names, y=[r["prior4"] for r in mom], name="직전 4주", marker_color="#9ecae1",
                               hovertemplate="%{x}<br>직전 4주 %{y:+.1f}%<extra></extra>"))
        fig_m.add_trace(go.Bar(x=names, y=[r["recent4"] for r in mom], name="최근 4주", marker_color="#08519c",
                               hovertemplate="%{x}<br>최근 4주 %{y:+.1f}%<extra></extra>"))
        fig_m.update_layout(barmode="group", yaxis_title="4주 변화율(%)")
        _style_chart_mobile(fig_m, title="현물가 모멘텀 (최근 4주 vs 직전 4주)")
        st.plotly_chart(fig_m, width="stretch", key="chart_cmp_momentum", config=PLOTLY_CONFIG)

    # ── 그래프 3: 분기 시작 대비 현물가 추이 ──
    base_day = contract_outlook._quarter_end(cmp["periods"][0])
    series = contract_outlook.rebased_spot(hist, base_day)
    if series:
        fig = go.Figure()
        for item, (xs, ys) in series.items():
            fig.add_trace(go.Scatter(x=xs, y=ys, name=_SPOT_SHORT.get(item, item), mode="lines"))
        prev_end = contract_outlook._quarter_end(contract_outlook._prev_quarter(cmp["periods"][-1]))
        if prev_end > base_day:
            fig.add_shape(type="line", x0=prev_end.isoformat(), x1=prev_end.isoformat(), y0=0, y1=1, yref="paper",
                          line=dict(color="gray", dash="dash", width=1))
            fig.add_annotation(x=prev_end.isoformat(), y=1, yref="paper", text="분기 경계", showarrow=False,
                               yanchor="bottom", font=dict(color="gray", size=11))
        fig.update_layout(yaxis_title=f"{base_day} = 100")
        _style_chart_mobile(fig, title=f"현물가 추이 ({base_day} = 100)")
        st.plotly_chart(fig, width="stretch", key="chart_contract_spot_cmp", config=PLOTLY_CONFIG)


def _render_dram_contract_tab() -> None:
    """TrendForce 보도자료의 메모리 고정가(계약가) 전망. 파일만 읽는다(수집기가 채운다)."""
    _subheader_with_help(
        "메모리 고정가 전망 (TrendForce)",
        "**고정가(계약가)의 실측치는 공개되지 않습니다.** DRAMeXchange의 계약가 상세·이력은 회원 전용이고, "
        "서버·모바일 DRAM 계약가는 가격 자체를 숨깁니다. 대신 TrendForce가 분기마다 보도자료로 "
        "\"범용 DRAM 계약가 4Q26 +10~15% QoQ\"처럼 **범위로 전망**을 냅니다. 그 전망을 발표 순서대로 모았습니다.\n\n"
        "**정확도**: AI가 보도자료에서 전망을 뽑을 때 원문 문장을 같이 내게 하고, 그 문장이 본문에 글자 그대로 있는지, "
        "하한·상한 숫자가 그 문장에 있는지, 분기 표기가 본문에 있는지 코드가 확인해 틀리면 버립니다. "
        "방향(상승/하락)과 아래의 모든 계산(상향·하향, 둔화·가속, 누적 지수)은 AI가 아니라 코드가 합니다.\n\n"
        "**한계**: 실측이 아니라 **전망**입니다. 같은 분기 전망도 발표마다 바뀝니다(그래서 ▲▼로 수정 방향을 보여줍니다). "
        "서버 DRAM·HBM의 달러 절대 수준은 유료 리서치에만 있어 알 수 없고, 누적 지수는 '전망 중간값을 이어 곱한 값'이라 "
        "실제 계약가 지수와 다를 수 있습니다. QoQ는 직전 분기 대비입니다.",
        key="contract_outlook",
    )
    store = contract_outlook.load()
    docs = store.get("docs", {})
    if not docs:
        st.info("수집기가 TrendForce 보도자료를 모으는 중입니다. 처음에는 수십 분 걸릴 수 있습니다.")
        return
    forecasts = contract_outlook.flat_forecasts(store)
    n_extracted = sum(1 for d in docs.values() if d["status"] == "extracted")
    n_pending = sum(1 for d in docs.values() if d["status"] == "pending")
    checked = store.get("checked_at")
    st.caption(f"마지막 확인 {checked or '-'} · 계약가 전망이 든 보도자료 {n_extracted}건 · 검증된 전망 {len(forecasts)}건"
               + (f" · 읽는 중 {n_pending}건" if n_pending else ""))
    if checked:
        age_h = (dt.datetime.now(om.KST).replace(tzinfo=None) - dt.datetime.strptime(checked, "%Y-%m-%d %H:%M")).total_seconds() / 3600
        if age_h > 12:
            st.warning(f"수집기가 {age_h:.0f}시간째 이 패널을 갱신하지 못했습니다. 아래 내용은 그 이전 기준입니다.")
    if not store.get("source_status", {}).get("ok", True):
        st.caption(f":red[TrendForce 목록을 못 가져오고 있습니다: {store['source_status'].get('error')}]")
    if not forecasts:
        st.caption("아직 검증을 통과한 전망이 없습니다.")
        return

    table = contract_outlook.latest_table(forecasts)
    today = dt.datetime.now(om.KST).date()
    cur_q = f"{today.year}Q{(today.month - 1) // 3 + 1}"
    first_q = cur_q
    for _ in range(3):                       # 현재 분기를 포함해 최근 4분기부터 보여준다(둔화·가속 흐름이 보이도록)
        first_q = contract_outlook._prev_quarter(first_q)
    lo_key = contract_outlook._period_key(first_q)
    all_periods = sorted({p for row in table.values() for p in row if p[4] == "Q"}, key=contract_outlook._period_key)
    periods = [p for p in all_periods if contract_outlook._period_key(p) >= lo_key]
    cats = [c for c in contract_outlook.CATEGORIES if c in table]

    # ── 분기별 최신 전망표 ──
    _bold_label_with_help(
        "분기별 최신 전망 (QoQ)",
        "품목별로 가장 최근에 발표된 전망입니다. ▲▼는 바로 앞선 발표 대비 전망 **중간값**이 몇 %p 올랐는지(상향)·내렸는지(하향)이고, "
        "'증가 속도'는 연속한 두 분기 전망을 비교한 것입니다(1%p 이상 차이면 가속/둔화). "
        "고정가가 계속 오르더라도 증가폭이 줄면 '둔화'로 표시됩니다.",
        key="contract_table",
    )
    rows = []
    for cat in cats:
        if not any(table[cat].get(p) for p in periods):
            continue                         # 표시 기간에 전망이 없는 품목은 줄을 만들지 않는다(원문 이력에는 남아 있다)
        row = {"품목": cat}
        for p in periods:
            cell = table[cat].get(p)
            if not cell:
                row[p] = ""
                continue
            txt = _co_range_text(cell["cur"])
            rev = cell["revision"]
            if rev is not None and abs(rev) >= 0.5:
                txt += f"  {'▲' if rev > 0 else '▼'}{abs(rev):g}%p"
            row[p] = txt
        pace = contract_outlook.pace_change(table[cat])
        row["증가 속도"] = (f"{pace['label']} ({pace['from']} {pace['from_mid']:g}% → {pace['to']} {pace['to_mid']:g}%)"
                         if pace else "")
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ── 분기별 막대(범위) ──
    default_cats = [c for c in ("범용 DRAM", "서버 DRAM", "NAND") if c in cats] or cats[:3]
    pick = st.multiselect("차트에 보일 품목", cats, default=default_cats, key="contract_pick")
    if pick and periods:
        fig_bar = go.Figure()
        for cat in pick:
            xs, mids, plus, minus = [], [], [], []
            for p in periods:
                cell = table[cat].get(p)
                if not cell or cell["cur"]["high"] is None:
                    continue
                f = cell["cur"]
                m = contract_outlook.mid_of(f)
                xs.append(p)
                mids.append(m)
                plus.append(f["high"] - m)
                minus.append(m - f["low"])
            if xs:
                fig_bar.add_trace(go.Bar(x=xs, y=mids, name=cat, error_y=dict(type="data", array=plus, arrayminus=minus),
                                         hovertemplate="%{x}  중간 %{y:.1f}%<extra>" + cat + "</extra>"))
        fig_bar.update_layout(barmode="group", yaxis_title="전망 변동률(QoQ, %)")
        _style_chart_mobile(fig_bar, title="TrendForce 계약가 전망 (QoQ, 막대=중간값, 선=범위)")
        st.plotly_chart(fig_bar, width="stretch", key="chart_contract_bar", config=PLOTLY_CONFIG)

    # ── 누적 추정 지수 ──
    indexes = {c: contract_outlook.build_index(table[c]) for c in cats}
    indexes = {c: v for c, v in indexes.items() if v}
    if indexes:
        _bold_label_with_help(
            "누적 추정 지수 (시작 직전 분기말 = 100)",
            "연속한 분기 전망의 **중간값을 이어 곱한** 값입니다. 예를 들어 3Q +15.5%, 4Q +12.5%이면 100 → 115.5 → 129.9입니다. "
            "점선은 모든 분기가 전망 하한(상한)대로 실현되는 극단이라 실제 범위보다 넓게 나옵니다.\n\n"
            "**실제 계약가 지수가 아닙니다.** TrendForce가 이미 지난 분기에는 실제 결과에 맞춰 전망을 고쳐 내므로 과거 구간은 "
            "실측에 가깝지만, 앞으로의 구간은 예측입니다. 품목마다 시작 시점이 달라 서로 비교하면 안 됩니다.",
            key="contract_index",
        )
        fig_idx = go.Figure()
        colors = ["#4c78a8", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
        for i, (cat, idx) in enumerate(indexes.items()):
            color = colors[i % len(colors)]
            xs = [pt["period"] for pt in idx["points"]]
            fig_idx.add_trace(go.Scatter(x=xs, y=[pt["mid"] for pt in idx["points"]], name=f"{cat}(시작 {idx['base']}=100)",
                                         mode="lines+markers", line=dict(color=color), legendgroup=cat))
            for key, dash in (("high", "dot"), ("low", "dot")):
                fig_idx.add_trace(go.Scatter(x=xs, y=[pt[key] for pt in idx["points"]], mode="lines", showlegend=False,
                                             line=dict(color=color, dash=dash, width=1), legendgroup=cat, hoverinfo="skip"))
        fig_idx.update_layout(yaxis_title="지수")
        _style_chart_mobile(fig_idx, title="누적 추정 지수 (전망 중간값 이어 곱하기)")
        st.plotly_chart(fig_idx, width="stretch", key="chart_contract_index", config=PLOTLY_CONFIG)

    # ── 발표 이력 (원문 인용 포함) ──
    with st.expander("전망 발표 이력과 원문 인용"):
        cat_filter = st.selectbox("품목", ["전체"] + cats, key="contract_hist_cat")
        hist_rows = [
            {"발표일": f["date"], "품목": f["category"], "분기": f["period"], "기준": f["basis"],
             "전망": _co_range_text(f), "원문 인용": f["quote"], "보도자료": f["url"]}
            for f in reversed(forecasts) if f["low"] is not None and (cat_filter == "전체" or f["category"] == cat_filter)]
        if hist_rows:
            st.dataframe(pd.DataFrame(hist_rows), hide_index=True, width="stretch",
                         column_config={"보도자료": st.column_config.LinkColumn(display_text="열기")})
        qualitative = [f for f in reversed(forecasts) if f["low"] is None]
        if qualitative:
            st.caption("숫자 없이 서술만 있는 전망 (방향 판단 없이 원문만 보여줍니다)")
            for f in qualitative[:8]:
                st.markdown(_md_safe(f"- **{f['date']}** {f['category']} {f['period']}  :gray[“{f['quote']}”]"))


@st.fragment
def _render_tab_dram():
    """DRAM 시세 탭. 안쪽 탭 셋: 현물가 / 고정가 전망 / 둘의 비교. 한 부분이 깨져도 나머지는 산다."""
    global dram_summary

    dram_summary = "해당 없음 (메모리 반도체 관련주가 아니라 DRAM 시세를 표시하지 않음)"
    if TICKER not in MEMORY_SEMICONDUCTOR_TICKERS:
        st.caption("이 지표는 메모리 반도체 관련주(SK하이닉스, 삼성전자)에서만 제공됩니다.")
        return

    tab_spot, tab_contract, tab_cmp = st.tabs(["DRAM 현물가", "DRAM 고정가", "현물가 vs 고정가"])
    with tab_spot:
        _render_dram_spot_tab()
    with tab_contract:
        try:
            _render_dram_contract_tab()
        except Exception as exc:
            print(f"[dram] 고정가 탭 실패: {type(exc).__name__}: {exc}", flush=True)
            st.caption(f":red[고정가 탭을 표시하지 못했습니다 ({type(exc).__name__}).]")
    with tab_cmp:
        try:
            _render_dram_compare_tab()
        except Exception as exc:
            print(f"[dram] 비교 탭 실패: {type(exc).__name__}: {exc}", flush=True)
            st.caption(f":red[비교 탭을 표시하지 못했습니다 ({type(exc).__name__}).]")


def _render_dram_spot_tab():
    """DRAM 현물가 안쪽 탭. (예전 DRAM 탭의 본문 — 칩·모듈 현물가 표와 추이.)"""
    global dram_summary

    _subheader_with_help(
        "DRAM 현물가 (모듈 + 칩)",
        "DRAMeXchange에 공시되는 DRAM 현물가입니다. 칩(반도체 단품)과 모듈(칩을 붙인 완제품) 가격을 각각 보여줍니다. "
        "현물가는 기업 간 장기 계약가(고정가)보다 먼저 움직이는 편이라, 메모리 업황의 선행 지표로 참고합니다.\n\n"
        "'변동률(%)'은 사이트의 직전 갱신 대비, 'N일 전 대비'는 이 대시보드가 쌓은 이력과 비교한 값입니다. "
        "사이트의 Last Update가 바뀔 때만 새 기록이 쌓입니다.",
        key="dram",
    )
    if TICKER not in MEMORY_SEMICONDUCTOR_TICKERS:
        st.caption("이 지표는 메모리 반도체 관련주(SK하이닉스, 삼성전자)에서만 제공됩니다.")
    else:
        try:
            module_df, module_last_update = fetch_dram_module_prices()
            chip_df, chip_last_update = fetch_dram_chip_prices()
            combined_df = pd.concat([module_df, chip_df], ignore_index=True)

            if combined_df.empty:
                st.warning("DRAM 현물가 데이터를 가져오지 못했습니다.")
            else:
                dram_summary = "\n".join(
                    f"- {row['품목']}: ${row['평균가(USD)']:,.3f} ({_signed_pct(row)})" for _, row in combined_df.iterrows()
                )
                # 기준일을 안 붙이면 AI가 며칠 전 시세를 '오늘 올랐다'로 옮겨 적는다.
                _asof = " · ".join(x for x in (
                    f"모듈 {module_last_update}" if module_last_update else "",
                    f"칩 {chip_last_update}" if chip_last_update else "") if x)
                if _asof:
                    dram_summary += (f"\n- (TrendForce 기준일: {_asof}. 매일 갱신되지는 않으므로"
                                     " 이 날짜를 확인하고 인용해라)")
                history = save_dram_snapshot(module_df, module_last_update, chip_df, chip_last_update)

                chip_hist = history[history["품목"].isin(chip_df["품목"])]
                module_hist = history[history["품목"].isin(module_df["품목"])]

                def _max_compare_days(item_hist: pd.DataFrame) -> int:
                    if item_hist.empty:
                        return 1
                    return max((item_hist["날짜"].max() - item_hist["날짜"].min()).days, 1)

                chip_max_days = _max_compare_days(chip_hist)
                module_max_days = _max_compare_days(module_hist)

                _bold_label_with_help(
                    "칩 현물가 (DDR5 16Gb, DDR4 16Gb)",
                    "칩(반도체 단품) 자체의 현물가입니다. 모듈보다 유통 단계가 적어 메모리 시황 변화가 먼저 반영되는 편입니다.",
                    key="dram_chip_label",
                )
                st.caption(
                    (f"사이트 기준 업데이트: {chip_last_update} (GMT+8)"
                     + _stale_note(chip_last_update)) if chip_last_update
                    else "사이트의 업데이트 시각을 확인하지 못해 조회 시각으로 기록했습니다."
                )
                if chip_max_days >= 2:
                    compare_days_chip = st.slider(
                        "변동률 비교 기간 (일 전)", min_value=1, max_value=chip_max_days,
                        value=min(30, chip_max_days), step=1, key="dram_chip_compare_days",
                    )
                else:
                    compare_days_chip = 1
                    st.caption("이력이 더 쌓이면 비교 기간을 선택할 수 있습니다.")
                chip_display = chip_df.drop(columns=["방향"]).copy()
                chip_display["평균가(USD)"] = chip_display["평균가(USD)"].map(lambda v: f"${v:,.3f}")
                chip_display["변동률(%)"] = chip_df.apply(_signed_pct, axis=1)
                chip_display[f"{compare_days_chip}일 전 대비"] = [
                    "N/A" if (p := _period_change_pct(history, item, compare_days_chip)) is None else f"{p:+.2f}%"
                    for item in chip_df["품목"]
                ]
                _render_dram_price_table(chip_display, ["변동률(%)", f"{compare_days_chip}일 전 대비"])
                if chip_hist["날짜"].nunique() >= 2:
                    st.markdown("**칩 현물가 추이 (누적 기록)**")
                    _render_dram_trend_chart(history, list(chip_df["품목"]), "dram_chip_toggle", "chart_dram_chip",
                                              default_days=compare_days_chip)
                else:
                    st.caption("아직 사이트 업데이트가 한 번만 기록돼 있어서, 다음 업데이트부터 추이 그래프가 표시됩니다.")

                st.divider()

                _bold_label_with_help(
                    "모듈 현물가 (DDR5 UDIMM/RDIMM)",
                    "칩을 기판에 조립해 PC/서버에 바로 장착할 수 있게 만든 완제품(RAM 카드) 현물가입니다. "
                    "칩 가격에 조립·유통 마진이 더해집니다.",
                    key="dram_module_label",
                )
                st.caption(
                    (f"사이트 기준 업데이트: {module_last_update} (GMT+8)"
                     + _stale_note(module_last_update)) if module_last_update
                    else "사이트의 업데이트 시각을 확인하지 못해 조회 시각으로 기록했습니다."
                )
                if module_max_days >= 2:
                    compare_days_module = st.slider(
                        "변동률 비교 기간 (일 전)", min_value=1, max_value=module_max_days,
                        value=min(7, module_max_days), step=1, key="dram_module_compare_days",
                    )
                else:
                    compare_days_module = 1
                    st.caption("이력이 더 쌓이면 비교 기간을 선택할 수 있습니다.")
                module_display = module_df.drop(columns=["방향"]).copy()
                module_display["평균가(USD)"] = module_display["평균가(USD)"].map(lambda v: f"${v:,.2f}")
                module_display["변동률(%)"] = module_df.apply(_signed_pct, axis=1)
                module_display[f"{compare_days_module}일 전 대비"] = [
                    "N/A" if (p := _period_change_pct(history, item, compare_days_module)) is None else f"{p:+.2f}%"
                    for item in module_df["품목"]
                ]
                _render_dram_price_table(module_display, ["변동률(%)", f"{compare_days_module}일 전 대비"])
                if module_hist["날짜"].nunique() >= 2:
                    st.markdown("**모듈 현물가 추이 (누적 기록)**")
                    _render_dram_trend_chart(history, list(module_df["품목"]), "dram_module_toggle", "chart_dram_module",
                                              default_days=compare_days_module)
                else:
                    st.caption("아직 사이트 업데이트가 한 번만 기록돼 있어서, 다음 업데이트부터 추이 그래프가 표시됩니다.")

                _render_dram_change_bars(history, list(combined_df["품목"]))
        except Exception as e:
            st.error(f"DRAM 현물가 조회에 실패했습니다: {e}")


def _md_safe(text: str) -> str:
    """Streamlit은 $...$를 수식으로 읽는다. '$1 billion' 같은 금액이 깨지지 않게 막는다."""
    return str(text).replace("$", "\\$")


def _hbm_direction_tag(direction: str) -> str:
    return {"호재": ":green[호재]", "악재": ":red[악재]"}.get(direction, ":gray[중립]")


def _hbm_fact_card(f: dict, fid: str | None = None) -> None:
    """검증된 사실 한 건. 원문 인용을 접지 않고 그대로 보여준다 — 근거가 보여야 믿을 수 있다."""
    with st.container(border=True):
        head = (f"**{fid}** · " if fid else "") + (
            f"**{f['date']}** · {hbm.TIER_LABEL[f['tier']]}({hbm.SOURCE_LABEL[f['source']]}) · "
            f"{f['subject']} · {f['topic']} · {_hbm_direction_tag(f['direction'])}")
        st.markdown(_md_safe(head))
        st.markdown(_md_safe(f["claim"]))
        st.caption(_md_safe(f"원문: “{f['quote']}” — [{f['title']}]({f['url']})"))


@st.fragment
def _render_tab_hbm():
    _subheader_with_help(
        "HBM 펀더멘털",
        "HBM은 현물가가 없습니다(고객사와 연·분기 단위로 협상하는 계약가). 그래서 매일 움직이는 숫자 대신 "
        "**날짜와 출처가 붙은 사실**을 모읍니다.\n\n"
        "**출처 등급**: 회사 자료(마이크론 실적·Prepared Remarks, SK하이닉스 뉴스룸) / TrendForce 리서치 보도자료 / "
        "언론 보도를 인용한 기사(소문일 수 있음).\n\n"
        "**정확도를 지키는 방법**: AI가 본문에서 사실을 뽑을 때 원문 문장을 같이 내게 하고, 그 문장이 "
        "본문에 **글자 그대로 있는지**, 요약에 쓴 숫자가 그 문장에 있는지 코드가 확인합니다. 하나라도 틀리면 "
        "버립니다. 마이크론 사업부 숫자는 AI를 거치지 않고 SEC 공시 표에서 코드가 직접 읽습니다.\n\n"
        "**한계**: 호재/악재 표시는 AI의 판단이라 틀릴 수 있습니다(HBM 시장의 가격·수요·공급 환경 기준). "
        "SK하이닉스의 HBM 점유율·가격 같은 수치는 공개되지 않아 직접 보여드리지 못하고, 마이크론이 가장 가까운 "
        "비교 대상입니다.",
        key="hbm",
    )
    store = hbm.load()
    docs = store.get("docs", {})
    if not docs:
        st.info("수집기가 HBM 자료를 모으는 중입니다. 처음에는 수십 분 걸릴 수 있습니다.")
        return

    counts: dict[str, int] = {}
    for d in docs.values():
        counts[d["status"]] = counts.get(d["status"], 0) + 1
    checked = store.get("checked_at")
    line = f"마지막 확인 {checked or '-'} · 읽은 문서 {counts.get('extracted', 0)}건"
    if counts.get("pending"):
        line += f" · 읽는 중 {counts['pending']}건"
    st.caption(line)
    if checked:
        now_naive = dt.datetime.now(om.KST).replace(tzinfo=None)
        age_h = (now_naive - dt.datetime.strptime(checked, "%Y-%m-%d %H:%M")).total_seconds() / 3600
        if age_h > 12:
            st.warning(f"수집기가 {age_h:.0f}시간째 이 탭을 갱신하지 못했습니다. 아래 내용은 그 이전 기준입니다.")
    failed = [k for k, v in (store.get("source_status") or {}).items() if not v.get("ok")]
    if failed:
        st.caption(f":red[일부 출처를 못 가져오고 있습니다: {', '.join(failed)}]  (아래 '수집 현황' 참고)")

    # ── 종합 ──
    synth = store.get("synthesis")
    _bold_label_with_help(
        "펀더멘털 종합",
        "검증을 통과한 사실만 근거로 AI가 정리한 글입니다. 문장 끝의 [F3]은 근거 사실 번호이고, [M2]는 코드가 "
        "SEC 표에서 뽑은 마이크론 숫자입니다. 번호가 목록에 없으면 코드가 지웁니다.\n\n"
        "'해석:'으로 시작하는 문장만 AI의 추론입니다. 나머지는 근거 사실을 옮긴 것입니다.",
        key="hbm_synth",
    )
    if synth:
        removed = synth.get("invalid_citations_removed", 0)
        st.caption(f"종합 기준 {synth['generated_at']} · 근거 사실 {len(synth['facts'])}건 · 모델 {synth['model']} · "
                   f"문장 중 근거 번호가 붙은 비율 {synth['cited_line_ratio']:.0%}"
                   + (f" · 존재하지 않는 번호 {removed}개 제거" if removed else ""))
        st.markdown(_md_safe(synth["text"]))
        with st.expander(f"근거 사실 목록 (F1~F{len(synth['facts'])})"):
            for m_i, ml in enumerate(synth.get("micron_lines", []), 1):
                st.markdown(_md_safe(f"**M{m_i}** · {ml}"))
            for f in synth["facts"]:
                _hbm_fact_card(f, f["fid"])
    else:
        st.caption("아직 종합을 만들 만큼 사실이 모이지 않았습니다.")

    # ── 마이크론 ──
    quarters = store.get("micron_quarters", [])
    if quarters:
        st.divider()
        _bold_label_with_help(
            "마이크론 클라우드 메모리 사업부 (HBM 포함)",
            "마이크론은 HBM만 따로 매출을 공개하지 않고, HBM이 속한 클라우드 메모리 사업부(CMBU)의 매출·마진을 "
            "분기마다 공개합니다. SEC에 제출한 실적 보도자료의 표를 코드가 직접 읽었고, 네 사업부 매출의 합이 전체 "
            "매출과 맞는 것만 씁니다.\n\n"
            "SK하이닉스 실적(10월 말 예정) 전에 HBM 업황의 방향을 가늠하는 가장 가까운 공개 지표입니다. "
            "다만 CMBU에는 HBM 외에 고용량 서버 모듈도 들어 있어 HBM 매출 그 자체는 아닙니다.",
            key="hbm_micron",
        )
        rows = []
        for i, q in enumerate(quarters):
            prev = quarters[i - 1] if i else None
            rows.append({
                "분기": q["quarter"], "전체 매출($B)": q["revenue"] / 1000, "CMBU 매출($B)": q["CMBU_rev"] / 1000,
                "CMBU 전분기 대비": (q["CMBU_rev"] / prev["CMBU_rev"] - 1) if prev else None,
                "CMBU 비중": q["CMBU_rev"] / q["revenue"], "CMBU 매출총이익률": q["CMBU_gm"] / 100,
                "CMBU 영업이익률": q["CMBU_om"] / 100,
            })
        mdf = pd.DataFrame(rows)
        fig_mu = make_subplots(specs=[[{"secondary_y": True}]])
        fig_mu.add_trace(go.Bar(x=mdf["분기"], y=mdf["CMBU 매출($B)"], name="CMBU 매출($B)", marker_color="#4c78a8"),
                         secondary_y=False)
        fig_mu.add_trace(go.Scatter(x=mdf["분기"], y=mdf["CMBU 매출총이익률"] * 100, name="매출총이익률(%)",
                                    mode="lines+markers", line=dict(color="#d62728")), secondary_y=True)
        fig_mu.update_yaxes(title_text="매출($B)", secondary_y=False)
        fig_mu.update_yaxes(title_text="총이익률(%)", range=[0, 100], secondary_y=True)
        _style_chart_mobile(fig_mu, title="마이크론 CMBU 분기 매출과 총이익률")
        st.plotly_chart(fig_mu, width="stretch", key="chart_hbm_micron", config=PLOTLY_CONFIG)
        st.dataframe(
            mdf.iloc[::-1], hide_index=True, width="stretch",
            column_config={
                "전체 매출($B)": st.column_config.NumberColumn(format="%.2f"),
                "CMBU 매출($B)": st.column_config.NumberColumn(format="%.2f"),
                "CMBU 전분기 대비": st.column_config.NumberColumn(format="percent"),
                "CMBU 비중": st.column_config.NumberColumn(format="percent"),
                "CMBU 매출총이익률": st.column_config.NumberColumn(format="percent"),
                "CMBU 영업이익률": st.column_config.NumberColumn(format="percent"),
            })

    # ── 사실 타임라인 ──
    st.divider()
    _bold_label_with_help(
        "검증된 사실 타임라인",
        "원문 인용이 확인된 사실만 최신순으로 보여줍니다. 필터로 주제·기간·출처 등급을 좁힐 수 있습니다.",
        key="hbm_timeline",
    )
    facts = hbm.collect_fact_list(store, balanced=False)
    col_a, col_b, col_c = st.columns([0.45, 0.3, 0.25])
    topic_pick = col_a.multiselect("주제", hbm.TOPICS, default=[], key="hbm_topic", placeholder="전체")
    span = col_b.selectbox("기간", ["최근 30일", "최근 90일", "전체"], index=1, key="hbm_span")
    with_c = col_c.checkbox("언론 보도 인용 포함", value=True, key="hbm_with_c")
    today = dt.datetime.now(om.KST).date()
    limit_days = {"최근 30일": 30, "최근 90일": 90}.get(span)
    shown = [f for f in facts
             if (not topic_pick or f["topic"] in topic_pick)
             and (with_c or f["tier"] != "C")
             and (limit_days is None or (today - dt.date.fromisoformat(f["date"])).days <= limit_days)]
    st.caption(f"{len(shown)}건")
    page = st.session_state.get("hbm_page", 12)
    for f in shown[:page]:
        _hbm_fact_card(f)
    if len(shown) > page and st.button("더 보기", key="hbm_more"):
        st.session_state["hbm_page"] = page + 12
        st.rerun(scope="fragment")

    # ── 헤드라인 / 수집 현황 ──
    headlines = store.get("headlines", [])
    if headlines:
        with st.expander(f"한국 뉴스 헤드라인 {len(headlines)}건 (참고용 — 본문 검증 없음)"):
            for h in headlines[:25]:
                st.markdown(_md_safe(f"- {h['title']}  :gray[{h.get('when') or h['first_seen']}]"))
    with st.expander("수집 현황"):
        by_src: dict[str, dict[str, int]] = {}
        for d in docs.values():
            by_src.setdefault(d["source"], {})
            by_src[d["source"]][d["status"]] = by_src[d["source"]].get(d["status"], 0) + 1
        source_state = store.get("source_status") or {}
        status_rows = []
        for key, label in hbm.SOURCE_LABEL.items():
            c = by_src.get(key, {})
            info = source_state.get("micron" if key == "micron_remarks" else key, {})
            status_rows.append({"출처": label, "등급": hbm.TIER_LABEL[hbm.SOURCE_TIER[key]],
                                "읽음": c.get("extracted", 0), "HBM 무관": c.get("skipped", 0), "대기": c.get("pending", 0),
                                "최근 확인": info.get("at", "-"), "상태": "정상" if info.get("ok", True) else "실패"})
        st.dataframe(pd.DataFrame(status_rows), hide_index=True, width="stretch")
        for k, v in source_state.items():
            if not v.get("ok"):
                st.caption(f":red[{k}: {v.get('error')}]")


# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_capex():
    _subheader_with_help(
        "빅테크 분기별 Capex",
        "마이크로소프트·구글·아마존·메타의 분기별 Capex(SEC 공시 기준)입니다. AI/데이터센터 투자가 HBM·DRAM 수요의 "
        "핵심 동력이라 참고용으로 제공하며, 실적 발표 지연으로 최신 분기 수치가 며칠–몇 주 늦어질 수 있습니다.",
        key="capex",
    )
    try:
        capex_df_all = fetch_bigtech_capex()
        if capex_df_all.empty:
            st.warning("Capex 데이터를 가져오지 못했습니다.")
        else:
            capex_df_all = capex_df_all.copy()
            capex_df_all["capex_B"] = capex_df_all["capex_USD"] / 1e9

            company_list = list(BIGTECH_CIKS.keys())
            selected_companies = [c for c in company_list if st.session_state.get(f"capex_company_{c}", True)]

            if not selected_companies:
                st.info("표시할 기업을 하나 이상 선택해주세요.")
            else:
                capex_df = capex_df_all[capex_df_all["기업"].isin(selected_companies)]

                # 예전 세션에 남아 있는 값(빠진 '연도별 누적' 등)이 그대로 있으면 st.radio가 터진다
                if st.session_state.get("capex_view_mode") not in CAPEX_VIEW_MODES:
                    st.session_state.pop("capex_view_mode", None)
                _mode = st.radio(
                    "보기 방식", CAPEX_VIEW_MODES, horizontal=True, key="capex_view_mode",
                    help=(
                        "**분기별** — 그 분기에 쓴 돈. 기본값입니다.\n\n"
                        "**최근 4분기 합(TTM)** — 분기 들쭉날쭉함을 걷어낸 실제 투자 속도입니다. "
                        "추세를 보려면 이걸 보세요.\n\n"
                        "**전체 누적** — 첫 분기부터 계속 더합니다. 항상 우상향이라 보기엔 좋지만, "
                        "시작점이 데이터를 어디부터 받아왔는지에 따라 정해질 뿐이라 "
                        "읽어낼 수 있는 정보는 가장 적습니다."
                    ),
                )

                totals = capex_df.groupby("분기말")["capex_B"].sum().reset_index().sort_values("분기말")

                if _mode == CAPEX_VIEW_MODES[0]:            # 분기별 (기존 그래프)
                    fig_capex = px.bar(
                        capex_df, x="분기말", y="capex_B", color="기업", barmode="stack",
                        labels={"capex_B": "Capex (10억달러)", "분기말": "분기"},
                        color_discrete_map=CAPEX_COMPANY_COLORS,
                    )
                    totals["qoq_pct"] = totals["capex_B"].pct_change() * 100
                    fig_capex.add_trace(
                        go.Scatter(x=totals["분기말"], y=totals["capex_B"], name="합계",
                                   mode="lines+markers", line=dict(color="gray", dash="dot")),
                    )
                    fig_capex.add_trace(
                        go.Scatter(
                            x=totals["분기말"], y=totals["qoq_pct"], name="증감률",
                            mode="lines+markers", line=dict(color="#d62728"), yaxis="y2",
                        ),
                    )
                    fig_capex.update_layout(
                        yaxis=dict(title="Capex (10억달러)"),
                        yaxis2=dict(title="증감률(%)", overlaying="y", side="right", showgrid=False),
                    )
                    _capex_note = "차트 하단 슬라이더를 드래그하면 보고 싶은 기간만 확대해서 볼 수 있습니다."
                else:
                    acc = _capex_accumulate(capex_df, _mode)
                    fig_capex = px.line(
                        acc, x="분기말", y="capex_B", color="기업", markers=True,
                        labels={"capex_B": "Capex (10억달러)", "분기말": "분기"},
                        color_discrete_map=CAPEX_COMPANY_COLORS,
                    )
                    tot_acc = acc.groupby("분기말")["capex_B"].sum().reset_index().sort_values("분기말")
                    fig_capex.add_trace(
                        go.Scatter(x=tot_acc["분기말"], y=tot_acc["capex_B"], name="4사 합계",
                                   mode="lines+markers", line=dict(color="gray", dash="dot")),
                    )
                    fig_capex.update_layout(yaxis=dict(title="Capex (10억달러)"))
                    if _mode == CAPEX_VIEW_MODES[1]:
                        last, prev = tot_acc["capex_B"].iloc[-1], (
                            tot_acc["capex_B"].iloc[-5] if len(tot_acc) >= 5 else None)
                        _capex_note = (f"최근 4분기 합계 {last:,.0f}B 달러"
                                       + (f" · 1년 전 같은 시점 {prev:,.0f}B 대비 {last/prev-1:+.0%}"
                                          if prev else ""))
                    else:
                        _capex_note = ("첫 분기부터 계속 더한 값입니다. 시작점이 데이터 수집 시작일일 뿐이라"
                                       " 기울기(=투자 속도)만 의미가 있습니다.")

                _style_chart_mobile(fig_capex)
                fig_capex.update_layout(legend=dict(title=dict(text="")))
                fig_capex.update_xaxes(rangeslider_visible=True)
                st.plotly_chart(fig_capex, width="stretch", key="chart_bigtech_capex", config=PLOTLY_CONFIG)
                st.caption(_capex_note)

                company_cols = st.columns(len(company_list))
                for col, company in zip(company_cols, company_list):
                    with col:
                        emoji = CAPEX_COMPANY_EMOJI.get(company, "⬜")
                        st.checkbox(f"{emoji} {company}", value=True, key=f"capex_company_{company}")

                company_count = capex_df.groupby("분기말")["기업"].nunique()
                n_companies = len(selected_companies)
                complete_qs = sorted(company_count[company_count == n_companies].index)
                incomplete_latest = capex_df["분기말"].max() not in complete_qs
                if incomplete_latest:
                    missing = set(selected_companies) - set(
                        capex_df[capex_df["분기말"] == capex_df["분기말"].max()]["기업"]
                    )
                    st.caption(f"⚠️ 최근 분기는 {', '.join(missing)}의 실적 발표 전이라 그래프의 마지막 막대는 아직 미완성입니다.")

                with st.expander("분기별 상세 수치 보기"):
                    pivot = capex_df.pivot(index="분기말", columns="기업", values="capex_B").sort_index(ascending=False)
                    pivot["합계"] = pivot.sum(axis=1)
                    qoq_pivot = pivot.pct_change(periods=-1) * 100
                    pivot.index = pivot.index.strftime("%Y-%m")
                    qoq_pivot.index = qoq_pivot.index.strftime("%Y-%m")

                    st.markdown("**Capex (10억달러)**")
                    st.table(pivot.round(1), width="stretch")

                    st.markdown("**전분기 대비 증감률(%)**")
                    st.table(qoq_pivot.round(1), width="stretch")
    except Exception as e:
        st.error(f"빅테크 Capex 조회에 실패했습니다: {e}")

def _render_financial_digest() -> None:
    """재무 탭 맨 위 AI 요약. **여기서 만들지 않는다.**

    예전에는 렌더 안에서 생성했는데, Streamlit이 보이는 탭을 매 리런마다 다시 그리는 탓에
    생성이 필요한 순간 페이지 전체가 20~60초 멈췄다. 게다가 생성이 실패하면 저장할 게 없어
    다음 리런에 또 시도했고, 모델이 전부 막힌 날은 클릭할 때마다 100초씩 멈췄다.
    이제 생성은 수집기가 아침에 한 번 하고, 화면은 저장된 결과를 읽기만 한다.
    """
    saved = financial_digest.load()
    col_a, col_b = st.columns([0.75, 0.25], vertical_alignment="center")
    if saved.get("text"):
        col_a.caption(f"요약 기준: {saved.get('date', '-')} · 매일 아침 값이 바뀌었을 때만 갱신")
    else:
        col_a.caption("아직 요약이 없습니다. 내일 아침 수집기가 만들거나, 지금 바로 만들 수 있습니다.")

    if col_b.button("지금 갱신", key="fin_refresh",
                    help="수집기를 기다리지 않고 지금 다시 만듭니다. 20~60초 걸립니다."):
        with st.spinner("재무 데이터를 읽는 중..."):
            try:
                saved, _ = financial_digest.refresh(TICKER, f"{STOCK_NAME}({TICKER})", force=True)
            except Exception as e:
                st.error(f"요약 생성에 실패했습니다: {e}")

    if saved.get("text"):
        if saved.get("note"):
            st.warning(saved["note"])
        st.markdown(_md_safe(saved["text"]))
        st.divider()


def _fin_style(df: pd.DataFrame) -> pd.DataFrame:
    """표에 넣을 수 있게 숫자를 사람이 읽는 형태로 바꾼다."""
    def fmt(name, v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "-"
        if "억원" in name:
            return f"{v:,.0f}"
        if "원)" in name:            # EPS·BPS
            return f"{v:,.0f}"
        return f"{v:,.2f}"
    # 숫자 표에 문자열을 덮어쓰면 pandas가 dtype 경고를 낸다. 새 표를 만들어 돌려준다.
    return pd.DataFrame(
        [[fmt(idx, v) for v in df.loc[idx]] for idx in df.index],
        index=df.index, columns=df.columns,
    )


# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_financials():
    _subheader_with_help(
        "재무 데이터",
        "FnGuide(Company Guide)의 Financial Highlight를 그대로 가져옵니다. IFRS 연결 기준이며, "
        "단위는 매출·이익이 억원, EPS·BPS가 원, 나머지는 %/배입니다.\n\n"
        "**(E)가 붙은 열은 확정 실적이 아니라 증권사 추정치 평균**입니다. 확정치와 섞어서 "
        "추세를 읽지 마세요.\n\n"
        "순이익률·ROE·BPS는 지배주주 기준입니다.",
        key="financials",
    )
    try:
        annual, quarter = fetch_financials(TICKER)
    except Exception as e:
        st.error(f"재무 데이터를 가져오지 못했습니다: {e}")
        return
    if annual.empty and quarter.empty:
        st.warning("재무 데이터를 가져오지 못했습니다.")
        return

    # 표보다 먼저 '이 숫자들이 무슨 뜻인지'를 읽히게 한다
    _render_financial_digest()

    if not annual.empty:
        st.markdown("**연간 (IFRS 연결)**")
        st.table(_fin_style(annual), width="stretch")

        # 매출·이익 추이와 이익률을 한 그림에 둔다. 규모와 효율은 같이 봐야 뜻이 생긴다.
        rev = annual.loc[[i for i in annual.index if i.startswith("매출액")]]
        op = annual.loc[[i for i in annual.index if i.startswith("영업이익 ")]]
        npf = annual.loc[[i for i in annual.index if i.startswith("당기순이익")]]
        opm = annual.loc[[i for i in annual.index if i.startswith("영업이익률")]]
        if not rev.empty:
            periods = list(annual.columns)
            fig = go.Figure()
            for frame, name, color in ((rev, "매출액", "#4c78a8"),
                                       (op, "영업이익", "#54a24b"),
                                       (npf, "당기순이익", "#e45756")):
                if not frame.empty:
                    fig.add_trace(go.Bar(x=periods, y=list(frame.iloc[0]), name=name,
                                         marker_color=color))
            if not opm.empty:
                fig.add_trace(go.Scatter(x=periods, y=list(opm.iloc[0]), name="영업이익률(%)",
                                         mode="lines+markers", yaxis="y2",
                                         line=dict(color="#f58518")))
            _style_chart_mobile(fig)
            fig.update_layout(
                barmode="group",
                yaxis=dict(title="억원"),
                yaxis2=dict(title="영업이익률(%)", overlaying="y", side="right", showgrid=False),
                legend=dict(title=dict(text="")),
            )
            st.plotly_chart(fig, width="stretch", key="chart_fin_annual",
                            config=PLOTLY_CONFIG)

    if not quarter.empty:
        st.markdown("**분기 (IFRS 연결)**")
        st.table(_fin_style(quarter), width="stretch")

    st.divider()
    _subheader_with_help(
        "밸류에이션과 시장 평가",
        "왼쪽은 증권사 컨센서스 목표주가가 어떻게 움직여왔는지, 오른쪽은 차입공매도 비중입니다. "
        "둘 다 FnGuide 주간 데이터라 최근 1년치만 있습니다.\n\n"
        "목표주가는 **수준보다 방향**이 중요합니다. 올라가는 중이면 실적 기대가 상향되고 있다는 뜻입니다.\n\n"
        "차입공매도 비중은 전체 거래에서 공매도가 차지하는 비율입니다. 높다고 곧 하락은 아니고, "
        "되레 숏커버링이 나오면 상승 재료가 되기도 합니다.",
        key="valuation",
    )
    vcol1, vcol2 = st.columns(2)
    try:
        tp = fetch_target_price_history(TICKER)
        with vcol1:
            if tp.empty:
                st.caption("목표주가 추이를 가져오지 못했습니다.")
            else:
                fig_t = go.Figure()
                fig_t.add_trace(go.Scatter(x=tp["일자"], y=tp["목표주가"], name="목표주가",
                                           mode="lines", line=dict(color="#4c78a8")))
                fig_t.add_trace(go.Scatter(x=tp["일자"], y=tp["주가"], name="주가",
                                           mode="lines", line=dict(color="#888", dash="dot")))
                _style_chart_mobile(fig_t)
                fig_t.update_layout(yaxis=dict(title="원"), legend=dict(title=dict(text="")))
                st.plotly_chart(fig_t, width="stretch", key="chart_target_price",
                                config=PLOTLY_CONFIG)
                first, last = tp.iloc[0], tp.iloc[-1]
                st.caption(f"{first['일자']:%Y-%m-%d} {first['목표주가']:,.0f}원 → "
                           f"{last['일자']:%Y-%m-%d} {last['목표주가']:,.0f}원 "
                           f"({last['목표주가'] / first['목표주가'] - 1:+.1%})")
    except Exception as e:
        vcol1.caption(f"목표주가 추이 실패: {type(e).__name__}")

    try:
        sb = fetch_short_balance(TICKER)
        with vcol2:
            if sb.empty:
                st.caption("차입공매도 비중을 가져오지 못했습니다.")
            else:
                fig_s = go.Figure()
                fig_s.add_trace(go.Scatter(x=sb["일자"], y=sb["차입공매도비중"],
                                           name="차입공매도비중(%)", mode="lines",
                                           line=dict(color="#e45756")))
                fig_s.add_trace(go.Scatter(x=sb["일자"], y=sb["수정주가"], name="주가",
                                           mode="lines", yaxis="y2",
                                           line=dict(color="#888", dash="dot")))
                _style_chart_mobile(fig_s)
                fig_s.update_layout(
                    yaxis=dict(title="공매도 비중(%)"),
                    yaxis2=dict(title="주가", overlaying="y", side="right", showgrid=False),
                    legend=dict(title=dict(text="")),
                )
                st.plotly_chart(fig_s, width="stretch", key="chart_short_balance",
                                config=PLOTLY_CONFIG)
                st.caption(f"최근 {sb.iloc[-1]['일자']:%Y-%m-%d} 기준 "
                           f"{sb.iloc[-1]['차입공매도비중']:.2f}% · "
                           f"1년 평균 {sb['차입공매도비중'].mean():.2f}%")
    except Exception as e:
        vcol2.caption(f"차입공매도 비중 실패: {type(e).__name__}")


# ── 애널리스트 리포트 ──────────────────────────────────────────────────────────
# 목록 조회·지문·요약 생성은 analyst_digest.py에 있다. 수집기(collector.py)가 아침에
# 같은 코드로 갱신하기 때문에, 여기서 따로 구현하면 두 곳이 어긋난다.


def _render_broker_targets():
    """증권사별 목표주가와, 그걸로 직접 계산한 컨센서스.

    FnGuide 컨센서스는 주 1회만 갱신돼서 목표주가 변경을 며칠 늦게 반영한다.
    같은 방식(최근 3개월·증권사별 최신 1건)으로 직접 세면 실측 오차 0.3%였고,
    새 리포트가 올라온 당일에 바로 반영된다.
    """
    _subheader_with_help(
        "증권사별 목표주가",
        "각 리포트 상세 페이지에서 목표주가·투자의견 숫자만 뽑아 모은 것입니다. "
        "AI가 개입하지 않은 원자료라 숫자를 그대로 믿어도 됩니다.\n\n"
        "**컨센서스 계산 방식** — 기간 안에서 증권사별로 가장 최근 리포트 한 건씩만 씁니다. "
        "리포트를 자주 내는 증권사가 평균을 좌우하지 않게 하려는 것입니다.\n\n"
        "한 곳이 크게 다른 값을 내면 평균이 끌려가므로 중앙값도 같이 봅니다. "
        "네이버에 리포트를 싣지 않는 증권사(예: LS증권)는 여기 잡히지 않습니다.",
        key="broker_targets",
    )
    months = st.slider("집계 기간 (개월)", min_value=1, max_value=12,
                       value=analyst_targets.CONSENSUS_MONTHS, key="target_months",
                       help="짧게 잡으면 최신 시각만, 길게 잡으면 표본이 늘지만 과거 목표가가 섞입니다.")
    try:
        best = analyst_targets.latest_by_broker(months=months)
        con = analyst_targets.consensus(months=months)
    except Exception as e:
        st.warning(f"목표주가 집계를 읽지 못했습니다: {e}")
        return
    if not con:
        st.info("아직 모인 목표주가가 없습니다. 수집기가 채우면 표시됩니다.")
        return

    cur = _to_number(st.session_state.get("current_price_value"))
    row = st.container(key="price_row_broker_target")
    c1, c2, c3, c4 = row.columns(4)
    with c1.container(key="metric_small_bt_mean"):
        _metric_with_help(
            "직접 집계 (네이버 게재분)", f"{con['평균']:,}원",
            f"최근 {months}개월 안에 목표주가를 낸 {con['기관수']}곳의 평균입니다. "
            f"가장 최근 리포트는 {con['최신일']}자입니다.\n\n"
            "AI 분석 탭의 '컨센서스 목표주가(FnGuide)'와 값이 다른 것이 정상입니다. "
            "FnGuide는 네이버에 리포트를 싣지 않는 증권사까지 포함하고, 이 값은 "
            "아래 표에서 증권사별 내역을 직접 확인할 수 있는 대신 네이버 게재분만 셉니다. "
            "아래 캡션에 두 값의 차이를 적어 둡니다.",
            key="bt_mean",
            delta=(f"{(con['평균'] / cur - 1) * 100:+.0f}% 여력" if cur else None),
            delta_color="normal",
        )
    with c2.container(key="metric_small_bt_median"):
        _metric_with_help(
            "중앙값", f"{con['중앙값']:,}원",
            "가운데 값입니다. 평균과 크게 벌어져 있으면 한쪽에 치우친 목표가가 섞여 있다는 뜻입니다.",
            key="bt_median",
        )
    with c3.container(key="metric_small_bt_range"):
        _metric_with_help(
            "최고 / 최저", f"{con['최고'] / 10000:,.0f} / {con['최저'] / 10000:,.0f}만원",
            "증권가 시각이 얼마나 갈리는지 보여줍니다. 폭이 넓을수록 전망이 엇갈린다는 뜻입니다.",
            key="bt_range",
        )
    with c4.container(key="metric_small_bt_count"):
        _metric_with_help(
            "집계 기관 수", f"{con['기관수']}곳",
            "이 기간에 목표주가를 제시한 증권사 수입니다. 적을수록 평균이 흔들립니다.",
            key="bt_count",
        )

    rows = []
    for brk, r in sorted(best.items(), key=lambda x: -x[1]["목표주가"]):
        rows.append({
            "증권사": brk,
            "목표주가": r["목표주가"],
            # 백분율로 미리 바꿔 넣는다. "percent" 프리셋은 소수점 두 자리가 붙어(138.95%)
            # 목표가처럼 큰 수에서는 자릿수만 늘린다.
            "상승여력": (r["목표주가"] / cur - 1) * 100 if cur else None,
            "투자의견": r.get("투자의견") or "-",
            "작성일": r.get("작성일"),
            "제목": r.get("제목"),
        })
    st.dataframe(
        pd.DataFrame(rows), width="stretch", hide_index=True,
        column_config={
            # printf의 "%,d"는 없는 서식이고, 비율을 "%.0f%%"로 주면 0.15가 "0%"로 찍힌다.
            # 스트림릿 프리셋을 쓴다("percent"가 100을 곱해준다).
            "목표주가": st.column_config.NumberColumn("목표주가(원)", format="localized"),
            "상승여력": st.column_config.NumberColumn("상승여력", format="%+.0f%%"),
        },
    )

    # AI 분석 탭에 뜨는 FnGuide 값과 나란히 보여준다. 두 탭에 같은 이름의 다른 숫자가
    # 떠 있으면 어느 쪽이 맞는지 알 수 없어서, 차이와 그 이유를 여기서 못박는다.
    # 차이의 주된 원인은 갱신 시차가 아니라 모집단이다. 우리는 네이버 게재분만 세고,
    # FnGuide는 LS증권처럼 네이버에 안 실리는 곳까지 넣는다. 실측 차이는 1~2% 안쪽이었다.
    try:
        snap_fn = fetch_stock_snapshot(TICKER) or {}
        fn = _to_number(snap_fn.get("목표주가"))
    except Exception:
        snap_fn, fn = {}, None         # 비교용일 뿐이라 못 받아도 표는 그대로 보여준다
    if fn:
        gap = con["평균"] / fn - 1
        st.caption(
            f"AI 분석 탭의 **컨센서스 목표주가(FnGuide)** {fn:,.0f}원"
            f"(기준일 {snap_fn.get('컨센서스일자') or '-'}) 대비 {gap * 100:+.1f}%. "
            "두 값이 다른 건 어느 한쪽이 틀려서가 아니라 세는 대상이 달라서입니다 — "
            "FnGuide는 네이버에 리포트를 싣지 않는 증권사까지 넣고, 위 표는 네이버 게재분만 "
            "대신 증권사별로 내역을 보여줍니다."
            + (" 차이가 큰 편이니 위 표의 작성일을 함께 보세요." if abs(gap) >= 0.05 else ""))


# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_disclosure():
    _subheader_with_help(
        "공시",
        "거래소·금감원에 접수된 전자공시입니다(네이버가 중계하는 KOSCOM 자료). "
        "뉴스보다 빠르고 숫자가 확정적이라, 주가를 움직인 원인이 여기 한 줄인 경우가 많습니다.\n\n"
        "맨 위 요약은 최근 공시 15건을 AI가 읽고 정리한 것으로, 그중 10건은 **본문까지** "
        "읽혀 금액·주식수·기간 같은 숫자가 들어갑니다.\n\n"
        "요약은 **새 공시가 떴을 때만** 다시 만듭니다(무료 AI 한도가 하루 20회라 매번 만들지 않습니다). "
        "아래 표에서 각 공시를 펼치면 본문 원문을 그대로 볼 수 있습니다.\n\n"
        "'주식선물·주식옵션 가격제한폭 확대요건 도달'처럼 거래소가 기계적으로 내는 공시도 "
        "섞여 있습니다. 회사의 의사결정이 아닙니다.",
        key="disclosure",
    )
    try:
        df = disclosure.fetch_list(TICKER)
    except Exception as e:
        st.error(f"공시 목록을 가져오지 못했습니다: {e}")
        return
    if df.empty:
        st.info("수집된 공시가 없습니다.")
        return

    saved = disclosure.load()
    fp = disclosure.fingerprint(df)
    new_items = bool(saved.get("fingerprint")) and saved["fingerprint"] != fp

    col_a, col_b = st.columns([0.75, 0.25], vertical_alignment="center")
    if saved.get("text"):
        col_a.caption(
            f"요약 기준: {saved.get('date', '-')} · 공시 {saved.get('count', '-')}건"
            f"(본문 {saved.get('body_count', '-')}건)"
            + (" · 새 공시가 있어 아직 반영 전입니다" if new_items else ""))
    else:
        col_a.caption("아직 요약이 없습니다. 수집기가 곧 만들거나, 지금 바로 만들 수 있습니다.")

    # 생성은 수집기가 맡는다. 화면에서 자동으로 만들면 그동안 페이지가 통째로 멈춘다.
    if col_b.button("요약 갱신", key="disc_refresh",
                    help="새 공시가 없어도 강제로 다시 정리합니다. 20~60초 걸립니다."):
        if not os.environ.get("GEMINI_API_KEY"):
            st.info("요약을 만들려면 GEMINI_API_KEY 환경변수가 필요합니다.")
        else:
            with st.spinner("공시를 읽는 중..."):
                try:
                    saved, _ = disclosure.refresh(
                        TICKER, f"{STOCK_NAME}({TICKER})", df=df, force=True)
                except Exception as e:
                    st.error(f"요약 생성에 실패했습니다: {e}")

    if saved.get("text"):
        st.markdown(_md_safe(saved["text"]))
    elif not os.environ.get("GEMINI_API_KEY"):
        st.info("요약을 보려면 GEMINI_API_KEY 환경변수를 설정해주세요.")

    st.divider()
    st.markdown(f"**공시 목록 ({len(df)}건)**")
    st.dataframe(df[["일시", "제목", "출처"]], width="stretch", hide_index=True)

    # 본문은 이미 받아 둔 것만 보여준다. 여기서 새로 받으면 탭을 열 때마다 수십 번
    # 요청이 나간다(펼치지 않아도 expander 안은 매번 실행된다).
    bodies = disclosure._load_bodies()
    shown = [(r["일시"], r["제목"], bodies.get(str(r["공시ID"])))
             for _, r in df.head(disclosure.BODY_COUNT).iterrows()]
    shown = [x for x in shown if x[2]]
    if shown:
        st.markdown("**공시 본문 원문**")
        for when, title, body in shown:
            with st.expander(f"{when}  {title}"):
                st.text(body)
    else:
        st.caption("본문은 요약을 한 번 만든 뒤에 여기 쌓입니다.")


# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_analyst():
    _subheader_with_help(
        "애널리스트 리포트",
        "네이버 금융이 모아주는 증권사 리포트 목록입니다. 맨 위 요약은 제목·증권사·날짜에 더해 "
        "최근 몇 건은 **PDF 본문까지** 읽혀 정리한 것이라, 목표주가와 추정 실적 숫자가 들어갑니다.\n\n"
        "그 아래 **증권사별 목표주가**는 리포트 상세 페이지에서 숫자만 따로 모아 누적한 것으로, "
        "AI를 거치지 않은 원자료입니다. 컨센서스도 이 값으로 직접 계산합니다.\n\n"
        "요약은 하루에 한 번, 그리고 **새 리포트가 올라왔을 때만** 다시 만듭니다. "
        "무료 AI 호출 한도가 하루 20회라 매번 새로 만들지 않습니다.\n\n"
        "리포트 제목은 홍보성으로 붙는 경우가 많아 단정적으로 읽지 마세요.",
        key="analyst",
    )
    try:
        df = fetch_analyst_reports(TICKER, count=40)
    except Exception as e:
        st.error(f"리포트 목록을 가져오지 못했습니다: {e}")
        return
    if df.empty:
        st.info("수집된 리포트가 없습니다.")
        return

    fp = analyst_digest.fingerprint(df)
    saved = analyst_digest.load()

    # 새 리포트가 올라왔으면 알아서 다시 정리한다. 날짜만 바뀐 경우에는 다시 하지 않는다
    # (내용이 그대로인데 매일 새로 부르면 하루 20회뿐인 무료 한도를 그냥 태운다).
    # 평일 아침에는 수집기가 먼저 갱신해두므로, 보통 여기서는 파일을 읽기만 한다.
    new_reports = bool(saved.get("fingerprint")) and saved["fingerprint"] != fp
    first_time = not saved.get("text")

    col_a, col_b = st.columns([0.75, 0.25], vertical_alignment="center")
    if saved.get("text"):
        col_a.caption(f"요약 기준: {saved.get('date', '-')} · 리포트 {saved.get('count', '-')}건"
                      + (" · 새 리포트를 반영해 다시 정리했습니다" if new_reports else ""))
    rerun = col_b.button("요약 갱신", key="analyst_refresh",
                         help="내용이 그대로여도 강제로 다시 정리합니다.")

    # 생성은 수집기가 아침에 맡는다. 화면에서 자동으로 만들면 그동안 페이지가 멈추고,
    # 실패했을 때 리런마다 다시 시도해서 클릭할 때마다 화면이 굳는다.
    if rerun and os.environ.get("GEMINI_API_KEY"):
        with st.spinner("리포트를 읽는 중..."):
            try:
                saved, _ = analyst_digest.refresh(
                    TICKER, f"{STOCK_NAME}({TICKER})", df=df, force=True)
            except Exception as e:
                st.error(f"요약 생성에 실패했습니다: {e}")

    if saved.get("text"):
        if saved.get("note"):
            st.warning(saved["note"])
        st.markdown(_md_safe(saved["text"]))
    elif not os.environ.get("GEMINI_API_KEY"):
        st.info("요약을 보려면 GEMINI_API_KEY 환경변수를 설정해주세요.")

    st.divider()
    _render_broker_targets()

    st.divider()
    st.markdown(f"**리포트 목록 ({len(df)}건)**")
    show = df.copy()
    if "url" in show.columns:
        st.dataframe(
            show, width="stretch", hide_index=True,
            column_config={"url": st.column_config.LinkColumn("원문", display_text="PDF")},
        )
    else:
        st.dataframe(show, width="stretch", hide_index=True)

    if "증권사" in df.columns:
        counts = df["증권사"].value_counts().head(8)
        st.caption("리포트를 많이 낸 곳 — " + " · ".join(f"{k} {v}건" for k, v in counts.items()))


# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_community():
    global community_summary

    community_summary = "커뮤니티 심리 데이터를 가져오지 못함"

    community_post_count = st.slider(
        "게시글 조회 개수 (네이버·디시인사이드 공통)", min_value=20, max_value=600, value=DEFAULT_COMMUNITY_POST_COUNT, step=20,
    )

    _subheader_with_help(
        "커뮤니티 심리 (네이버 종목토론방)",
        f"네이버 종목토론방의 최근 게시글 {community_post_count}건을 긍정/부정/중립으로 분류한 결과입니다. "
        "기본은 제목에 담긴 키워드로 분류하며, 반어법이나 문맥은 잡지 못합니다. "
        "아래 'AI로 더 정확하게 분류' 토글을 켜면 Gemini가 제목의 문맥까지 보고 다시 분류합니다(GEMINI_API_KEY 필요, "
        "시간이 다소 걸릴 수 있음).\n\n"
        "익명 게시판의 여론일 뿐 사실이 아니며, 매매 신호로 쓰지 마세요.",
        key="community",
    )
    try:
        posts_df = fetch_community_posts(TICKER, community_post_count)
        if posts_df.empty:
            st.warning("커뮤니티 게시글을 가져오지 못했습니다.")
        else:
            use_ai_sentiment = st.toggle(
                "AI로 더 정확하게 분류 (키워드 매칭 대신 Gemini 사용)", key="use_ai_sentiment",
            )
            if not use_ai_sentiment:
                sentiment_df = classify_sentiment(posts_df)
                sentiment_method_caption = "키워드 기반 단순 분류"
            elif not os.environ.get("GEMINI_API_KEY"):
                st.info("AI 분류를 사용하려면 GEMINI_API_KEY 환경변수를 설정해주세요. 키워드 분류로 표시합니다.")
                sentiment_df = classify_sentiment(posts_df)
                sentiment_method_caption = "키워드 기반 단순 분류"
            else:
                ai_labels = classify_sentiment_ai(tuple(posts_df["제목"]))
                sentiment_df = posts_df[["날짜", "제목"]].copy()
                sentiment_df["심리"] = ai_labels
                sentiment_method_caption = "Gemini AI 분류"

            st.caption(f"현재 분류 방식: {sentiment_method_caption}")

            counts = sentiment_df["심리"].value_counts()
            total = len(sentiment_df)
            pos_n = int(counts.get("긍정", 0))
            neg_n = int(counts.get("부정", 0))
            neu_n = int(counts.get("중립", 0))

            col1, col2, col3 = st.columns(3)
            col1.metric("긍정", f"{pos_n}건", f"{pos_n / total:.0%}")
            col2.metric("부정", f"{neg_n}건", f"{neg_n / total:.0%}", delta_color="inverse")
            col3.metric("중립", f"{neu_n}건", f"{neu_n / total:.0%}")

            daily = sentiment_df.groupby(["날짜", "심리"]).size().reset_index(name="건수")
            num_days = sentiment_df["날짜"].nunique()
            if num_days >= 2:
                st.markdown("**일자별 심리 추이**")
                fig_sentiment = px.bar(
                    daily, x="날짜", y="건수", color="심리", barmode="stack",
                    color_discrete_map={"긍정": _UP_COLOR, "부정": _DOWN_COLOR, "중립": "#7f7f7f"},
                )
                _style_chart_mobile(fig_sentiment)
                st.plotly_chart(fig_sentiment, width="stretch", key="chart_sentiment", config=PLOTLY_CONFIG)
            else:
                st.caption(f"조회된 게시글이 전부 {sentiment_df['날짜'].iloc[0]} 하루에 몰려 있어 일자별 비교는 아직 어렵습니다 (조회 개수를 늘려보세요).")

            with st.expander(f"게시글 {total}건 상세 보기 (날짜별)"):
                sentiment_table = sentiment_df.sort_values("날짜", ascending=False)
                st.table(
                    sentiment_table.style.map(_sentiment_text_color, subset=["심리"]),
                    width="stretch", hide_index=True,
                )

            community_summary = (
                f"최근 게시글 {total}건({num_days}일치) 중 긍정 {pos_n}건({pos_n / total:.0%}), "
                f"부정 {neg_n}건({neg_n / total:.0%}), 중립 {neu_n}건({neu_n / total:.0%}). "
                f"({sentiment_method_caption}이며 여론 참고용)"
            )
    except Exception as e:
        st.error(f"커뮤니티 심리 분석에 실패했습니다: {e}")

    st.divider()

    _subheader_with_help(
        "디시인사이드 주식갤러리 (krstock)",
        "특정 종목 전용 갤러리가 아니라 국내 주식 전반을 다루는 갤러리라, 거래량·관심도가 낮은 종목은 "
        "검색 결과가 적거나 없을 수 있습니다. 제목·본문에 종목명이 포함된 게시글만 모았습니다.\n\n"
        "워드클라우드는 제목에 자주 등장한 단어를 크기로 나타낸 것이고, 초록색은 호재, 빨간색은 악재 키워드가 "
        "포함된 단어입니다. 익명 게시판의 여론일 뿐 사실이 아니며, 매매 신호로 쓰지 마세요.",
        key="dcinside",
    )
    try:
        dc_posts_df = fetch_dc_gallery_posts(STOCK_NAME, community_post_count)
        if dc_posts_df.empty:
            st.warning(f"'{STOCK_NAME}' 관련 게시글을 찾지 못했습니다.")
        else:
            st.metric("검색된 게시글", f"{len(dc_posts_df)}건")

            word_freq = extract_korean_word_freq(dc_posts_df["제목"].tolist())
            wc_image = render_wordcloud_image(word_freq)
            if wc_image is not None:
                st.markdown("**워드클라우드 (게시글 제목 기반)**")
                st.caption("단어가 클수록 자주 언급된 것이고, 초록색은 호재 키워드, 빨간색은 악재 키워드가 포함된 단어입니다 (키워드 기반 단순 분류).")
                st.image(wc_image, width="stretch")
            else:
                st.caption("한글 폰트를 찾지 못해 워드클라우드를 표시할 수 없습니다 (서버에 한글 폰트 설치가 필요합니다).")

            with st.expander(f"게시글 {len(dc_posts_df)}건 목록 보기"):
                dc_sentiment = classify_sentiment(dc_posts_df)["심리"].values
                dc_display_df = dc_posts_df[["날짜", "제목", "조회수", "추천", "url"]].copy()
                dc_display_df["심리"] = dc_sentiment
                st.caption("심리는 제목의 키워드로 분류한 것입니다 (키워드 기반 단순 분류).")
                st.dataframe(
                    dc_display_df[["날짜", "제목", "심리", "조회수", "추천", "url"]]
                    .sort_values("날짜", ascending=False)
                    .style.map(_sentiment_text_color, subset=["심리"]),
                    width="stretch", hide_index=True,
                    column_config={"url": st.column_config.LinkColumn("링크")},
                )

            st.markdown("**AI로 우수 분석글 찾기**")
            st.caption(
                "최근 게시글 중 최대 20개의 본문을 가져와 AI가 잡담·비방을 걸러내고 근거 있는 분석글만 추려줍니다. "
                "시간이 다소 걸릴 수 있습니다."
            )
            if not os.environ.get("GEMINI_API_KEY"):
                st.info("이 기능을 사용하려면 GEMINI_API_KEY 환경변수를 설정해주세요.")
            else:
                if st.button("우수 분석글 추리기", key="dc_curate_button"):
                    with st.spinner("게시글 본문을 확인하고 분석글을 추리는 중..."):
                        try:
                            raw_text, picks = curate_good_dc_posts(dc_posts_df, STOCK_NAME)
                            st.session_state["dc_curation_raw"] = raw_text
                            st.session_state["dc_curation_picks"] = picks
                        except Exception as e:
                            st.error(f"AI 분석글 추리기에 실패했습니다: {e}")

                if "dc_curation_picks" in st.session_state:
                    picks = st.session_state["dc_curation_picks"]
                    if picks:
                        for i, pick in enumerate(picks, 1):
                            st.markdown(_md_safe(f"{i}. [{pick['제목']}]({pick['url']}) — {pick['이유']}"))
                    else:
                        st.info(st.session_state.get("dc_curation_raw", "").strip() or "조건에 맞는 분석글을 찾지 못했습니다.")
    except Exception as e:
        st.error(f"디시인사이드 주식갤러리 조회에 실패했습니다: {e}")

# 탭 하나를 프래그먼트로 둔다. 안에 있는 위젯(표시 품목·기간 슬라이더 등)을 건드리면
# 이 탭만 다시 그린다. 예전에는 전부 모듈 수준이라 위젯 하나에 스크립트 전체가 다시
# 돌았고, 보이는 탭 8개가 통째로 재렌더됐다(실측: DRAM 표시 품목 전환에 13.7초).
# 안쪽에 또 프래그먼트를 두면 안 된다 — 중첩은 Streamlit이 막는다.
@st.fragment
def _render_tab_ai():
    _subheader_with_help(
        "AI 분석: 오늘의 주가 변동 요인",
        "공시·뉴스·리포트·DRAM·매크로·대시보드 지표에 장중 흐름과 시간외까지 넘겨서, "
        "강세/약세 근거를 갈래별로 정리하게 합니다. 커뮤니티 여론도 따로 짚습니다.\n\n"
        "버튼을 눌러야 실행됩니다. AI가 지어낼 수 있으니 참고용으로만 보세요.",
        key="ai",
    )

    # AI를 돌리지 않아도 판단 재료는 바로 보이게 한다 (컨센서스·밸류에이션은 다른 탭에 없던 정보다)
    snapshot = None
    try:
        snapshot = fetch_stock_snapshot(TICKER)
    except Exception:
        snapshot = None

    if snapshot:
        # 목표주가 추이는 아무도 안 주므로 직접 쌓는다. 같은 날 두 번은 안 쓴다.
        record_consensus_snapshot(TICKER, snapshot)
        target = _to_number(snapshot.get("목표주가"))
        cur = _to_number(st.session_state.get("current_price_value"))
        # price_row_ 접두어를 붙여야 좁은 화면에서 2열로 접힌다.
        # 안 붙이면 지표 넷이 세로로 쌓여 모바일에서 화면 한 판을 다 먹는다.
        snapshot_row = st.container(key="price_row_ai_snapshot")
        col1, col2, col3, col4 = snapshot_row.columns(4)
        with col1.container(key="metric_small_ai_target"):
            upside = f"{(target / cur - 1) * 100:+.0f}% 여력" if (target and cur) else None
            # 애널리스트 탭에는 우리가 직접 센 컨센서스가 따로 있다. 모집단이 달라서
            # 값이 조금 다른데(FnGuide는 네이버 미게재 증권사까지 포함), 두 탭에 같은
            # 이름의 다른 숫자가 떠 있으면 어느 쪽이 맞는지 알 수 없다. 출처를 이름에 박고
            # 도움말에서 다른 쪽 값을 함께 보여준다.
            try:
                _own = analyst_targets.consensus()
            except Exception:
                _own = {}
            _cmp = ""
            if _own and target:
                _gap = _own["평균"] / target - 1
                _cmp = (f"\n\n애널리스트 탭의 **직접 집계**는 {_own['평균']:,}원입니다"
                        f"(네이버 게재 {_own['기관수']}곳, 최신 {_own['최신일']}). "
                        f"이 값과 {_gap * 100:+.1f}% 차이인데, 둘 중 하나가 틀린 게 아니라 "
                        "모집단이 다릅니다 — FnGuide는 네이버에 리포트를 싣지 않는 증권사까지 "
                        "포함하고, 직접 집계는 증권사별 내역을 눈으로 확인할 수 있습니다.")
            _metric_with_help(
                "컨센서스 목표주가 (FnGuide)", f"{target:,.0f}원" if target else "N/A",
                f"증권사 평균 목표주가 (기준일 {snapshot.get('컨센서스일자') or '-'}). "
                "네이버·FnGuide가 제공하는 값으로 주 1회 갱신됩니다. 기대치일 뿐 보장이 아닙니다."
                + _cmp,
                key="ai_target", delta=upside, delta_color="normal",
            )
        with col2.container(key="metric_small_ai_recomm"):
            _metric_with_help(
                "투자의견 평균", snapshot.get("투자의견") or "N/A",
                "5점 만점에 가까울수록 매수 의견이 우세하다는 뜻입니다.",
                key="ai_recomm",
            )
        with col3.container(key="metric_small_ai_per"):
            _metric_with_help(
                "PER", snapshot.get("PER") or "N/A",
                f"EPS {snapshot.get('EPS') or '-'}", key="ai_per",
            )
        with col4.container(key="metric_small_ai_52w"):
            # 고가와 저가를 "1,758,000 / 890,000"처럼 한 줄에 붙이면 좁은 화면에서 잘린다.
            # 고가를 값으로, 저가를 아래 줄로 내려 두 줄에 나눠 담는다.
            st.metric(
                "52주 최고", f"{snapshot.get('52주최고') or '-'}",
                delta=f"최저 {snapshot.get('52주최저') or '-'}", delta_color="off",
            )

        peers = snapshot.get("동일업종") or []
        if peers:
            peer_txt = " · ".join(f"{p['종목']} {p['등락률']}%" for p in peers[:6] if p.get("등락률"))
            st.caption(f"같은 업종 오늘 등락률 — {peer_txt}")

    if not os.environ.get("GEMINI_API_KEY"):
        st.info("AI 분석을 사용하려면 GEMINI_API_KEY 환경변수를 설정해주세요.")
    else:
        # 토글은 지표가 아니라 겹쳐 띄울 자리가 없다. 제목 옆 물음표와 같은 방식으로
        # 토글 바로 오른쪽에 팝오버 버튼을 붙인다 (help_row_ CSS가 한 줄로 붙여준다).
        with st.container(key="help_row_ai_search"):
            _toggle_col, _toggle_help = st.columns([0.9, 0.1], vertical_alignment="center")
            use_search = _toggle_col.toggle(
                "업종·매크로 뉴스까지 넓게 수집",
                key="ai_use_search", value=True,
            )
            with _toggle_help.popover("", icon=":material/help:"):
                st.markdown(
                    "종목명으로만 뉴스를 모으면 '올랐다/내렸다'는 시황 기사만 쌓여서 원인을 못 짚습니다.\n\n"
                    "이 옵션을 켜면 HBM·메모리 업황·D램 가격·엔비디아·반도체 수출로도 각각 검색해서, "
                    "주가가 왜 움직였는지에 해당하는 재료를 같이 넘깁니다. 수집에 몇 초 더 걸립니다.\n\n"
                    "'투자의견' 검색도 함께 돕니다. 아래 리포트 목록은 네이버가 싣는 13개 증권사뿐이라, "
                    "그 밖의 증권사가 목표주가를 바꾼 건은 이 기사로만 잡힙니다."
                )
        # 꺼진 탭의 항목은 계산 자체가 안 돌아서 AI가 못 본다. 조용히 빠지면
        # "왜 이건 분석에 안 나오지?" 하게 되므로 미리 알려주고 켜는 법도 적어 둔다.
        _missing = missing_tab_summaries()
        if _missing:
            st.caption(
                f"참고 — {' · '.join(_missing)}은(는) 해당 탭이 꺼져 있어 이번 분석에서 빠집니다. "
                "왼쪽 사이드바 '표시할 탭 선택'에서 켜면 다음 분석부터 반영됩니다."
            )

        _render_saved_ai_analysis()




def _render_saved_ai_analysis() -> None:
    """저장된 분석을 읽어 보여준다. 여기서 만들지 않는다.

    만드는 건 자동 새로고침 시각과 '지표 새로고침' 버튼이 맡는다. 화면에서 만들면
    탭을 열 때마다 30~100초를 기다려야 한다(예전에 그랬다).
    """
    saved = ai_analysis.load(TICKER)
    if not saved.get("text"):
        st.info("아직 만들어 둔 분석이 없습니다. 위 **🔄 지표 새로고침**을 누르거나, "
                "예약된 자동 새로고침 시각이 되면 만들어집니다.")
        return

    age = ai_analysis.age_note(saved)
    st.caption(f"기준 시각: {saved.get('time')} ({age})" if age else f"기준 시각: {saved.get('time')}")
    # 장중에는 몇십 분만 지나도 이 안의 주가·수급 숫자가 지금과 다르다. 눈에 띄게 알린다.
    _mins = 0
    try:
        _made = dt.datetime.strptime(str(saved.get("time")), "%Y-%m-%d %H:%M")
        _mins = int((dt.datetime.now() - _made).total_seconds() // 60)
    except Exception:
        pass
    if _mins >= 60:
        st.warning(f"이 분석은 {age} 것입니다. 안에 적힌 현재가·수급 숫자는 그 시점 기준이라 "
                   "지금과 다를 수 있습니다. 최신으로 보려면 위 **🔄 지표 새로고침**을 누르세요.")

    note = saved.get("search_note")
    if note == "search_ok":
        st.success("구글 검색으로 최신 정보를 보강해 분석했습니다.")
    elif note:
        st.warning(note)
    st.markdown(_md_safe(saved["text"]))

    with st.expander("분석에 사용된 원본 데이터 보기"):
        for label, key in ai_analysis.SOURCE_FIELDS:
            value = saved.get(key)
            if value:
                st.write(f"**{label}**")
                st.text(value)
        st.write("**뉴스 헤드라인**")
        _heads = saved.get("headlines") or []
        st.markdown(_md_safe("\n".join(f"- {h}" for h in _heads)) if _heads
                    else "수집된 헤드라인 없음")


_TAB_RENDERERS = {
    "매매 신호": _render_tab_signal,
    "수급 현황": _render_tab_supply,
    "가격 과열도": _render_tab_overheat,
    "선물 경보": _render_tab_futures,
    "통합 신호": _render_tab_composite,
    "수급 약화 경고": _render_tab_decline,
    "수급 강세 신호": _render_tab_rally,
    "DRAM 시세": _render_tab_dram,
    "HBM": _render_tab_hbm,
    "빅테크 Capex": _render_tab_capex,
    "재무 데이터": _render_tab_financials,
    "공시": _render_tab_disclosure,
    "애널리스트": _render_tab_analyst,
    "커뮤니티": _render_tab_community,
    "AI 분석": _render_tab_ai,
}

# 사이드바에서 숨기지 않은(선택된) 탭만 실제로 렌더링한다. 숨겨진 탭은 함수 자체가
# 호출되지 않으므로 데이터 조회도 일어나지 않는다.
#
# 예전엔 여기서 첫 탭만 그리고 st.rerun()으로 나머지를 채우는 2단계 지연 렌더를 썼다
# (탭 8개가 각자 무거운 네트워크 스크레이핑을 했을 때 얘기 — 그때는 합쳐서 20초였다).
# 그 뒤 데이터 소스가 대부분 파일 기반 캐시로 옮겨가면서, 지금은 8개를 전부 그려도
# 서버 쪽 계산은 실측 1초 안쪽이다(BOOT_PROFILE). 반면 st.rerun() 한 번은 브라우저
# ↔ 서버 왕복을 통째로 하나 더 만든다 — Tailscale Funnel처럼 왕복 지연이 큰 경로에서는
# 그 왕복 자체가 계산 시간보다 훨씬 크다(실측 `/_stcore/health` 왕복만 약 0.7초).
# 그래서 지연 렌더를 걷어내고 한 번에 다 그린다: 첫 화면이 뜨는 시점은 조금 늦어지지만
# (계산 ~0.3초 -> ~1.3초), 그 대신 왕복 지연이 큰 네트워크에서 뒤따르던 재실행 왕복을
# 통째로 없애 총 체감 시간이 줄어든다.
for _label in _visible_tab_labels:
    _tab_t0 = time.monotonic()
    with _tab_map[_label]:
        _TAB_RENDERERS[_label]()
    if _BOOT_PROFILE:
        print(f"[boot]   탭 '{_label}' {time.monotonic() - _tab_t0:6.2f}s", flush=True)

_boot_lap("탭 렌더 루프 완료")


# AI 분석 생성은 **여기서** 한다. 탭을 다 그린 뒤라야 과열도·DRAM 요약(그 탭이 그려질 때
# 전역에 채워지는 값)이 들어간다. 예약 시각이 지났거나 '지표 새로고침'을 누르면
# _mark_ai_analysis_due()가 표시를 남기고, 그 표시를 여기서 받아 만든다.
if st.session_state.pop("_ai_refresh_pending", False):
    if os.environ.get("GEMINI_API_KEY"):
        with st.spinner("AI 분석을 만드는 중... 30~100초 걸립니다 (다 만들면 화면에 남습니다)"):
            _made = ai_report.build_and_save(
                TICKER, STOCK_NAME,
                use_search=st.session_state.get("ai_use_search", True))
        if _made:
            st.rerun()          # 새로 만든 분석을 화면에 반영한다

