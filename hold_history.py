"""외국인 보유율(실제 공시값) 일별 이력을 파일로 들고 있는다. **streamlit을 import하지 않는다.**

출처는 네이버 모바일 trend API(m.stock.naver.com/api/stock/{종목}/trend)다. pageSize는 60이 상한이지만
bizdate를 주면 **그 날짜보다 앞선** 60일을 돌려주므로, 가장 오래된 날짜를 다음 커서로 넘기면 2005년까지 간다
(SK하이닉스 약 5,400일 = 90여 장). 첫 생성만 길고, 그 뒤로는 파일과 겹칠 때까지만 받는다.

2026-11-09~12-23에는 이 경로를 놓치고 순매수 누적으로 보유율을 역산해 그렸다. 실제보다 평균 약 4%p 높았고
그 값으로 "12년 만의 최저"라는 틀린 결론까지 냈다(CONTEXT.md §5). 실제 값이 있으면 추정하지 말 것.
"""
import datetime as dt
import os
import time

import pandas as pd
import requests

STORE_DIR = os.environ.get("HOLD_HISTORY_DIR", "data")
COLUMNS = ["날짜", "외국인보유율"]
SINCE = pd.Timestamp("2005-01-03")
TREND_URL = "https://m.stock.naver.com/api/stock/{ticker}/trend"
_UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://m.stock.naver.com/"}
PAGE = 60
MAX_PAGES = 150
MIN_ROWS = 500           # 이보다 짧으면 받다 만 것으로 보고 화면에 쓰지 않는다


def path_for(ticker: str) -> str:
    return os.path.join(STORE_DIR, f"foreign_hold_{ticker}.csv")


def _page(ticker: str, before: dt.date) -> pd.DataFrame:
    """before보다 앞선 최근 60거래일."""
    r = requests.get(TREND_URL.format(ticker=ticker), headers=_UA, timeout=10,
                     params={"pageSize": PAGE, "bizdate": before.strftime("%Y%m%d")})
    r.raise_for_status()
    js = r.json()
    rows = js if isinstance(js, list) else ((js or {}).get("dealTrendInfos") or [])
    out = []
    for x in rows:
        try:
            out.append({"날짜": pd.Timestamp(str(x["bizdate"])),
                        "외국인보유율": float(str(x["foreignerHoldRatio"]).replace("%", "").replace(",", ""))})
        except (KeyError, TypeError, ValueError):
            continue
    return pd.DataFrame(out, columns=COLUMNS)


def fetch(ticker: str, until: pd.Timestamp) -> pd.DataFrame:
    """오늘부터 until까지 거슬러 받는다. 도중에 실패하면 예외 — 가운데가 빈 이력을 저장하지 않으려고."""
    cursor = dt.date.today() + dt.timedelta(days=2)
    frames = []
    for _ in range(MAX_PAGES):
        df = _page(ticker, cursor)
        if df.empty:
            break
        frames.append(df)
        oldest = df["날짜"].min()
        if oldest <= until or oldest.date() >= cursor:
            break
        cursor = oldest.date()
        time.sleep(0.12)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(frames).drop_duplicates("날짜").sort_values("날짜").reset_index(drop=True)


def load(ticker: str) -> pd.Series | None:
    """index=날짜, 값=보유율(%). 파일이 없거나 너무 짧으면 None."""
    try:
        df = pd.read_csv(path_for(ticker), parse_dates=["날짜"])
    except (OSError, ValueError):
        return None
    if not set(COLUMNS).issubset(df.columns) or len(df) < MIN_ROWS:
        return None
    return df.dropna().sort_values("날짜").set_index("날짜")["외국인보유율"]


REFRESH_MIN = 180                        # 하루 한 번 바뀌는 값이라 3시간마다 한 장이면 충분하다
_last_attempt: dict[str, dt.datetime] = {}


def tick(now: dt.datetime, ticker: str, log=print) -> None:
    last = _last_attempt.get(ticker)
    if last is not None and now - last < dt.timedelta(minutes=REFRESH_MIN):
        return
    _last_attempt[ticker] = now
    old = load(ticker)
    new = fetch(ticker, SINCE if old is None else old.index.max())
    if new.empty:
        log(f"[보유율이력] {ticker} 받은 값 없음")
        return
    if old is not None:
        new = pd.concat([old.reset_index(), new], ignore_index=True)
    new = new.drop_duplicates("날짜", keep="last").sort_values("날짜")
    p = path_for(ticker)
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    new.to_csv(p + ".tmp", index=False)
    os.replace(p + ".tmp", p)
    if old is None or new["날짜"].max() > old.index.max():
        log(f"[보유율이력] {ticker} {'최초 생성' if old is None else '갱신'} — {len(new)}행, 최신 {new['날짜'].max():%Y-%m-%d}")
