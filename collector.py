"""프리장/애프터장 시세를 상시 기록하는 독립 프로세스.

Streamlit은 브라우저 세션이 붙어야만 스크립트를 실행한다. 그래서 대시보드 안에 스레드를 띄우면
아무도 화면을 안 보는 새벽·아침에는 수집이 시작되지 않아, 정작 프리장(08:00~09:00)이 비어버린다.
이 스크립트를 별도 컨테이너로 띄워 화면 접속과 무관하게 계속 돌린다.
"""
import datetime as dt
import faulthandler
import os
import sys
import threading
import time

import ai_report
import analyst_digest
import analyst_targets
import daily_history
import disclosure
import financial_digest
import flow_probe
import contract_outlook
import futures_history
import hbm
import long_history
import signal_ledger
import keep_warm
import hold_history
import over_market as om

# 로그 한 줄 때문에 수집기가 죽는 일이 없게 한다.
# (한글·특수문자가 콘솔 인코딩과 안 맞으면 print가 UnicodeEncodeError로 터진다)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):
    pass


def log(msg: str) -> None:
    now = dt.datetime.now(om.KST).strftime("%Y-%m-%d %H:%M:%S")
    try:
        print(f"[{now}] {msg}", flush=True)
    except UnicodeEncodeError:
        print(f"[{now}] {msg.encode('ascii', 'replace').decode('ascii')}", flush=True)


# 거래 시간대에는 이만큼마다 상태를 한 줄 남긴다.
# 예전에는 '기록에 성공했을 때만' 로그를 찍어서, 하루 종일 한 건도 못 담은 날은
# 로그가 통째로 비었다. 그러면 수집기가 죽은 건지, 원래 장이 안 열린 건지(공휴일 등)
# 구분할 방법이 없다. 0건인 날도 0건이라고 말하게 한다.
HEARTBEAT_SEC = 1800

# 아침에 리포트 요약을 확인할 종목. 대시보드 기본 종목과 같게 둔다.
DIGEST_TICKER = os.environ.get("ANALYST_DIGEST_TICKER", "000660")
DIGEST_STOCK_NAME = os.environ.get("ANALYST_DIGEST_NAME", "SK하이닉스(000660)")
# AI 분석의 이름표는 ai_report가 f"{이름}({코드})"로 만든다. 코드가 붙은 위 문자열을
# 그대로 넘기면 "SK하이닉스(000660)(000660)"이 되므로 순수 이름을 따로 둔다.
AI_STOCK_NAME = os.environ.get("AI_ANALYSIS_NAME", "SK하이닉스")


# 루프가 이만큼 한 바퀴도 못 돌면 멈춘 것으로 본다. 정상 한 바퀴의 최악은 AI 분석이 모델 여럿을
# 차례로 기다리는 경우(수 분)와 선물 이력 최초 생성이라, 그보다 넉넉하게 잡는다.
STALL_LIMIT_SEC = int(os.environ.get("COLLECTOR_STALL_LIMIT_SEC", "1800"))
_progress = {"at": time.monotonic()}

# AI 분석·HBM 수집은 한 번에 수십 초~수 분이 걸리고 외부 API에 매달린다. 메인 루프에서 직접 돌리면
# 그동안 시세 기록이 멈추고, 어디선가 막히면 기록까지 같이 죽는다. 각자 별도 스레드로 돌린다.
# 이름 -> {thread, started, limit(초: 이만큼 안 끝나면 멈춘 것으로 본다)}
_jobs = {
    "AI분석": {"thread": None, "started": None, "limit": int(os.environ.get("COLLECTOR_AI_STALL_LIMIT_SEC", "1200"))},
    "HBM수집": {"thread": None, "started": None, "limit": int(os.environ.get("COLLECTOR_HBM_STALL_LIMIT_SEC", "3600"))},
    "고정가수집": {"thread": None, "started": None, "limit": int(os.environ.get("COLLECTOR_CONTRACT_STALL_LIMIT_SEC", "3600"))},
    # KIS 페이지를 180장쯤 넘겨 받는 첫 생성이 1~2분 걸린다. 메인 루프에서 돌리면 그동안 시세 기록이 멈춘다.
    "장기이력": {"thread": None, "started": None, "limit": int(os.environ.get("COLLECTOR_LONG_HISTORY_STALL_LIMIT_SEC", "1800"))},
    "보유율이력": {"thread": None, "started": None, "limit": 1800},
    "신호장부": {"thread": None, "started": None, "limit": int(os.environ.get("COLLECTOR_LEDGER_STALL_LIMIT_SEC", "900"))},
    # 대시보드 스크립트를 한 번 돌리는 데 콜드로 7초쯤 걸린다. 메인 루프(시세 기록)를 붙잡지 않게 별도 스레드로 돌린다.
    "캐시예열": {"thread": None, "started": None, "limit": 300},
}


def _tick_async(name: str, fn) -> None:
    """이전 실행이 아직 돌고 있으면 건너뛴다. 실행 시각 판정은 fn 쪽이 한다."""
    job = _jobs[name]
    if job["thread"] is not None and job["thread"].is_alive():
        return

    def run() -> None:
        try:
            fn()
        except Exception as exc:
            log(f"{name} 오류: {type(exc).__name__}: {exc}")
        finally:
            job["started"] = None

    job["started"] = time.monotonic()
    job["thread"] = threading.Thread(target=run, name=name, daemon=True)
    job["thread"].start()


def _watchdog() -> None:
    """메인 루프가 멈추면 스택을 남기고 프로세스를 끝내 docker가 다시 띄우게 한다.

    2026-10-05 14:36 이후 18시간 동안 컨테이너는 Up인데 루프가 한 바퀴도 안 돌았다 — 로그도
    에러도 없이 주 스레드가 sleep에 붙은 채였고(실측: 45초 사이 컨텍스트 스위치 0),
    그동안 AI 분석 예약분과 프리장 기록이 통째로 빠졌다. 원인 위치를 못 봤으므로 다음엔
    멈춘 줄이 로그에 남도록 모든 스레드의 스택을 먼저 덤프한다.
    """
    while True:
        time.sleep(60)
        stalled = time.monotonic() - _progress["at"]
        reason = None
        if stalled > STALL_LIMIT_SEC:
            reason = f"수집기 루프가 {stalled:.0f}초째 멈춤"
        else:
            for name, job in _jobs.items():
                if job["started"] is not None and time.monotonic() - job["started"] > job["limit"]:
                    reason = f"{name}이(가) {time.monotonic() - job['started']:.0f}초째 안 끝남"
                    break
        if reason is None:
            continue
        log(f"{reason} - 스택을 남기고 재시작합니다")
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        sys.stderr.flush()
        os._exit(1)


def main() -> None:
    log(f"수집기 시작 | 종목={om.COLLECT_TICKERS} | 주기={om.POLL_SEC}s | 저장={om.TICK_FILE}")
    threading.Thread(target=_watchdog, name="watchdog", daemon=True).start()
    last_state = None
    day = None
    recorded = skipped = failed = 0
    last_beat = 0.0

    def summary() -> str:
        return f"기록 {recorded}건 / 휴장·미체결 {skipped}회 / 오류 {failed}회"

    while True:
        _progress["at"] = time.monotonic()
        now = dt.datetime.now(om.KST)
        if now.date() != day:                   # 날짜가 바뀌면 그날 집계를 마무리하고 초기화
            if day is not None:
                log(f"{day} 집계: {summary()}")
            day, recorded, skipped, failed = now.date(), 0, 0, 0

        # 마감 후 투자자 수급이 어느 경로에 먼저 올라오는지 기록한다.
        # 수집 시간대(~20:30) 판정보다 앞에 둔다. 탐침 창이 21:00까지라 대기 모드에서도 돌아야 한다.
        try:
            flow_probe.tick(now, log=log)
        except Exception as exc:                # 탐침 때문에 시세 수집이 멈추면 안 된다
            log(f"수급탐침 오류: {type(exc).__name__}: {exc}")

        # 애널리스트 리포트 요약. 아침에 하루 한 번 확인해서 새 리포트가 있을 때만 다시 만든다.
        # 대시보드에서만 확인하면 화면을 열기 전까지 옛 요약이 그대로 보인다.
        try:
            analyst_digest.tick(now, DIGEST_TICKER, DIGEST_STOCK_NAME, log=log)
        except Exception as exc:
            log(f"리포트요약 오류: {type(exc).__name__}: {exc}")

        # 증권사별 목표주가 누적. 새 리포트의 상세 페이지만 열어 목표가를 뽑아 쌓는다.
        # 이걸 모아야 컨센서스를 직접 계산할 수 있다(FnGuide 값은 주 1회만 갱신된다).
        try:
            analyst_targets.tick(now, DIGEST_TICKER, log=log)
        except Exception as exc:
            log(f"목표주가수집 오류: {type(exc).__name__}: {exc}")

        # 공시 요약. 공시는 뉴스보다 빠르고 숫자가 확정적이라 새로 뜨면 바로 정리해 둔다.
        try:
            disclosure.tick(now, DIGEST_TICKER, DIGEST_STOCK_NAME, log=log)
        except Exception as exc:
            log(f"공시요약 오류: {type(exc).__name__}: {exc}")

        # 재무 요약도 같은 방식으로. 화면에서 만들면 생성되는 동안 페이지가 통째로 멈춘다.
        try:
            financial_digest.tick(now, DIGEST_TICKER, DIGEST_STOCK_NAME, log=log)
        except Exception as exc:
            log(f"재무요약 오류: {type(exc).__name__}: {exc}")

        # 일별 시세·수급 이력 파일. 화면이 700일 백테스트를 볼 때 네이버 35페이지를
        # 받지 않고 이 파일을 읽게 한다(콜드 로드에서 5~7초짜리 한 덩어리였다).
        # 삼성전자도 같이 쌓는다 — 안 쌓으면 삼성전자 화면을 볼 때마다 네트워크로 간다.
        for hist_ticker in (DIGEST_TICKER, "005930"):
            try:
                daily_history.tick(now, hist_ticker, log=log)
            except Exception as exc:
                log(f"일별이력 오류({hist_ticker}): {type(exc).__name__}: {exc}")

        # 10년 이상 장기 이력(KIS). 조기신호·괴리율 백테스트가 읽는다. 첫 생성이 길어 별도 스레드로 돌린다.
        # (종목마다 따로 _tick_async를 부르면 앞 스레드가 아직 살아 있어 뒤 종목이 계속 건너뛰어진다.)
        _tick_async("장기이력", lambda: [long_history.tick(now, t, log=log) for t in (DIGEST_TICKER, "005930")])

        # 외국인 보유율 실제 이력(네이버). 첫 생성은 90여 장이라 별도 스레드로 돌린다.
        _tick_async("보유율이력", lambda: [hold_history.tick(now, t, log=log) for t in (DIGEST_TICKER, "005930")])

        # 낙폭 관리 규칙의 전향 검증 장부(마감 뒤 하루 한 줄, 수정·백필 금지 — signal_ledger 모듈 설명 참고).
        _tick_async("신호장부", lambda: signal_ledger.tick(now, log=log))

        # 대시보드 캐시 예열: 몇 분마다 가짜 접속으로 스크립트를 돌려, 오랜만에 여는 사람이 캐시가 식은 7초짜리 첫 렌더를 안 겪게 한다.
        _tick_async("캐시예열", lambda: keep_warm.tick(log=log))

        # 코스피200 선물 외국인 순매수 이력 파일. 옛 소스가 통째로 없어져서(HTTP 410)
        # 하루치씩만 주는 새 API로 갈아탔다 - 파일이 없는 최초 1회는 700일을 하루씩
        # 걸어 받느라 몇 분 걸린다(다음 tick부터는 최근 며칠치만 덧붙여 순식간이다).
        try:
            futures_history.tick(now, log=log)
        except Exception as exc:
            log(f"선물이력 오류: {type(exc).__name__}: {exc}")

        # AI 분석. 예약 시각(08~20시 정시)마다 한 번씩 만든다.
        # 예전에는 대시보드가 만들었는데, Streamlit은 브라우저가 붙어야 스크립트를
        # 돌리므로 아무도 화면을 안 열어 둔 시각은 통째로 건너뛰었다(실측 11시간).
        # 한 번에 30~100초가 걸리지만 시세 기록은 20초 주기라 그 사이가 비지는 않는다.
        _tick_async("AI분석", lambda: ai_report.tick(now, DIGEST_TICKER, AI_STOCK_NAME, log=log))
        _tick_async("HBM수집", lambda: hbm.tick(now, log=log))
        _tick_async("고정가수집", lambda: contract_outlook.tick(now, log=log))

        if not om.in_collect_window(now):
            if last_state != "idle":
                log(f"거래 시간대 아님 - 대기 모드 (오늘까지 {summary()})")
                last_state = "idle"
            time.sleep(om.IDLE_SEC)
            continue

        if last_state != "active":
            log("거래 시간대 진입 - 수집 시작")
            last_state = "active"
            last_beat = time.monotonic()

        for ticker in om.COLLECT_TICKERS:
            try:
                if om.record_once(ticker):
                    recorded += 1
                else:
                    # 시간외 장이 안 열렸거나(공휴일·주말 대체) 아직 체결이 없는 정상 상황
                    skipped += 1
            except Exception as exc:            # 네트워크 오류로 수집기가 죽으면 안 된다
                failed += 1
                if failed % 20 == 1:            # 같은 오류가 쏟아질 때 로그를 채우지 않게
                    log(f"{ticker} 수집 실패: {type(exc).__name__}: {exc}")

        if time.monotonic() - last_beat >= HEARTBEAT_SEC:
            log(f"수집 중 | {summary()}")
            last_beat = time.monotonic()
        time.sleep(om.POLL_SEC)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("종료")
        sys.exit(0)
