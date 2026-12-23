FROM python:3.11-slim

ENV TZ=Asia/Seoul
RUN apt-get update && apt-get install -y --no-install-recommends tzdata fonts-nanum && \
    ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY over_market.py .
COPY collector.py .
COPY flow_probe.py .
COPY ai_analysis.py .
COPY ai_inputs.py .
COPY ai_report.py .
COPY daily_history.py .
COPY futures_history.py .
COPY long_history.py .
COPY signal_lab.py .
COPY signal_ledger.py .
COPY keep_warm.py .
COPY hold_history.py .
COPY analyst_digest.py .
COPY analyst_targets.py .
COPY disclosure.py .
COPY financial_digest.py .
COPY fnguide.py .
COPY hbm.py .
COPY contract_outlook.py .
COPY llm.py .
COPY .streamlit/ .streamlit/

EXPOSE 8501

# 같은 이미지를 대시보드와 시간외 수집기가 함께 쓴다.
# 수집기는 docker-compose에서 command로 collector.py를 지정해 띄운다.
CMD ["streamlit", "run", "app.py"]
