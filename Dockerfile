FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.12.1 \
    --index-url https://download.pytorch.org/whl/cu130 \
    --default-timeout=1000

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --default-timeout=1000

COPY app.py .

RUN useradd --create-home --uid 10001 reranker \
    && mkdir -p /models/huggingface \
    && chown -R reranker:reranker /app /models/huggingface

USER reranker

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=5 \
    CMD curl --fail http://127.0.0.1:8001/health || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1", "--limit-concurrency", "32"]
