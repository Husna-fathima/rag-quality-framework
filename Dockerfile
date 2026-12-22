FROM python:3.11-slim

WORKDIR /service

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt requirements-live.txt constraints.txt ./

RUN python -m pip install --no-cache-dir \
    -r requirements-live.txt \
    -c constraints.txt

COPY app ./app
COPY data/documents.json ./data/documents.json
COPY scripts/smoke.py ./scripts/smoke.py

RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid 10001 \
    --create-home appuser

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=6s \
    --start-period=90s --retries=4 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).close()"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]