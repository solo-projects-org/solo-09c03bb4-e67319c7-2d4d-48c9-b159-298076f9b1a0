FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    BATCH_DIR=/data/batches

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY road_split ./road_split
COPY templates ./templates
COPY samples ./samples
COPY app.py .

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data/batches \
    && chown -R appuser:appuser /data
USER appuser

EXPOSE 8000

CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "2", "--threads", "4", "--timeout", "120", "app:app"]
