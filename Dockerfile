FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend/src:/app/frontend

COPY pyproject.toml ./
COPY backend ./backend
COPY frontend ./frontend
COPY scripts/start_server.sh ./scripts/start_server.sh

RUN pip install --no-cache-dir "certifi>=2024.0" && chmod +x /app/scripts/start_server.sh && mkdir -p /app/runs

VOLUME ["/app/runs"]
EXPOSE 8080

CMD ["/app/scripts/start_server.sh"]
