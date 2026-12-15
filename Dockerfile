FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

COPY __init__.py api_config.py metrics.py ./
COPY contestAI/__init__.py contestAI/app.py contestAI/chat_logger.py contestAI/contest_client.py contestAI/log_route.py contestAI/rate_limiter.py contestAI/session_agent.py contestAI/session_chat_route.py contestAI/session_store.py ./contestAI/

RUN useradd --create-home --shell /bin/bash appuser
USER appuser

EXPOSE 8000

CMD ["sh", "-c", "exec python -m uvicorn contestAI.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
