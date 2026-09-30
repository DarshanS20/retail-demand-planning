# This Dockerfile is intentionally consumed by docker compose using named targets.
# Use `docker compose up --build`, not `docker build`/`docker run`, to run the app.
FROM python:3.11-slim AS python-base

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

WORKDIR /app


FROM python-base AS api

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src ./src
COPY scripts ./scripts

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]


FROM api AS artifacts

COPY requirements-artifacts.txt .
RUN pip install --no-cache-dir -r requirements-artifacts.txt

CMD ["python", "scripts/bootstrap_local_db.py"]

FROM python-base AS dashboard

COPY requirements-dashboard.txt .
RUN pip install --no-cache-dir -r requirements-dashboard.txt

COPY dashboard ./dashboard
COPY src ./src

VOLUME ["/app/artifacts"]

EXPOSE 8501

CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501"]


FROM python-base AS mlflow

RUN pip install --no-cache-dir mlflow==2.19.0 psycopg2-binary==2.9.9

EXPOSE 5000


FROM ollama/ollama AS ollama

COPY docker/ollama-entrypoint.sh /usr/local/bin/ollama-entrypoint.sh

ENTRYPOINT ["/bin/sh", "/usr/local/bin/ollama-entrypoint.sh"]


FROM python-base AS compose-only

CMD ["python", "-c", "print('Use docker compose up --build to run this project. The runnable images are named Dockerfile targets used by docker-compose.yml.')"]
