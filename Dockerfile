FROM python:3.14-slim
WORKDIR /app
COPY requirements/backend.txt requirements/constraints.txt ./requirements/
RUN pip install --no-cache-dir -r requirements/backend.txt -c requirements/constraints.txt \
    && useradd --create-home zeroauth && mkdir /data && chown zeroauth /data
COPY backend/ ./backend/
COPY zeroauth_crypto/ ./zeroauth_crypto/
COPY frontend/data/benchmark_results.json ./frontend/data/
ENV DATABASE_PATH=/data/zeroauth.db FLASK_RUN_HOST=0.0.0.0 PYTHONDONTWRITEBYTECODE=1
USER zeroauth
EXPOSE 5000
CMD ["python", "-m", "backend.app"]
