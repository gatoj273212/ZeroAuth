FROM python:3.14-slim
WORKDIR /app
COPY requirements-backend.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements-backend.txt -c constraints.txt \
    && useradd --create-home zeroauth && mkdir /data && chown zeroauth /data
COPY backend/ ./backend/
COPY zeroauth_crypto/ ./zeroauth_crypto/
COPY benchmark_results.json ./
ENV DATABASE_PATH=/data/zeroauth.db FLASK_RUN_HOST=0.0.0.0 PYTHONDONTWRITEBYTECODE=1
USER zeroauth
EXPOSE 5000
CMD ["python", "-m", "backend.app"]
