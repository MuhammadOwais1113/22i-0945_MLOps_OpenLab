FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY src src
COPY tests tests
COPY tools tools
COPY pytest.ini .
COPY data/nvda.csv.dvc data/nvda.csv.dvc
COPY dvc_storage dvc_storage
RUN useradd --uid 10001 --create-home app && mkdir -p /state /evidence && chown app:app /state /evidence
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python", "-m", "nvda.api"]
