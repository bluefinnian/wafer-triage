# Wafer map triage service: CPU only, no GPU, no internet access needed at run time.
#   docker build -t wafer-triage .
#   docker run -p 8000:8000 -v $PWD/data:/data wafer-triage                     # web API on port 8000
#   docker run -v $PWD/data:/data wafer-triage python drop_folder.py --in /data/in --out /data/out
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 WT_ENGINE=numpy WT_DB=/data/history.sqlite WT_NO_REVIEW=1
WORKDIR /app
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt
COPY src/ src/
COPY models/final/ models/final/
RUN useradd --create-home --uid 10001 triage && mkdir -p /data && chown triage /data
USER triage
WORKDIR /app/src
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
