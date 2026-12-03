FROM python:3.12-slim

# LightGBM needs OpenMP at runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY service/ service/
COPY scripts/ scripts/
COPY app/ app/
COPY reports/ reports/
COPY forecasts/ forecasts/

ENV PYTHONUNBUFFERED=1 PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn service.api:app --host 0.0.0.0 --port ${PORT}"]
