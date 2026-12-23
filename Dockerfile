FROM python:3.12-slim AS dependencies

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=dependencies /install /usr/local
COPY app ./app
USER app

EXPOSE 8000 8001 8002
