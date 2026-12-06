FROM python:3.13.5-slim-bookworm

LABEL org.opencontainers.image.title="post-call-compliance-auditor"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    DB=/app/data/auditor.db \
    AUDITOR_DB=/app/data/auditor.db \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock ./
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.lock

COPY Makefile ./
COPY config ./config
COPY data ./data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data/cache /app/data/audio

EXPOSE 8000

ENTRYPOINT ["make"]
CMD ["run"]
