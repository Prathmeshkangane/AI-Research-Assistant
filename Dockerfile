# Web application image.  Embeddings are NOT baked in: mount ./embeddings (see docker-compose.yml).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/hf-cache

WORKDIR /app

# CPU-only PyTorch keeps the image small. For GPU inside Docker use a CUDA base image instead
# (needs NVIDIA Container Toolkit); for an RTX 3050 on Windows it is simpler to run the
# one-off embedding script on the host and only serve from Docker.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install torch --index-url ${TORCH_INDEX}

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

RUN useradd --create-home appuser && mkdir -p /hf-cache && chown -R appuser /app /hf-cache
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/healthz', timeout=4).status == 200 else 1)"

# ONE worker: the BGE model and FAISS index are loaded per worker (RAM), and the in-memory
# rate limiter is per worker.  Threads give concurrency.  --timeout 300 because the research
# agent makes ~7 LLM calls (gunicorn's default 30 s would kill it).
CMD ["gunicorn", "-w", "1", "--threads", "4", "--timeout", "300", "-b", "0.0.0.0:5000", "app:app"]
