# BOA GPU Reranker

FastAPI service for English and Amharic cross-encoder reranking. Both models are
loaded once on startup and all model inference runs on the configured NVIDIA GPU.
The tokenizer and HTTP handling remain CPU work by design.

## API

- `GET /health`
- `POST /rerank`

GPU inference is serialized to prevent two models from competing for memory.
The waiting queue is bounded and requests are rejected with `503` when the
configured queue timeout is exceeded.

## GPU host prerequisites

Install:

1. A compatible NVIDIA driver.
2. Docker Engine and Docker Compose v2.
3. NVIDIA Container Toolkit configured for Docker.

Verify the host and container runtime:

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:13.0.1-base-ubuntu24.04 nvidia-smi
docker compose version
```

## Configure

```bash
cd /path/to/reranker_server
cp .env.example .env
openssl rand -hex 32
```

Put the generated value in `RERANKER_API_KEY`. Do not use the example value.
For production, pin reviewed Hugging Face commit hashes in
`RERANKER_REVISION_EN` and `RERANKER_REVISION_AM`.

The default bind address is `127.0.0.1`. To make the service reachable on the
server's private network, export the private interface address before starting:

```bash
export RERANKER_BIND_ADDRESS=10.9.15.137
```

Do not set `RERANKER_ALLOW_UNAUTHENTICATED=true` unless access is restricted by
another trusted authentication layer.

## Deploy

```bash
docker compose build --pull
docker compose up -d
docker compose ps
docker compose logs -f reranker
```

The first startup downloads both models to the persistent
`huggingface_cache` volume and can take several minutes.

Verify that PyTorch and both models use CUDA:

```bash
docker compose exec reranker python -c \
  'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
curl -fsS http://127.0.0.1:8001/health
nvidia-smi
```

The health response must report `"status":"ready"`, `"device":"cuda"`, and
`"cuda_available":true`.

## Test reranking

```bash
set -a
. ./.env
set +a

curl --fail http://127.0.0.1:8001/rerank \
  -H "Authorization: Bearer ${RERANKER_API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Tell me about Bank of Abyssinia",
    "documents": [
      "Bank of Abyssinia provides commercial banking services.",
      "This document describes an unrelated topic."
    ],
    "language": "en"
  }'
```

The response contains one numeric score for every document, in the original
order.

## Configure the chatbot

```dotenv
ENABLE_RERANKER=true
RERANKER_PROVIDER=remote
REMOTE_RERANKER_BASE_URL=http://10.9.15.137:8001
REMOTE_RERANKER_TIMEOUT_SECONDS=30
REMOTE_RERANKER_API_KEY=the-same-generated-secret
```

Recreate the chatbot API container:

```bash
docker compose -f docker-compose.prod.yml up -d --build api
docker compose -f docker-compose.prod.yml logs -f api
```

## Operations

Watch GPU memory and service logs:

```bash
watch -n 2 nvidia-smi
docker compose logs --tail=200 -f reranker
```

If the two reranker models and another service such as vLLM do not fit in GPU
memory, use separate GPUs with `CUDA_VISIBLE_DEVICES`, move a model to another
service, or reduce competing services' memory allocations. Do not add Uvicorn
workers: every worker would load another copy of both models into GPU memory.

Update and roll back with an explicitly versioned source revision or image tag;
the model cache volume survives container recreation.
