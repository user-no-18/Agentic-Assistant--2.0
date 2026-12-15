# Deployment Guide (Portable Docker + Microsoft Azure)

This service has two entrypoints:
- **`contestAI/app.py` (Recommended for Production):** Slim session-chat backend (~41 MB baseline RAM, no ChromaDB/LangChain).
- **`server.py` (Local full dev server):** Includes legacy `RAG/` (`/api/upload`, `/api/ask`, `/api/chat`) and `contestAI/` routes.

---

## 1. Local Docker Test (Runs Identically Anywhere)

```bash
docker build -t erithx-advisor:latest .
docker run --rm -p 8000:8000 \
  -e CONTEST_SERVICE_BASE_URL="https://erithx.dev" \
  -e GROQ_API_KEY="gsk_..." \
  -e GROQ_FALLBACK_KEY="gsk_..." \
  -e ALLOWED_ORIGINS="http://localhost:3000,https://erithx.dev" \
  erithx-advisor:latest
```

Verify probes:
- `GET /health` → `200 OK` (`{"status":"ok", ...}`)
- `GET /health/ready` → `200 OK` when `GROQ_API_KEY` and `CONTEST_SERVICE_BASE_URL` are set (`503` otherwise)

---

## 2. Azure Container Apps (Recommended for Student Pack)

To avoid paying ~$5/mo for Azure Container Registry, push your image to **GitHub Container Registry (`ghcr.io`)** for free and deploy from there:

```bash
# 1. Create resource group + Container Apps environment (pick a region near your users/DB)
az group create --name erithx-rg --location centralindia
az containerapp env create --name erithx-env --resource-group erithx-rg --location centralindia

# 2. Deploy slim container (0.25 vCPU, 0.5 GiB RAM, scale-to-zero)
az containerapp create \
  --name erithx-chat-api \
  --resource-group erithx-rg \
  --environment erithx-env \
  --image ghcr.io/<your-github-user>/erithx-advisor:latest \
  --target-port 8000 \
  --ingress external \
  --cpu 0.25 --memory 0.5Gi \
  --min-replicas 0 --max-replicas 1 \
  --secrets groq-primary="gsk_..." groq-fallback="gsk_..." \
  --env-vars \
    CONTEST_SERVICE_BASE_URL="https://erithx.dev" \
    ALLOWED_ORIGINS="https://erithx.dev" \
    GROQ_API_KEY=secretref:groq-primary \
    GROQ_FALLBACK_KEY=secretref:groq-fallback \
    ENVIRONMENT="production" \
    DISABLE_DOCS="true"
```

### Health Probes in Azure Container Apps
- **Liveness / Startup:** HTTP `GET /health` on port `8000`
- **Readiness:** HTTP `GET /health/ready` on port `8000`

---

## 3. Azure App Service (Alternative)

If deploying directly without Docker (or via App Service for Containers):
- **Startup command:**
  ```bash
  python -m uvicorn contestAI.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
  ```
- **App Settings:** Set `CONTEST_SERVICE_BASE_URL`, `GROQ_API_KEY`, `GROQ_FALLBACK_KEY`, `ALLOWED_ORIGINS`, and `WEBSITES_PORT=8000`.

---

## 4. Important Production Notes
- **Keep `--workers 1` (`max-replicas 1`):** `SessionStore` and `DailyRateLimiter` are currently in-memory; multiple workers/replicas would split session cache and daily quotas.
- **Scale-to-zero behavior:** With `--min-replicas 0`, idle containers sleep (near $0 cost) and reset RAM on wake-up. Set `--min-replicas 1` (or move state to Redis later) if sessions must survive idle periods.
- **Never deploy `.env`:** `.dockerignore` and `.gitignore` exclude `.env` files automatically.
