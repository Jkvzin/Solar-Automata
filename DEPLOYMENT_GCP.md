# Google Cloud Run Distributed Deployment Guide
## LuminaPV Two-Node Optical Inspection Backend

This document details the complete, step-by-step production deployment workflow for the LuminaPV distributed architecture on **Google Cloud Run**, covering containerized microservice orchestration, Redis/SQS async Work Queue connectivity, end-to-end security (OAuth 2.0, TLS/HTTPS, AES-256-GCM, RBAC, `X-Internal-Service-Token`), and authenticated smoke testing.

---

## 1. Architectural Topology on Google Cloud

> 📄 **Related Technical Documentation:**
> - **[docs/entrega_5_relatorio_final.md](docs/entrega_5_relatorio_final.md)** — Consolidated Delivery 4/5 distributed architecture, security model, reliable queue recovery, and calibrated AI metrics.
> - **[docs/roteiro_demonstracao_entrega_5.md](docs/roteiro_demonstracao_entrega_5.md)** — Reproducible Delivery 5 demonstration runbook and zero-loss failover simulation.

```text
[ Web Browser Client ]
          │
          │ HTTPS (Public Port 443, TLS 1.2/1.3, OAuth 2.0 + Bearer JWT)
          ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Cloud Run Service 1: `luminapv-gateway` (Node 1)                       │
│ - Ingress: All (Publicly accessible, TLS terminated by Cloud Run)      │
│ - Serves: LuminaPV Console (`frontend/`) & Static Assets               │
│ - Auth/Security: JWT + OAuth2 + RBAC + Anti-IDOR + AES-256-GCM         │
│ - Ingests: POST /api/v1/analyze/bulk -> HTTP 202 + SQS/Redis WorkQueue │
│ - Persistence: AWS S3 (`users/{user_id}/`, SSE-AES256) & Redis State   │
└────────────────────────────────────────────────────────────────────────┘
          │
          │ Shared Redis (`$REDIS_URL`) + AWS SQS (`$AWS_SQS_QUEUE_URL`)
          │ + Internal REST (`$WORKER_SERVICE_URL` + `X-Internal-Service-Token`)
          ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Cloud Run Service 2: `luminapv-worker` (Node 2)                        │
│ - Ingress: Internal / IAM-protected                                    │
│ - Compute: 2 vCPU, 2 GiB RAM (OpenCV / SciPy / PyTorch YOLOv8-cls)     │
│ - Consumes: AWS SQS / Redis Reliable Queue (`LMOVE` + Reaper + DLQ)    │
│ - Pipeline: CLAHE + Homography -> Letterbox 224x224 -> Batch YOLO      │
│   (`YOLO_DEFECT_THRESHOLD=0.68`) -> 2-Pass Spatial 6x24 -> Active Lrn. │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Prerequisites & Cloud Setup

### 2.1 Install Google Cloud CLI & Authenticate
Ensure `gcloud` CLI is installed and configured:

```bash
# Login to Google Cloud
gcloud auth login

# Set your active Google Cloud Project ID
PROJECT_ID="your-gcp-project-id"
REGION="us-central1"

gcloud config set project $PROJECT_ID
gcloud config set run/region $REGION
```

### 2.2 Enable Required Google Cloud APIs
Enable Cloud Run, Cloud Build, and Artifact Registry:

```bash
gcloud services enable \
    run.googleapis.com \
    artifactregistry.googleapis.com \
    cloudbuild.googleapis.com
```

### 2.3 Create Artifact Registry Docker Repository
```bash
gcloud artifacts repositories create luminapv-repo \
    --repository-format=docker \
    --location=$REGION \
    --description="Docker repository for LuminaPV microservices"
```

### 2.4 Required Shared State & Security Secrets (`LUMINAPV_ENV=production`)
Because LuminaPV runs an asynchronous **Work Queue** architecture, both `luminapv-gateway` and `luminapv-worker` must share the same Redis state store (`REDIS_URL` — e.g., Google Cloud Memorystore for Redis via Serverless VPC Access, or managed TLS Redis) and, when cloud persistence is enabled, the same AWS S3 bucket and SQS queue (`AWS_INGESTION_ENABLED=true`, `AWS_S3_BUCKET`, `AWS_SQS_QUEUE_URL`).

> **Mandatory Production Security Guard (`node1_gateway/security.py`):** When `LUMINAPV_ENV=production`, the gateway enforces strict startup validation (`validate_production_security_config`) and refuses to boot unless **all three** secrets below are explicitly configured (not dev defaults) with **at least 32 characters (`>= 32` chars)** each:
> - `JWT_SECRET_KEY` (`>= 32` chars) — HS256 JWT signing key.
> - `DATA_ENCRYPTION_KEY` (`>= 32` chars) — Master secret used for **AES-256-GCM (`AESGCM`)** at-rest encryption of OAuth tokens and sensitive user fields.
> - `INTERNAL_SERVICE_TOKEN` (`>= 32` chars) — Shared secret sent via `X-Internal-Service-Token` between `node1_gateway` and `node2_worker`.

```bash
# Example strong secret generation (64 hex characters each)
export REDIS_URL="rediss://default:<REDIS_PASSWORD>@<REDIS_HOST>:6379/0"
export AWS_S3_BUCKET="dataset-paineis-solares-joaoguilherme-joaovictor-gustavo-2026"
export AWS_SQS_QUEUE_URL="https://sqs.us-east-2.amazonaws.com/058835009582/fila-imagens-paineis-solares"
export JWT_SECRET_KEY="$(openssl rand -hex 32)"
export DATA_ENCRYPTION_KEY="$(openssl rand -hex 32)"
export INTERNAL_SERVICE_TOKEN="$(openssl rand -hex 32)"
```

---

## 3. Step 1: Build & Deploy Node 2 (CV Worker) First

Node 2 must be deployed first so its generated Cloud Run HTTPS URL can be captured and injected into Node 1.

### 3.1 Build and Push Node 2 Worker Image
From the repository root:

```bash
gcloud builds submit ./node2_worker \
    --tag $REGION-docker.pkg.dev/$PROJECT_ID/luminapv-repo/node2-worker:latest
```

### 3.2 Deploy Node 2 Worker on Cloud Run
Deploy with adequate memory, CPU, shared `REDIS_URL`, AWS Work Queue variables, and `INTERNAL_SERVICE_TOKEN`:

```bash
gcloud run deploy luminapv-worker \
    --image $REGION-docker.pkg.dev/$PROJECT_ID/luminapv-repo/node2-worker:latest \
    --platform managed \
    --region $REGION \
    --cpu 2 \
    --memory 2Gi \
    --min-instances 1 \
    --concurrency 10 \
    --timeout 120s \
    --set-env-vars "LUMINAPV_ENV=production,REDIS_URL=$REDIS_URL,INTERNAL_SERVICE_TOKEN=$INTERNAL_SERVICE_TOKEN,AWS_INGESTION_ENABLED=true,AWS_DEFAULT_REGION=us-east-2,AWS_S3_BUCKET=$AWS_S3_BUCKET,AWS_SQS_QUEUE_URL=$AWS_SQS_QUEUE_URL,YOLO_DEFECT_THRESHOLD=0.68,ACTIVE_LEARNING_ENABLED=true,ACTIVE_LEARNING_MIN_CONF=0.50,ACTIVE_LEARNING_MAX_CONF=0.75,TASK_PROCESSING_TIMEOUT_SECONDS=60,MAX_TASK_RETRIES=3,REAPER_INTERVAL_SECONDS=4.0" \
    --allow-unauthenticated
```

> **Note on Background Consumers & Security**: Setting `--min-instances 1` keeps the Competing Consumer and Leader Orphan Task Reaper active on Cloud Run. For zero-trust private deployments (without `--allow-unauthenticated`), see Section 5 below. Prefer Google Secret Manager (`--set-secrets`) over plain `--set-env-vars` for sensitive credentials in production.

### 3.3 Capture and Export the Generated Worker HTTPS URL
Capture the dynamic service URL assigned by Google Cloud Run:

```bash
# Linux / macOS / Cloud Shell:
export WORKER_SERVICE_URL=$(gcloud run services describe luminapv-worker \
    --region $REGION \
    --format='value(status.url)')

echo "Worker deployed at: $WORKER_SERVICE_URL"
```

In Windows PowerShell:
```powershell
$WORKER_SERVICE_URL = (gcloud run services describe luminapv-worker `
    --region $REGION `
    --format='value(status.url)')

Write-Host "Worker deployed at: $WORKER_SERVICE_URL"
```

---

## 4. Step 2: Build & Deploy Node 1 (API Gateway)

Now build and deploy Node 1, injecting `$WORKER_SERVICE_URL`, `$REDIS_URL`, AWS SQS/S3 variables, and the production security keys (`>= 32` chars).

### 4.1 Build and Push Node 1 Gateway Image
From the repository root (including `frontend/`, `luminapv-el-console.html`, and `fixtures/`):

```bash
docker build -f node1_gateway/Dockerfile -t $REGION-docker.pkg.dev/$PROJECT_ID/luminapv-repo/node1-gateway:latest .
docker push $REGION-docker.pkg.dev/$PROJECT_ID/luminapv-repo/node1-gateway:latest
```

### 4.2 Deploy Node 1 Gateway with Work Queue & Security Variables
```bash
gcloud run deploy luminapv-gateway \
    --image $REGION-docker.pkg.dev/$PROJECT_ID/luminapv-repo/node1-gateway:latest \
    --platform managed \
    --region $REGION \
    --cpu 1 \
    --memory 1Gi \
    --concurrency 80 \
    --timeout 90s \
    --allow-unauthenticated \
    --set-env-vars "WORKER_SERVICE_URL=$WORKER_SERVICE_URL,REDIS_URL=$REDIS_URL,AWS_INGESTION_ENABLED=true,AWS_DEFAULT_REGION=us-east-2,AWS_S3_BUCKET=$AWS_S3_BUCKET,AWS_SQS_QUEUE_URL=$AWS_SQS_QUEUE_URL,LUMINAPV_ENV=production,LUMINAPV_HTTPS_ENABLED=true,AUTH_STORAGE_BACKEND=s3,AUTH_ENFORCE_PROTECTED_ROUTES=true,JWT_SECRET_KEY=$JWT_SECRET_KEY,DATA_ENCRYPTION_KEY=$DATA_ENCRYPTION_KEY,INTERNAL_SERVICE_TOKEN=$INTERNAL_SERVICE_TOKEN,ALLOWED_ORIGINS=https://your-console-domain,OAUTH_REDIRECT_BASE_URL=https://your-console-domain"
```

### 4.3 Obtain the Public LuminaPV Console URL
```bash
CONSOLE_URL=$(gcloud run services describe luminapv-gateway \
    --region $REGION \
    --format='value(status.url)')

echo "LuminaPV Optical Inspection Console is live at: $CONSOLE_URL"
```

Open `$CONSOLE_URL` in any modern web browser to access the live console.

---

## 5. Enterprise Service-to-Service IAM Authentication (Optional)

In academic or enterprise zero-trust configurations, Node 2 should reject all public traffic and only accept authenticated requests signed by Node 1's Service Account (in addition to `X-Internal-Service-Token`).

### 5.1 Create a Dedicated Gateway Service Account
```bash
gcloud iam service-accounts create luminapv-gateway-sa \
    --display-name="LuminaPV API Gateway Service Account"
```

### 5.2 Grant Cloud Run Invoker Role on Node 2 Worker
```bash
gcloud run services add-iam-policy-binding luminapv-worker \
    --region $REGION \
    --member="serviceAccount:luminapv-gateway-sa@$PROJECT_ID.iam.gserviceaccount.com" \
    --role="roles/run.invoker"
```

### 5.3 Redeploy Node 2 with Ingress Restricted & No Public Access
```bash
gcloud run services update luminapv-worker \
    --region $REGION \
    --no-allow-unauthenticated \
    --ingress internal-and-cloud-load-balancing
```

### 5.4 Attach the Service Account to Node 1 Gateway
```bash
gcloud run services update luminapv-gateway \
    --region $REGION \
    --service-account "luminapv-gateway-sa@$PROJECT_ID.iam.gserviceaccount.com"
```

---

## 6. Verification and Smoke Testing

### 6.1 Test Gateway Health & Detailed Observability Endpoints
```bash
curl -i "$CONSOLE_URL/health"
curl -s "$CONSOLE_URL/api/v1/health/detailed"
```
Expected `/health` output:
```json
{
  "status": "healthy",
  "service": "node1_gateway",
  "worker_service_url": "https://luminapv-worker-...",
  "worker_connectivity": "connected"
}
```

### 6.2 Test Authenticated Bulk Ingestion & Async Batch Polling via CLI
Because Section 4.2 enables `AUTH_ENFORCE_PROTECTED_ROUTES=true`, authenticate first to obtain a Bearer JWT token before invoking `POST /api/v1/analyze/bulk`:

```bash
# 1. Authenticate and capture Bearer JWT token
TOKEN=$(curl -s -X POST "$CONSOLE_URL/api/auth/login" \
    -H "Content-Type: application/json" \
    -d '{"email":"operador@luminapv.local","password":"LuminaPV@2026"}' \
    | python3 -c "import sys, json; print(json.load(sys.stdin)['access_token'])")

# 2. Submit bulk inspection batch (returns HTTP 202 Accepted + batch_id)
BATCH_ID=$(curl -s -X POST "$CONSOLE_URL/api/v1/analyze/bulk" \
    -H "Authorization: Bearer $TOKEN" \
    -F "files=@tests/fixtures/scan_module_6x10_pass.png" \
    -F "files=@tests/fixtures/scan_module_6x12_fail.png" \
    | python3 -c "import sys, json; print(json.load(sys.stdin)['batch_id'])")

echo "Submitted batch: $BATCH_ID"

# 3. Poll consolidated batch result until status == COMPLETED
curl -s "$CONSOLE_URL/api/v1/batches/$BATCH_ID" \
    -H "Authorization: Bearer $TOKEN"
```

---

## 7. Teardown and Resource Cleanup
To prevent ongoing charges after validation:

```bash
# Delete Cloud Run services
gcloud run services delete luminapv-gateway --region $REGION --quiet
gcloud run services delete luminapv-worker --region $REGION --quiet

# Delete Artifact Registry repository
gcloud artifacts repositories delete luminapv-repo --location $REGION --quiet
```
