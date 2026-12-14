# Solar-Automata ⚡🔬
### Distributed Optical Inspection & Electroluminescence (EL) Diagnostic Platform for Photovoltaic Modules

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-5C3EE8.svg?logo=opencv)](https://opencv.org/)
[![SciPy](https://img.shields.io/badge/SciPy-1.12+-8CAAE6.svg?logo=scipy)](https://scipy.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg?logo=docker)](https://www.docker.com/)
[![Google Cloud Run](https://img.shields.io/badge/GCP-Cloud_Run-4285F4.svg?logo=googlecloud)](https://cloud.google.com/run)
[![Tests Passing](https://img.shields.io/badge/tests-126%2F126%20passing-brightgreen.svg)]()
[![Status](https://img.shields.io/badge/status-production--ready-success.svg)]()

**Solar-Automata** is a high-performance, distributed computer vision platform designed for automated optical quality assurance (QA) and electroluminescence (EL) diagnostic inspection of solar photovoltaic (PV) modules.

Combining a TLS reverse proxy, an asynchronous API gateway with OAuth 2.0/RBAC/AES-256-GCM security and observability, reliable work-queue orchestration with automatic failover and DLQ, calibrated `YOLOv8-cls` computer vision worker nodes with Active Learning, and an industrial-grade workstation console (**LuminaPV Console**), the system automatically detects crystalline silicon defects—including micro-cracks, inactive finger grids, hot-spots, cell delamination, and dead cells—without manual intervention.

---

## 📑 Table of Contents

- [System Architecture & Topology](#1-system-architecture--topology)
- [Key Innovations & Technical Capabilities](#2-key-innovations--technical-capabilities)
- [Workspace & Repository Layout](#3-workspace--repository-layout)
- [Quickstart: Local Deployment](#4-quickstart-local-deployment)
  - [Option A: Docker Compose (Recommended)](#option-a-docker-compose-recommended)
  - [Option B: Native Python Execution](#option-b-native-python-execution)
- [REST API Reference & Data Contracts](#5-rest-api-reference--data-contracts)
- [Automated Testing & Verification](#6-automated-testing--verification)
- [Industrial Frontend Console (LuminaPV)](#7-industrial-frontend-console-luminapv)
- [Google Cloud Run Deployment](#8-google-cloud-run-deployment)
- [AWS & OAuth 2.0 Deployment (Google / GitHub)](#81-aws--oauth-20-deployment-google--github)
- [Distributed Systems Architecture (Entregas 3, 4 & 5)](#9-distributed-systems-architecture-entregas-3-4--5)
- [EL Hardware & Inspection Principles](#10-el-hardware--inspection-principles)
- [License & Credits](#11-license--credits)

---

## 1. System Architecture & Topology

Solar-Automata (**LuminaPV**) is engineered around an asynchronous, fault-tolerant distributed microservices architecture combining secure client access (TLS + OAuth 2.0 + RBAC + AES-256-GCM), reliable work-queue orchestration (`LMOVE` + *Orphan Task Reaper* + DLQ), Redis-backed coordination/replication, AWS S3/SQS integration, structured observability (`X-Correlation-ID`), and a calibrated `YOLOv8-cls` + Active Learning inference pipeline.

```mermaid
flowchart TB
    Browser["Browser / LuminaPV Console (OAuth 2.0 + Observability + Active Learning Review)"]
    TLS["TLS 1.2/1.3 Reverse Proxy (luminapv-tls-proxy: 80->443 + Security Headers)"]
    Gateway["Node 1: node1_gateway (gateway.luminapv.local:8080 - RBAC + AES-256-GCM + Correlation-ID)"]
    Redis["Redis State Store (state.luminapv.local:6379 - Discovery, Leases, Lua Locks, Reliable Queue/DLQ, RYW Cache, Logs)"]
    AWS["AWS S3 (users/user_id/, SSE-AES256, active_learning/) & AWS SQS"]
    Worker1["Node 2: worker-1.luminapv.local:8001 (Host 8001 - LEADER: Competing Consumer + Reaper)"]
    Worker2["Node 2: worker-2.luminapv.local:8001 (Host 8002 - FOLLOWER: Competing Consumer)"]
    CV["CV/AI Engine: CLAHE + Homografia -> Divisor Adaptativo MBB/Half-Cut -> Letterbox 224x224 -> Batch YOLOv8-cls Thread-Safe (0.68) -> Espacial 2-Passos -> Active Learning Review"]

    Browser -->|"HTTPS + OAuth2 + Bearer JWT"| TLS
    TLS --> Gateway
    Gateway -->|"Auth, RBAC, Queue, Batch State & Logs"| Redis
    Gateway -->|"Raw Uploads, User Partitions & Tasks"| AWS
    Gateway -.->|"Internal REST (X-Internal-Service-Token)"| Worker1
    Gateway -.->|"Internal REST (X-Internal-Service-Token)"| Worker2
    AWS -->|"SQS Long Polling"| Worker1
    AWS -->|"SQS Long Polling"| Worker2
    Redis -->|"LMOVE processing / Heartbeat / RYW"| Worker1
    Redis -->|"LMOVE processing / Heartbeat / RYW"| Worker2
    Worker1 --> CV
    Worker2 --> CV
    CV -->|"Uncertain Crops (0.50-0.75) + manifest sharded"| AWS
```

```text
┌──────────────────────────────────────────────────────────────────────────────────┐
│                 Browser / LuminaPV Diagnostic Console (frontend/)                │
│     OAuth 2.0 (GitHub/Google) • Cluster Topology • Health, Metrics & Logs        │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │
          HTTPS (TLS 1.2/1.3 + HSTS + X-Correlation-ID + RBAC + Bearer JWT)
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│             NODE 1: API Gateway & Orchestrator (gateway.luminapv.local)          │
│  - Internal Port: 8080 (behind luminapv-tls-proxy 443) | Security Headers & CORS │
│  - Auth: PBKDF2-SHA256 + OAuth 2.0 (PKCE/state) + Redis JTI Revocation Blacklist │
│  - Security: RBAC + Anti-IDOR + AES-256-GCM (AESGCM) at rest + SSE-S3 (AES256)   │
│  - Ingestion: POST /api/v1/analyze/bulk -> HTTP 202 + poll_url (Work Queue)      │
│  - User Partitioning: users/{user_id}/scans, reports, batches                    │
│  - Observability: X-Correlation-ID, /health/detailed, /metrics & /logs/recent    │
└──────────────────┬───────────────────────────────────────────────┬───────────────┘
                   │                                               │
                   ▼                                               ▼
┌─────────────────────────────────────────┐   ┌────────────────────────────────────┐
│  REDIS STATE (state.luminapv.local:6379)│   │  AWS S3 & SQS (Ports & Adapters)   │
│  - Discovery: luminapv:services:*       │   │  - S3 raw_uploads/ & users/{uid}/  │
│  - Leader Lease: luminapv:leader NX     │   │  - S3 active_learning/uncertain_*  │
│  - Locks Lua: luminapv:active_locks     │   │  - SQS Work Queue & Audit Events   │
│  - Reliable Queue (LMOVE):              │   │    (VisibilityTimeout + DLQ)       │
│    luminapv:queue:tasks ->              │   └──────────────────┬─────────────────┘
│    luminapv:queue:processing:{node} ->  │                      │
│    luminapv:queue:dlq                   │                      │
│  - RYW Cache: luminapv:replica:module:  │                      │
│    <content_sha256>:yolo=<0|1>          │                      │
│  - Logs/Metrics: luminapv:logs:recent   │                      │
└──────────────────┬──────────────────────┘                      │
                   └──────────────────────┬──────────────────────┘
                                          │ Competing Consumers + Orphan Task Reaper
                                          ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│        NODE 2: Computer Vision Worker Replicas (service://luminapv-vision-worker)│
│  - worker-1.luminapv.local:8001 (Host 8001, LEADER)                              │
│  - worker-2.luminapv.local:8001 (Host 8002, FOLLOWER)                            │
│  - CLAHE + 4-Line Hull Homography -> Adaptive Grid Segmentation (Full & Half-Cut)│
│  - Isotropic letterbox_square_pad (224x224) -> Batch YOLOv8-cls (th=0.68)        │
│  - 2-Pass Spatial Grid Consistency 6x24 (central busbar cols // 2)               │
│  - Async ActiveLearningCollector (0.50 <= P <= 0.75) + Radiometric Fine-Tuning   │
│  - Primary-Backup replication & Read-Your-Writes cache (model_sha256 validated)  │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Key Innovations & Technical Capabilities

### 🔍 Pure Dynamic Grid Topology Inference
- **Zero hardcoded dimensions**: Adapts seamlessly to standard ($6\times10$, $6\times12$), half-cut ($12\times10$, $12\times12$, $6\times20$, $6\times24$), and isolated single-cell ($1\times1$ TTA) topologies without manual configuration.
- **Sobel & Luminescence Valley Projections**: Computes horizontal and vertical gradient projection profiles combined with intensity valley extraction using `scipy.signal.find_peaks` with dynamic prominence thresholds and central busbar trimming.

### 📐 Perspective Homography Rectification
- Robust 3-stage quadrilateral contour estimation (adaptive thresholding, Convex Hull 4-line decomposition, and Multi-Otsu) detects tilted, skewed, or dark-border solar panels.
- Computes an optimal $3\times3$ homography matrix (`cv2.getPerspectiveTransform`) preserving native landscape/portrait orientation prior to cell slicing.

### ⚡ Zero-Disk In-Memory Processing, Calibrated Batch YOLOv8-cls & Active Learning
- Entire inspection cycle—from upload decoding to homography, cell segmentation, isotropic `letterbox_square_pad` (`224x224`), vectorized batch **YOLOv8-cls** inference (`best.pt`, `YOLO_DEFECT_THRESHOLD=0.68`), diagonal edge-energy crack support (`min(|Gx|, |Gy|)` + `MORPH_BLACKHAT` hairline recovery), 2-pass spatial consistency (`apply_spatial_grid_consistency`), and JSON serialization—executes in memory off the asyncio event loop (`asyncio.to_thread`).
- Uncertain cells in the gray zone (`0.50 <= P(defeituosa) <= 0.75`) are asynchronously isolated by `ActiveLearningCollector` into lossless PNGs and sharded manifests (`manifest.<NODE_ID>.jsonl`) for radiometric fine-tuning (`node2_worker/training/train_yolo_cls.py`).

### 🛡️ Strict Defect Classification & Decision Rules
Each sliced cell is evaluated via the trained **YOLOv8-cls** model (`boa` vs. `defeituosa`) with radiometric cross-validation and automatic heuristic fallback:
- **`defeituosa`**: Cell classified as defective by the calibrated YOLOv8-cls neural network (`best.pt`).
- **`micro-crack`**: Hairline crystalline fractures causing localized luminescence loss.
- **`dead`**: Completely inactive cell or disconnected wafer area (near-zero emission).
- **`hot-spot`**: Localized resistance anomalies exhibiting abnormal high-intensity emission.
- **`delamination`**: EVA/encapsulant degradation with diffuse edge decay.
- **`grid-fault`**: Broken busbar or interrupted finger electrodes.
- **`none`**: Structurally sound, nominal cell.

$$\text{Module Damage Percentage} = \left( \frac{\text{Defective Cells Count}}{\text{Total Cells Count}} \right) \times 100$$

$$\text{Inspection Verdict} = \begin{cases} \mathbf{FAIL}, & \text{if } \text{Damage} \ge 5.0\% \\ \mathbf{PASS}, & \text{if } \text{Damage} < 5.0\% \end{cases}$$

### 📊 Consolidated Batch Telemetry
The orchestrator aggregates module results into industrial metrics:
- `total_modules`: Total modules inspected in the batch.
- `defective_modules_count`: Quantity of modules flagged as `FAIL`.
- `batch_failure_percentage`: $\frac{\text{Defective Modules}}{\text{Total Modules}} \times 100$.
- `average_cell_degradation_percentage`: Average cell degradation across the entire batch.

---

## 3. Workspace & Repository Layout

```text
Solar-Automata/
├── .github/workflows/
│   └── ci.yml                         # GitHub Actions CI consolidation (126/126 unittest suite)
├── deploy/tls/                        # TLS 1.2/1.3 Nginx reverse proxy & dev cert generators
│   ├── Dockerfile
│   ├── entrypoint.sh
│   ├── nginx.conf
│   ├── generate_dev_certs.py
│   ├── generate_dev_certs.ps1
│   └── generate_dev_certs.sh
├── frontend/                          # Decoupled LuminaPV diagnostic console
│   ├── index.html                     # Semantic HTML5 workstation entry point
│   ├── css/
│   │   ├── variables.css              # Design tokens (VS Code Dark Technical palette)
│   │   ├── layout.css                 # Grid/Flexbox workstation layout & panels
│   │   └── components.css             # Buttons, badges, tables, modals, observability & cards
│   └── js/
│       ├── config.js                  # Global configuration, defect dictionary & helpers
│       ├── state.js                   # Reactive state, formatters, topology & logger
│       ├── api.js                     # REST ingestion, OAuth/auth, monitoring & CSV export
│       ├── charts.js                  # HiDPI canvas charts (sparkline & histogram)
│       ├── render.js                  # DOM rendering pipeline (viewport, plate, inspector)
│       └── app.js                     # Pan/zoom, events, shortcuts & boot sequence
│
├── node1_gateway/                     # API Gateway, Auth, Security, History & Observability (FastAPI)
│   ├── main.py                        # Bulk ingestion, work queue, DLQ admin, telemetry & proxies
│   ├── auth.py                        # Stateless JWT (HS256), PBKDF2-SHA256, OAuth 2.0, RBAC & JTI blacklist
│   ├── security.py                    # AES-256-GCM DataEncryptor, SecurityHeadersMiddleware & prod guards
│   ├── history.py                     # User-partitioned scan/batch history, S3 sync & pre-signed URLs
│   ├── observability.py               # Structured JSON logging, X-Correlation-ID & Prometheus/JSON metrics
│   ├── sqs_audit_consumer.py          # Async AWS SQS audit event consumer
│   ├── requirements.txt               # Gateway dependencies (fastapi, httpx, redis, boto3, cryptography)
│   └── Dockerfile                     # Production container spec
│
├── node2_worker/                      # Computer Vision Worker (FastAPI + OpenCV + YOLOv8-cls)
│   ├── main.py                        # REST endpoints, heartbeat registry, leader election, internal token & AL API
│   ├── cv_engine.py                   # CLAHE, homography, letterbox 224x224, threshold 0.68 & 2-pass spatial 6x24
│   ├── sqs_task_consumer.py           # Competing Consumer, Redis LMOVE reliable queue, Orphan Reaper, Lua & DLQ
│   ├── observability.py               # Worker structured logging, correlation propagation & stage metrics
│   ├── active_learning.py             # Async gray-zone (0.50-0.75) PNG & sharded manifest.jsonl collector
│   ├── training/
│   │   ├── __init__.py
│   │   └── train_yolo_cls.py          # Fine-tuning CLI with radiometric CLAHE/gamma/Gaussian noise augmentation
│   ├── models/best.pt                 # Trained YOLOv8-cls solar cell classification weights
│   ├── requirements.txt               # Worker dependencies (opencv, scipy, ultralytics, torch, redis)
│   └── Dockerfile                     # Production container spec (Debian + GL/X11 libs)
│
├── docs/                              # Centralized Technical Documentation & Delivery Reports
│   ├── README.md                      # Documentation index
│   ├── 01-relatorio-tecnico-final.md  # Delivery 5 Final Architecture, AI Calibration & Consolidated Report
│   ├── 02-roteiro-demonstracao-final.md # Delivery 5 reproducible demo & failover runbook
│   ├── 03-calibracao-modelo-yolo.md   # Precision-Recall / FPR threshold calibration curve on datasets/amostra
│   ├── 04-relatorio-entrega-4.md      # Dedicated Delivery 4 Report (Fault Tolerance, Security & Monitoring)
│   ├── 05-relatorio-entrega-3.md      # Delivery 3 Distributed Systems Report & Runbook
│   ├── 06-guia-implantacao-gcp.md     # Complete Google Cloud Run deployment manual
│   └── 07-especificacao-design-ui.md  # UI tokens & industrial design system specifications
│
├── scripts/
│   └── demo_entrega_5.py              # Automated Delivery 5 demo & failover orchestration CLI
│
├── fixtures/                          # Sample batch payloads & curated Delivery 5 demo pack
│   ├── luminapv-batch-sample.json     # Pre-analyzed batch dataset
│   └── demo_sample_pack/              # Curated 5-scenario EL sample pack + manifest.json + generator
│
├── tests/                             # Consolidated automated test suite (126 tests)
│   ├── fixtures/                      # Synthetic & real EL/PVEL reference imagery
│   │   ├── scan_module_6x10_pass.png
│   │   ├── scan_module_6x12_fail.png
│   │   ├── scan_module_12x10_fail.png
│   │   ├── scan_module_tilted_6x10.png
│   │   ├── Electroluminescence+(EL)+Testing+for+PV+Modules.webp
│   │   └── 04022_*_PVEL_opt.jpeg      # Real PVEL Half-Cut (20x6, 24x6), 5-Busbar MBB & LRF panels
│   ├── generate_test_modules.py       # Deterministic EL solar panel scan generator
│   ├── test_cv_engine.py              # 33 unit tests (CV, PVEL/MBB grid divider, _YOLO_LOCK, AL review -> training)
│   ├── test_api_integration.py        # 71 integration tests (isolated REDIS_URL, coordination, auth/OAuth, RBAC, TLS, Redis/S3 history, AL failover, SQS/DLQ, metrics)
│   ├── test_issue_51_fault_tolerance.py   # 8 tests (Lua atomic election, zero-loss queues/Reaper, RAM bounds, S3/DLQ)
│   ├── test_issue_52_security_hardening.py # 5 tests (prod secrets/admin, /logs/recent RBAC+PII, non-ASCII JWT, S3 auth)
│   ├── test_demo_entrega_5.py         # 6 tests (demo sample pack, zero-loss failover, Docker finally recovery, AL curation)
│   └── test_e2e_system_consolidation.py # 3 E2E tests (OAuth/RBAC, user batches/RYW, real failover/observability)
│
├── test_panel.py                      # Standalone CLI end-to-end panel diagnostic script
├── docker-compose.yml                 # Multi-container stack (Redis + 2 Workers + Gateway + TLS Proxy)
├── luminapv-el-console.html           # Legacy monolithic workstation (maintained for parity)
└── README.md                          # Project documentation
```

---

## 4. Quickstart: Local Deployment

### Option A: Docker Compose (Recommended)

Requires Docker and Docker Compose installed:

```bash
# Clone repository
git clone https://github.com/Jkvzin/Solar-Automata.git
cd Solar-Automata

# Build images and start services (Redis + 2 Workers + Gateway + TLS Proxy)
docker compose up --build -d

# Verify container health
docker compose ps

# View live aggregate logs
docker compose logs -f
```

#### Service Ports & Internal DNS Mapping

| Container / Service | Host Port | Internal DNS Alias (`.luminapv.local`) | Role |
| :--- | :--- | :--- | :--- |
| **`luminapv-tls-proxy`** | `http://localhost:80`, `https://localhost:443` | `tls.luminapv.local:443` | Nginx TLS 1.2/1.3 Reverse Proxy (HTTPS termination & security headers) |
| **`node1_gateway`** | `http://localhost:8080` | `gateway.luminapv.local:8080` | LuminaPV Web Console, Auth/OAuth2, RBAC, History, Work Queue & Observability |
| **`node2-worker-1`** | `http://localhost:8001` | `worker-1.luminapv.local:8001` | Vision Worker Replica 1 (Homography, Batch YOLOv8-cls, Leader/Reaper, Cache & AL) |
| **`node2-worker-2`** | `http://localhost:8002` | `worker-2.luminapv.local:8001` | Vision Worker Replica 2 (Homography, Batch YOLOv8-cls, Follower/Failover, Cache & AL) |
| **`luminapv-registry`** | `localhost:6379` | `state.luminapv.local:6379` / `redis.luminapv.local` | Distributed State Store (Discovery, Leases, Locks, Reliable Queue/DLQ, RYW Cache & Logs) |

#### Default Seeded Credentials (LuminaPV Console)
When accessing **[http://localhost:8080/](http://localhost:8080/)** (or **[https://localhost/](https://localhost/)** via TLS proxy), you can inspect batches anonymously (when `AUTH_ENFORCE_PROTECTED_ROUTES=false`) or authenticate with the pre-seeded administrator account:
- **E-mail:** `operador@luminapv.local`
- **Password:** `LuminaPV@2026`
- **Role:** `admin` (`Operador Chefe LuminaPV`)

> For a reproducible guided demonstration with failover simulation and curated EL fixtures, see **[docs/02-roteiro-demonstracao-final.md](docs/02-roteiro-demonstracao-final.md)** (`python scripts/demo_entrega_5.py --no-docker`).

To shut down the cluster:
```bash
docker compose down
```

---

### Option B: Native Python Execution

#### Prerequisites
- Python 3.11 or higher
- C/C++ compiler and OpenCV system dependencies (if running on Linux)

#### 1. Setup Virtual Environment & Dependencies
```bash
# Create and activate virtual environment
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

# Install dependencies for both nodes
pip install -r node2_worker/requirements.txt
pip install -r node1_gateway/requirements.txt
```

#### 2. Start Node 2 (CV Worker)
In your first terminal:
```bash
cd node2_worker
uvicorn main:app --host 0.0.0.0 --port 8001
```

#### 3. Start Node 1 (API Gateway)
In your second terminal:
```bash
cd node1_gateway

# Configure worker target URL
# Windows PowerShell:
$env:WORKER_SERVICE_URL="http://localhost:8001"
# Linux/macOS:
export WORKER_SERVICE_URL="http://localhost:8001"

uvicorn main:app --host 0.0.0.0 --port 8080
```

Access the UI at **[http://localhost:8080/](http://localhost:8080/)**.

---

## 5. REST API Reference & Data Contracts

### 🌐 Node 1: API Gateway (Port 8080 / TLS 443)

#### Bulk Inspection & Asynchronous Work Queue
- `POST /api/v1/analyze/bulk`: Ingests `multipart/form-data` uploads under key `"files"`, creates batch tracker (`luminapv:batch:{batch_id}`), persists raw uploads, publishes tasks to SQS/Redis reliable queue, and returns `HTTP 202 Accepted` with `batch_id`, `poll_url`, and `X-Correlation-ID`.
- `GET /api/v1/batches/{batch_id}`: Polls consolidated batch execution status (`QUEUED`, `PROCESSING`, `COMPLETED`, `PARTIAL_ERROR`), module metrics, and cell-level diagnostics (protected by anti-IDOR ownership checks).

**Sample cURL Request:**
```bash
curl -X POST "http://localhost:8080/api/v1/analyze/bulk" \
  -F "files=@tests/fixtures/scan_module_6x10_pass.png" \
  -F "files=@tests/fixtures/scan_module_6x12_fail.png"
```

#### Authentication, OAuth 2.0 & RBAC (`/api/auth/*` and `/api/v1/auth/*`)
- `POST /api/auth/register` / `POST /api/auth/login` / `POST /api/auth/logout`: Operator registration (public self-register restricted to non-privileged roles), JWT login, and distributed Redis JTI revocation (`luminapv:auth:revoked:{jti}`).
- `GET /api/auth/me` / `GET /api/auth/session` / `GET /api/auth/status`: Current operator profile, active session verification, and auth/S3 backend telemetry.
- `GET /api/v1/auth/oauth/{provider}/authorize` & `GET /api/v1/auth/oauth/{provider}/callback`: Federated **OAuth 2.0 Authorization Code + PKCE + `state`** flow for `github` and `google`.
- `GET /api/v1/admin/users` (and `GET /api/v1/auth/users`): Lists registered accounts (RBAC: `admin` only).

#### User-Partitioned History & Batches (`/api/v1/user/*`)
- `GET /api/v1/user/history` / `POST /api/v1/user/history/sync`: Lists and synchronizes the authenticated user's inspection history (`users/{user_id}/`).
- `GET /api/v1/user/history/{module_id}` / `DELETE /api/v1/user/history/{module_id}` / `GET /api/v1/user/history/{module_id}/image`: Retrieves detailed report, removes entry, or serves raw EL scan image.
- `GET /api/v1/user/batches` / `GET /api/v1/user/batches/{batch_id}`: Lists and retrieves user-owned persisted batches with pre-signed S3 URLs when cloud storage is enabled.

#### Cluster Coordination, DLQ, Active Learning & Observability
- `GET /health` & `GET /api/v1/health`: Lightweight gateway health probe.
- `GET /api/v1/health/detailed`: Detailed healthcheck of Gateway, Redis (`PING` latency & masked `REDIS_URL`), active workers, S3/SQS status, and security posture.
- `GET /api/v1/metrics` (`?format=json|prometheus`): Consolidated runtime metrics (throughput, inference stage latencies, queue depths, cache hit rate, remote worker snapshots).
- `GET /api/v1/logs/recent`: Authenticated RBAC endpoint (`401` anonymous, `403` `viewer`, PII masked without `telemetry:read`) serving structured JSON logs from Redis (`luminapv:logs:recent`) and local ring buffer with filters (`level`, `correlation_id`, `batch_id`, `q`).
- `GET /api/v1/cluster/status` & `GET /api/v1/telemetry/metrics`: Live cluster topology, leader lease/term, naming registry, active locks, and replication stats.
- `POST /api/v1/cluster/election`: Triggers leader step-down / failover simulation (RBAC: `admin`).
- `GET /api/v1/cluster/dlq` & `POST /api/v1/cluster/dlq/reprocess`: Inspects and reprocesses Dead-Letter Queue (`luminapv:queue:dlq`) tasks (RBAC scope: `dlq:admin`).
- `GET /api/v1/ai/active-learning/queue` & `POST /api/v1/ai/active-learning/review`: RBAC-protected proxies (`engineer`, `auditor`, `admin`) forwarding with `X-Internal-Service-Token` to list uncertain cells (`include_thumbs=true`) and persist append-only human curation labels (`boa`/`defeituosa`).

---

### 🔬 Node 2: Vision Worker (Internal Port 8001; Host Ports 8001 / 8002)

> When `INTERNAL_SERVICE_TOKEN` is configured, internal `/api/v1/*` worker endpoints require the `X-Internal-Service-Token` header.

- `POST /api/v1/process-module`: Processes a single `multipart/form-data` `"file"` upload (`?use_yolo=true`) directly with Read-Your-Writes replication.
- `GET /health` / `GET /api/v1/health`: Worker health, leader role/term, `model_sha256`, `yolo_defect_threshold`, queue metrics (`pending`, `inflight`, `dlq`, `recovered`), and Active Learning stats.
- `GET /api/v1/registry/node`: Active node naming, threshold (`yolo_defect_threshold`), and heartbeat metadata.
- `GET /api/v1/replicas/stats` & `GET /api/v1/replicas/{content_sha256}`: Replication metrics, SHA-256 model consistency, and lookup of replicated `ModuleResult` entries.
- `POST /api/v1/cluster/election`: Local leader step-down / re-election trigger.
- `GET /api/v1/ai/active-learning/queue`: Returns paginated uncertain cell crops (`0.50 <= P(defeituosa) <= 0.75`) aggregated across sharded `manifest.<NODE_ID>.jsonl` files.

### ⚙️ Key Environment Variables (Security, AI, Fault Tolerance & Infrastructure)

| Variable | Component | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `YOLO_DEFECT_THRESHOLD` | `node2_worker` | `0.68` | Calibrated decision cutoff on `probs.data[def_idx]` for `defeituosa` |
| `ACTIVE_LEARNING_ENABLED` | `node2_worker` | `true` | Enables async lossless crop isolation in the gray zone |
| `ACTIVE_LEARNING_MIN_CONF` / `MAX_CONF` | `node2_worker` | `0.50` / `0.75` | Uncertainty probability bounds for Active Learning capture |
| `ACTIVE_LEARNING_DIR` | `node2_worker` | `active_learning` | Local directory for `uncertain_crops/` and `manifest.<NODE_ID>.jsonl` |
| `TASK_PROCESSING_TIMEOUT_SECONDS` | `node2_worker` | `60` | Timeout before the leader Orphan Task Reaper reclaims a stalled task |
| `MAX_TASK_RETRIES` / `REAPER_INTERVAL_SECONDS` | `node2_worker` | `3` / `4.0` | Max task retry attempts before DLQ promotion and reaper sweep interval |
| `REDIS_URL` | Gateway & Worker | `redis://state.luminapv.local:6379/0` | Distributed state store (discovery, leases, locks, queues, cache, logs) |
| `AWS_INGESTION_ENABLED` | Gateway & Worker | `false` | Enables S3/SQS cloud storage (`SSE-AES256`) and work-queue messaging |
| `AWS_SQS_AUDIT_QUEUE_URL` | `node1_gateway` | empty | Optional dedicated SQS queue for `SQSAuditConsumer` (prevents stealing `INSPECT_MODULE` tasks) |
| `AUTH_STORAGE_BACKEND` | `node1_gateway` | `memory` | Operator auth persistence backend (`memory` or `s3`) |
| `AUTH_ENFORCE_PROTECTED_ROUTES` | `node1_gateway` | `false` | Enforces mandatory JWT + RBAC checks on protected analysis routes |
| `LUMINAPV_ENV` | Gateway & Worker | `development` | Environment profile (`production` enforces `>= 32`-char secret validation) |
| `JWT_SECRET_KEY` / `DATA_ENCRYPTION_KEY` / `INTERNAL_SERVICE_TOKEN` | Gateway & Worker | dev fallback | JWT signing, AES-256-GCM at-rest encryption, and inter-service auth (`>= 32` chars in prod) |
| `OAUTH_MOCK_ENABLED` / `GITHUB_CLIENT_ID` / `GOOGLE_CLIENT_ID` | `node1_gateway` | `false` / empty | Federated OAuth 2.0 providers and offline deterministic mock mode |
| `ALLOWED_ORIGINS` / `LUMINAPV_HTTPS_ENABLED` | `node1_gateway` | empty / `false` | CORS origin allowlist and HTTPS/HSTS enforcement flag |

---

## 6. Automated Testing & Verification

The repository includes a consolidated **126-test** multi-layer suite executed automatically on GitHub Actions (`.github/workflows/ci.yml` — **LuminaPV CI Consolidation**):

### 1. Run Computer Vision & AI Calibration Unit Tests (33 tests)
```bash
python -m unittest tests/test_cv_engine.py -v
```

### 2. Run Distributed Integration, Fault-Tolerance & Security Tests (84 tests)
```bash
python -m unittest tests/test_api_integration.py tests/test_issue_51_fault_tolerance.py tests/test_issue_52_security_hardening.py -v
```

### 3. Run Delivery 5 Demo & E2E Consolidation Suites (9 tests)
```bash
python -m unittest tests/test_demo_entrega_5.py tests/test_e2e_system_consolidation.py -v
```

### 4. Run the Full Consolidated Test Suite (126/126 tests)
```bash
python -m unittest discover -s tests -v
```

---

## 7. Industrial Frontend Console (LuminaPV)

The frontend is built according to the **VS Code Dark Technical** industrial design specification ([docs/07-especificacao-design-ui.md](docs/07-especificacao-design-ui.md)):

| Characteristic | Specification |
|---|---|
| **Palette** | Flat 1px borders (`#2D2D30`), deep canvas (`#1E1E1E`), panel surfaces (`#252526`), accent blue (`#007ACC`) |
| **Typography** | UI: Segoe UI / Inter (11–13px); Telemetry: Monospace (`JetBrains Mono`, `Consolas`) |
| **Viewport** | Interactive pan, zoom, reset, 1:1 pixel inspection, and adaptive overlay toggle |
| **Telemetry & Monitoring** | Live cluster topology, leader failover badge, health/metrics/logs panel, and HiDPI `<canvas>` charts |
| **Auth & History** | Local JWT + OAuth 2.0 (GitHub/Google) login, user-partitioned history gallery & S3 sync |
| **Reporting** | Instant CSV report generation with complete cell-level coordinate, defect, and confidence metadata |
| **Architecture** | Zero framework overhead (Vanilla CSS variables + ES6 modules), responsive grid layout |

---

## 8. Google Cloud Run Deployment

Solar-Automata is fully containerized and production-ready for deployment on **Google Cloud Run**. Detailed step-by-step CLI commands, Work Queue (`REDIS_URL` / AWS SQS/S3) setup, production security key requirements (`>= 32` chars), IAM configuration, and authenticated smoke tests are available in:
📄 **[docs/06-guia-implantacao-gcp.md](docs/06-guia-implantacao-gcp.md)**

---

## 8.1. AWS & OAuth 2.0 Deployment (Google / GitHub)

Copy `.env.example` to `.env` before running `docker compose up -d` or deploying on AWS (EC2 / ECS / ALB / CloudFront).

### Important Google OAuth 2.0 Rules for AWS
- Google OAuth **Web application** clients reject raw IP addresses (including EC2 public IPs like `3.14.x.x`), `.local` hostnames, and plain HTTP outside `localhost` with `Erro 400: invalid_request (flowName=GeneralOAuthFlow)`.
- On AWS, serve the gateway behind a public DNS domain over **HTTPS** (AWS ALB / CloudFront + ACM certificate, or Nginx TLS + Let's Encrypt), set `LUMINAPV_ENV=production`, `LUMINAPV_HTTPS_ENABLED=true`, and point `OAUTH_REDIRECT_BASE_URL=https://luminapv.yourdomain.com`.
- Include all public origins in `ALLOWED_ORIGINS` (and `OAUTH_ALLOWED_REDIRECT_BASES` if serving multiple hostnames/environments).

### Provider Console Setup
1. **Google Cloud Console** (`APIs & Services` -> `Credentials` -> `Create OAuth client ID`):
   - **Application type:** `Web application`
   - **Authorized JavaScript origins:**
     - Local: `http://localhost:8080`, `https://localhost`
     - AWS: `https://luminapv.yourdomain.com`
   - **Authorized redirect URIs:**
     - Local: `http://localhost:8080/api/v1/auth/oauth/google/callback`, `https://localhost/api/v1/auth/oauth/google/callback`
     - AWS: `https://luminapv.yourdomain.com/api/v1/auth/oauth/google/callback`
   - On **OAuth consent screen**, add your Google account under **Test users** while the app is in `Testing` status.
2. **GitHub OAuth App** (`Settings` -> `Developer settings` -> `OAuth Apps`):
   - **Authorization callback URL:** `<OAUTH_REDIRECT_BASE_URL>/api/v1/auth/oauth/github/callback`
3. **Local Development Sandbox (without external credentials):**
   - Set `OAUTH_MOCK_ENABLED=true` in `.env` (`LUMINAPV_ENV=development`). Production (`LUMINAPV_ENV=production`) always forces mock OAuth off.

---

## 9. Distributed Systems Architecture (Entregas 3, 4 & 5)

> 📄 **Documentação Oficial ([docs/README.md](docs/README.md)):** Consulte **[docs/01-relatorio-tecnico-final.md](docs/01-relatorio-tecnico-final.md)** (Relatório Técnico Final Consolidado com arquitetura, métricas reais e testes), **[docs/02-roteiro-demonstracao-final.md](docs/02-roteiro-demonstracao-final.md)** (roteiro reproduzível de demonstração e failover), **[docs/03-calibracao-modelo-yolo.md](docs/03-calibracao-modelo-yolo.md)** (curva Precision-Recall), **[docs/04-relatorio-entrega-4.md](docs/04-relatorio-entrega-4.md)** (Entrega 4: Tolerância a Falhas, Segurança e Monitoramento) e **[docs/05-relatorio-entrega-3.md](docs/05-relatorio-entrega-3.md)** (pilares da Entrega 3).

### 9.1. Esquema de Nomeação e Descoberta de Serviços (Naming & Service Discovery)
O cluster utiliza um esquema híbrido composto por **DNS estruturado na rede interna Docker** (`*.luminapv.local`) e **Catálogo Dinâmico com Auto-Registro via Heartbeat**:
- **Domínio Interno Padronizado**:
  - `tls.luminapv.local` (`luminapv-tls-proxy` — Portas `80` / `443`)
  - `gateway.luminapv.local` (`node1_gateway` — Porta `8080`)
  - `state.luminapv.local` / `redis.luminapv.local` (`luminapv-registry` — Porta `6379`)
  - `worker-1.luminapv.local` (`node2-worker-1` — Porta `8001` interna / `8001` host)
  - `worker-2.luminapv.local` (`node2-worker-2` — Porta `8001` interna / `8002` host)
- **Identificador Lógico de Serviço**: `service://luminapv-vision-worker`.
- **Protocolo de Heartbeat (`WorkerServiceRegistry`)**: Cada réplica publica metadados (`node_id`, `dns_name`, `endpoint`, `role`, `term`, `leader_id`, `model_sha256`, `yolo_defect_threshold`, `last_seen`) em `luminapv:services:vision-worker:<node_id>` (`TTL = 10s`, intervalo `3s`) e no Set `luminapv:services:vision-worker:nodes`, com limpeza imediata em `stop()`.

### 9.2. Coordenação, Tolerância a Falhas & Fila Confiável (Entregas 3 e 4)
- **Eleição de Líder (`LeaderElectionManager`):** Workers disputam o *lease* atômico `SET luminapv:leader <payload> NX EX 8` (renovado a cada `2s`, termo monotônico em `luminapv:leader:term`). Em queda do líder, a reeleição ocorre automaticamente e o novo líder assume o *Orphan Task Reaper*.
- **Exclusão Mútua Distribuída (`DistributedLock`):** Disponível no `node1_gateway` com `SET NX EX 30` + script Lua `_LUA_RELEASE_LOCK` e registro em `luminapv:active_locks` para proteção de seções críticas.
- **Fila Confiável & Recuperação sem Perda (`node2_worker/sqs_task_consumer.py`):** Em `POST /api/v1/analyze/bulk`, o gateway inicializa `luminapv:batch:{batch_id}` + `luminapv:user:{user_id}:batches`, armazena o upload bruto e publica tarefas na fila. Os *Competing Consumers* retiram itens de forma atômica via **`LMOVE`** (`luminapv:queue:tasks` -> `luminapv:queue:processing:{node_id}`) com rastreamento `luminapv:task:inflight:{scan_id}` e atualização idempotente de lote via script Lua. O *Orphan Task Reaper* do líder recupera tarefas órfãs de nós caídos (até `MAX_TASK_RETRIES=3`), direcionando falhas definitivas para `luminapv:queue:dlq` (gerenciada via `/api/v1/cluster/dlq` e `/reprocess`).

### 9.3. Replicação, Modelo de Consistência, Segurança, Observabilidade e IA Calibrada
- **Replicação Primary-Backup & Consistência Híbrida (CAP/PACELC `PA/EL`):** Resultados são replicados sincronamente no Redis sob `luminapv:replica:module:<content_sha256>:yolo=<0|1>` (índice secundário `luminapv:replica:result:<content_sha256>`, `TTL=3600s`) garantindo **Read-Your-Writes** centrado no cliente e **Consistência Eventual** entre caches locais (`LRUReplicaStore`). `get_model_sha256()` embute o hash de `best.pt`, `cv_engine.py` e `|threshold={threshold:.4f}|letterbox=224|spatial=v2`, invalidando caches antigos automaticamente.
- **Segurança & Identidade (Entregas 4 e 5):** Proxy TLS 1.2/1.3 (`deploy/tls/`), OAuth 2.0 (GitHub/Google com PKCE + `state`), criptografia em repouso **AES-256-GCM (`AESGCM`)** + **SSE-S3 (`AES256`)**, revogação distribuída de JWT (`luminapv:auth:revoked:{jti}`), `X-Internal-Service-Token` inter-serviços e RBAC granular com anti-IDOR.
- **Observabilidade & Active Learning:** Propagação ponta a ponta de `X-Correlation-ID`, logs JSON em `luminapv:logs:recent`, métricas por estágio (`homography_ms`, `grid_segmentation_ms`, `yolo_inference_ms`) em `/api/v1/metrics` (JSON/Prometheus) e coleta assíncrona de células limítrofes (`0.50–0.75`) via `ActiveLearningCollector` + pipeline `node2_worker/training/train_yolo_cls.py`.

---

## 10. EL Hardware & Inspection Principles

### Physics of Electroluminescence in Photovoltaics
Electroluminescence inspection functions as the reverse of the photovoltaic effect:
1. When forward-biased with a DC power supply (operating near module short-circuit current $I_{sc}$), silicon solar cells emit near-infrared (NIR) radiative recombination photons with a peak around **$1150\text{ nm}$**.
2. **Defect Mechanism**: Micro-cracks and crystalline dislocations increase series resistance or induce shunt pathways, starving localized areas of current. In the resulting EL image, damaged zones appear as dark lines, inactive black patches ("dead cells"), or intense current concentrations ("hot-spots").
3. **Recommended Imaging Equipment**:
   - InGaAs cameras or cooled scientific Si-CCD cameras with enhanced NIR sensitivity (900–1700 nm).
   - Light-tight darkroom inspection tunnel or optical light shielding enclosure.

---

## 11. License & Credits

- **Repository**: [Jkvzin/Solar-Automata](https://github.com/Jkvzin/Solar-Automata)
- **Engine**: LuminaPV Distributed Optical Diagnostic Engine
- **License**: MIT License. Open for academic, industrial, and commercial solar quality control applications.
