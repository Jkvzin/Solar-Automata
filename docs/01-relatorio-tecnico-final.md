# Relatório Técnico Final — Entregas 4 e 5: Arquitetura Distribuída, Segurança, IA Calibrada e Active Learning (LuminaPV / Solar-Automata)

**Repositório:** `https://github.com/Jkvzin/Solar-Automata`  
**Plataforma:** **LuminaPV** — Inspeção Óptica Automatizada de Módulos Fotovoltaicos por Eletroluminescência (EL)  
**Consolidação:** Entregas 3, 4 e 5 (`main` consolidada após merge das PRs `#37`–`#45` e `#57`–`#65`)

---

## 1. Resumo Executivo e Arquitetura Distribuída Final

A plataforma **Solar-Automata (LuminaPV)** automatiza o controle de qualidade industrial de módulos fotovoltaicos por imagens de Eletroluminescência (EL), integrando um proxy reverso TLS (`luminapv-tls-proxy`), um gateway assíncrono de orquestração (`node1_gateway`), um cluster de *workers* de Visão Computacional (`node2_worker` com `OpenCV`, `SciPy` e `YOLOv8-cls`), barramento de estado em **Redis** (`state.luminapv.local`), mensageria e armazenamento na **AWS (SQS/S3)** e o console técnico **LuminaPV Console** (`frontend/`).

Após a consolidação da **Entrega 3** ([docs/05-relatorio-entrega-3.md](05-relatorio-entrega-3.md)), o sistema evoluiu nas **Entregas 4 e 5** para uma arquitetura orientada a filas confiáveis (*Reliable Work Queue* via `LMOVE` + *Competing Consumers* + *Orphan Task Reaper* + DLQ), segurança ponta a ponta (OAuth 2.0, TLS/HTTPS, criptografia em repouso `AES-256-GCM` + `SSE-S3`, `X-Internal-Service-Token` e RBAC com proteção anti-IDOR), observabilidade distribuída (`X-Correlation-ID`, logs estruturados JSON e métricas Prometheus/JSON) e um motor de IA calibrado com padronização *letterbox* `224x224`, filtro espacial 2-passos `6x24` e ciclo contínuo de **Active Learning (*Human-in-the-Loop*)**.

### 1.1. Diagrama de Topologia Distribuída Consolidada (Mermaid)

```mermaid
flowchart TB
    Client["Console Web LuminaPV (OAuth 2.0 + Monitoramento + Curadoria Active Learning)"]
    TLS["Proxy Reverso TLS 1.2/1.3 (luminapv-tls-proxy: 80->443 + Security Headers)"]
    GW["Node 1: node1_gateway (gateway.luminapv.local:8080 - FastAPI + RBAC + AES-256-GCM + Correlation-ID)"]

    subgraph StateLayer["Camada de Estado, Coordenacao e Mensageria"]
        Redis["Redis Registry (state.luminapv.local:6379) - Discovery, Leases, Locks Lua, Reliable Queue/DLQ, RYW Cache, Logs"]
        SQS["AWS SQS (fila-imagens-paineis-solares - Long Polling + VisibilityTimeout)"]
        S3["AWS S3 (SSE-AES256 - users/user_id/scans, reports, batches + active_learning)"]
    end

    subgraph WorkerCluster["Node 2: Cluster de Workers (service://luminapv-vision-worker)"]
        W1["worker-1.luminapv.local:8001 (Host 8001 - LEADER: Competing Consumer + Orphan Task Reaper)"]
        W2["worker-2.luminapv.local:8001 (Host 8002 - FOLLOWER: Competing Consumer + Failover)"]
    end

    subgraph AIPipeline["Pipeline CV & YOLOv8-cls Calibrado (node2_worker/cv_engine.py)"]
        P1["1. CLAHE + Homografia Convex Hull 4 Retas"]
        P2["2. Divisor de Grade Adaptativo (Full-Cell, Half-Cut 6x24/20x6/24x6 e MBB 12x6)"]
        P3["3. letterbox_square_pad 224x224 + Recorte Fenda Central"]
        P4["4. Batch YOLOv8-cls Thread-Safe (_YOLO_LOCK, th=0.68) + Veto MBB"]
        P5["5. Consistencia Espacial 2-Passos (Barramento cols//2 ou rows//2)"]
        P6["6. ActiveLearningCollector (0.50-0.75 -> manifest + reviews append-only -> Fine-Tuning)"]
    end

    Client -->|"HTTPS + OAuth2 + Bearer JWT"| TLS
    TLS -->|"HTTP/Internal + X-Correlation-ID"| GW
    GW -->|"Auth, RBAC, Queue, Batch State & Logs"| Redis
    GW -->|"Task Msg + Audit Events"| SQS
    GW -->|"Particao users/user_id/ (SSE-AES256)"| S3
    GW -.->|"REST Interno + Active Learning Review (X-Internal-Service-Token)"| W1
    GW -.->|"REST Interno + Active Learning Review (X-Internal-Service-Token)"| W2
    SQS -->|"Competing Consumers"| W1
    SQS -->|"Competing Consumers"| W2
    Redis -->|"LMOVE processing / Leases / RYW Cache"| W1
    Redis -->|"LMOVE processing / Leases / RYW Cache"| W2
    W1 --> P1
    W2 --> P1
    P1 --> P2 --> P3 --> P4 --> P5 --> P6
    P6 -->|"PNG + manifest/reviews sharded + S3"| S3
```

### 1.2. Diagrama Estruturado da Pilha e Fluxo de Dados (ASCII)

```text
+-----------------------------------------------------------------------------------+
|  [Browser / Console LuminaPV]  <-- OAuth 2.0 (GitHub/Google, PKCE + state) -->    |
+-----------------------------------------+-----------------------------------------+
                                          | HTTPS (TLS 1.2/1.3 + HSTS + X-Correlation-ID)
                                          v
+-----------------------------------------------------------------------------------+
|  [luminapv-tls-proxy (443)] ---> [node1_gateway (gateway.luminapv.local:8080)]    |
|   - Auth JWT + Blacklist Redis (luminapv:auth:revoked:{jti}) + RBAC + Anti-IDOR   |
|   - Criptografia em repouso: AES-256-GCM (AESGCM) + SSE-S3 (AES256)               |
|   - Ingestao POST /api/v1/analyze/bulk -> 202 Accepted + poll_url                 |
|   - Particionamento por usuario: users/{user_id}/scans | reports | batches        |
|   - Observabilidade: /api/v1/health/detailed, /api/v1/metrics, /api/v1/logs/recent|
+-------------------+-----------------------------------+---------------------------+
                    |                                   |
                    v                                   v
+---------------------------------------+   +---------------------------------------+
|  [Redis: state.luminapv.local:6379]   |   |  [AWS S3 & SQS (Ports & Adapters)]    |
|  - Discovery: luminapv:services:*     |   |  - S3 raw_uploads/ & users/{uid}/     |
|  - Leader Lease: luminapv:leader NX   |   |  - S3 active_learning/uncertain_crops |
|  - Locks Lua: luminapv:active_locks   |   |  - SQS Work Queue & Audit Events      |
|  - Fila Confiavel (LMOVE):            |   |    (VisibilityTimeout + Retry/DLQ)    |
|    luminapv:queue:tasks ->            |   +-------------------+-------------------+
|    luminapv:queue:processing:{node} ->|                       |
|    luminapv:queue:dlq                 |                       |
|  - Cache RYW: luminapv:replica:module:|                       |
|    <content_sha256>:yolo=<0|1>        |                       |
|  - Logs & Metricas: luminapv:logs:*   |                       |
+-------------------+-------------------+                       |
                    |                                           |
                    +---------------------+---------------------+
                                          | Competing Consumers + Orphan Task Reaper
                                          v
+-----------------------------------------------------------------------------------+
|  [node2_worker Replicas: service://luminapv-vision-worker]                        |
|   worker-1.luminapv.local:8001 (Host 8001, LEADER)                                |
|   worker-2.luminapv.local:8001 (Host 8002, FOLLOWER)                              |
|   CLAHE + Homografia -> Divisor Adaptativo (MBB/Half-Cut) -> Letterbox 224x224      |
|   -> Batch YOLOv8-cls Thread-Safe (_YOLO_LOCK, th=0.68) -> Espacial 2-Passos        |
|   -> Active Learning (GET /queue?include_thumbs=true & POST /review append-only)    |
+-----------------------------------------------------------------------------------+
```

### 1.3. Fluxo Ponta a Ponta (Sequência Síncrona/Assíncrona)

```mermaid
sequenceDiagram
    participant Op as Operador Console Web
    participant GW as node1_gateway RBAC e Correlation-ID
    participant R as Redis state.luminapv.local
    participant Q as Fila AWS SQS ou Redis Reliable Queue
    participant W as node2_worker LEADER e FOLLOWER
    participant AL as ActiveLearningCollector

    Op->>GW: POST /api/v1/analyze/bulk com Bearer JWT e Imagens
    GW->>R: Inicializa luminapv:batch:{id}, indexa luminapv:user:{uid}:batches e armazena raw_uploads
    GW->>Q: Publica task_msg com batch_id, scan_id, user_id e correlation_id
    GW-->>Op: HTTP 202 Accepted com batch_id, poll_url e X-Correlation-ID
    W->>Q: Consome tarefa via SQS receive_message ou LMOVE para luminapv:queue:processing:{node_id}
    W->>R: Registra luminapv:task:inflight:{scan_id} e consulta cache RYW validando model_sha256
    alt Cache Miss
        W->>W: CLAHE + Homografia + Letterbox 224x224 + Batch YOLO 0.68 + Espacial 2-Passos
        W->>AL: Enfileira async crops na zona cinzenta 0.50 a 0.75 em manifest.NODE_ID.jsonl
        W->>R: Replica resultado em luminapv:replica:module:{sha}:yolo={0|1} e atualiza lote via Lua atomico
    else Cache Hit
        W->>R: Reutiliza resultado replicado e atualiza lote de forma idempotente por scan_id
    end
    W->>Q: ACK removendo de processing:{node_id} e inflight:{scan_id}
    Op->>GW: GET /api/v1/batches/{batch_id}
    GW->>R: Verifica propriedade anti-IDOR user_id e le estado consolidado
    GW-->>Op: HTTP 200 OK com status=COMPLETED, metrics, stage_latencies_ms e cells
```

### 1.4. Modelo Formal de Consistência (CAP / PACELC)

| Plano do Sistema | Garantia Adotada | Classificação CAP / PACELC | Mecanismo Implementado |
| :--- | :--- | :--- | :--- |
| **Cache de Inferência & Réplicas** | *Read-Your-Writes* (RYW) no primário + *Eventual Consistency* entre caches locais (`LRUReplicaStore`) | **PA / EL** | Escrita síncrona no Redis (`luminapv:replica:module:<content_sha256>:yolo=<0|1>` + índice secundário `luminapv:replica:result:<content_sha256>`) antes do ACK; leitura subsequente enxerga o resultado imediatamente, mantendo disponibilidade em fallback local se o Redis cair. |
| **Coordenação & Locks Distribuídos** | Exclusão mútua com *lease* temporizado e liberação atômica | **CP (por chave com TTL)** | Liderança via `SET luminapv:leader <payload> NX EX 8` (termo monotônico `luminapv:leader:term`, renovação compare-and-renew `_LUA_RENEW_LEADER` e renúncia exata `_LUA_STEP_DOWN_LEADER` preservando `_held_lease_term`); exclusão mútua via `DistributedLock` (`SET NX EX 30` + script Lua `_LUA_RELEASE_LOCK` e registro `luminapv:active_locks`). |
| **Fila de Tarefas & Estado de Lote** | Entrega *at-least-once* com atualização idempotente por `scan_id` | **PA / EC parcial** | Fila confiável (`LMOVE` atômico de `luminapv:queue:tasks` para `luminapv:queue:processing:{node_id}` + `luminapv:task:inflight:{scan_id}` + *Orphan Task Reaper* no líder + `luminapv:queue:dlq` + Lua atômico em `luminapv:batch:{batch_id}`), evitando perda de lotes ou contagem duplicada em failover. |

---

## 2. Stack Tecnológica e Justificativas de Engenharia

| Camada | Tecnologia | Papel e Justificativa Técnica |
| :--- | :--- | :--- |
| **Proxy TLS & Borda** | **Nginx Alpine (`deploy/tls/`) + TLS 1.2/1.3** | Terminação HTTPS (`443`), redirecionamento `80 -> 443`, propagação de `X-Forwarded-Proto` e cabeçalhos de segurança. |
| **API Gateway & Workers** | **Python 3.11 + FastAPI + Uvicorn + Pydantic v2** | I/O assíncrono nativo (`asyncio`), validação estrita de contratos (`ModuleResult`, `CellInspection`, `BatchStatusResponse`) e baixo *overhead* em containers. |
| **Estado, Coordenação & Fila** | **Redis 7 (`redis.asyncio`) + Scripts Lua** | Operações atômicas em sub-milissegundo para *Service Discovery*, *leader leases*, locks Lua, fila confiável (`LMOVE` + `processing` + DLQ), blacklist JWT, logs/métricas e cache RYW. |
| **Armazenamento & Mensageria Cloud** | **AWS S3 + AWS SQS (`boto3`)** | Persistência durável particionada por operador (`users/{user_id}/`), `SSE-S3 (AES256)`, *Long Polling* SQS com `VisibilityTimeout` e arquitetura *Ports & Adapters* com fallback local offline. |
| **Visão Computacional & Geometria** | **OpenCV (`cv2`) + NumPy + SciPy (`ndimage`, `signal`)** | Normalização CLAHE, decomposição de Convex Hull em 4 retas colineares, homografia $3 \times 3$, perfis de projeção Sobel/vales e consistência espacial 2-passos na grade. |
| **Classificação Neural & MLOps** | **PyTorch + Ultralytics YOLOv8n-cls (`best.pt`, `224x224`)** | Inferência vetorizada em lote (*Batch Inference*) em memória, *letterbox* isotrópico, calibração por classe (`probs.data[def_idx]`) e pipeline de *fine-tuning* radiométrico + Active Learning. |
| **Segurança & Identidade** | **JWT (HS256), PBKDF2-SHA256, OAuth 2.0, AES-256-GCM (`AESGCM`), SSE-S3, RBAC** | Login federado (GitHub/Google) com PKCE + `state` anti-CSRF, blacklist distribuída de `jti`, `X-Internal-Service-Token` inter-serviços, RBAC por roles/escopos, anti-IDOR e validação rígida de chaves em produção (`>= 32` chars). |
| **Console Operacional** | **HTML5 + CSS Variables + ES6 Modules (`frontend/`)** | Zero dependência de *bundler*, canvas HiDPI interativo (pan/zoom), visualização da topologia de cluster, failover visual, painel de observabilidade (saúde, métricas, logs) e exportação CSV. |

---

## 3. Implementações da Entrega 4: Tolerância a Falhas, OAuth 2.0, Segurança e Observabilidade

Todas as frentes planejadas para a Entrega 4 (Issues `#31`, `#32`, `#34` e `#35`) foram implementadas, revisadas e consolidadas na `main`:

1. **Tolerância a Falhas & Fila Confiável com Recuperação Automática sem Perda (Issues `#31` e `#51` — PRs `#43` e `#59`):**
   - Consumo confiável em `node2_worker/sqs_task_consumer.py` utilizando **`LMOVE`** atômico de `luminapv:queue:tasks` para `luminapv:queue:processing:{node_id}` e rastreamento em `luminapv:task:inflight:{scan_id}` com *heartbeat* e timeout (`TASK_PROCESSING_TIMEOUT_SECONDS=60`).
   - **Eleição Atômica Lua & Zero-Loss:** Scripts Lua `_LUA_RENEW_LEADER` (compare-and-renew com `_held_lease_term`) e `_LUA_STEP_DOWN_LEADER` (compare-and-delete exato sem colisão de prefixo entre `worker-1` e `worker-10`), além de preservação de tarefas em `processing:{node_id}` até confirmação de `rpush` em retries, Reaper e *self-recovery*.
   - **Orphan Task Reaper no Líder:** O worker eleito `LEADER` varre periodicamente (`REAPER_INTERVAL_SECONDS=4.0`) as listas `luminapv:queue:processing:*` registradas em `luminapv:queue:processing:workers`, detectando nós com *heartbeat* expirado (`luminapv:services:vision-worker:{node_id}`) ou tarefas travadas. Tarefas órfãs são reenfileiradas até `MAX_TASK_RETRIES=3` (incrementando `luminapv:queue:metrics:recovered_tasks`) e falhas recorrentes/irrecuperáveis são promovidas à **Dead-Letter Queue** (`luminapv:queue:dlq`), evitando bloqueio *head-of-line* por *poison pills*.
   - **Atomicidade, Memória Limitada & I/O S3:** Atualização do lote `luminapv:batch:{batch_id}` via script Lua atômico indexado por `scan_id`; persistência de `initial_tracker` antes do enqueue em `analyze_bulk`; limites de RAM com eviction FIFO/LRU no fallback local (`_bounded_store_put`); leitura/fechamento de `StreamingBody` fora do *event loop* e MIME `.jpg`/`image/jpeg` para imagens anotadas JPEG.
   - **Administração de DLQ:** Endpoints protegidos por escopo `dlq:admin` no gateway: `GET /api/v1/cluster/dlq` (contagem real via `LLEN`) e `POST /api/v1/cluster/dlq/reprocess` (`LPOP` atômico com rollback `LPUSH` em erro).
2. **Autenticação Federada OAuth 2.0 & Persistência por Usuário (Issues `#34` e `#55` — PRs `#40` e `#62`):**
   - Fluxo **OAuth 2.0 Authorization Code + PKCE + `state` anti-CSRF** em `node1_gateway/auth.py` para **GitHub** e **Google** (`/api/v1/auth/oauth/{provider}/authorize` e `/api/v1/auth/oauth/{provider}/callback`), com estado efêmero no Redis (`luminapv:oauth:state:{state_token}`) e modo determinístico offline (`OAUTH_MOCK_ENABLED`).
   - Particionamento estrito por usuário autenticado sob `users/{user_id}/scans/`, `users/{user_id}/reports/` e `users/{user_id}/batches/`, sanitização de `user_id`/`scan_id`/`module_id` contra *path traversal*, paginação S3 via `ContinuationToken` ordenada por `(LastModified, Key)` decrescente, indexação em `luminapv:user:{user_id}:batches` e exposição via `/api/v1/user/history*` e `/api/v1/user/batches*` (`node1_gateway/history.py`).
3. **Segurança Ponta a Ponta — TLS/HTTPS, Hardening de Produção, Criptografia em Repouso e RBAC (Issues `#32` e `#52` — PRs `#44` e `#60`):**
   - Terminação **TLS 1.2/1.3** via `deploy/tls/` (`luminapv-tls-proxy` com Nginx + scripts de geração de certificados dev) e middleware `SecurityHeadersMiddleware` (`HSTS`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Content-Security-Policy`).
   - **Hardening de Produção (`LUMINAPV_ENV=production`):** validação *fail-fast* em `validate_security_configuration()` rejeitando segredos padrão ou fracos (incluindo `DEFAULT_OPERATOR_PASSWORD`), desabilitação automática do seed `admin` padrão em produção, retorno `None` em `NoSuchKey` no `S3UserRepository`, tratamento `401` para JWT não-ASCII/`exp` inválido, `409 Conflict` em corrida de `/register`, `502` em erro upstream OAuth e remoção de varredura S3/vazamento de bucket em `/api/auth/status`.
   - Criptografia autenticada em repouso com **AES-256-GCM (`AESGCM`)** em `node1_gateway/security.py` (`DataEncryptor`) e `node1_gateway/auth.py` para tokens OAuth no Redis (`luminapv:auth:oauth:{user_id}`) e campos sensíveis, combinada a **SSE-S3 (`ServerSideEncryption="AES256"`)** nos uploads S3.
   - Comunicação inter-serviços protegida por `X-Internal-Service-Token`, revogação distribuída de JWT no Redis (`luminapv:auth:revoked:{jti}`), matriz **RBAC** (`viewer`, `user`, `operator`, `engineer`, `auditor`, `admin` via `require_roles` / `require_scopes`), bloqueio anônimo (`401`) e `viewer` (`403`) + mascaramento de PII (`_sanitize_log_message_pii`) em `GET /api/v1/logs/recent`, bloqueio de auto-registro público de `PRIVILEGED_ROLES` e mascaramento de credenciais em `REDIS_URL`.
4. **Observabilidade Distribuída & Estabilidade de Console (Issues `#35`, `#54` e `#55` — PRs `#41`, `#61` e `#62`):**
   - Módulos `node1_gateway/observability.py` e `node2_worker/observability.py` com logs estruturados em JSON, unificação de `X-Correlation-ID` sem *split-brain* entre `SecurityHeadersMiddleware` e `correlation_id_and_metrics_middleware`, ring buffer distribuído em `luminapv:logs:recent`, agregação de métricas por worker em `luminapv:metrics:workers`, alinhamento de `/api/v1/metrics` com `get_work_queue_metrics`, resiliência a *poison pills* no `SQSAuditConsumer` e endpoints `GET /api/v1/health/detailed`, `GET /api/v1/metrics` (JSON e `format=prometheus`) e `GET /api/v1/logs/recent`.
   - Estabilização do console web (`frontend/js/`): escopo `.seg button[data-filter]`, cancelamento assíncrono via `AbortSignal` em `pollBatchAsync`, `safeCssUrl()` + revogação de Object URLs, tratamento de HTTP `401`/`403` na aba Monitoramento, `gridDims()` corrigido para `120` células (`6x20`) e aba dedicada **Active Learning**.

---

## 4. Evolução do Motor de Visão Computacional, Calibração e Active Learning (Issues `#28` e `#29`)

### 4.1. Padronização Sem Distorção (`letterbox_square_pad`)
Antes da Issue `#28`, os recortes de células eram enviados ao `YOLOv8-cls` sofrendo *stretch* anelástico para `224x224`, comprimindo ou esticando microfissuras em meias-células retangulares *Half-Cut* (`6x24` e `12x10`). Em `node2_worker/cv_engine.py`:
- Implementou-se `letterbox_square_pad(cell_crop, target_size=224, border_mode=cv2.BORDER_CONSTANT)`:
  - Normaliza entradas grayscale (`2D`/`1ch`) e `BGRA` (`4ch`) para `BGR` 3 canais (`uint8`), garantindo saída exata `(224, 224, 3)`.
  - Escala isotrópica $s = \frac{224}{\max(h, w)}$ usando `cv2.INTER_AREA` na redução e `cv2.INTER_CUBIC` na ampliação.
  - *Padding* simétrico até `224x224` utilizando preenchimento constante com a **mediana das bordas** por padrão (e suporte validado a `cv2.BORDER_REFLECT_101` e `cv2.BORDER_REPLICATE`).
  - **Achado Experimental Crítico:** Em testes comparativos sobre os painéis reais, `BORDER_REFLECT_101` introduziu costuras espelhadas em bordas inclinadas/retangulares que elevaram os falsos positivos em `scan_module_tilted_6x10.png` (`8/60`, `13,3% FAIL`) e `6x24` (`85/144`), ao passo que o *padding* constante com a mediana das bordas preservou integralmente os ângulos de microfissuras e manteve `2/60` (`3,3% PASS`) no painel inclinado.

### 4.2. Threshold Tuning por Classe (`YOLO_DEFECT_THRESHOLD`) e Invalidação de Cache
- `get_yolo_defect_threshold()` valida valores finitos (`math.isfinite`, protegendo contra `NaN`/`inf`) com clamp seguro em `[0.05, 0.99]` e padrão calibrado **`0.68`** (configurável via `YOLO_DEFECT_THRESHOLD`).
- As funções `classify_cell_yolo`, `classify_cells_batch_yolo` e `classify_single_cell_tta_yolo` extraem explicitamente `probs.data[int(def_idx)]` (`_extract_defect_probability`) com clamp `[0.0, 1.0]`.
- `get_model_sha256()` combina o hash de `best.pt`, o código de `cv_engine.py` e a assinatura `|threshold={threshold:.4f}|letterbox=224|spatial=v2`, invalidando automaticamente entradas obsoletas no cache Redis sempre que pesos, código ou limiar mudarem.
- Curva completa Precision-Recall / FPR registrada em [docs/03-calibracao-modelo-yolo.md](03-calibracao-modelo-yolo.md).

### 4.3. Consistência Espacial 2-Passos na Grade (`apply_spatial_grid_consistency`)
- Aplicada após a inferência por célula em `evaluate_module`, particiona simetricamente módulos Half-Cut em qualquer orientação (`>= 108` células, respeitando o barramento central):
  - Paisagem (`6x24`, `6x20`, `6x18`): metades independentes `[0 .. cols//2 - 1]` e `[cols//2 .. cols - 1]`;
  - Retrato (`12x10`, `12x12`, `18x6`): metades `[0 .. rows//2 - 1]` e `[rows//2 .. rows - 1]`.
- Executa filtragem em **2 passos** com separação explícita entre `radiometric_support` e `radiometric_veto`:
  1. **Passo 1 (Supressão):** remove falsos positivos isolados (sem vizinhos 8-conectados, confiança abaixo de `min(0.95, max(threshold + 0.10, 0.78))` ou com veto radiométrico) e grava na matriz binária.
  2. **Passo 2 (Reforço):** recalcula conectividade 4/8-vizinhos e fechamento morfológico direcional (`1x3` e `3x1`) sobre a matriz já filtrada antes de reforçar células limítrofes adjacentes a trincas contíguas — evitando propagação a partir de FPs já suprimidos e preservando células `DEAD`, `HOT_SPOT` e `GRID_FAULT`.

### 4.4. Pipeline de Treinamento Radiométrico, Curadoria Human-in-the-Loop e Evolução sobre Painéis Reais (Issues `#29`, `#48` e `#49`)
- **`node2_worker/training/train_yolo_cls.py`:** Pipeline CLI (`imgsz=224`) alinhado ao `letterbox_square_pad`, aplicando *augmentation* radiométrico estocástico **antes** do *letterbox*: **flips H/V**, **CLAHE** (`clipLimit` em `[1.5, 4.0]`, `tileGridSize=(8, 8)`), *jitter* de gama e **ruído gaussiano NIR/InGaAs** ($\sigma \in [2.0, 10.0]$). Ingere de forma segura tanto os shards `manifest.<NODE_ID>.jsonl` quanto o journal append-only `reviews.<NODE_ID>.jsonl` (`human_label` / `reviewed_label`) com proteção contra *path traversal* (`is_relative_to`).
- **`node2_worker/active_learning.py` (`ActiveLearningCollector`):** Isola de forma assíncrona (`ThreadPoolExecutor`, `max_pending_tasks=256`) crops pré-resize na zona cinzenta **`0.50 <= P(defeituosa) <= 0.75`**. A curadoria humana pelo console (`GET /api/v1/ai/active-learning/queue?include_thumbs=true` e `POST /api/v1/ai/active-learning/review`, protegidos por RBAC `engineer`/`auditor`/`admin` + failover multi-worker no gateway) grava rótulos em **`reviews.<NODE_ID>.jsonl` append-only**, eliminando race conditions cross-process sobre os manifestos dos demais workers.
- **Divisor de Grade Adaptativo & Estabilidade Neural (`#48` e `#49`):**
  - `_normalize_interior_profile()` normaliza os perfis de projeção 1D sobre o interior do módulo (evitando compressão pela moldura externa e preservando ápices sem platô para `find_peaks`), combinado a suavização adaptativa por resolução (`20x6` / `24x6` em imagens compactas `~400px`) e `_prune_subharmonic_dividers()` para rejeitar barramentos centrais MBB em módulos 5-busbar (`04022_6b_MBB`).
  - `segment_panel_cells()` aplica recorte proporcional na fenda central Half-Cut em orientação retrato (`20x6`, `24x6`), eliminando falsos positivos na fileira adjacente ao barramento central; imagens pequenas válidas (`min(h, w) < 32`) passam a ser tratadas sem crash de crop vazio.
  - `_YOLO_LOCK` (`threading.RLock`) protege inicialização e inferência concorrente do singleton `_YOLO_CLASSIFIER` sob `asyncio.to_thread`; o cache distribuído isola resultados heurísticos (`use_yolo=False`) da chave genérica `{sha256}` e recalcula `module_id` em cache hits; e `drop_p2_clean_limit` adapta o veto radiométrico à mediana de cada painel MBB.

### 4.5. Tabela Comparativa Real de Métricas (Antes vs. Depois — Issues `#28` e `#29`)

#### A. Dataset Real de Células Isoladas (`datasets/amostra` — 280 células: 206 `Defeito`, 74 `Sem defeito`)

| Threshold / Pipeline Avaliado | TP | TN | FP | FN | Precision | Recall | F1-Score | FPR (`FP/(FP+TN)`) | Acurácia |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.50` *(baseline)* — Letterbox `224x224`** | 201 | 67 | 7 | 5 | 96,63% | 97,57% | 97,10% | 9,46% | 95,71% |
| **`0.68` *(padrão adotado)* — Letterbox `224x224`** | **201** | **68** | **6** | **5** | **97,10%** | **97,57%** | **97,34%** | **8,11%** | **96,07%** |
| **`0.70` — Letterbox `224x224`** | 198 | 69 | 5 | 8 | 97,54% | 96,12% | 96,82% | 6,76% | 95,36% |
| **`0.75` — Letterbox `224x224`** | 197 | 70 | 4 | 9 | 98,01% | 95,63% | 96,81% | 5,41% | 95,36% |
| **Split Validação `train_yolo_cls.py` (`val=20%`, `th=0.68`, N=56)** | 41 | 13 | 2 | 0 | 95,35% | **100,00%** | **97,62%** | 13,33% | **96,43%** |

> **Nota sobre o Split de Treino (`train_yolo_cls.py --augment-multiplier 2`):** A partir das 224 células restantes do split `train`, o pipeline gerou **672 amostras** padronizadas em `224x224` (`177 boa` + `495 defeituosa`) com *augmentation* radiométrico CLAHE + gama + ruído gaussiano NIR aplicado antes do *letterbox*.

#### B. Painéis de Referência Multi-Célula (`evaluate_module`, `use_yolo=True`, medido na `main` consolidada — 3 execuções aquecidas por painel, `N=15`)

| Painel de Referência (`tests/fixtures/`) | Topologia | Defeituosas / Dano (`th=0.68` + Espacial v2) | Veredito | Latência Média | Latência Máx. | Por Célula |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `scan_module_6x10_pass.png` | `6x10` (60 Full-Cell) | `1/60` (`1,7%`) | `PASS` | `225,77 ms` | `270,63 ms` | `3,43 ms` |
| `scan_module_tilted_6x10.png` | `6x10` (Inclinado) | `2/60` (`3,3%`) | `PASS` | `209,90 ms` | `215,78 ms` | `3,59 ms` |
| `scan_module_6x12_fail.png` | `6x12` (72 Full-Cell) | `7/72` (`9,7%`) | `FAIL` | `252,19 ms` | `259,64 ms` | `3,56 ms` |
| `scan_module_12x10_fail.png` | `12x10` (120 Half-Cut) | `8/120` (`6,7%`) | `FAIL` | `359,86 ms` | `368,93 ms` | `3,07 ms` |
| `Electroluminescence+(EL)+Testing+for+PV+Modules.webp` | `6x24` (144 Half-Cut) | `45/144` (`31,2%`) *(com energia diagonal `min(\|Gx\|,\|Gy\|)`)* | `FAIL` | `556,57 ms` | `570,01 ms` | `3,75 ms` |
| **Consolidado (`N=15` inferências em CPU)** | `60` a `144` células | — | **100% aderente** | **`320,86 ms`** | **Mediana `259,64 ms` / P95 `558,94 ms`** | **`~3,48 ms`** |

#### C. Painéis Reais PVEL Adicionais — Evolução do Divisor de Grade & IA (Issues `#48` e `#49`)

| Painel Real PVEL (`tests/fixtures/`) | Topologia Real | Grade Antes | Grade Atual (`#48`) | Dano Antes -> Atual | Veredito Final |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `04022_4a_size_PVEL_opt.jpeg` *(Half-Cut Retrato)* | `20x6` (`120`) | `16x6` (`96`) ❌ | **`20x6` (`120`)** ✅ | `6,2% (FAIL)` -> **`3,3% (4/120)`** | **`PASS`** ✅ |
| `04022_4b_size_PVEL_opt.jpeg` *(Half-Cut Retrato)* | `24x6` (`144`) | `16x6` (`96`) ❌ | **`24x6` (`144`)** ✅ | `21,9%` -> **`11,1% (16/144)`** | **`FAIL`** ✅ |
| `04022_6b_MBB_PVEL_opt.jpeg` *(5-Busbar MBB)* | `12x6` (`72`) | `12x7` (`84`) ❌ | **`12x6` (`72`)** ✅ | `42,9%` -> **`38,9% (28/72)`** | **`FAIL`** ✅ |
| `04022_7b_LRF_PVEL_opt.jpeg` *(LRF Baixa Res.)* | `12x6` (`72`) | fallback geométrico | **`12x6` (`72`)** ✅ | `13,9%` -> **`13,9% (10/72)`** | **`FAIL`** ✅ |

---

## 5. Resultados dos Testes Consolidados (Entrega 5)

Todas as execuções foram validadas em **Python 3.11** localmente (`python -m unittest discover -s tests -v`) e no pipeline CI oficial do GitHub Actions (**`LuminaPV CI Consolidation`** em `.github/workflows/ci.yml`), atingindo **126/126 testes automatizados aprovados (`100%`)** na `main` após o merge conjunto das PRs `#57`, `#59`–`#65`:

| Módulo de Teste | Qtd. | Status | Principais Cenários Validados |
| :--- | :---: | :---: | :--- |
| `tests/test_cv_engine.py` | **33** | **33/33 OK** | Homografia (rotações `±10°`, distorção trapezoidal, bordas escuras), Half-Cut `6x24` / `12x10`, **painéis reais PVEL (`20x6`, `24x6`, `12x6` MBB e LRF)**, edge case `< 32px`, **concorrência multi-thread `_YOLO_LOCK`**, célula única `1x1` TTA, `letterbox_square_pad`, calibração `YOLO_DEFECT_THRESHOLD`, recuperação de falsos negativos + energia diagonal `min(\|Gx\|,\|Gy\|)`, consistência espacial 2-passos + veto MBB, `datasets/amostra`, **Active Learning `review_sample()` append-only → ingestão em `train_yolo_cls.py`**. |
| `tests/test_api_integration.py` | **71** | **71/71 OK** | Isolamento padrão de `REDIS_URL` (`.invalid` fail-fast), service discovery, eleição de líder, locks distribuídos Lua, cache RYW + isolamento `use_yolo=true/false` + invalidação `model_sha256`, Auth JWT + OAuth 2.0 (PKCE/state/mock), persistência particionada por usuário, **reconciliação de histórico assíncrono Redis sem S3 + anti-ressurreição**, paginação S3 via `ContinuationToken`, sanitização de `user_id`/`scan_id`, *poison-pill* SQS, unificação de `X-Correlation-ID`, `/metrics`, `/logs/recent` RBAC e **proxy Active Learning com failover multi-worker `404`/`502`**. |
| `tests/test_issue_51_fault_tolerance.py` | **8** | **8/8 OK** | Atomicidade Lua em eleição (`_LUA_RENEW_LEADER` com `_held_lease_term`, `_LUA_STEP_DOWN_LEADER` sem colisão `worker-1`/`worker-10`), zero-loss em falha de `rpush` (retry/Reaper/recovery), `analyze_bulk` ordenado + sem vazamento de RAM, leitura/fechamento S3 fora do *event loop*, contagem real `LLEN` + rollback `LPUSH` na DLQ e MIME JPEG. |
| `tests/test_issue_52_security_hardening.py` | **5** | **5/5 OK** | Rejeição de senha padrão/fraca em `LUMINAPV_ENV=production`, desabilitação do seed `admin` e `NoSuchKey` sem fallback no `S3UserRepository`, RBAC (`401`/`403`) + mascaramento PII em `/api/v1/logs/recent`, JWT não-ASCII (`401`), corrida em `/register` (`409`), paginação/decriptação S3 sem vazamento em `/api/auth/status`, erro upstream OAuth (`502`) e fechamento do pool Redis de auth. |
| `tests/test_demo_entrega_5.py` | **6** | **6/6 OK** | Integridade do sample pack curado (`fixtures/demo_sample_pack/manifest.json`), execução ponta a ponta do roteiro `scripts/demo_entrega_5.py --no-docker` com failover sem perda, restauração garantida de container no `finally` sob `TimeoutError` e transição Active Learning `pending -> reviewed` (e degradação `404`). |
| `tests/test_e2e_system_consolidation.py` | **3** | **3/3 OK** | **Fluxo 1:** OAuth 2.0 + rotas protegidas + RBAC/anti-IDOR; **Fluxo 2:** Persistência de lotes particionados por usuário + sincronização de histórico + cache RYW; **Fluxo 3:** Queda real do worker líder + reeleição + *Orphan Task Reaper* + conclusão `COMPLETED` sem perda + rastreio autenticado por `correlation_id` em `/logs/recent` e `/metrics`. |
| **Total Consolidado (`main`)** | **126** | **126/126 (`100%`)** | **GitHub Actions CI (`ubuntu-latest`, Python 3.11):** Verde (`~1m40s`). |

### Evolução Histórica da Cobertura
- **Baseline pré-Entrega 4 (`b035751`):** `57` testes (`test_cv_engine` + `test_api_integration`).
- **Pós-PRs `#40`–`#45` (Entrega 4 & 5 Infra/Auth/Security/Observability/Demo/E2E):** `85` testes.
- **Pós-PR `#37` (Issue `#28` — Calibração IA):** `94` testes.
- **Pós-PR `#38` (Issue `#29` — Active Learning & Treinamento):** `100` testes.
- **Pós-Refinamentos de Performance AWS/Cache, Fluidez UI e Recall Real:** `102` testes.
- **Consolidação Final Entrega 5 (PRs `#57`, `#59`–`#65` na `main`):** **`126` testes (`100%` aprovados)**.

---

## 6. Rastreabilidade de Issues, Pull Requests e Referências Cruzadas

| Issue / PR | Escopo | Responsável | Status |
| :--- | :--- | :--- | :--- |
| **Entregas 1–3 (PRs `#1`–`#27`)** | Base CV/YOLOv8-cls, DNS/Discovery, Leases, Locks Lua, Cache RYW, Auth JWT, S3 Gallery, UI/A11y, Work Queue SQS (`b035751`) | Equipe LuminaPV | `MERGED` ([05-relatorio-entrega-3.md](05-relatorio-entrega-3.md)) |
| **Issue `#28` / PR `#37`** | Threshold `0.68`, `letterbox_square_pad` `224x224`, consistência espacial 2-passos `6x24` e invalidação `model_sha256` | `@Jkvzin` | `MERGED` |
| **Issue `#29` / PR `#38`** | Pipeline `train_yolo_cls.py` (CLAHE/ruído pré-letterbox) e `ActiveLearningCollector` (`0.50–0.75` + `/ai/active-learning/queue` RBAC) | `@Jkvzin` | `MERGED` |
| **Issue `#31` / PR `#43`** | Fila confiável Redis (`LMOVE`), *Orphan Task Reaper* no líder, Lua atômico idempotente e DLQ | `@JoaoGarciaM` | `MERGED` |
| **Issue `#32` / PR `#44`** | Proxy TLS/HTTPS (`deploy/tls/`), criptografia `AES-256-GCM` + `SSE-S3`, revogação JTI Redis, `X-Internal-Service-Token` e RBAC | `@JoaoGarciaM` | `MERGED` |
| **Issue `#33` / PR `#45`** | Roteiro reproduzível de demonstração, sample pack curado (`fixtures/demo_sample_pack/`) e CLI de failover (`scripts/demo_entrega_5.py`) | `@JoaoGarciaM` | `MERGED` |
| **Issue `#34` / PR `#40`** | Login federado OAuth 2.0 (GitHub/Google, PKCE/state) e persistência de lotes particionados por usuário | `@GrouwBer` | `MERGED` |
| **Issue `#35` / PR `#41`** | Logs estruturados JSON com `X-Correlation-ID`, métricas Prometheus/JSON e painel de monitoramento | `@GrouwBer` | `MERGED` |
| **Issue `#36` / PR `#42`** | Suíte E2E consolidada (`tests/test_e2e_system_consolidation.py`) e pipeline CI (`.github/workflows/ci.yml`) | `@GrouwBer` | `MERGED` |
| **Issue `#30` / PR `#39`** | Atualização dos diagramas arquiteturais e Relatório Técnico Final da Entrega 5 | `@Jkvzin` | `MERGED` |
| **Issues `#48`, `#49` / PR `#57`** | Divisor de grade adaptativo (painéis reais PVEL/MBB/Half-Cut retrato + `<32px`), thread-safety `_YOLO_LOCK`, curadoria Active Learning append-only → fine-tuning e isolamento de cache `use_yolo` | `@Jkvzin` | `MERGED` |
| **Issue `#51` / PR `#59`** | Eleição atômica Lua (`_LUA_RENEW_LEADER` / `_LUA_STEP_DOWN_LEADER` + `_held_lease_term`), zero-loss em retries/Reaper/DLQ, limites de RAM e I/O S3 não-bloqueante | `@JoaoGarciaM` | `MERGED` |
| **Issue `#52` / PR `#60`** | Hardening de produção (admin padrão, `S3UserRepository` `NoSuchKey`), RBAC/PII em `/api/v1/logs/recent`, JWT não-ASCII `401`, `/register` `409` e OAuth `502` | `@JoaoGarciaM` | `MERGED` |
| **Issue `#53` / PR `#63`** | Roteiro reproduzível Entrega 5, restauração garantida Docker (`finally`), passo Active Learning + painel real em `scripts/demo_entrega_5.py` | `@JoaoGarciaM` | `MERGED` |
| **Issue `#54` / PR `#61`** | Estabilização do console web (escopo `.seg`, cancelamento assíncrono `AbortSignal`, `safeCssUrl`, statusbar, `401`/`403` em logs e `gridDims` `6x20`) | `@GrouwBer` | `MERGED` |
| **Issue `#55` / PR `#62`** | Unificação `X-Correlation-ID`, paginação S3 via `ContinuationToken`, sanitização `user_id`/`scan_id`, MIME `/image`, *poison-pill* SQS e alinhamento `/metrics` | `@GrouwBer` | `MERGED` |
| **PR `#64`** | Reconciliação de lotes assíncronos no histórico Redis sem S3 (com anti-ressurreição), retomada automática `resumePendingBatch()` no frontend e `flush_pending=True` na fila Active Learning | `@Jkvzin` | `MERGED` |
| **Issue `#56` / PR `#65`** | Isolamento padrão de `REDIS_URL` (`.invalid` fail-fast) em `test_api_integration.py`, failover multi-worker `404`/`502` em `proxy_active_learning_review` e consolidação CI **126/126** | `@Jkvzin` / `@GrouwBer` | `MERGED` |
| **Issue `#50` / PR `#58`** | Atualização final dos diagramas arquiteturais, calibração PVEL e consolidação deste Relatório Técnico Final da Entrega 5 | `@Jkvzin` | **Consolidação Final** |

### Documentos Relacionados
- [docs/README.md](README.md) — Índice geral da documentação do repositório.
- [docs/04-relatorio-entrega-4.md](04-relatorio-entrega-4.md) — Relatório dedicado à Entrega 4 (Tolerância a Falhas, Segurança e Monitoramento).
- [README.md](../README.md) — Visão geral da plataforma, diagrama atualizado, referência completa da API, variáveis de ambiente e guia de execução.
- [docs/02-roteiro-demonstracao-final.md](02-roteiro-demonstracao-final.md) — Roteiro reproduzível de demonstração prática da Entrega 5, *sample pack* EL e simulação de failover sem perda.
- [docs/03-calibracao-modelo-yolo.md](03-calibracao-modelo-yolo.md) — Curva Precision-Recall / FPR da calibração do threshold `YOLOv8-cls` sobre `datasets/amostra`.
- [docs/05-relatorio-entrega-3.md](05-relatorio-entrega-3.md) — Relatório técnico dos pilares da Entrega 3 e runbook de failover.
- [docs/06-guia-implantacao-gcp.md](06-guia-implantacao-gcp.md) — Guia de implantação em produção no Google Cloud Run com Work Queue, segurança e smoke tests autenticados.
- [docs/07-especificacao-design-ui.md](07-especificacao-design-ui.md) — Especificação de design e tokens visuais do Console LuminaPV.
