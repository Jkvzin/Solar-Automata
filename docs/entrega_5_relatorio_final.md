# Relatório Técnico Final — Entregas 4 e 5: Arquitetura Distribuída, Segurança, IA Calibrada e Active Learning (LuminaPV / Solar-Automata)

**Repositório:** `https://github.com/Jkvzin/Solar-Automata`  
**Plataforma:** **LuminaPV** — Inspeção Óptica Automatizada de Módulos Fotovoltaicos por Eletroluminescência (EL)  
**Consolidação:** Entregas 3, 4 e 5 (`main` + PRs #37 e #38 das Issues #28 e #29)

---

## 1. Resumo Executivo e Arquitetura Distribuída Final

A plataforma **Solar-Automata (LuminaPV)** automatiza o controle de qualidade industrial de módulos fotovoltaicos por imagens de Eletroluminescência (EL), integrando um gateway assíncrono de orquestração (`node1_gateway`), um cluster de *workers* de Visão Computacional (`node2_worker` com `OpenCV`, `SciPy` e `YOLOv8-cls`), barramento de estado em **Redis** (`state.luminapv.local`), mensageria e armazenamento na **AWS (SQS/S3)** e o console técnico **LuminaPV Console** (`frontend/`).

Após a consolidação da **Entrega 3** (`docs/entrega_3_relatorio.md`), o sistema evoluiu nas **Entregas 4 e 5** para uma arquitetura orientada a filas confiáveis (*Work Queue* + *Competing Consumers*), segurança ponta a ponta (OAuth 2.0, TLS/HTTPS, criptografia em repouso e RBAC), observabilidade distribuída (`X-Correlation-ID` e métricas de inferência) e um motor de IA calibrado com padronização *letterbox* `224x224`, filtro espacial `6x24` e ciclo contínuo de **Active Learning (*Human-in-the-Loop*)**.

### 1.1. Diagrama de Topologia Distribuída Consolidada (Mermaid)

```mermaid
flowchart TB
    Client["Console Web LuminaPV (OAuth 2.0 GitHub/Google + Monitoramento)"]
    TLS["Proxy Reverso TLS 1.2/1.3 (HTTPS 443 + Security Headers)"]
    GW["Node 1: node1_gateway (gateway.luminapv.local:8080 - FastAPI + RBAC + AES-GCM + Correlation-ID)"]

    subgraph StateLayer["Camada de Estado, Coordenacao e Mensageria"]
        Redis["Redis Registry (state.luminapv.local:6379) - Leases, Locks Lua, Processing/DLQ, RYW Cache, Logs"]
        SQS["AWS SQS (fila-imagens-paineis-solares - Long Polling + VisibilityTimeout)"]
        S3["AWS S3 (SSE-AES256 - users/user_id/scans, reports, batches + active_learning)"]
    end

    subgraph WorkerCluster["Node 2: Cluster de Workers (service://luminapv-vision-worker)"]
        W1["worker-1.luminapv.local:8001 (LEADER - Competing Consumer + Orphan Task Reaper)"]
        W2["worker-2.luminapv.local:8002 (FOLLOWER - Competing Consumer + Failover)"]
    end

    subgraph AIPipeline["Pipeline YOLOv8-cls Calibrado (node2_worker/cv_engine.py)"]
        P1["1. CLAHE + Homografia Convex Hull 4 Retas"]
        P2["2. Segmentacao Adaptativa Full-Cell e Half-Cut"]
        P3["3. letterbox_square_pad 224x224 sem Distorcao"]
        P4["4. Batch YOLOv8-cls (YOLO_DEFECT_THRESHOLD=0.68)"]
        P5["5. Consistencia Espacial 6x24 (Barramento cols//2)"]
        P6["6. ActiveLearningCollector (0.50 <= P <= 0.75 -> manifest.jsonl)"]
    end

    Client -->|"HTTPS + OAuth2 + Bearer JWT"| TLS
    TLS -->|"HTTP/Internal + X-Correlation-ID"| GW
    GW -->|"Auth, RBAC, Locks Lua, Fila & Batch State"| Redis
    GW -->|"Task Msg + Audit Events"| SQS
    GW -->|"Particao users/user_id/ (SSE-AES256)"| S3
    SQS -->|"Competing Consumers"| W1
    SQS -->|"Competing Consumers"| W2
    Redis -->|"BLMOVE processing / Leases / RYW Cache"| W1
    Redis -->|"BLMOVE processing / Leases / RYW Cache"| W2
    W1 --> P1
    W2 --> P1
    P1 --> P2 --> P3 --> P4 --> P5 --> P6
    P6 -->|"PNG + manifest.jsonl + S3"| S3
```

### 1.2. Diagrama Estruturado da Pilha e Fluxo de Dados (ASCII)

```text
+-----------------------------------------------------------------------------------+
|  [Browser / Console LuminaPV]  <-- OAuth 2.0 (GitHub/Google, PKCE + state) -->    |
+-----------------------------------------+-----------------------------------------+
                                          | HTTPS (TLS 1.2/1.3 + HSTS + X-Correlation-ID)
                                          v
+-----------------------------------------------------------------------------------+
|  [Proxy TLS] ---> [node1_gateway (gateway.luminapv.local:8080)]                   |
|   - Auth JWT + Blacklist Redis (luminapv:auth:revoked:{jti}) + RBAC + Anti-IDOR   |
|   - Criptografia em repouso (AES-256-GCM/Fernet) + SSE-S3 (AES256)                |
|   - Ingestao POST /api/v1/analyze/bulk -> 202 Accepted + poll_url                 |
|   - Particionamento por usuario: users/{user_id}/scans | reports | batches        |
+-------------------+-----------------------------------+---------------------------+
                    |                                   |
                    v                                   v
+---------------------------------------+   +---------------------------------------+
|  [Redis: state.luminapv.local:6379]   |   |  [AWS S3 & SQS (Ports & Adapters)]    |
|  - Discovery: luminapv:services:*     |   |  - S3 raw_uploads/ & users/{uid}/     |
|  - Leader Lease: luminapv:leader NX   |   |  - S3 active_learning/uncertain_crops |
|  - Locks Lua: lock:module:{sha256}    |   |  - SQS Work Queue & Audit Events      |
|  - Fila Confiavel: tasks ->           |   |    (VisibilityTimeout + Retry/DLQ)    |
|    processing:{node_id} -> dlq        |   +-------------------+-------------------+
|  - Cache RYW: replica:module:{sha}    |                       |
+-------------------+-------------------+                       |
                    |                                           |
                    +---------------------+---------------------+
                                          | Competing Consumers + Orphan Task Reaper
                                          v
+-----------------------------------------------------------------------------------+
|  [node2_worker Replicas: worker-1 (8001, LEADER) & worker-2 (8002, FOLLOWER)]     |
|   CLAHE + Homografia -> Segmentacao -> Letterbox 224x224 -> Batch YOLOv8-cls      |
|   (YOLO_DEFECT_THRESHOLD=0.68) -> Consistencia Espacial 6x24 -> Active Learning   |
|   -> GET /api/v1/ai/active-learning/queue -> Fine-Tuning Radiometrico             |
+-----------------------------------------------------------------------------------+
```

### 1.3. Fluxo Ponta a Ponta (Sequência Síncrona/Assíncrona)

```mermaid
sequenceDiagram
    participant Op as "Operador (Console Web)"
    participant GW as "node1_gateway (RBAC + Correlation-ID)"
    participant R as "Redis (state.luminapv.local)"
    participant Q as "Fila (AWS SQS / Redis Reliable Queue)"
    participant W as "node2_worker (LEADER/FOLLOWER)"
    participant AL as "ActiveLearningCollector"

    Op->>GW: "POST /api/v1/analyze/bulk (Bearer JWT + Imagens)"
    GW->>R: "Adquire lock:module:{sha256} (SET NX EX) + Inicializa luminapv:batch:{id}"
    GW->>Q: "Publica task_msg (batch_id, scan_id, user_id, correlation_id)"
    GW-->>Op: "HTTP 202 Accepted (batch_id, poll_url, X-Correlation-ID)"
    W->>Q: "Consome tarefa (SQS receive_message ou BLMOVE -> processing:{node_id})"
    W->>R: "Consulta cache Read-Your-Writes (valida model_sha256)"
    alt "Cache Miss"
        W->>W: "CLAHE + Homografia + Letterbox 224x224 + Batch YOLO (0.68) + Espacial 6x24"
        W->>AL: "Enfileira async crops na zona cinzenta (0.50 <= P <= 0.75)"
        W->>R: "Replica resultado (Primary-Backup) + Atualiza lote (Lua atomico)"
    end
    Op->>GW: "GET /api/v1/batches/{batch_id}"
    GW->>R: "Verifica propriedade user_id e le estado consolidado"
    GW-->>Op: "HTTP 200 OK (status=COMPLETED, metrics, cells)"
```

### 1.4. Modelo Formal de Consistência (CAP / PACELC)

| Plano do Sistema | Garantia Adotada | Classificação CAP / PACELC | Mecanismo Implementado |
| :--- | :--- | :--- | :--- |
| **Cache de Inferência & Réplicas** | *Read-Your-Writes* (RYW) no primário + *Eventual Consistency* entre caches locais (`LRUReplicaStore`) | **PA / EL** | Escrita síncrona no Redis (`luminapv:replica:module:*`) antes do ACK; leitura subsequente pelo gateway/cliente enxerga o resultado imediatamente, mantendo disponibilidade em fallback local se o Redis cair. |
| **Coordenação & Locks Distribuídos** | Exclusão mútua com *lease* temporizado e liberação atômica | **CP (por chave com TTL)** | `SET resource token NX EX 30` + script Lua `_LUA_RELEASE_LOCK`; liderança via `SET luminapv:leader NX EX 8`. |
| **Fila de Tarefas & Estado de Lote** | Entrega *at-least-once* com atualização idempotente por `scan_id` | **PA / EC parcial** | Fila confiável (`processing:{node_id}` + *Orphan Task Reaper* + `DLQ`), evitando perda de lotes em queda de worker sem bloqueio síncrono de múltiplas réplicas. |

---

## 2. Stack Tecnológica e Justificativas de Engenharia

| Camada | Tecnologia | Papel e Justificativa Técnica |
| :--- | :--- | :--- |
| **API Gateway & Workers** | **Python 3.11 + FastAPI + Uvicorn + Pydantic v2** | I/O assíncrono nativo (`asyncio`), validação estrita de contratos (`ModuleResult`, `CellInspection`, `BatchStatusResponse`) e baixo *overhead* em containers. |
| **Estado, Coordenação & Fila** | **Redis 7 (`redis.asyncio`) + Scripts Lua** | Operações atômicas em sub-milissegundo para *Service Discovery*, *leader leases*, locks distribuídos, fila confiável (`processing` + DLQ) e cache RYW. |
| **Armazenamento & Mensageria Cloud** | **AWS S3 + AWS SQS (`boto3`)** | Persistência durável particionada por operador (`users/{user_id}/`), *Long Polling* SQS com `VisibilityTimeout` e arquitetura *Ports & Adapters* com fallback local offline. |
| **Visão Computacional & Geometria** | **OpenCV (`cv2`) + NumPy + SciPy (`ndimage`, `signal`)** | Normalização CLAHE, decomposição de Convex Hull em 4 retas colineares, homografia $3 \times 3$, perfis de projeção Sobel/vales e morfologia espacial na grade. |
| **Classificação Neural & MLOps** | **PyTorch + Ultralytics YOLOv8n-cls (`best.pt`, `224x224`)** | Inferência vetorizada em lote (*Batch Inference*) em memória, *letterbox* isotrópico, calibração por classe (`probs.data[def_idx]`) e pipeline de *fine-tuning* radiométrico. |
| **Segurança & Identidade** | **JWT (HS256), PBKDF2-SHA256, OAuth 2.0, AES-256-GCM/SSE-S3, TLS** | Login federado (GitHub/Google), proteção anti-CSRF (`state` + PKCE), blacklist distribuída de `jti`, RBAC por escopos e cifragem em trânsito/repouso. |
| **Console Operacional** | **HTML5 + CSS Variables + ES6 Modules (`frontend/`)** | Zero dependência de *bundler*, canvas HiDPI interativo (pan/zoom), visualização da topologia de cluster, logs/métricas e exportação CSV. |

---

## 3. Evolução da Entrega 4: Tolerância a Falhas, Segurança, OAuth 2.0 e Observabilidade

As frentes arquiteturais definidas nas Issues #31, #32, #34 e #35 complementam o núcleo distribuído entregue na Entrega 3:

1. **Tolerância a Falhas & Recuperação Automática sem Perda (Issue #31):**
   - Evolução do consumo em fila Redis para o padrão **Reliable Work Queue** (`BLMOVE`/`LMOVE` atômico de `luminapv:queue:tasks` para `luminapv:queue:processing:{node_id}` com metadado `luminapv:task:inflight:{scan_id}`).
   - **Orphan Task Reaper no Líder:** O worker eleito `LEADER` monitora periodicamente filas `processing:*` de nós cujo *heartbeat* expirou (`luminapv:services:vision-worker:{node_id}`) ou que ultrapassaram o timeout de processamento, reenfileirando tarefas até `MAX_TASK_RETRIES=3` e encaminhando falhas recorrentes para a **Dead-Letter Queue** (`luminapv:queue:dlq`).
   - Atualização atômica e idempotente de `luminapv:batch:{batch_id}` indexada por `scan_id` para evitar contagem duplicada após *failover*.
2. **Autenticação Federada OAuth 2.0 & Persistência por Usuário (Issue #34):**
   - Fluxo **OAuth 2.0 Authorization Code + PKCE + `state` anti-CSRF** para provedores **GitHub** e **Google** (com modo *mock* determinístico `OAUTH_MOCK_ENABLED` para validação offline), reconciliado aos repositórios `InMemoryUserRepository` e `S3UserRepository` em `node1_gateway/auth.py`.
   - Particionamento estrito de imagens originais, anotadas, relatórios JSON e histórico sob `users/{user_id}/scans/`, `users/{user_id}/reports/` e `users/{user_id}/batches/` (`node1_gateway/history.py` e `node2_worker/sqs_task_consumer.py`).
3. **Segurança Ponta a Ponta — TLS/HTTPS, Criptografia em Repouso e RBAC (Issue #32):**
   - Terminação **TLS 1.2/1.3** via proxy reverso + cabeçalhos de segurança (`HSTS`, `X-Content-Type-Options`, `X-Frame-Options`), `ServerSideEncryption="AES256"` nos uploads S3, cifragem de segredos OAuth em repouso, revogação distribuída de tokens no Redis (`luminapv:auth:revoked:{jti}`) e matriz **RBAC** (`viewer`, `operator`, `engineer`, `auditor`, `admin`) com proteção anti-IDOR.
4. **Observabilidade Distribuída (Issue #35):**
   - Logs estruturados em JSON com propagação de `X-Correlation-ID` entre Gateway, fila SQS/Redis e Worker, registro de latências por etapa (`homography_ms`, `grid_segmentation_ms`, `yolo_inference_ms`, `total_module_ms`) e endpoints `/api/v1/health/detailed` e `/api/v1/metrics`.

---

## 4. Evolução do Motor de Visão Computacional, Calibração e Active Learning (Issues #28 e #29)

### 4.1. Padronização Sem Distorção (`letterbox_square_pad`)
Antes da Issue #28, os recortes de células eram enviados ao `YOLOv8-cls` sofrendo *stretch* anelástico para `224x224`, comprimindo ou esticando microfissuras em meias-células retangulares *Half-Cut* (`6x24` e `12x10`). Em `node2_worker/cv_engine.py`:
- Implementou-se `letterbox_square_pad(cell_crop, target_size=224, border_mode=cv2.BORDER_CONSTANT)`:
  - Escala isotrópica $s = \frac{224}{\max(h, w)}$ usando `cv2.INTER_AREA` na redução e `cv2.INTER_CUBIC` na ampliação.
  - *Padding* simétrico até `224x224` utilizando preenchimento constante com a **mediana das bordas** por padrão (e suporte iterativo a `cv2.BORDER_REFLECT_101`).
  - **Achado Experimental Crítico:** Em testes comparativos sobre os painéis reais, `BORDER_REFLECT_101` introduziu costuras espelhadas em bordas inclinadas/retangulares que elevaram os falsos positivos em `scan_module_tilted_6x10.png` (`8/60`, `13.3% FAIL`) e `6x24` (`85/144`), ao passo que o *padding* constante com a mediana das bordas manteve `2/60` (`3.3% PASS`) e `35/144` (`24.3% FAIL`), preservando integralmente os ângulos de microfissuras (`slope_ratio = 1.0 ± 0.15`).

### 4.2. Threshold Tuning por Classe (`YOLO_DEFECT_THRESHOLD`) e Cache
- As funções `classify_cell_yolo`, `classify_cells_batch_yolo` e `classify_single_cell_tta_yolo` extraem explicitamente `probs.data[def_idx]` (`_extract_defect_probability`) e aplicam `YOLO_DEFECT_THRESHOLD` (padrão calibrado **`0.68`**, configurável via env var).
- `get_model_sha256()` inclui o hash de `best.pt`, o código de `cv_engine.py` e a assinatura `|threshold={threshold:.4f}|letterbox=224|spatial=v1`, garantindo invalidação automática de entradas obsoletas no cache Redis sempre que o limiar ou os pesos forem alterados.

### 4.3. Consistência Espacial na Grade (`apply_spatial_grid_consistency`)
- Aplicada após a inferência por célula em `evaluate_module`, particiona automaticamente a grade para respeitar o barramento central físico:
  - `6x24` / `6x20` paisagem: metades independentes `[0 .. cols//2 - 1]` e `[cols//2 .. cols - 1]`;
  - `12x10` / `12x12` retrato: metades `[0 .. rows//2 - 1]` e `[rows//2 .. rows - 1]`.
- Utiliza conectividade 4/8-vizinhos e fechamento morfológico direcional (`1x3` e `3x1` com `BORDER_CONSTANT=0`) para suprimir falsos positivos isolados limítrofes sem suporte radiométrico e reforçar células adjacentes a trincas contíguas na mesma string/metade — preservando integralmente células `DEAD`, `HOT_SPOT`, `GRID_FAULT` e detecções de alta confiança.

### 4.4. Pipeline de Treinamento Radiométrico e Coletor Active Learning (Issue #29)
- **`node2_worker/training/train_yolo_cls.py`:** Pipeline CLI (`imgsz=224`) alinhado ao `letterbox_square_pad`, aplicando *augmentation* radiométrico estocástico (**CLAHE** com `clipLimit` em `[1.5, 4.0]` e `tileGridSize=(8, 8)`, **ruído gaussiano** $\sigma \in [2.0, 10.0]$ simulando sensor NIR/InGaAs, *jitter* de gama e flips H/V), ingestão combinada de datasets e amostras curadas de `manifest.jsonl`, além de relatório pós-treino com Matriz de Confusão e varredura de limiar ótimo.
- **`node2_worker/active_learning.py` (`ActiveLearningCollector`):** Isola de forma assíncrona (`ThreadPoolExecutor`) e não-bloqueante apenas *crops* pré-resize com probabilidade bruta na zona cinzenta **`0.50 <= P(defeituosa) <= 0.75`** (`ACTIVE_LEARNING_MIN_CONF` / `ACTIVE_LEARNING_MAX_CONF`), persistindo PNG sem perda, `manifest.jsonl` (`review_status="pending"`) e upload opcional para S3 (`active_learning/uncertain_crops/`, `SSE-AES256`), exposto via `GET /api/v1/ai/active-learning/queue`.

### 4.5. Tabela Comparativa Real de Métricas (Antes vs. Depois — Issues #28 e #29)

#### A. Dataset Real de Células Isoladas (`datasets/amostra` — 280 células: 206 `Defeito`, 74 `Sem defeito`)

| Cenário / Pipeline Avaliado | Amostras | TP | TN | FP | FN | Precision | Recall | F1-Score | Acurácia | Latência Lote |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Stretch (`0.50`, sem letterbox)** | 280 | 200 | 68 | 6 | 6 | 97,09% | 97,09% | 97,09% | 95,71% | 3470,06 ms |
| **Stretch + Threshold Calibrado (`0.68`)** | 280 | 200 | 69 | 5 | 6 | 97,56% | 97,09% | 97,32% | 96,07% | — |
| **Letterbox `224x224` + `YOLO_DEFECT_THRESHOLD=0.68` (PR #37)** | 280 | 200 | 68 | 6 | 6 | 97,09% | 97,09% | 97,09% | 95,71% | **3112,40 ms (-10,3%)** |
| **Split Validação `train_yolo_cls.py` (`val=20%`, `th=0.68`, PR #38)** | 56 (`15 boa / 41 def`) | 41 | 13 | 2 | 0 | 95,35% | **100,00%** | **97,62%** | **96,43%** | — |

> **Nota sobre o Split de Treino (`train_yolo_cls.py --augment-multiplier 2`):** A partir das 224 células restantes do split `train`, o pipeline gerou **672 amostras** padronizadas em `224x224` (`177 boa` + `495 defeituosa`) com *augmentation* radiométrico CLAHE + ruído gaussiano NIR.

#### B. Painéis de Referência Multi-Célula (`use_yolo=True`, comparando corte `0.50` vs. calibrado `0.68` + Letterbox + Espacial)

| Painel de Referência (`tests/fixtures/`) | Topologia | `th=0.50` (Defeituosas / Dano) | `th=0.68` + Espacial `6x24` (Defeituosas / Dano) | Veredito | Latência Média (`th=0.68`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `scan_module_6x10_pass.png` | `6x10` (60 Full-Cell) | `1/60` (`1,7%`) | `1/60` (`1,7%`) | `PASS` | `881,35 ms` |
| `scan_module_tilted_6x10.png` | `6x10` (Inclinado) | `2/60` (`3,3%`) | `2/60` (`3,3%`) | `PASS` | `865,26 ms` |
| `scan_module_6x12_fail.png` | `6x12` (72 Full-Cell) | `6/72` (`8,3%`) | `6/72` (`8,3%`) | `FAIL` | `1011,32 ms` |
| `scan_module_12x10_fail.png` | `12x10` (120 Half-Cut) | `8/120` (`6,7%`) | `8/120` (`6,7%`) | `FAIL` | `1518,02 ms` |
| `Electroluminescence+(EL)+Testing+for+PV+Modules.webp` | `6x24` (144 Half-Cut) | `36/144` (`25,0%`) | **`35/144` (`24,3%`)** | `FAIL` | `2373,76 ms` |

---

## 5. Resultados Consolidados da Suíte Automatizada (Entrega 5)

Todas as execuções foram realizadas em ambiente Python 3.11.9 com `python -m unittest discover -s tests -v`:

| Marco / Branch | Suíte Executada | Total | Aprovados | Tempo | Cobertura Principal |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Baseline `main` (pré-PR #37)** | `test_cv_engine` + `test_api_integration` | 57 | **57 (`100%`)** | 70,58s | Homografia, Half-Cut `6x24`, Coordenação, Auth JWT, S3/SQS Work Queue |
| **Issue #28 (`PR #37`)** | `test_cv_engine` + `test_api_integration` | 62 | **62 (`100%`)** | 39,46s | +5 testes: `letterbox_square_pad`, `YOLO_DEFECT_THRESHOLD`, espacial `6x24`, `model_sha256`, `datasets/amostra` |
| **Issue #29 (`PR #38`, Stacked)** | `test_cv_engine` + `test_api_integration` | **66** | **66 (`100%`)** | **35,95s** | +4 testes: CLAHE/ruído NIR, preparo dataset + Active Learning curado, isolamento zona cinzenta `0.50–0.75` + resiliência I/O, endpoint `/api/v1/ai/active-learning/queue` + S3 |

---

## 6. Rastreabilidade de Issues, Pull Requests e Referências Cruzadas

| Issue / PR | Escopo | Responsável | Status / Relação |
| :--- | :--- | :--- | :--- |
| **Entregas 1–3 (PRs #1–#27)** | Base CV/YOLOv8-cls, DNS/Discovery, Leases, Locks Lua, Cache RYW, Auth JWT, S3 Gallery, UI/A11y, Work Queue SQS (`b035751`) | Equipe LuminaPV | `MERGED` (detalhes em [entrega_3_relatorio.md](entrega_3_relatorio.md)) |
| **Issue #28 / PR #37** | Threshold `0.68`, `letterbox_square_pad` `224x224`, consistência espacial `6x24` e invalidação `model_sha256` | `@Jkvzin` | `OPEN` (`--base main`) |
| **Issue #29 / PR #38** | Pipeline `train_yolo_cls.py` (CLAHE/ruído) e `ActiveLearningCollector` (`0.50–0.75` + `/active-learning/queue`) | `@Jkvzin` | `OPEN` (*Stacked* sobre PR #37) |
| **Issue #30 (este documento)** | Atualização dos diagramas arquiteturais e Relatório Técnico Final da Entrega 5 | `@Jkvzin` | `OPEN` (`--base main`) |
| **Issues #31–#33** | Fila confiável (`processing`/DLQ + *reaper*), TLS/Criptografia/RBAC e Roteiro de Demonstração | `@JoaoGarciaM` | Escopo Entrega 4/5 |
| **Issues #34–#36** | OAuth 2.0 (GitHub/Google), Observabilidade (`correlation_id`/métricas) e Suíte E2E + CI | `@GrouwBer` | Escopo Entrega 4/5 |

### Documentos Relacionados
- [README.md](../README.md) — Visão geral da plataforma, variáveis de ambiente, endpoints e guia de execução.
- [docs/entrega_3_relatorio.md](entrega_3_relatorio.md) — Relatório técnico dos pilares da Entrega 3 e runbook de failover.
- [DEPLOYMENT_GCP.md](../DEPLOYMENT_GCP.md) — Guia de implantação em produção no Google Cloud Run.
