# Solar-Automata (LuminaPV) — README da Entrega 4

> **Escopo Oficial da Entrega 4:**
> - **Implementação de mecanismos de tolerância a falhas (detecção e recuperação)**
> - **Configuração de segurança: criptografia, autenticação e autorização**
> - **Logs básicos e monitoramento (observabilidade distribuída)**
>
> **Status:** Concluída, integrada na `main` e validada com **102/102 testes automatizados aprovados** (`python -m unittest discover -s tests -v`).

---

## 1. Visão Geral da Arquitetura na Entrega 4

Na **Entrega 4**, a plataforma distribuída **Solar-Automata (LuminaPV)** — que realiza inspeção óptica por Eletroluminescência (EL) de módulos fotovoltaicos via `OpenCV` + `YOLOv8-cls` — foi blindada para operação confiável em produção. A pilha evoluiu para 5 serviços orquestrados via Docker Compose (`luminapv-tls-proxy`, `node1_gateway`, `node2-worker-1`, `node2-worker-2` e `luminapv-registry` em Redis 7), integrando opcionalmente **Amazon S3** e **Amazon SQS**:

```mermaid
flowchart TB
    Browser["Console LuminaPV (frontend/ · OAuth 2.0 + Monitoramento)"]
    TLS["luminapv-tls-proxy (Nginx TLS 1.2/1.3 · 80 -> 443 · Security Headers)"]
    GW["node1_gateway (gateway.luminapv.local:8080 · JWT/OAuth2 · RBAC · AES-256-GCM · X-Correlation-ID)"]
    Redis["luminapv-registry (Redis 7 · Discovery · Leader Lease · Reliable Queue LMOVE · DLQ · RYW Cache · Logs/Metrics)"]
    AWS["AWS S3 (SSE-AES256 · users/user_id/) & AWS SQS (Task Queue + Audit Guard)"]
    W1["node2-worker-1 (worker-1.luminapv.local:8001 · LEADER · Competing Consumer + Orphan Reaper)"]
    W2["node2-worker-2 (worker-2.luminapv.local:8001 · FOLLOWER · Competing Consumer + Failover)"]

    Browser -->|"HTTPS + Bearer JWT / Cookie HttpOnly"| TLS
    TLS -->|"X-Forwarded-Proto + X-Correlation-ID"| GW
    GW -->|"Auth/JTI · Batch State · Reliable Queue · Logs"| Redis
    GW -->|"Raw Uploads (parallel S3) + Task Msg"| AWS
    GW -.->|"REST Interno (X-Internal-Service-Token)"| W1
    GW -.->|"REST Interno (X-Internal-Service-Token)"| W2
    Redis -->|"LMOVE processing:{node} · Heartbeat · RYW Cache"| W1
    Redis -->|"LMOVE processing:{node} · Heartbeat · RYW Cache"| W2
    AWS -->|"SQS Long Polling + VisibilityTimeout"| W1
    AWS -->|"SQS Long Polling + VisibilityTimeout"| W2
```

---

## 2. Pilar 1 — Tolerância a Falhas (Detecção e Recuperação)

Implementado principalmente em `node2_worker/sqs_task_consumer.py`, `node2_worker/main.py` e `node1_gateway/main.py` (PR `#43` + refinamentos de estabilidade e concorrência):

### 2.1. Detecção de Falhas
- **Heartbeats e Descoberta Dinâmica (`WorkerServiceRegistry`):** cada worker publica `luminapv:services:vision-worker:{node_id}` no Redis a cada `3s` com `TTL = 10s`. Se um container trava ou sofre `docker kill`, a chave expira automaticamente e o nó sai do catálogo ativo.
- **Eleição de Líder com Lease Atômico (`LeaderElectionManager`):** workers disputam `SET luminapv:leader <json> NX EX 8` (renovado a cada `2s` com termo monotônico em `luminapv:leader:term`). Em queda do líder, uma réplica `FOLLOWER` assume automaticamente a liderança e o papel de *Reaper*.
- **Inferência Não-Bloqueante (`asyncio.to_thread`):** a execução CPU-bound de `cv_engine.evaluate_module()` é executada fora do *event loop* principal (`node2_worker/sqs_task_consumer.py` e `node2_worker/main.py`), impedindo falsos timeouts de heartbeat ou perda indevida de liderança durante painéis pesados (`6x24`).
- **Rastreamento de Tarefas em Voo (`inflight`):** cada tarefa consumida registra `luminapv:task:inflight:{scan_id}` com `timeout_at` (`TASK_PROCESSING_TIMEOUT_SECONDS=60`).

### 2.2. Recuperação Automática sem Perda de Dados
- **Fila Confiável com `LMOVE` Atômico (`WorkerTaskConsumer`):** tarefas saem de `luminapv:queue:tasks` direto para `luminapv:queue:processing:{node_id}` de forma atômica, e só recebem ACK (`LREM` + deleção de `inflight` + `delete_message` no SQS) **após** inferência, replicação RYW e atualização do lote.
- **Orphan Task Reaper no Líder (`reap_orphaned_tasks`):** o worker `LEADER` varre periodicamente (`REAPER_INTERVAL_SECONDS=4.0`) todas as filas `luminapv:queue:processing:*` (ignorando com segurança o conjunto `luminapv:queue:processing:workers`), identifica tarefas presas de workers mortos ou expiradas e as reenfileira automaticamente até `MAX_TASK_RETRIES=3` (contabilizando em `luminapv:queue:metrics:recovered_tasks`).
- **Auto-Recuperação em Restart Rápido (`recover_own_processing_queue`):** ao subir após um crash rápido, o worker recupera tarefas pendentes na sua própria lista `processing:{node_id}`.
- **Dead-Letter Queue (DLQ) e Reprocessamento:** falhas permanentes (imagem corrompida) ou tarefas que excedem `MAX_TASK_RETRIES` vão para `luminapv:queue:dlq` sem travar a fila (*head-of-line poison pill*), gerenciáveis via `GET /api/v1/cluster/dlq` e `POST /api/v1/cluster/dlq/reprocess`.
- **Idempotência Atômica via Script Lua (`_LUA_UPDATE_BATCH_TRACKER`):** garante que reentregas pós-failover não dupliquem módulos em `luminapv:batch:{batch_id}` (indexado por `scan_id`) e promovam corretamente tarefas reprocessadas da DLQ.
- **Proteção contra Conflito de Fila SQS:** `SQSAuditConsumer` só é habilitado automaticamente quando `AWS_SQS_AUDIT_QUEUE_URL` aponta para uma fila separada de `AWS_SQS_QUEUE_URL`, e possui guarda defensiva que nunca deleta tarefas `INSPECT_MODULE`.
- **Replicação Primary-Backup & Cache RYW (`DistributedResultReplicator`):** resultados replicados no Redis com verificação de `model_sha256` (tanto em `get_cached_result` quanto em `get_replica_by_sha256`), evitando *model drift* e acelerando reenvios repetidos (~`13–23 ms`).

---

## 3. Pilar 2 — Segurança (Criptografia, Autenticação e Autorização)

Implementado em `deploy/tls/`, `node1_gateway/security.py`, `node1_gateway/auth.py`, `node1_gateway/history.py` e `node2_worker/main.py` (PRs `#40`, `#44` e integração RBAC da PR `#38`):

### 3.1. Criptografia em Trânsito e em Repouso
- **TLS 1.2 / 1.3 em Trânsito (`deploy/tls/`):** proxy reverso Nginx (`luminapv-tls-proxy`) terminando HTTPS na porta `443`, redirecionando `80 -> 443`, gerando certificados autoassinados de dev (`entrypoint.sh`, `generate_dev_certs.py`) e aplicando cabeçalhos de segurança (`HSTS`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `CSP`) também reforçados pelo `SecurityHeadersMiddleware`.
- **Criptografia Autenticada em Repouso (`AES-256-GCM`):** `DataEncryptor` em `node1_gateway/security.py` protege tokens OAuth no Redis (`luminapv:auth:oauth:{user_id}`) e campos sensíveis de contas de usuário no formato `enc:v1:...`.
- **Criptografia no Amazon S3 (`SSE-S3`):** todos os `put_object` no Gateway, Histórico, Worker e Active Learning enviam `ServerSideEncryption="AES256"`.
- **Validação Fail-Fast em Produção (`validate_security_configuration`):** quando `LUMINAPV_ENV=production`, bloqueia a inicialização caso `JWT_SECRET_KEY`, `DATA_ENCRYPTION_KEY` ou `INTERNAL_SERVICE_TOKEN` sejam fracos (`< 32` caracteres) ou iguais aos valores de desenvolvimento.

### 3.2. Autenticação
- **Autenticação Local Segura:** senhas com hash **PBKDF2-HMAC-SHA256** (`260.000` iterações + salt), emissão de tokens **JWT (HS256)** + cookie `HttpOnly` (`luminapv_token`).
- **OAuth 2.0 Federado (`GitHub` e `Google`):** fluxo *Authorization Code* com **PKCE** e token `state` anti-CSRF armazenado atomicamente no Redis (`luminapv:oauth:state:{token}`, consumido via `GETDEL`/Lua), além de modo determinístico offline (`OAUTH_MOCK_ENABLED=true`).
- **Revogação Distribuída de Sessões:** `POST /api/auth/logout` registra o `jti` na blacklist distribuída do Redis (`luminapv:auth:revoked:{jti}`) com TTL igual ao tempo restante do token.
- **Autenticação Inter-Serviços:** comunicação interna Gateway → Worker protegida pelo cabeçalho `X-Internal-Service-Token` (`hmac.compare_digest` em `verify_internal_service_token_middleware`).

### 3.3. Autorização (RBAC e Anti-IDOR)
- **Matriz RBAC Granular (`ROLE_SCOPES`):** papéis `viewer`, `user`, `operator`, `engineer`, `auditor` e `admin` verificados via `require_roles(...)` e `require_scopes(...)`:
  - `POST /api/v1/analyze/bulk`: exige escopo `batches:write` (bloqueia `viewer` e `auditor` com `403`).
  - `POST /api/v1/cluster/election`: exige `cluster:admin` (`admin`).
  - `GET/POST /api/v1/cluster/dlq*`: exige `dlq:admin` (`admin`).
  - `GET /api/v1/ai/active-learning/queue`: restrito a `engineer`, `auditor` e `admin`.
  - `GET /api/v1/admin/users` e `/api/v1/auth/users`: restrito a `admin`.
- **Bloqueio de Escalação de Privilégio:** cadastro público (`POST /api/auth/register`) recusa auto-atribuição de cargos privilegiados (`PRIVILEGED_ROLES = {"admin", "auditor", "engineer"}`).
- **Isolamento Anti-IDOR:** lotes (`GET /api/v1/batches/{batch_id}` e `/api/v1/user/batches/{batch_id}`) e histórico (`users/{user_id}/`) validam propriedade do `user_id`, retornando `401` para anônimos e `403` para outro operador.

---

## 4. Pilar 3 — Logs Básicos e Monitoramento (Observabilidade)

Implementado em `node1_gateway/observability.py`, `node2_worker/observability.py`, `node1_gateway/main.py` e `frontend/` (PR `#41`):

- **Logs Estruturados em JSON + `X-Correlation-ID`:** `StructuredJsonFormatter` gera logs JSON padronizados (`timestamp`, `level`, `service`, `node_id`, `correlation_id`, `batch_id`, `module_id`, `user_id`, `event`, `latency_ms`, `message`), propagando `X-Correlation-ID` de ponta a ponta (Nginx → Gateway → Fila SQS/Redis → Worker → Resposta HTTP).
- **Ring Buffer Distribuído de Logs:** `RingBufferLogHandler` mantém buffer em memória e espelha no Redis (`luminapv:logs:recent`), consultável em `GET /api/v1/logs/recent` com filtros (`level`, `correlation_id`, `batch_id`, `q`) e mascaramento de `user_id` para perfis sem `telemetry:read`.
- **Healthcheck Detalhado (`GET /api/v1/health/detailed`):** reporta status e latência `PING` do Redis (com credenciais mascaradas em `REDIS_URL`), lista de workers ativos com `role`/`term`/`model_sha256`, estado de S3/SQS e postura de segurança.
- **Métricas em Tempo Real (`GET /api/v1/metrics` — JSON e `?format=prometheus`):** agrega métricas do Gateway e dos workers (`luminapv:metrics:workers`), incluindo throughput HTTP, taxa de erro, profundidade de filas (`pending`, `inflight`, `dlq`, `recovered`), taxa de *cache hit* e latências médias/P95 por etapa de Visão Computacional (`homography_ms`, `grid_segmentation_ms`, `yolo_inference_ms`, `total_module_ms`, `per_cell_ms`).
- **Painel Visual de Monitoramento no Console (`frontend/`):** aba dedicada **Monitoramento** na doca inferior exibindo cartões de saúde, métricas de inferência/fila/cache e tabela filtrável de logs estruturados.

---

## 5. Evoluções Complementares Integradas (IA Calibrada, Active Learning & Performance)

Além dos 3 pilares obrigatórios da Entrega 4, o ciclo recente consolidou melhorias diretas na precisão do modelo e na responsividade ponta a ponta:

- **Calibração `YOLOv8-cls` & Redução de Falsos Negativos (`node2_worker/cv_engine.py`, PR `#37` + refinamentos):**
  - `letterbox_square_pad(224x224)` isotrópico sem distorção, threshold calibrado `YOLO_DEFECT_THRESHOLD=0.68` e filtro de consistência espacial 2-passos respeitando o barramento central Half-Cut (`6x24`, `12x10`).
  - Detector morfológico `MORPH_BLACKHAT` para micro-trincas finas, correção da recuperação híbrida (`hot-spot` e `micro-crack` de alto contraste) e energia de borda diagonal `min(|Gx|, |Gy|)` — recuperando **+8 trincas reais** no painel real `6x24` (`37/144 -> 45/144`, `31,2%`) e **100% de recall (`6/6`)** no benchmark multi-categoria sem falsos positivos.
- **Active Learning & Pipeline de Treino (`node2_worker/active_learning.py` e `node2_worker/training/train_yolo_cls.py`, PR `#38`):** captura assíncrona de células na zona cinzenta (`0.50–0.75`) em manifests *sharded* (`manifest.<NODE_ID>.jsonl`) + CLI de fine-tuning com *augmentation* radiométrico (CLAHE, gamma, ruído gaussiano NIR).
- **Performance AWS, Cache e Console Web:** uploads e leituras S3 paralelizados (`asyncio.gather`), eliminação de re-upload duplicado em cache hit, polling adaptativo no frontend (`250 ms` inicial), omissão de base64 gigante na aba `Payload bruto`, `Blob ObjectURL` no viewport e hover/pan/zoom via GPU (`translate3d` + `requestAnimationFrame`).

---

## 6. Rastreabilidade por Responsável (Entregas 4 e Consolidação)

| Responsável | Issues / PRs / Commits | Contribuições Principais |
| :--- | :--- | :--- |
| **João Victor (`@Jkvzin`)** | PRs `#37`, `#38`, `#39` + commits `1667589`, `9d54ffa`, `7c677de` + otimizações UI/CV | Calibração `YOLOv8-cls` (`letterbox 224x224`, threshold `0.68`, espacial 2-passos), Active Learning + proxy RBAC/`X-Internal-Service-Token`, pipeline de treino radiométrico, consolidação arquitetural, correção de roubo de fila SQS, bug do *Orphan Task Reaper* (`WRONGTYPE`), Lua duplicado, offload `asyncio.to_thread`, paralelização S3/cache, redução de falsos negativos (energia diagonal `min(\|Gx\|, \|Gy\|)`) e fluidez do frontend. |
| **João Guilherme (`@JoaoGarciaM`)** | PRs `#43`, `#44`, `#45` | Fila confiável Redis (`LMOVE`), *Orphan Task Reaper* no líder, DLQ e Lua idempotente (`#31`); proxy TLS/Nginx, `AES-256-GCM`, `SSE-S3`, revogação JTI e RBAC (`#32`); roteiro de demonstração, *sample pack* curado e CLI de failover `scripts/demo_entrega_5.py` (`#33`). |
| **Gustavo (`@GrouwBer`)** | PRs `#40`, `#41`, `#42` | OAuth 2.0 (GitHub/Google com PKCE/`state`) e lotes particionados por usuário (`#34`); logs estruturados JSON, `X-Correlation-ID`, `/health/detailed`, `/metrics` (JSON/Prometheus), `/logs/recent` e painel Monitoramento (`#35`); suíte E2E consolidada e CI GitHub Actions (`#36`). |

---

## 7. Como Rodar e Validar Localmente

### 7.1. Subir o Cluster Completo (Docker Compose)
```bash
docker compose up --build -d
docker compose ps
```
- **Console HTTP:** `http://localhost:8080/`
- **Console HTTPS (TLS 1.2/1.3):** `https://localhost/`
- **Credencial admin semeada (dev):** `operador@luminapv.local` / `LuminaPV@2026`

### 7.2. Validar Saúde, Segurança, Monitoramento e Failover
```bash
# 1. Saúde detalhada (Redis, Workers, Segurança)
curl -k https://localhost/api/v1/health/detailed

# 2. Métricas (JSON e Prometheus)
curl -k https://localhost/api/v1/metrics
curl -k "https://localhost/api/v1/metrics?format=prometheus"

# 3. Logs estruturados recentes
curl -k "https://localhost/api/v1/logs/recent?limit=20"

# 4. Demonstração automatizada com simulação de failover sem perda (sem Docker ou contra cluster ativo)
python scripts/demo_entrega_5.py --no-docker --simulate-failover
```

### 7.3. Executar a Suíte Completa de Testes (102 Testes)
```bash
python -m unittest discover -s tests -v
```

---

## 8. Documentação Relacionada
- [README.md](README.md) — Documentação geral do repositório, endpoints REST e variáveis de ambiente.
- [docs/entrega_5_relatorio_final.md](docs/entrega_5_relatorio_final.md) — Relatório técnico consolidado completo com métricas e diagramas.
- [docs/roteiro_demonstracao_entrega_5.md](docs/roteiro_demonstracao_entrega_5.md) — Passo a passo de demonstração e teste de failover ao vivo.
- [docs/entrega_3_relatorio.md](docs/entrega_3_relatorio.md) — Relatório dos pilares anteriores (Entrega 3: coordenação, nomeação e replicação).
- [docs/yolo_threshold_calibration.md](docs/yolo_threshold_calibration.md) — Curva Precision-Recall / FPR da calibração do modelo.
