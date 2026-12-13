# Roteiro de Demonstração Prática — Entrega 5 (LuminaPV / Solar-Automata)

**Objetivo:** Apresentar, ao vivo ou em vídeo gravado (**10–12 minutos**), todas as capacidades consolidadas do cluster distribuído **LuminaPV**: subida segura via TLS/HTTPS, autenticação OAuth 2.0 / JWT com RBAC, inspeção óptica de módulos Full-Cell, Half-Cut (`6x24`) e painel real PVEL, curadoria **Active Learning** (*Human-in-the-Loop*), observabilidade por `X-Correlation-ID`, **injeção de falha real com recuperação sem perda de módulos** e persistência de histórico por usuário.

---

## 0. Checklist de Pré-Voo & Subida Limpa do Zero

Antes de iniciar a gravação ou apresentação ao vivo, valide todos os itens abaixo:

- [ ] **Portas livres no host:** `80`, `443` (Nginx TLS proxy), `8080` (Gateway), `6379` (Redis), `8001` e `8002` (Workers).
- [ ] **Variáveis / credenciais:** `.env` revisado (em desenvolvimento, `LUMINAPV_ENV=development`; em produção/AWS, segredos fortes e credenciais OAuth/AWS configuradas).
- [ ] **Pacote curado validado:** [`fixtures/demo_sample_pack/`](../fixtures/demo_sample_pack/README.md) presente (`5` amostras determinísticas) + fixtures reais PVEL opcionais em `tests/fixtures/`.
- [ ] **Subida limpa do zero:** executar `docker compose down -v` e `docker compose up --build -d` e confirmar `healthy` em todos os serviços.

### Windows PowerShell (5.1+)
```powershell
docker compose down -v
docker compose up --build -d
docker compose ps
```

### Linux / macOS (Bash)
```bash
docker compose down -v && docker compose up --build -d
docker compose ps
```

**Serviços esperados (`healthy`):**
- `luminapv-registry` (Redis `state.luminapv.local:6379`)
- `luminapv-node2-worker-1` (`worker-1.luminapv.local:8001`)
- `luminapv-node2-worker-2` (`worker-2.luminapv.local:8002`)
- `luminapv-node1-gateway` (`gateway.luminapv.local:8080`)
- `luminapv-tls-proxy` (Nginx TLS 1.2/1.3 em `https://localhost:443` com redirect `80 -> 443`)

---

## Cronograma Sugerido (Vídeo / Ao Vivo · 10–12 min)

| Janela | Ato | Foco Principal | Critério Visual de Sucesso |
| :--- | :--- | :--- | :--- |
| **0:00 – 2:00** | **Ato 1** | Cluster TLS/HTTPS + Topologia | `2` workers `ONLINE`, `1` `LEADER` (`term >= 1`), headers HSTS/CSP/`X-Correlation-ID`. |
| **2:00 – 4:00** | **Ato 2** | Login OAuth 2.0 / JWT & RBAC | Login autenticado no console + `POST /api/v1/cluster/election` bloqueado com `HTTP 403` para `operator`. |
| **4:00 – 6:45** | **Ato 3** | Inspeção Mista + Painel Real + Active Learning | Grades `6x10`, `6x12`, `6x24` e real segmentadas; célula incerta curada na aba **Active Learning** (`pending -> reviewed`). |
| **6:45 – 9:30** | **Ato 4** | Failover Real (`docker kill`) & Observabilidade | Reeleição automática, `6/6` módulos completos (`0` perdas), logs rastreados por `X-Correlation-ID` na aba **Monitoramento**. |
| **9:30 – 11:30** | **Ato 5** | Persistência Cross-Session & Encerramento | Sync + Logout + Relogin restaurando histórico na aba **Histórico**. |

---

## Ato 1 — Subida do Cluster Seguro & Topologia Inicial (0:00 – 2:00)

1. Verificar saúde detalhada via HTTPS (propagando `X-Correlation-ID` explícito para rastreabilidade fim-a-fim):

**PowerShell:**
```powershell
$CORR = "corr-demo5-live-001"
curl.exe -k -i -H "X-Correlation-ID: $CORR" https://localhost/api/v1/health/detailed
curl.exe -k -s -H "X-Correlation-ID: $CORR" https://localhost/api/v1/cluster/status
```

**Linux / macOS:**
```bash
CORR="corr-demo5-live-001"
curl -k -i -H "X-Correlation-ID: $CORR" https://localhost/api/v1/health/detailed
curl -ks -H "X-Correlation-ID: $CORR" https://localhost/api/v1/cluster/status | jq .
```

2. **Pontos para destacar na apresentação:**
   - Cabeçalhos de segurança ativos (`Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-Correlation-ID`).
   - Topologia no Console Web (`https://localhost` → aba **Topologia do Cluster**): `2` workers `ONLINE` (`worker-1` e `worker-2`) e exatamente `1` nó eleito `LEADER` com `term >= 1`.

---

## Ato 2 — Login OAuth 2.0, Perfil & Bloqueio RBAC (2:00 – 4:00)

1. No Console Web (`https://localhost`), realize login via **OAuth 2.0** (GitHub/Google) ou com o operador de desenvolvimento (`operador@luminapv.local` / `LuminaPV@2026`).
2. Via CLI, registre um operador comum (`role: operator`), valide `/api/auth/me` e demonstre o bloqueio **RBAC `403 Forbidden`** ao tentar acionar eleição administrativa (`/api/v1/cluster/election`):

**PowerShell (compatível com Windows PowerShell 5.1):**
```powershell
$opAuth = (@{ name = "Operador Campo"; email = "op.campo@luminapv.local"; password = "OperatorDemo!2026"; role = "operator" } | ConvertTo-Json -Compress) | `
  curl.exe -k -s -X POST https://localhost/api/auth/register `
  -H "Content-Type: application/json" `
  --data-binary "@-" | ConvertFrom-Json
if (-not $opAuth.access_token) {
  # Fallback caso a conta já exista (HTTP 409 Conflict em reexecuções)
  $opAuth = (@{ email = "op.campo@luminapv.local"; password = "OperatorDemo!2026" } | ConvertTo-Json -Compress) | `
    curl.exe -k -s -X POST https://localhost/api/auth/login `
    -H "Content-Type: application/json" `
    --data-binary "@-" | ConvertFrom-Json
}
$OP_TOKEN = $opAuth.access_token

curl.exe -k -s -H "Authorization: Bearer $OP_TOKEN" https://localhost/api/auth/me
# Esperado: HTTP 403 Forbidden (RBAC cluster:admin exigido)
curl.exe -k -i -X POST -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/cluster/election?action=step_down"
```

**Linux / macOS:**
```bash
REG_RESP=$(curl -ks -X POST https://localhost/api/auth/register \
  -H "Content-Type: application/json" \
  -d '{"name":"Operador Campo","email":"op.campo@luminapv.local","password":"OperatorDemo!2026","role":"operator"}')
OP_TOKEN=$(printf '%s' "$REG_RESP" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('access_token',''))")
if [ -z "$OP_TOKEN" ]; then
  OP_TOKEN=$(curl -ks -X POST https://localhost/api/auth/login \
    -H "Content-Type: application/json" \
    -d '{"email":"op.campo@luminapv.local","password":"OperatorDemo!2026"}' \
    | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")
fi

curl -ks -H "Authorization: Bearer $OP_TOKEN" https://localhost/api/auth/me
curl -k -i -X POST -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/cluster/election?action=step_down"
```

---

## Ato 3 — Inspeção de Painéis (Full-Cell, Half-Cut, Real PVEL) & Curadoria Active Learning (4:00 – 6:45)

1. No Console Web (ou via API), envie em lote as 5 imagens de [`fixtures/demo_sample_pack/`](../fixtures/demo_sample_pack/README.md) (e opcionalmente um painel real PVEL de `tests/fixtures/`, quando disponível após merge da PR #57 / Issue #48):
   - `01_module_6x10_pass.png` → `6x10` Full-Cell (`PASS`)
   - `02_module_6x12_fail_multicrack.png` → `6x12` Full-Cell (`FAIL`)
   - `03_module_6x10_tilted.png` → `6x10` inclinado com retificação homográfica (`PASS`)
   - `04_module_6x24_halfcut_fail.png` → `6x24` Half-Cut `144` células em paisagem (`FAIL`)
   - `05_cell_active_learning_borderline.png` → célula unitária `1x1` na zona cinzenta `0.50–0.75` para curadoria Active Learning

**PowerShell:**
```powershell
curl.exe -k -s -H "Authorization: Bearer $OP_TOKEN" -H "X-Correlation-ID: $CORR" `
  -F "files=@fixtures/demo_sample_pack/01_module_6x10_pass.png" `
  -F "files=@fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png" `
  -F "files=@fixtures/demo_sample_pack/03_module_6x10_tilted.png" `
  -F "files=@fixtures/demo_sample_pack/04_module_6x24_halfcut_fail.png" `
  -F "files=@fixtures/demo_sample_pack/05_cell_active_learning_borderline.png" `
  https://localhost/api/v1/analyze/bulk
```

**Linux / macOS:**
```bash
curl -ks -H "Authorization: Bearer $OP_TOKEN" -H "X-Correlation-ID: $CORR" \
  -F "files=@fixtures/demo_sample_pack/01_module_6x10_pass.png" \
  -F "files=@fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png" \
  -F "files=@fixtures/demo_sample_pack/03_module_6x10_tilted.png" \
  -F "files=@fixtures/demo_sample_pack/04_module_6x24_halfcut_fail.png" \
  -F "files=@fixtures/demo_sample_pack/05_cell_active_learning_borderline.png" \
  https://localhost/api/v1/analyze/bulk
```

2. **Curadoria Active Learning (Console Web + API · requer perfil `admin`/`engineer`/`auditor` e integração com PR #57 / Issues #49 e #54):**
   - No Console Web, abra a aba **Active Learning**, filtre por **PENDENTES**, inspecione o recorte da célula incerta (`P(def)` entre `50%` e `75%`) e clique em **✓ Boa** ou **✕ Defeituosa**.
   - Via CLI (usando token de administrador/engenheiro `$ADM_TOKEN`):

**PowerShell (compatível com Windows PowerShell 5.1):**
```powershell
$admAuth = (@{ email = "operador@luminapv.local"; password = "LuminaPV@2026" } | ConvertTo-Json -Compress) | `
  curl.exe -k -s -X POST https://localhost/api/auth/login `
  -H "Content-Type: application/json" `
  --data-binary "@-" | ConvertFrom-Json
$ADM_TOKEN = $admAuth.access_token

$alQueue = curl.exe -k -s -H "Authorization: Bearer $ADM_TOKEN" `
  "https://localhost/api/v1/ai/active-learning/queue?review_status=pending&limit=10&include_thumbs=true" | ConvertFrom-Json
$SAMPLE_ID = $alQueue.items[0].sample_id

(@{ sample_id = $SAMPLE_ID; human_label = "defeituosa" } | ConvertTo-Json -Compress) | `
  curl.exe -k -s -X POST https://localhost/api/v1/ai/active-learning/review `
  -H "Authorization: Bearer $ADM_TOKEN" `
  -H "Content-Type: application/json" `
  --data-binary "@-"

curl.exe -k -s -H "Authorization: Bearer $ADM_TOKEN" `
  "https://localhost/api/v1/ai/active-learning/queue?review_status=reviewed&limit=10"
```

**Linux / macOS:**
```bash
ADM_TOKEN=$(curl -ks -X POST https://localhost/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"operador@luminapv.local","password":"LuminaPV@2026"}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

SAMPLE_ID=$(curl -ks -H "Authorization: Bearer $ADM_TOKEN" \
  "https://localhost/api/v1/ai/active-learning/queue?review_status=pending&limit=10&include_thumbs=true" \
  | python3 -c "import sys,json; items=json.load(sys.stdin).get('items',[]); print(items[0]['sample_id'] if items else '')")

curl -ks -X POST https://localhost/api/v1/ai/active-learning/review \
  -H "Authorization: Bearer $ADM_TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"sample_id\":\"$SAMPLE_ID\",\"human_label\":\"defeituosa\"}"

curl -ks -H "Authorization: Bearer $ADM_TOKEN" \
  "https://localhost/api/v1/ai/active-learning/queue?review_status=reviewed&limit=10" | jq .
```

3. **Pontos para destacar na apresentação:**
   - Preservação de orientação paisagem `6x24` (`1184x529`) e fenda central sem distorção.
   - Caixas delimitadoras alinhadas às células após retificação homográfica (`03_module_6x10_tilted.png`) e validação em painel real PVEL (`--include-real-panel`).
   - Fechamento do ciclo *Human-in-the-Loop*: amostra incerta transicionando `pending -> reviewed` na aba **Active Learning**.

---

## Ato 4 — Simulação de Queda de Nó, Recuperação Zero-Loss & Observabilidade (6:45 – 9:30)

1. Submeta um lote maior (6 módulos) propagando `$CORR` e **derrube abruptamente o worker líder** durante o processamento:

**PowerShell:**
```powershell
$batchResp = curl.exe -k -s -H "Authorization: Bearer $OP_TOKEN" -H "X-Correlation-ID: $CORR" `
  -F "files=@fixtures/demo_sample_pack/01_module_6x10_pass.png" `
  -F "files=@fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png" `
  -F "files=@fixtures/demo_sample_pack/03_module_6x10_tilted.png" `
  -F "files=@fixtures/demo_sample_pack/04_module_6x24_halfcut_fail.png" `
  -F "files=@fixtures/demo_sample_pack/01_module_6x10_pass.png" `
  -F "files=@fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png" `
  https://localhost/api/v1/analyze/bulk | ConvertFrom-Json

# Simular falha abrupta (SIGKILL) no worker líder
docker kill luminapv-node2-worker-1

# Acompanhar conclusão do lote e logs rastreados pelo X-Correlation-ID (requer Authorization)
curl.exe -k -s -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/batches/$($batchResp.batch_id)"
curl.exe -k -s -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/logs/recent?correlation_id=$CORR&limit=20"
```

**Linux / macOS:**
```bash
BATCH_ID=$(curl -ks -H "Authorization: Bearer $OP_TOKEN" -H "X-Correlation-ID: $CORR" \
  -F "files=@fixtures/demo_sample_pack/01_module_6x10_pass.png" \
  -F "files=@fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png" \
  -F "files=@fixtures/demo_sample_pack/03_module_6x10_tilted.png" \
  -F "files=@fixtures/demo_sample_pack/04_module_6x24_halfcut_fail.png" \
  -F "files=@fixtures/demo_sample_pack/01_module_6x10_pass.png" \
  -F "files=@fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png" \
  https://localhost/api/v1/analyze/bulk | python3 -c "import sys,json; print(json.load(sys.stdin)['batch_id'])")

docker kill luminapv-node2-worker-1
curl -ks -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/batches/$BATCH_ID" | jq .
curl -ks -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/logs/recent?correlation_id=$CORR&limit=20" | jq .
```

2. **Observabilidade no Console Web:** abra a aba **Monitoramento**, filtre pelo `$CORR` e mostre os eventos `BATCH_INGESTED`, `TASK_STARTED`, `LEADER_ELECTED` e `TASK_COMPLETED` correlacionados entre `node1_gateway` e `node2_worker`.
3. **Resultado esperado:**
   - O lease do `worker-1` expira no Redis (`8s`), o `worker-2` assume como novo `LEADER` (`term` incrementado).
   - O *Orphan Task Reaper* do novo líder detecta a tarefa presa em `luminapv:queue:processing:worker-1`, reenfileira em `luminapv:queue:tasks` e o lote finaliza com `completed_modules == 6` (`100%`, **zero módulos perdidos**).
4. Suba novamente o worker derrubado (em execução automatizada via `demo_entrega_5.py`, o bloco `finally` já garante essa restauração): `docker start luminapv-node2-worker-1`.

---

## Ato 5 — Persistência por Usuário (9:30 – 11:30)

1. Sincronize os resultados concluídos do lote para o histórico do usuário via `POST /api/v1/user/history/sync`, execute logout, novo login e consulte o histórico restaurado em `GET /api/v1/user/history` *(nota: `scripts/demo_entrega_5.py` realiza esse sync automaticamente)*:

**PowerShell (compatível com Windows PowerShell 5.1):**
```powershell
$batchFinal = curl.exe -k -s -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/batches/$($batchResp.batch_id)" | ConvertFrom-Json
$syncBody = @{ modules = $batchFinal.modules } | ConvertTo-Json -Depth 8 -Compress
$syncBody | curl.exe -k -s -X POST -H "Authorization: Bearer $OP_TOKEN" -H "Content-Type: application/json" --data-binary "@-" https://localhost/api/v1/user/history/sync

curl.exe -k -s -X POST -H "Authorization: Bearer $OP_TOKEN" https://localhost/api/auth/logout
$relogin = (@{ email = "op.campo@luminapv.local"; password = "OperatorDemo!2026" } | ConvertTo-Json -Compress) | `
  curl.exe -k -s -X POST https://localhost/api/auth/login `
  -H "Content-Type: application/json" `
  --data-binary "@-" | ConvertFrom-Json
curl.exe -k -s -H "Authorization: Bearer $($relogin.access_token)" "https://localhost/api/v1/user/history?limit=20"
```

**Linux / macOS:**
```bash
curl -ks -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/batches/$BATCH_ID" \
  | python3 -c "import sys,json; print(json.dumps({'modules': json.load(sys.stdin).get('modules', [])}))" \
  | curl -ks -X POST -H "Authorization: Bearer $OP_TOKEN" -H "Content-Type: application/json" -d @- \
    https://localhost/api/v1/user/history/sync

curl -ks -X POST -H "Authorization: Bearer $OP_TOKEN" https://localhost/api/auth/logout
NEW_TOKEN=$(curl -ks -X POST https://localhost/api/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"op.campo@luminapv.local","password":"OperatorDemo!2026"}' \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")
curl -ks -H "Authorization: Bearer $NEW_TOKEN" "https://localhost/api/v1/user/history?limit=20" | jq .
```

---

## Execução Automatizada (`scripts/demo_entrega_5.py`) & Plano de Contingência

### Contra Docker Compose ativo (HTTPS + `docker kill` real com restauração garantida em `finally`)
```bash
python scripts/demo_entrega_5.py --base-url https://localhost --simulate-failover --output-dir demo_outputs
# Opcionalmente incluindo painel real PVEL no Ato 3:
python scripts/demo_entrega_5.py --base-url https://localhost --simulate-failover --include-real-panel --output-dir demo_outputs
```

### Plano de Contingência (`--no-docker`, sem depender de daemon Docker)
Caso haja indisponibilidade do Docker daemon durante a apresentação, execute em modo in-process local:
```bash
python scripts/demo_entrega_5.py --no-docker --simulate-failover --output-dir demo_outputs
```

### Saída de Referência Validada (`--no-docker --simulate-failover`)
```text
==============================================================================
  ATO 3 — Inspeção em Lote (6x10, 6x12, Tilted, 6x24 Half-Cut, 1x1 AL)
==============================================================================
  - 01_module_6x10_pass.png                  | Grid=6x10  | Def=1  (  1.7%) | Status=PASS | GrayZone=26
  - 02_module_6x12_fail_multicrack.png       | Grid=6x12  | Def=7  (  9.7%) | Status=FAIL | GrayZone=30
  - 03_module_6x10_tilted.png                | Grid=6x10  | Def=2  (  3.3%) | Status=PASS | GrayZone=10
  - 04_module_6x24_halfcut_fail.png          | Grid=6x24  | Def=18 ( 12.5%) | Status=FAIL | GrayZone=51
  - 05_cell_active_learning_borderline.png   | Grid=1x1   | Def=1  (100.0%) | Status=FAIL | GrayZone=1

==============================================================================
  ATO 4 — Simulação de Queda de Worker & Recuperação Zero-Loss
==============================================================================
  Failover       : worker-1 -> worker-2 (0.36 ms)
  Completos      : 6/6 | Falhos=0 | Perdidos=0

==============================================================================
  RESUMO FINAL — DEMONSTRAÇÃO ENTREGA 5
==============================================================================
  Status Geral       : PASS
  Ato 3 Batch        : 5/5 completos (6433.5 ms)
  Ato 4 Batch        : 6/6 completos, 0 perdidos (3975.19 ms)
  Histórico Ato 5    : 11 itens restaurados após relogin
```

### Validação Standalone via `test_panel.py`
```bash
python test_panel.py --image fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png --output resultado_painel_demo.png
```

---

## Troubleshooting Rápido
- **Certificado autoassinado recusado pelo `curl` / script:** use `-k` no `curl` ou omita `--verify-ssl` em `scripts/demo_entrega_5.py`.
- **`docker kill` demora para eleger novo líder:** aguarde até `8–12s` (`LEADER_LEASE_TTL_SECONDS=8` + `REAPER_INTERVAL_SECONDS=4`). O bloco `finally` do `demo_entrega_5.py` reinicia automaticamente o container abatido mesmo em timeout.
- **Porta `80`/`443` ocupada no host:** pare serviços locais concorrentes antes de subir `luminapv-tls-proxy`, ou rode o script com `--base-url http://localhost:8080`.
