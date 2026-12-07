# Roteiro de Demonstração Prática — Entrega 5 (LuminaPV / Solar-Automata)

**Objetivo:** Apresentar, ao vivo ou em vídeo gravado (~10–12 minutos), todas as capacidades consolidadas do cluster distribuído **LuminaPV**: subida segura via TLS/HTTPS, autenticação OAuth 2.0 / JWT com RBAC, inspeção óptica de módulos Full-Cell e Half-Cut (`6x24`), Active Learning, observabilidade por `correlation_id`, **injeção de falha real com recuperação sem perda de módulos** e persistência de histórico por usuário.

---

## 0. Pré-requisitos e Subida Limpa do Zero

Antes da apresentação, valide o pacote curado em [`fixtures/demo_sample_pack/`](../fixtures/demo_sample_pack/README.md) e suba o ambiente limpo:

### Windows PowerShell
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
- `luminapv-tls-proxy` (Nginx TLS 1.2/1.3 em `https://localhost:443` com redirect `80 -> 443`, após merge da PR #44 (Issue #32))

---

## Ato 1 — Subida do Cluster Seguro & Topologia Inicial (0:00 – 2:00)

1. Verificar saúde detalhada via HTTPS (com `X-Correlation-ID` explícito para rastreabilidade):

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

> **Fallback HTTP direto** (caso esteja rodando antes do merge do proxy TLS): substitua `https://localhost` por `http://localhost:8080` e `/api/v1/health/detailed` por `/health`.

2. **Pontos para destacar na apresentação:**
   - Cabeçalhos de segurança ativos (`Strict-Transport-Security`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-Correlation-ID`).
   - Topologia no Console Web (`https://localhost` → aba **Topologia do Cluster**): `2` workers `ONLINE` (`worker-1` e `worker-2`) e exatamente `1` nó eleito `LEADER` com `term >= 1`.

---

## Ato 2 — Login OAuth 2.0, Perfil & Bloqueio RBAC (2:00 – 4:00)

1. No Console Web (`https://localhost`), realize login via **OAuth 2.0** (GitHub/Google, PR #40) ou com o operador padrão (`operador@luminapv.local` / `LuminaPV@2026`).
2. Via CLI, registre um operador comum (`role: operator`), valide `/api/auth/me` e demonstre o bloqueio **RBAC `403 Forbidden`** ao tentar acionar eleição administrativa (`/api/v1/cluster/election`):

**PowerShell (compatível com Windows PowerShell 5.1):**
```powershell
$opAuth = curl.exe -k -s -X POST https://localhost/api/auth/register `
  -H "Content-Type: application/json" `
  -d '{"name":"Operador Campo","email":"op.campo@luminapv.local","password":"OperatorDemo!2026","role":"operator"}' | ConvertFrom-Json
if (-not $opAuth.access_token) {
  # Fallback caso a conta já exista (HTTP 409 Conflict em reexecuções)
  $opAuth = curl.exe -k -s -X POST https://localhost/api/auth/login `
    -H "Content-Type: application/json" `
    -d '{"email":"op.campo@luminapv.local","password":"OperatorDemo!2026"}' | ConvertFrom-Json
}
$OP_TOKEN = $opAuth.access_token

curl.exe -k -s -H "Authorization: Bearer $OP_TOKEN" https://localhost/api/auth/me
# Esperado após merge da PR #44 (Issue #32): HTTP 403 Forbidden (RBAC cluster:admin exigido)
curl.exe -k -i -X POST -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/cluster/election?action=step_down"
```

**Linux / macOS:**
```bash
REG_RESP=$(curl -ks -X POST https://localhost/api/auth/register \
  -H "Content-Type: application/json" \
  -d '{"name":"Operador Campo","email":"op.campo@luminapv.local","password":"OperatorDemo!2026","role":"operator"}')
OP_TOKEN=$(printf '%s' "$REG_RESP" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('access_token',''))")
if [ -z "$OP_TOKEN" ]; then
  # Fallback caso HTTP 409 Conflict em reexecuções
  OP_TOKEN=$(curl -ks -X POST https://localhost/api/auth/login \
    -H "Content-Type: application/json" \
    -d '{"email":"op.campo@luminapv.local","password":"OperatorDemo!2026"}' \
    | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")
fi

curl -ks -H "Authorization: Bearer $OP_TOKEN" https://localhost/api/auth/me
curl -k -i -X POST -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/cluster/election?action=step_down"
```

---

## Ato 3 — Inspeção de Painéis + Evolução da IA (4:00 – 6:30)

1. No Console Web (ou via API), envie em lote as 5 imagens de [`fixtures/demo_sample_pack/`](../fixtures/demo_sample_pack/README.md):
   - `01_module_6x10_pass.png` → `6x10` Full-Cell (`1.7%` dano, `PASS`)
   - `02_module_6x12_fail_multicrack.png` → `6x12` Full-Cell (`6.9%` dano, `FAIL`)
   - `03_module_6x10_tilted.png` → `6x10` inclinado com retificação homográfica (`3.3%` dano, `PASS`)
   - `04_module_6x24_halfcut_fail.png` → `6x24` Half-Cut `144` células em paisagem (`12.5%` dano, `FAIL`)
   - `05_cell_active_learning_borderline.png` → célula unitária `1x1` com confiança `0.7140` (zona cinzenta `0.50–0.75` para curadoria Active Learning)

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

2. **Pontos para destacar na apresentação:**
   - Preservação de orientação paisagem `6x24` (`1184x529`) e fenda central sem distorção.
   - Caixas delimitadoras alinhadas às células após retificação homográfica (`03_module_6x10_tilted.png`).
   - Célula limítrofe (`conf=0.7140`) elegível à fila de Active Learning (`0.50–0.75`).

---

## Ato 4 — Simulação de Queda de Nó & Recuperação Sem Perda (6:30 – 9:30)

1. Submeta um lote maior (6 módulos) e **derrube abruptamente o worker líder** durante o processamento:

**PowerShell:**
```powershell
# 1. Submeter lote maior propagando o mesmo correlation_id
$batchResp = curl.exe -k -s -H "Authorization: Bearer $OP_TOKEN" -H "X-Correlation-ID: $CORR" `
  -F "files=@fixtures/demo_sample_pack/01_module_6x10_pass.png" `
  -F "files=@fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png" `
  -F "files=@fixtures/demo_sample_pack/03_module_6x10_tilted.png" `
  -F "files=@fixtures/demo_sample_pack/04_module_6x24_halfcut_fail.png" `
  -F "files=@fixtures/demo_sample_pack/01_module_6x10_pass.png" `
  -F "files=@fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png" `
  https://localhost/api/v1/analyze/bulk | ConvertFrom-Json

# 2. Simular falha abrupta (SIGKILL) no worker-1
docker kill luminapv-node2-worker-1

# 3. Acompanhar reeleição, logs pelo correlation_id (usando nomes de serviço do Compose) e conclusão do lote
docker compose logs --since 60s node1_gateway node2-worker-2 | Select-String $CORR
curl.exe -k -s -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/batches/$($batchResp.batch_id)"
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
docker compose logs --since 60s node1_gateway node2-worker-2 | grep "$CORR"
curl -ks -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/batches/$BATCH_ID" | jq .
```

2. **Resultado esperado:**
   - O lease do `worker-1` expira no Redis (`8s`), o `worker-2` assume como novo `LEADER` (`term` incrementado).
   - O *Orphan Task Reaper* do novo líder detecta a tarefa presa em `luminapv:queue:processing:worker-1`, reenfileira em `luminapv:queue:tasks` e o lote finaliza com `completed_modules == 6` (`100%`, **zero módulos perdidos**).
3. Após validar o failover, suba novamente o worker derrubado: `docker start luminapv-node2-worker-1`.

---

## Ato 5 — Persistência por Usuário (9:30 – 11:00)

1. Sincronize os resultados concluídos do lote para o histórico do usuário via `POST /api/v1/user/history/sync`, execute logout, novo login e consulte o histórico restaurado em `GET /api/v1/user/history` *(nota: `scripts/demo_entrega_5.py` realiza esse sync automaticamente)*:

**PowerShell (compatível com Windows PowerShell 5.1):**
```powershell
$batchFinal = curl.exe -k -s -H "Authorization: Bearer $OP_TOKEN" "https://localhost/api/v1/batches/$($batchResp.batch_id)" | ConvertFrom-Json
$syncBody = @{ modules = $batchFinal.modules } | ConvertTo-Json -Depth 8 -Compress
$syncBody | curl.exe -k -s -X POST -H "Authorization: Bearer $OP_TOKEN" -H "Content-Type: application/json" --data-binary "@-" https://localhost/api/v1/user/history/sync

curl.exe -k -s -X POST -H "Authorization: Bearer $OP_TOKEN" https://localhost/api/auth/logout
$relogin = curl.exe -k -s -X POST https://localhost/api/auth/login `
  -H "Content-Type: application/json" `
  -d '{"email":"op.campo@luminapv.local","password":"OperatorDemo!2026"}' | ConvertFrom-Json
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

## Execução Automatizada (`scripts/demo_entrega_5.py`) & `test_panel.py`

Para executar os 5 Atos de forma 100% automatizada com validação assertiva de `completed_modules == total_modules`:

### Contra Docker Compose ativo (HTTPS + `docker kill` real)
```bash
python scripts/demo_entrega_5.py --base-url https://localhost --simulate-failover --output-dir demo_outputs
```

### Modo local sem Docker (`--no-docker`, validado neste repositório)
```bash
python scripts/demo_entrega_5.py --no-docker --simulate-failover --output-dir demo_outputs
```

### Saída de Referência Validada (`--no-docker --simulate-failover`)
```text
==============================================================================
  ATO 3 — Inspeção em Lote (6x10, 6x12, Tilted, 6x24 Half-Cut, 1x1 AL)
==============================================================================
  - 01_module_6x10_pass.png                  | Grid=6x10  | Def=1  (  1.7%) | Status=PASS | GrayZone=34
  - 02_module_6x12_fail_multicrack.png       | Grid=6x12  | Def=5  (  6.9%) | Status=FAIL | GrayZone=28
  - 03_module_6x10_tilted.png                | Grid=6x10  | Def=2  (  3.3%) | Status=PASS | GrayZone=3
  - 04_module_6x24_halfcut_fail.png          | Grid=6x24  | Def=18 ( 12.5%) | Status=FAIL | GrayZone=2
  - 05_cell_active_learning_borderline.png   | Grid=1x1   | Def=1  (100.0%) | Status=FAIL | GrayZone=1

==============================================================================
  ATO 4 — Simulação de Queda de Worker & Recuperação Zero-Loss
==============================================================================
  Failover       : worker-1 -> worker-2 (1.37 ms)
  Completos      : 6/6 | Falhos=0 | Perdidos=0
```

### Validação Standalone via `test_panel.py`
```bash
python test_panel.py --image fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png --output resultado_painel_demo.png
```

---

## Troubleshooting Rápido
- **Certificado autoassinado recusado pelo `curl` / script:** use `-k` no `curl` ou omita `--verify-ssl` em `scripts/demo_entrega_5.py`.
- **`docker kill` demora para eleger novo líder:** aguarde até `8–12s` (`LEADER_LEASE_TTL_SECONDS=8` + `REAPER_INTERVAL_SECONDS=4`).
- **Porta `80`/`443` ocupada no host:** pare serviços locais concorrentes antes de subir `luminapv-tls-proxy`, ou rode o script com `--base-url http://localhost:8080`.
