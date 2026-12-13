# LuminaPV — Pacote Curado de Amostras (Entrega 5)

Este diretório contém o pacote padronizado e determinístico de imagens de eletroluminescência (EL) para demonstração ao vivo via **Console Web**, execução CLI com `test_panel.py` e validação automatizada com `scripts/demo_entrega_5.py`.

## Amostras Incluídas e Resultados Validados (`cv_engine.evaluate_module`, `use_yolo=True`)

| Arquivo | Cenário | Resolução | Grade Detectada | Defeitos / Dano | Status | Confiança Mínima / Zona Cinzenta (`0.50–0.75`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `01_module_6x10_pass.png` | Full-Cell 60 células saudável (`< 5%` dano) | `802x498` | `6x10` (`60`) | `1` (`1.7%`) | `PASS` | `0.5125` |
| `02_module_6x12_fail_multicrack.png` | Full-Cell 72 células multi-defeito (`>= 5%` dano) | `954x498` | `6x12` (`72`) | `5` (`6.9%`) | `FAIL` | `0.5129` |
| `03_module_6x10_tilted.png` | Painel 60 células inclinado (retificação homográfica) | `922x618` | `6x10` (`60`) | `2` (`3.3%`) | `PASS` | `0.5047` (células `[39, 54, 56]`) |
| `04_module_6x24_halfcut_fail.png` | Half-Cut 144 células em paisagem com fenda central e falhas | `1184x529` | `6x24` (`144`) | `18` (`12.5%`) | `FAIL` | `0.7287` (células `[56, 117]`) |
| `05_cell_active_learning_borderline.png` | Célula unitária `1x1` calibrada para zona cinzenta de Active Learning | `300x300` | `1x1` (`1`) | `1` (`100.0%`) | `FAIL` | `0.7140` (célula `[0]`) |

## Como Regenerar

```bash
python fixtures/demo_sample_pack/generate_sample_pack.py
```

## Como Validar com `test_panel.py`

```bash
python test_panel.py --image fixtures/demo_sample_pack/02_module_6x12_fail_multicrack.png --output resultado_painel_demo.png
```

## Validação Combinada com Painel Real (`demo_entrega_5.py`)

O pacote curado mantém as `5` amostras determinísticas em `manifest.json`. Para incluir também um painel real PVEL/EL durante a demonstração do Ato 3, passe `--include-real-panel` (ou `--real-panel <caminho>`):

```bash
python scripts/demo_entrega_5.py --no-docker --simulate-failover --include-real-panel --output-dir demo_outputs
```
