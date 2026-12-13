# Calibração de Threshold YOLOv8-cls & Padronização Letterbox (Issue #28)

Este documento registra a curva Precision-Recall / FPR medida sobre o conjunto real de células EL (`datasets/amostra`, 280 amostras: 206 `Defeito`, 74 `Sem defeito`) utilizando `letterbox_square_pad(..., target_size=224)` e extração explícita de `probs.data[def_idx]`, bem como os resultados consolidados nos painéis de referência.

## 1. Curva Precision-Recall / Taxa de Falsos Positivos (`datasets/amostra`, `N=280`)

| Threshold (`YOLO_DEFECT_THRESHOLD`) | TP | TN | FP | FN | Precision | Recall | F1-Score | FPR (`FP / (FP+TN)`) | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` *(baseline)* | 201 | 67 | 7 | 5 | 0.9663 | 0.9757 | 0.9710 | 0.0946 | 0.9571 |
| `0.55` | 201 | 67 | 7 | 5 | 0.9663 | 0.9757 | 0.9710 | 0.0946 | 0.9571 |
| `0.60` | 201 | 68 | 6 | 5 | 0.9710 | 0.9757 | 0.9734 | 0.0811 | 0.9607 |
| `0.65` | 201 | 68 | 6 | 5 | 0.9710 | 0.9757 | 0.9734 | 0.0811 | 0.9607 |
| **`0.68` *(padrão adotado)*** | **201** | **68** | **6** | **5** | **0.9710** | **0.9757** | **0.9734** | **0.0811** | **0.9607** |
| `0.70` | 198 | 69 | 5 | 8 | 0.9754 | 0.9612 | 0.9682 | 0.0676 | 0.9536 |
| `0.75` | 197 | 70 | 4 | 9 | 0.9801 | 0.9563 | 0.9681 | 0.0541 | 0.9536 |

**Justificativa da escolha (`0.68`):**
- Reduz a taxa de falsos positivos (FPR) de `9.46%` (`0.50`) para `8.11%` (`0.68`) mantendo **Recall de 97.57%** (sem perda de `TP=201`) e atingindo o maior **F1-Score (`0.9734`)** e maior **Accuracy (`0.9607`)** da faixa avaliada.
- Em `0.70` e `0.75`, ocorre queda de Recall (`0.9757 -> 0.9612 / 0.9563`, aumentando `FN` de `5` para `8`/`9`), razão pela qual `0.68` foi fixado como `DEFAULT_YOLO_DEFECT_THRESHOLD`.

## 2. Resultados nos Painéis de Referência (`cv_engine.evaluate_module`, `use_yolo=True`)

### A. Painéis Sintéticos e Reais Consolidados (Entregas 4 e 5 — Issues `#28`, `#48` e `#49`)

| Fixture | Topologia Real | Grade Antes (`#48`) | Grade Atual (`#48`) | Células Defeituosas | Dano (%) | Status |
| :--- | :---: | :---: | :---: | ---: | ---: | :--- |
| `scan_module_6x10_pass.png` | `6x10` (`60`) | `6x10` | **`6x10`** (`60`) | `1/60` | `1.7%` | `PASS` |
| `scan_module_6x12_fail.png` | `6x12` (`72`) | `6x12` | **`6x12`** (`72`) | `7/72` | `9.7%` | `FAIL` |
| `scan_module_12x10_fail.png` | `12x10` (`120`) | `12x10` | **`12x10`** (`120`) | `8/120` | `6.7%` | `FAIL` |
| `scan_module_tilted_6x10.png` | `6x10` (`60`) | `6x10` | **`6x10`** (`60`) | `2/60` | `3.3%` | `PASS` |
| `Electroluminescence+(EL)+Testing+for+PV+Modules.webp` | `6x24` (`144`) | `6x24` | **`6x24`** (`144`) | `45/144` | `31.2%` | `FAIL` |
| `04022_4a_size_PVEL_opt.jpeg` *(Real PVEL Half-Cut)* | `20x6` (`120`) | `16x6` (`96`) ❌ | **`20x6`** (`120`) ✅ | `4/120` | `3.3%` | `PASS` *(era `6.2% FAIL`)* |
| `04022_4b_size_PVEL_opt.jpeg` *(Real PVEL Half-Cut)* | `24x6` (`144`) | `16x6` (`96`) ❌ | **`24x6`** (`144`) ✅ | `16/144` | `11.1%` | `FAIL` *(era `21.9%`)* |
| `04022_6b_MBB_PVEL_opt.jpeg` *(Real PVEL 5-Busbar MBB)* | `12x6` (`72`) | `12x7` (`84`) ❌ | **`12x6`** (`72`) ✅ | `28/72` | `38.9%` | `FAIL` *(era `42.9%`)* |
| `04022_7b_LRF_PVEL_opt.jpeg` *(Real PVEL LRF)* | `12x6` (`72`) | fallback geométrico | **`12x6`** (`72`) ✅ | `10/72` | `13.9%` | `FAIL` |

**Evoluções técnicas que resolveram os casos reais PVEL (`#48` e `#49`):**
- **Normalização interior sem platô (`_normalize_interior_profile`) + suavização adaptativa por resolução:** impediu que molduras pretas comprimissem vales internos em módulos compactos (`20x6` / `24x6` em `~400px` de altura) e preservou o ápice exato das frestas em painéis inclinados.
- **Rejeição sub-harmônica / rede alternada de barramentos MBB (`_prune_subharmonic_dividers`):** eliminou divisões falsas causadas por barramentos centrais em painéis 5-busbar (`04022_6b_MBB`), recuperando a grade exata `12x6`.
- **Recorte proporcional da fenda central Half-Cut em retrato (`segment_panel_cells`):** removeu a faixa escura da junção central em `20x6` e `24x6`, eliminando falsos positivos em toda a fileira adjacente ao barramento central (`04022_4a` corrigido de `FAIL` para `PASS`).
- **Veto radiométrico adaptativo `drop_p2_clean_limit`:** calibrado sobre a mediana do próprio módulo (`max(0.29, min(0.42, median_drop_p2 * 1.25))`), reduzindo falsos positivos em células sadias de painéis MBB sem perder recall de microfissuras.
