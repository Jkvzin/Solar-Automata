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

| Fixture | Grade Detectada | Células Defeituosas | Dano (%) | Status |
| :--- | :--- | ---: | ---: | :--- |
| `scan_module_6x10_pass.png` | `6x10` (`60`) | `1/60` | `1.7%` | `PASS` |
| `scan_module_6x12_fail.png` | `6x12` (`72`) | `7/72` | `9.7%` | `FAIL` |
| `scan_module_12x10_fail.png` | `12x10` (`120`) | `8/120` | `6.7%` | `FAIL` |
| `scan_module_tilted_6x10.png` | `6x10` (`60`) | `2/60` | `3.3%` | `PASS` |
