# Documentação Técnica — Solar-Automata (LuminaPV)

Toda a documentação técnica, relatórios de entrega, diagramas de arquitetura, roteiro de demonstração e guias operacionais do projeto **Solar-Automata / LuminaPV** está centralizada neste diretório, ordenada por relevância para a **Entrega 5 (Final)**.

| Ordem | Documento | Descrição |
| :---: | :--- | :--- |
| **01** | [01-relatorio-tecnico-final.md](01-relatorio-tecnico-final.md) | **Relatório Técnico Final (Entrega 5):** arquitetura distribuída atualizada (diagramas Mermaid e ASCII), modelo CAP/PACELC, stack tecnológica, implementações das Entregas 4 e 5, calibração da IA/Active Learning, resultados dos `126/126` testes e rastreabilidade de PRs. |
| **02** | [02-roteiro-demonstracao-final.md](02-roteiro-demonstracao-final.md) | **Roteiro de Demonstração Prática (Entrega 5):** guia de apresentação em 5 atos (10–12 min), comandos PowerShell/Bash, simulação de failover real (`docker kill`) sem perda e plano de contingência (`scripts/demo_entrega_5.py --no-docker`). |
| **03** | [03-calibracao-modelo-yolo.md](03-calibracao-modelo-yolo.md) | **Calibração do Modelo `YOLOv8-cls`:** curva Precision-Recall / FPR em `datasets/amostra`, justificativa do threshold `0.68`, padronização *letterbox* `224x224` e benchmarks nos painéis reais PVEL. |
| **04** | [04-relatorio-entrega-4.md](04-relatorio-entrega-4.md) | **Relatório da Entrega 4:** tolerância a falhas (fila confiável `LMOVE`, *Orphan Task Reaper*, DLQ), segurança ponta a ponta (TLS 1.2/1.3, OAuth 2.0, `AES-256-GCM`, RBAC) e observabilidade distribuída. |
| **05** | [05-relatorio-entrega-3.md](05-relatorio-entrega-3.md) | **Relatório da Entrega 3:** coordenação distribuída (eleição de líder e locks Lua), esquema de nomeação/descoberta (`.luminapv.local`) e replicação Primary-Backup com consistência *Read-Your-Writes*. |
| **06** | [06-guia-implantacao-gcp.md](06-guia-implantacao-gcp.md) | **Guia de Implantação (Google Cloud Run):** passo a passo de deploy em produção, configuração de Redis/AWS SQS/S3, chaves de segurança e *smoke tests* autenticados. |
| **07** | [07-especificacao-design-ui.md](07-especificacao-design-ui.md) | **Especificação de Design & UI:** paleta *VS Code Dark Technical*, tokens CSS, contrastes de acessibilidade e padrões visuais do Console LuminaPV. |

## Outros Documentos no Repositório
- [README.md](../README.md) — Visão geral da plataforma, quickstart, referência da API REST e instruções de execução.
- [fixtures/demo_sample_pack/README.md](../fixtures/demo_sample_pack/README.md) — Descrição do pacote curado de 5 imagens EL usado na demonstração da Entrega 5.
