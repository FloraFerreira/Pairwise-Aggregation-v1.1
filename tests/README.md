# Testes automatizados — Pairwise Aggregation

A pasta contém testes pytest para os módulos do projeto.

## Executar

A partir da pasta raiz do projeto:

```bash
python -m pytest tests -v
```

## Organização

- `test_preprocessing.py`: testes unitários de pré-processamento.
- `test_similarity.py`: correlação e seleção de pares candidatos.
- `test_aggregation.py`: criação, fusão e gestão de clusters.
- `test_preservation.py`: métricas de preservação de anomalias.
- `test_anomaly_detection.py`: testes do detetor com perfis determinísticos simulados.
- `test_algorithm.py`: fluxo do algoritmo Pairwise Aggregation.
- `test_baselines.py`: baselines hierárquico e aleatório.
- `test_evaluation.py`: avaliação externa e exportação.
- `test_config.py`: configuração e validação de parâmetros.
- `test_integration.py`: testes de integração entre módulos.

Os testes de `anomaly_detection.py` usam uma função de perfil determinística para testar a lógica sem depender da instalação de STUMPY. A validação de STUMPY real será feita separadamente.
