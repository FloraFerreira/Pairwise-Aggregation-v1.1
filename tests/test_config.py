from dataclasses import replace

from config import (
    DetectorConfig,
    EvaluationConfig,
    ExperimentConfig,
    PairwiseConfig,
    PreprocessingConfig,
    ProjectConfig,
    default_config,
)


def test_config_module_behaviour():
    # TEST 1 — Main methodological defaults
    cfg = default_config()
    assert cfg.pairwise.correlation_method == "pearson"
    assert cfg.pairwise.use_absolute_correlation is False
    assert cfg.pairwise.aggregation_method == "zscore_sum"
    assert cfg.pairwise.renormalize_after_merge is False
    assert cfg.pairwise.preservation_metric == "f1"
    assert cfg.pairwise.f1_threshold == 0.90
    print("TEST 1 — Defaults metodológicos: OK")


    # TEST 2 — Detector defaults and constructor kwargs
    assert cfg.detector.window_length == 24
    assert cfg.detector.threshold_multiplier == 3.0
    assert cfg.detector.event_mapping == "start"
    assert cfg.detector.to_kwargs()["window_length"] == 24
    print("TEST 2 — Configuração do Matrix Profile: OK")


    # TEST 3 — Experiment defaults
    assert cfg.experiment.scenarios == ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
    assert len(cfg.experiment.random_seeds) == 30
    assert len(cfg.experiment.linkage_methods) == 4
    print("TEST 3 — Desenho experimental: OK")


    # TEST 4 — Pairwise kwargs compatible with algorithm interface
    kwargs = cfg.pairwise.to_kwargs()
    assert set(kwargs) == {
        "correlation_threshold", "f1_threshold", "min_periods",
        "aggregation_operator", "id_prefix", "merged_id_prefix"
    }
    assert kwargs["f1_threshold"] == 0.90
    assert kwargs["aggregation_operator"] == "sum"
    print("TEST 4 — Integração com algoritmo: OK")


    # TEST 5 — Reject unsupported/methodologically inconsistent settings
    for factory in (
        lambda: PairwiseConfig(correlation_threshold=1.2),
        lambda: PairwiseConfig(f1_threshold=-0.1),
        lambda: PairwiseConfig(use_absolute_correlation=True),
        lambda: PairwiseConfig(renormalize_after_merge=True),
        lambda: DetectorConfig(window_length=2),
        lambda: DetectorConfig(event_mapping="middle"),
        lambda: EvaluationConfig(tolerance_steps=-1),
        lambda: ExperimentConfig(random_seeds=()),
        lambda: PreprocessingConfig(min_observations=1),
    ):
        try:
            factory()
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError from {factory}")
    print("TEST 5 — Validação de parâmetros: OK")


    # TEST 6 — Configurations are immutable and can be varied safely
    sensitivity = replace(cfg.pairwise, correlation_threshold=0.70)
    assert cfg.pairwise.correlation_threshold == 0.80
    assert sensitivity.correlation_threshold == 0.70
    print("TEST 6 — Configurações de sensibilidade sem alterar defaults: OK")


    # TEST 7 — Reproducibility summary can be serialized
    summary = cfg.summary()
    assert summary["pairwise"]["f1_threshold"] == 0.90
    assert summary["experiment"]["random_seeds"] == list(range(30))
    assert summary["detector"]["window_length"] == 24
    print("TEST 7 — Resumo de configuração: OK")

    print("\nTodos os testes de config.py passaram.")
