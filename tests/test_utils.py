import os

from src.utils import load_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_repo_config_loads_with_expected_sections():
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    for key in ("paths", "data", "cv", "model_1", "model_2", "model_3", "model_4", "rag", "ensemble"):
        assert key in cfg
    assert len(cfg["ensemble"]["weights"]) == 4
    assert cfg["rag"]["chunk_overlap"] < cfg["rag"]["chunk_size"]

