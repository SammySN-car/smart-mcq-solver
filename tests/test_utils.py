import os

from src.utils import load_config, resolve_paths

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_repo_config_loads_with_expected_sections():
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    for key in ("paths", "data", "cv", "model_1", "model_2", "model_3", "model_4", "rag", "ensemble"):
        assert key in cfg
    assert len(cfg["ensemble"]["weights"]) == 4
    assert cfg["rag"]["chunk_overlap"] < cfg["rag"]["chunk_size"]


def test_resolve_paths_uses_config_when_no_flags():
    # main.py used to hardcode ./data, train.csv and test.csv, ignoring config.yaml.
    cfg = {"paths": {"data_dir": "d", "output_dir": "o"},
           "data": {"train_file": "tr.csv", "test_file": "te.csv"}}
    assert resolve_paths(cfg) == ("d", "o", os.path.join("d", "tr.csv"), os.path.join("d", "te.csv"))


def test_resolve_paths_flags_win_and_defaults():
    cfg = {"paths": {"data_dir": "d"}}
    data_dir, out, tr, te = resolve_paths(cfg, data_dir="x", output_dir="y")
    assert (data_dir, out, tr) == ("x", "y", os.path.join("x", "train.csv"))
    assert resolve_paths({})[:2] == ("./data", "./output")
