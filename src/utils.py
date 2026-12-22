import gc
import os
import random

import numpy as np
import torch
import yaml


def load_config(config_path: str = "config.yaml"):
    # utf-8-sig: config.yaml carries a BOM, which the Windows default codec turns into garbage.
    with open(config_path, 'r', encoding='utf-8-sig') as f:
        return yaml.safe_load(f)


def resolve_paths(config, data_dir=None, output_dir=None):
    """CLI flags win; otherwise use config ``paths`` / ``data`` (then the defaults)."""
    paths = config.get('paths') or {}
    data_cfg = config.get('data') or {}
    data_dir = data_dir or paths.get('data_dir') or './data'
    output_dir = output_dir or paths.get('output_dir') or './output'
    train_path = os.path.join(data_dir, data_cfg.get('train_file') or 'train.csv')
    test_path = os.path.join(data_dir, data_cfg.get('test_file') or 'test.csv')
    return data_dir, output_dir, train_path, test_path


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def clear_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("VRAM cleared successfully!")


def mapk(actual, predicted, k=3):
    score = 0.0
    for i in range(len(actual)):
        for j in range(k):
            if predicted[i][j] == actual[i]:
                score += 1.0 / (j + 1)
                break
    return score / len(actual)


def normalize_matrix(mat):
    row_min = mat.min(axis=1, keepdims=True)
    row_max = mat.max(axis=1, keepdims=True)
    return (mat - row_min) / np.clip(row_max - row_min, 1e-9, None)
