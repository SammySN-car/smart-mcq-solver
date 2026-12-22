import numpy as np
import pandas as pd
from src.utils import normalize_matrix


def ensemble_predictions(test_tfidf_matrix, test_electra_matrix, test_minilm_matrix,
                         test_rag_matrix, weights, options):
    """Blend per-model scores; ``weights[i]`` belongs to model i+1 in config order
    (1 MCQNet/TF-IDF, 2 ELECTRA, 3 MiniLM, 4 Qwen RAG)."""
    matrices = (test_tfidf_matrix, test_electra_matrix, test_minilm_matrix, test_rag_matrix)
    if len(weights) != len(matrices):
        raise ValueError(f"ensemble.weights needs {len(matrices)} values, got {len(weights)}")

    test_combined = sum(w * normalize_matrix(m) for w, m in zip(weights, matrices, strict=True))

    top3_indices = np.argsort(-test_combined, axis=1, kind="stable")[:, :3]
    test_predictions = [" ".join([options[idx] for idx in row]) for row in top3_indices]

    return test_combined, test_predictions


def create_submission(test_df, predictions, output_path='submission.csv'):
    sub = pd.DataFrame({
        'id': test_df['id'] if 'id' in test_df.columns else np.arange(len(test_df)),
        'prediction': predictions
    })

    sub.to_csv(output_path, index=False)
    print(sub.head(10))
    print(f"Total rows: {len(sub)}")

    return sub


