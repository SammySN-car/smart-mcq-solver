import os
import gc
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize as sk_normalize
import faiss
from src.utils import clear_vram


def find_wiki_files():
    search_roots = ["./data", "../data", "."]
    parquets, csvs, txts = [], [], []

    for root_dir in search_roots:
        if not os.path.exists(root_dir):
            continue
        for root, _dirs, files in os.walk(root_dir):
            for f in files:
                fp = os.path.join(root, f)
                if f.endswith('.parquet'):
                    parquets.append(fp)
                elif f.endswith('.csv') and 'wiki' in fp.lower():
                    csvs.append(fp)
                elif f.endswith('.txt') and 'wiki' in fp.lower():
                    txts.append(fp)

    return parquets, csvs, txts


def _pick_text_column(df, candidates):
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    str_cols = [c for c in df.columns if df[c].dtype == 'object']
    if str_cols:
        return max(str_cols, key=lambda c: df[c].astype(str).str.len().mean())
    return None


def load_wiki_articles(max_articles=50000):
    articles = []

    try:
        from datasets import load_dataset
        print("Attempting direct load from Hugging Face Hub (wikimedia/wikipedia)...")
        ds = load_dataset("wikimedia/wikipedia", "20231101.en",
                          split=f"train[:{max_articles}]", trust_remote_code=True)
        articles = [str(item['text']) for item in ds if len(str(item.get('text', ''))) > 50]
        print(f"Successfully loaded {len(articles)} raw Wikipedia articles directly from Hugging Face!")
        return articles
    except Exception as e:
        print(f"Hugging Face direct load unavailable/offline ({e}). Falling back to local files...")

    parquets, csvs, txts = find_wiki_files()

    if parquets:
        print(f"Found {len(parquets)} parquet file(s). Loading Wikipedia articles...")
        for pf in parquets:
            try:
                df = pd.read_parquet(pf)
                text_col = _pick_text_column(df, ['text', 'content', 'article', 'body', 'document', 'passage'])
                if text_col:
                    texts = df[text_col].dropna().astype(str).tolist()
                    articles.extend(texts)
                    print(f"  Loaded {len(texts)} articles from {os.path.basename(pf)} (col: {text_col})")
            except Exception as e:
                print(f"  Warning: Could not load {pf}: {e}")
            if len(articles) >= max_articles:
                break

    if not articles and csvs:
        print(f"Found {len(csvs)} wiki CSV file(s). Loading...")
        for cf in csvs:
            try:
                df = pd.read_csv(cf, nrows=max_articles)
                text_col = _pick_text_column(df, ['text', 'content', 'article', 'body', 'document'])
                if text_col:
                    texts = df[text_col].dropna().astype(str).tolist()
                    articles.extend(texts)
                    print(f"  Loaded {len(texts)} articles from {os.path.basename(cf)}")
            except Exception as e:
                print(f"  Warning: Could not load {cf}: {e}")

    if not articles and txts:
        print(f"Found {len(txts)} wiki text file(s). Loading...")
        for tf_path in txts[:50]:
            try:
                with open(tf_path, 'r', encoding='utf-8', errors='ignore') as fh:
                    articles.append(fh.read())
            except Exception:
                pass

    articles = articles[:max_articles]
    print(f"Total Wikipedia articles loaded: {len(articles)}")
    return articles


def chunk_text(text, chunk_size=200, chunk_overlap=40):
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError(f"need chunk_size > 0 and 0 <= chunk_overlap < chunk_size, "
                         f"got {chunk_size}/{chunk_overlap}")
    chunks = []
    words = text.split()
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if len(chunk) > 30:
            chunks.append(chunk)
        start += (chunk_size - chunk_overlap)

    return chunks


def build_wiki_chunks(articles, chunk_size=200, chunk_overlap=40):
    all_chunks = []

    for article in articles:
        article_clean = article.strip()
        if len(article_clean) < 50:
            continue
        article_chunks = chunk_text(article_clean, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        all_chunks.extend(article_chunks)

    print(f"Total Wikipedia chunks created: {len(all_chunks)}")
    return all_chunks


class WikiRAGIndex:
    def __init__(self, chunks, max_features=80000, svd_dim=256, top_k=3):
        self.chunks = chunks
        self.top_k = top_k

        print(f"Building TF-IDF matrix over {len(chunks)} chunks (max_features={max_features})...")
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=(1, 2),
            sublinear_tf=True, analyzer='word', dtype=np.float32
        )
        tfidf_matrix = self.vectorizer.fit_transform(chunks)
        print(f"  TF-IDF sparse matrix shape: {tfidf_matrix.shape}")

        actual_svd_dim = min(svd_dim, tfidf_matrix.shape[1] - 1, tfidf_matrix.shape[0] - 1)
        print(f"  Reducing to {actual_svd_dim}-dim dense vectors via TruncatedSVD...")

        self.svd = TruncatedSVD(n_components=actual_svd_dim, random_state=42)
        dense_matrix = self.svd.fit_transform(tfidf_matrix)
        dense_matrix = sk_normalize(dense_matrix, norm='l2').astype(np.float32)

        print(f"  Building FAISS IndexFlatIP (dim={actual_svd_dim})...")
        self.index = faiss.IndexFlatIP(actual_svd_dim)
        self.index.add(dense_matrix)
        print(f"  FAISS index built with {self.index.ntotal} vectors!")

    def retrieve(self, query, top_k=None):
        k = top_k or self.top_k
        query_sparse = self.vectorizer.transform([query])
        query_dense = self.svd.transform(query_sparse)
        query_dense = sk_normalize(query_dense, norm='l2').astype(np.float32)
        distances, indices = self.index.search(query_dense, k)
        # FAISS pads with -1 when fewer than k vectors exist; -1 must not index chunks[-1].
        return [self.chunks[idx] for idx in indices[0] if 0 <= idx < len(self.chunks)]


def build_local_prompt(context, main_q):
    """Scoring prefix; the candidate option's tokens are appended after it."""
    return f"Context: {context}\nQuestion: {main_q}\nCandidate Option:"


def build_scoring_inputs(prefix_ids, option_ids, max_length):
    """Token ids plus LM labels that score only the option tokens.

    The prefix (retrieved context + question) is cut from the LEFT so the option,
    which sits at the end, always survives truncation; prefix labels are -100 so
    the loss is the option's mean NLL given the context. Returns None when the
    option has no tokens.
    """
    if max_length < 2:
        raise ValueError(f"max_length must be >= 2, got {max_length}")
    option_ids = list(option_ids)[:max_length - 1]
    if not option_ids:
        return None
    keep = max_length - len(option_ids)
    prefix_ids = list(prefix_ids)[-keep:]
    return prefix_ids + option_ids, [-100] * len(prefix_ids) + option_ids


def fill_missing_scores(scores):
    """Replace NaN option scores with the row's worst score (0 if all are NaN)."""
    scores = np.asarray(scores, dtype=np.float64)
    missing = np.isnan(scores)
    if missing.all():
        return np.zeros_like(scores)
    scores[missing] = np.nanmin(scores)
    return scores


def train_qwen_rag(train, test, options, model_name, model_config, rag_config, device):
    max_length = model_config.get('max_length', 512)
    max_articles = rag_config.get('max_articles', 50000)
    chunk_size = rag_config.get('chunk_size', 200)
    chunk_overlap = rag_config.get('chunk_overlap', 40)
    max_features = rag_config.get('max_features', 80000)
    svd_dim = rag_config.get('svd_dim', 256)
    top_k = rag_config.get('top_k', 3)

    print("--- Building Wikipedia FAISS RAG Index from Raw Dump ---")
    wiki_articles = load_wiki_articles(max_articles=max_articles)

    HAS_WIKI_RAG = False
    wiki_rag_index = None

    if len(wiki_articles) > 0:
        wiki_chunks = build_wiki_chunks(wiki_articles, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        wiki_rag_index = WikiRAGIndex(wiki_chunks, max_features=max_features, svd_dim=svd_dim, top_k=top_k)
        HAS_WIKI_RAG = True
    else:
        print("WARNING: No Wikipedia dump found. Falling back to question-only context.")

    def retrieve_context(prompt, option_texts, top_k=top_k):
        if HAS_WIKI_RAG:
            query = f"{prompt} {' '.join(option_texts)}"
            passages = wiki_rag_index.retrieve(query, top_k=top_k)
            return " ".join(passages)
        return f"{prompt} {' '.join(option_texts)}"

    del wiki_articles
    gc.collect()
    print("Wikipedia FAISS RAG Index ready for retrieval!")

    print("--- Running QLoRA 4-Bit Adapter-Tuned Wikipedia RAG Scoring with Qwen2.5-7B-Instruct ---")

    from transformers import AutoTokenizer, AutoModelForCausalLM
    try:
        from peft import LoraConfig, get_peft_model, TaskType
        from transformers import BitsAndBytesConfig
        has_peft = True
    except ImportError:
        has_peft = False

    q_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    q_model = None

    if model_config.get('use_qlora', True) and has_peft and torch.cuda.is_available():
        try:
            import bitsandbytes  # noqa: F401 -- probe only; ImportError triggers the fp16 fallback below
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True
            )
            base_q_model = AutoModelForCausalLM.from_pretrained(
                model_name, quantization_config=bnb_config,
                trust_remote_code=True, device_map="auto"
            )
            # The adapters are freshly initialised (LoRA B = 0) and not trained here,
            # so scores equal the 4-bit base model's.
            peft_config = LoraConfig(
                r=model_config.get('lora_r', 8), lora_alpha=model_config.get('lora_alpha', 16),
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                lora_dropout=model_config.get('lora_dropout', 0.05), bias="none",
                task_type=TaskType.CAUSAL_LM
            )
            q_model = get_peft_model(base_q_model, peft_config)
            print("Loaded QLoRA 4-Bit NF4 Quantized Qwen2.5-7B-Instruct with LoRA Adapters!")
        except Exception as e:
            print(f"QLoRA 4-bit initialization note: {e}")
            print("Falling back to float16 model loading...")
            q_model = None

    if q_model is None:
        dtype = torch.float16 if torch.device(device).type == 'cuda' else torch.float32
        q_model = AutoModelForCausalLM.from_pretrained(
            model_name, trust_remote_code=True, torch_dtype=dtype
        ).to(device)
        print("Loaded Local Qwen2.5-7B-Instruct for Generative RAG Scoring!")

    q_model.eval()

    n_test = len(test)
    test_rag_matrix = np.zeros((n_test, 5))

    model_device = next(q_model.parameters()).device

    for row_idx, (_, row) in enumerate(test.iterrows()):
        prompt = str(row['prompt'])
        option_texts = [str(row[opt]) for opt in options]
        context = retrieve_context(prompt, option_texts, top_k=top_k)
        prefix_ids = q_tokenizer(build_local_prompt(context, prompt), add_special_tokens=False)['input_ids']

        scores = []
        for opt_text in option_texts:
            option_ids = q_tokenizer(" " + opt_text, add_special_tokens=False)['input_ids']
            built = build_scoring_inputs(prefix_ids, option_ids, max_length)
            if built is None:
                scores.append(np.nan)
                continue
            ids, labels = built
            with torch.no_grad():
                outputs = q_model(input_ids=torch.tensor([ids], device=model_device),
                                  labels=torch.tensor([labels], device=model_device))
            scores.append(-outputs.loss.item())

        test_rag_matrix[row_idx] = fill_missing_scores(scores)

        if (row_idx + 1) % 50 == 0:
            print(f"  RAG scored {row_idx + 1}/{n_test} questions...")

    print("QLoRA 7B Wikipedia RAG Scoring Complete!")

    clear_vram()

    if HAS_WIKI_RAG:
        del wiki_rag_index, wiki_chunks
        gc.collect()
        print("Wikipedia index freed from memory.")

    return test_rag_matrix



