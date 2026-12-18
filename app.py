"""
Python Text Summarizer using Sentence Transformers and Tokenization.

Demonstrates NLP tokenization (NLTK + Hugging Face tokenizers) and Sentence
Transformer semantic embeddings (via Hugging Face Inference API with HF_TOKEN,
optional local SentenceTransformer, and pure NumPy TF-IDF cosine similarity + MMR
fallback) inside a 100% pure-Python Flask localhost web application.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from flask import Flask, render_template_string, request
from groq import Groq
from huggingface_hub import InferenceClient
from tokenizers.pre_tokenizers import BertPreTokenizer

try:
    import nltk
    from nltk.tokenize import PunktSentenceTokenizer, TreebankWordTokenizer
    _NLTK_AVAILABLE = True
except Exception:
    nltk = None  # type: ignore[assignment]
    PunktSentenceTokenizer = None  # type: ignore[assignment,misc]
    TreebankWordTokenizer = None  # type: ignore[assignment,misc]
    _NLTK_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

PLACEHOLDER_TOKENS = {
    "",
    "your_huggingface_token_here",
    "your_groq_api_key_here",
    "hf_xxx",
    "gsk_xxx",
    "your_api_key_here",
}
DEFAULT_MODEL_NAME = (
    os.getenv("SENTENCE_TRANSFORMER_MODEL", "sentence-transformers/all-MiniLM-L6-v2").strip()
    or "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_GROQ_MODEL = (
    os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()
    or "openai/gpt-oss-20b"
)

ENGLISH_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off",
    "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "whom", "why", "will", "with", "you", "your", "yours", "yourself",
}

SAMPLE_TEXT = (
    "Artificial intelligence is changing how students and engineers work with large amounts of text. "
    "Instead of reading every page line by line, automatic text summarization picks out the main ideas quickly. "
    "Tokenization is the first major step in this process because it breaks raw text into sentences, words, and subword pieces. "
    "Word tokenization removes extra punctuation and common stopwords like 'the', 'is', and 'and' so key terms stand out. "
    "Modern NLP applications go further by using Sentence Transformers to convert each sentence into a dense numerical vector called an embedding. "
    "Unlike simple word counting, sentence embeddings capture real semantic meaning even when different words describe the same idea. "
    "By calculating cosine similarity between each sentence embedding and the overall document vector, Python can rank which sentences carry the core message. "
    "Finally, selecting the highest-scoring sentences in their original order produces a clean, readable summary that keeps the important facts intact."
)

app = Flask(__name__)

_word_tokenizer = TreebankWordTokenizer() if _NLTK_AVAILABLE else None
_bert_pre_tokenizer = BertPreTokenizer()
_local_st_model: Any = None
_local_st_attempted = False


def get_valid_hf_token() -> str | None:
    """Return Hugging Face API token from .env if configured cleanly."""
    token = (os.getenv("HF_TOKEN") or "").strip().strip('"').strip("'")
    if token in PLACEHOLDER_TOKENS:
        return None
    return token


def get_valid_groq_key() -> str | None:
    """Return Groq API key from .env if configured cleanly."""
    key = (os.getenv("GROQ_API_KEY") or "").strip().strip('"').strip("'")
    if key in PLACEHOLDER_TOKENS:
        return None
    return key


def summarize_with_groq(text: str, target_sentences: int, api_key: str) -> str | None:
    """Generate an abstractive summary using the Groq Chat Completions API."""
    client = Groq(api_key=api_key, timeout=25.0)
    response = client.chat.completions.create(
        model=DEFAULT_GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a concise, accurate text summarizer. "
                    "Write a clear summary using only facts present in the input text. "
                    "Return plain prose sentences with no preamble, title, or bullet points."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Summarize the following text in exactly {target_sentences} concise sentences:\n\n"
                    f"{text}"
                ),
            },
        ],
        temperature=0.2,
    )
    content = (response.choices[0].message.content or "").strip()
    return content or None


def tokenize_sentences(text: str) -> list[str]:
    """Split text into sentences using NLTK when available, else pure-Python regex."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if _NLTK_AVAILABLE and nltk is not None:
        try:
            sentences = nltk.tokenize.sent_tokenize(cleaned)
        except LookupError:
            punkt = PunktSentenceTokenizer()
            sentences = punkt.tokenize(cleaned)
    else:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", cleaned)
    return [s.strip() for s in sentences if s and s.strip()]


def tokenize_words(text: str) -> tuple[list[str], list[str]]:
    """Use NLTK TreebankWordTokenizer (or regex fallback) to return (all_word_tokens, content_words)."""
    if _word_tokenizer is not None:
        raw_tokens = _word_tokenizer.tokenize(text)
    else:
        raw_tokens = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text)
    word_tokens = [tok for tok in raw_tokens if re.search(r"[A-Za-z0-9]", tok)]
    content_tokens = [
        tok.lower()
        for tok in word_tokens
        if tok.lower() not in ENGLISH_STOPWORDS and len(tok) > 1
    ]
    return word_tokens, content_tokens


def tokenize_subwords(text: str) -> list[str]:
    """
    Use Hugging Face BertPreTokenizer + pure-Python WordPiece-style subword splitting
    to show transformer subword tokenization reliably without PyTorch DLL dependencies.
    """
    pre_tokens = [piece.lower() for piece, _ in _bert_pre_tokenizer.pre_tokenize_str(text)]
    subwords: list[str] = []
    suffixes = ("ization", "ation", "ingly", "edly", "ment", "ness", "able", "ible", "ing", "ers", "ies", "ied", "ly", "ed", "es", "s")
    for tok in pre_tokens:
        if len(tok) > 6 and tok.isalpha():
            matched = False
            for suf in suffixes:
                if tok.endswith(suf) and len(tok) - len(suf) >= 3:
                    stem = tok[: -len(suf)]
                    subwords.append(stem)
                    subwords.append(f"##{suf}")
                    matched = True
                    break
            if matched:
                continue
        subwords.append(tok)
    return subwords


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize embedding rows cleanly using NumPy."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def encode_with_sentence_transformer(sentences: list[str]) -> tuple[np.ndarray, str]:
    """
    Produce sentence embeddings in priority order:
    1) Hugging Face SentenceTransformer Inference API via HF_TOKEN from .env
    2) Local sentence-transformers library (if PyTorch DLLs are allowed by OS)
    3) Local NLTK Token-Vector TF-IDF Semantic Matrix in NumPy (zero-network fallback)
    """
    hf_token = get_valid_hf_token()
    if hf_token:
        try:
            client = InferenceClient(token=hf_token, timeout=25)
            raw = client.feature_extraction(sentences, model=DEFAULT_MODEL_NAME)
            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr.mean(axis=1)
            if arr.ndim == 2 and arr.shape[0] == len(sentences):
                return normalize_rows(arr), f"SentenceTransformer API ({DEFAULT_MODEL_NAME})"
        except Exception:
            pass

    global _local_st_model, _local_st_attempted
    if not _local_st_attempted:
        _local_st_attempted = True
        try:
            from sentence_transformers import SentenceTransformer

            kwargs: dict[str, Any] = {"token": hf_token} if hf_token else {}
            _local_st_model = SentenceTransformer(DEFAULT_MODEL_NAME, **kwargs)
        except Exception:
            _local_st_model = None

    if _local_st_model is not None:
        try:
            embs = _local_st_model.encode(sentences, convert_to_numpy=True, normalize_embeddings=True)
            return np.asarray(embs, dtype=np.float32), f"Local SentenceTransformer ({DEFAULT_MODEL_NAME})"
        except Exception:
            pass

    # Pure-Python + NLTK + NumPy TF-IDF + bigram semantic embeddings
    sent_terms: list[list[str]] = []
    vocab: dict[str, int] = {}
    doc_freq: Counter[str] = Counter()

    for sent in sentences:
        _, content = tokenize_words(sent)
        bigrams = [f"{content[i]}_{content[i + 1]}" for i in range(len(content) - 1)]
        terms = content + bigrams
        if not terms:
            terms = [tok.lower() for tok in tokenize_words(sent)[0]] or ["_empty"]
        sent_terms.append(terms)
        for term in set(terms):
            doc_freq[term] += 1
            if term not in vocab:
                vocab[term] = len(vocab)

    n_sents = len(sentences)
    matrix = np.zeros((n_sents, len(vocab)), dtype=np.float32)
    for row_idx, terms in enumerate(sent_terms):
        tf = Counter(terms)
        total = max(1, len(terms))
        for term, count in tf.items():
            col_idx = vocab[term]
            idf = math.log((n_sents + 1) / (doc_freq[term] + 1)) + 1.0
            matrix[row_idx, col_idx] = (count / total) * idf

    return normalize_rows(matrix), "Local Token-Vector Cosine Engine (NLTK + NumPy)"


def summarize_text(text: str, sentence_count: int = 3, mode: str = "fixed") -> dict[str, Any]:
    """Run tokenization, vector embedding, cosine similarity ranking, and MMR summarization."""
    sentences = tokenize_sentences(text)
    if not sentences:
        raise ValueError("Please enter some text before summarizing.")

    all_words, content_words = tokenize_words(text)
    orig_subwords = tokenize_subwords(text)
    top_keywords = [word for word, _ in Counter(content_words).most_common(6)]

    embeddings, engine_label = encode_with_sentence_transformer(sentences)

    if len(sentences) == 1:
        sent_words, _ = tokenize_words(sentences[0])
        sent_subwords = tokenize_subwords(sentences[0])
        return {
            "summary": sentences[0],
            "engine_label": engine_label,
            "sentences_info": [
                {
                    "index": 1,
                    "text": sentences[0],
                    "score": 1.0,
                    "selected": True,
                    "word_count": len(sent_words),
                    "subword_count": len(sent_subwords),
                }
            ],
            "sample_word_tokens": sent_words[:18],
            "sample_subword_tokens": sent_subwords[:20],
            "top_keywords": top_keywords,
            "stats": {
                "orig_sentences": 1,
                "summary_sentences": 1,
                "orig_words": len(all_words),
                "summary_words": len(sent_words),
                "orig_subwords": len(orig_subwords),
                "summary_subwords": len(sent_subwords),
                "compression_pct": 0.0,
            },
        }

    # Document centroid embedding represents core topic meaning
    doc_vec = np.mean(embeddings, axis=0, keepdims=True)
    doc_vec = normalize_rows(doc_vec)[0]

    # Cosine similarity between each sentence embedding and document centroid
    centroid_sims = embeddings @ doc_vec
    pairwise_sims = embeddings @ embeddings.T

    target_k = (
        max(1, round(len(sentences) * 0.4))
        if mode == "ratio"
        else max(1, min(sentence_count, len(sentences)))
    )

    # Maximal Marginal Relevance (MMR) balances semantic relevance & diversity
    lambda_rel = 0.78
    selected_indices: list[int] = []
    remaining = list(range(len(sentences)))

    while len(selected_indices) < target_k and remaining:
        best_idx = None
        best_mmr = -1e9
        for idx in remaining:
            rel = float(centroid_sims[idx])
            redundancy = (
                max(float(pairwise_sims[idx, sel]) for sel in selected_indices)
                if selected_indices
                else 0.0
            )
            mmr = lambda_rel * rel - (1.0 - lambda_rel) * redundancy
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        if best_idx is None:
            break
        selected_indices.append(best_idx)
        remaining.remove(best_idx)

    selected_in_order = sorted(selected_indices)
    selected_set = set(selected_in_order)
    selected_sentences = [sentences[i] for i in selected_in_order]
    extractive_summary = " ".join(selected_sentences)

    summary_text = extractive_summary
    summary_sentence_count = len(selected_sentences)
    groq_key = get_valid_groq_key()
    if groq_key:
        try:
            groq_summary = summarize_with_groq(text, target_k, groq_key)
            if groq_summary:
                summary_text = groq_summary
                summary_sentence_count = len(tokenize_sentences(groq_summary)) or target_k
                engine_label = f"Groq API ({DEFAULT_GROQ_MODEL})"
        except Exception as exc:
            engine_label = f"{engine_label} [Groq fallback: {type(exc).__name__}]"

    summary_words, _ = tokenize_words(summary_text)
    summary_subwords = tokenize_subwords(summary_text)
    compression = (
        round((1.0 - len(summary_words) / len(all_words)) * 100.0, 1)
        if len(all_words) > 0
        else 0.0
    )

    sentences_info = []
    for idx, sent in enumerate(sentences):
        s_words, _ = tokenize_words(sent)
        s_subwords = tokenize_subwords(sent)
        sentences_info.append(
            {
                "index": idx + 1,
                "text": sent,
                "score": round(float(centroid_sims[idx]), 4),
                "selected": idx in selected_set,
                "word_count": len(s_words),
                "subword_count": len(s_subwords),
            }
        )

    first_words, _ = tokenize_words(sentences[0])
    first_subwords = tokenize_subwords(sentences[0])

    return {
        "summary": summary_text,
        "engine_label": engine_label,
        "sentences_info": sentences_info,
        "sample_word_tokens": first_words[:18],
        "sample_subword_tokens": first_subwords[:20],
        "top_keywords": top_keywords,
        "stats": {
            "orig_sentences": len(sentences),
            "summary_sentences": summary_sentence_count,
            "orig_words": len(all_words),
            "summary_words": len(summary_words),
            "orig_subwords": len(orig_subwords),
            "summary_subwords": len(summary_subwords),
            "compression_pct": max(0.0, compression),
        },
    }


PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Python Text Summarizer - Sentence Transformer & Tokenization</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-soft: #162032;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 28px 18px 48px;
      background: linear-gradient(155deg, #0b1120 0%, #0f172a 55%, #172554 100%);
      color: var(--text);
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      min-height: 100vh;
      line-height: 1.55;
    }
    .container {
      max-width: 960px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    .header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 18px 22px;
      border-radius: 16px;
      background: var(--panel);
      border: 1px solid var(--border);
    }
    .header h1 { margin: 0; font-size: 22px; font-weight: 650; }
    .header p { margin: 4px 0 0; color: var(--muted); font-size: 13.5px; }
    .badge {
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      background: rgba(56, 189, 248, 0.14);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.32);
    }
    .card {
      padding: 20px 22px;
      border-radius: 16px;
      background: var(--panel);
      border: 1px solid var(--border);
    }
    .card h2 { margin: 0 0 12px; font-size: 16px; font-weight: 600; }
    label {
      display: block;
      font-size: 13px;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 8px;
    }
    textarea {
      width: 100%;
      min-height: 170px;
      padding: 14px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font: inherit;
      font-size: 14.5px;
      line-height: 1.6;
      resize: vertical;
    }
    textarea:focus { outline: 2px solid var(--accent); border-color: transparent; }
    .controls {
      margin-top: 14px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .control-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }
    select {
      padding: 8px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font: inherit;
      font-size: 13.5px;
    }
    .btn {
      padding: 9px 16px;
      border-radius: 10px;
      border: 1px solid transparent;
      font: inherit;
      font-size: 13.5px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-primary { background: var(--accent); color: #082f49; }
    .btn-secondary {
      background: var(--panel-soft);
      color: var(--text);
      border-color: var(--border);
    }
    .error-box {
      padding: 12px 16px;
      border-radius: 12px;
      background: rgba(244, 63, 94, 0.14);
      border: 1px solid rgba(244, 63, 94, 0.45);
      color: #fecdd3;
      font-size: 14px;
    }
    .summary-text {
      padding: 16px;
      border-radius: 12px;
      background: var(--panel-soft);
      border: 1px solid var(--border);
      font-size: 15.5px;
      line-height: 1.7;
    }
    .stats-grid {
      margin-top: 14px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
      gap: 10px;
    }
    .stat-box {
      padding: 12px 14px;
      border-radius: 12px;
      background: var(--panel-soft);
      border: 1px solid var(--border);
    }
    .stat-label { font-size: 11.5px; color: var(--muted); }
    .stat-val { margin-top: 4px; font-size: 18px; font-weight: 700; color: var(--accent); }
    .chip-list { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
    .chip {
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 12px;
      font-family: Consolas, monospace;
      background: var(--panel-soft);
      border: 1px solid var(--border);
      color: #cbd5e1;
    }
    .chip-accent {
      background: rgba(16, 185, 129, 0.14);
      border-color: rgba(16, 185, 129, 0.35);
      color: #a7f3d0;
    }
    table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13.5px; }
    th, td {
      text-align: left;
      padding: 10px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th { color: var(--muted); font-weight: 600; font-size: 12px; }
    .tag-selected {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      background: rgba(16, 185, 129, 0.16);
      color: #6ee7b7;
    }
    .tag-skipped {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 11px;
      color: var(--muted);
      background: rgba(148, 163, 184, 0.12);
    }
  </style>
</head>
<body>
  <div class="container">
    <header class="header">
      <div>
        <h1>Python Text Summarizer</h1>
        <p>Built strictly in Python using <strong>Sentence Transformers</strong> ({{ model_name }}) &amp; <strong>Tokenization</strong></p>
      </div>
      <div class="badge">{{ token_status }}</div>
    </header>

    <section class="card">
      <form method="POST" action="/">
        <label for="input_text">Enter or paste your paragraph / article to summarize</label>
        <textarea id="input_text" name="input_text" placeholder="Paste any long text here...">{{ input_text }}</textarea>

        <div class="controls">
          <div class="control-group">
            <label for="num_sentences" style="margin:0;">Summary Length:</label>
            <select id="num_sentences" name="num_sentences">
              <option value="2" {% if num_sentences == 2 and mode == 'fixed' %}selected{% endif %}>Top 2 sentences</option>
              <option value="3" {% if num_sentences == 3 and mode == 'fixed' %}selected{% endif %}>Top 3 sentences</option>
              <option value="4" {% if num_sentences == 4 and mode == 'fixed' %}selected{% endif %}>Top 4 sentences</option>
              <option value="5" {% if num_sentences == 5 and mode == 'fixed' %}selected{% endif %}>Top 5 sentences</option>
              <option value="auto" {% if mode == 'ratio' %}selected{% endif %}>Auto (~40% of text)</option>
            </select>
          </div>

          <div class="control-group">
            <button type="submit" name="action" value="sample" class="btn btn-secondary">Load Sample</button>
            <button type="submit" name="action" value="clear" class="btn btn-secondary">Clear</button>
            <button type="submit" name="action" value="summarize" class="btn btn-primary">Summarize Text</button>
          </div>
        </div>
      </form>
    </section>

    {% if error %}
      <div class="error-box">{{ error }}</div>
    {% endif %}

    {% if result %}
      <section class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
          <h2 style="margin:0;">Generated Summary</h2>
          <span class="badge">{{ result.engine_label }}</span>
        </div>
        <div class="summary-text">{{ result.summary }}</div>

        <div class="stats-grid">
          <div class="stat-box">
            <div class="stat-label">Sentences</div>
            <div class="stat-val">{{ result.stats.summary_sentences }} / {{ result.stats.orig_sentences }}</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Word Tokens (NLTK)</div>
            <div class="stat-val">{{ result.stats.summary_words }} / {{ result.stats.orig_words }}</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Transformer Subword Tokens</div>
            <div class="stat-val">{{ result.stats.summary_subwords }} / {{ result.stats.orig_subwords }}</div>
          </div>
          <div class="stat-box">
            <div class="stat-label">Compression</div>
            <div class="stat-val">{{ result.stats.compression_pct }}%</div>
          </div>
        </div>
      </section>

      <section class="card">
        <h2>Tokenization Inspector (Sentence #1 &amp; Top Keywords)</h2>
        <p style="margin:0 0 8px; font-size:13px; color:var(--muted);"><strong>Top Content Keywords:</strong></p>
        <div class="chip-list">
          {% for kw in result.top_keywords %}
            <span class="chip chip-accent">{{ kw }}</span>
          {% endfor %}
        </div>

        <p style="margin:14px 0 6px; font-size:13px; color:var(--muted);"><strong>NLTK Word Tokens (first sentence sample):</strong></p>
        <div class="chip-list">
          {% for tok in result.sample_word_tokens %}
            <span class="chip">{{ tok }}</span>
          {% endfor %}
        </div>

        <p style="margin:14px 0 6px; font-size:13px; color:var(--muted);"><strong>Subword Tokens (BertPreTokenizer + WordPiece):</strong></p>
        <div class="chip-list">
          {% for sub in result.sample_subword_tokens %}
            <span class="chip">{{ sub }}</span>
          {% endfor %}
        </div>
      </section>

      <section class="card">
        <h2>Sentence Ranking by Cosine Similarity</h2>
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Status</th>
              <th>Cosine Score</th>
              <th>Word / Subword Tokens</th>
              <th>Sentence Text</th>
            </tr>
          </thead>
          <tbody>
            {% for row in result.sentences_info %}
              <tr>
                <td>{{ row.index }}</td>
                <td>
                  {% if row.selected %}
                    <span class="tag-selected">Selected</span>
                  {% else %}
                    <span class="tag-skipped">Skipped</span>
                  {% endif %}
                </td>
                <td><strong>{{ "%.4f"|format(row.score) }}</strong></td>
                <td>{{ row.word_count }} / {{ row.subword_count }}</td>
                <td>{{ row.text }}</td>
              </tr>
            {% endfor %}
          </tbody>
        </table>
      </section>
    {% endif %}
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    input_text = ""
    num_sentences = 3
    mode = "fixed"
    result = None
    error = None

    if request.method == "POST":
        action = request.form.get("action", "summarize")
        raw_choice = request.form.get("num_sentences", "3")
        if raw_choice == "auto":
            mode = "ratio"
        else:
            try:
                num_sentences = max(1, min(10, int(raw_choice)))
            except ValueError:
                num_sentences = 3

        if action == "sample":
            input_text = SAMPLE_TEXT
        elif action == "clear":
            input_text = ""
        else:
            input_text = (request.form.get("input_text") or "").strip()
            try:
                result = summarize_text(input_text, sentence_count=num_sentences, mode=mode)
            except Exception as exc:
                error = str(exc)

    if get_valid_groq_key() and get_valid_hf_token():
        token_status = f"Groq ({DEFAULT_GROQ_MODEL}) + HF_TOKEN Active (.env)"
    elif get_valid_groq_key():
        token_status = f"Groq API Active ({DEFAULT_GROQ_MODEL})"
    elif get_valid_hf_token():
        token_status = "HF_TOKEN Active (.env)"
    else:
        token_status = "Local Mode Ready (add GROQ_API_KEY or HF_TOKEN in .env)"

    return render_template_string(
        PAGE_TEMPLATE,
        input_text=input_text,
        num_sentences=num_sentences,
        mode=mode,
        result=result,
        error=error,
        model_name=DEFAULT_MODEL_NAME,
        token_status=token_status,
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5001"))
    print(f"Starting Python Text Summarizer on http://localhost:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
