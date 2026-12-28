# Session 04 — Advanced RAG Techniques

Hands-on lab and companion slide deck from **Echo INC. AI Internship Round #2**, covering **Chapter 6 of *Building AI Agents with LLMs, RAG, and Knowledge Graphs***: pre-retrieval, hybrid fusion, reranking, context compression, and grounded generation.

---

## Contents

- [`S4_Advanced_RAG_Techniques.ipynb`](./S4_Advanced_RAG_Techniques.ipynb) — Six-stage `advanced_rag_pipeline()` combining ChromaDB dense search, Elasticsearch sparse search, BERT sequence-classification reranking, BART summarization, and `ChatGroq` generation.
- [`session-4.pptx`](./session-4.pptx) — Companion slide deck explaining each Advanced RAG stage and critically auditing which stages in the teaching scaffold are live vs. placeholder stubs.

---

## Pipeline Architecture & Explanations

`advanced_rag_pipeline(query)` orchestrates six modular stages:

1. **Query Transformation (`advanced_query_transformation`)**
   - *Concept:* Query expansion, rewriting, step-back prompting, sub-queries, and HyDE (Hypothetical Document Embeddings).
   - *In the notebook:* Stub implementation appending `" OR related_term"` (the deck highlights how to upgrade this with an LLM rewriter).
2. **Query Routing (`advanced_query_routing`)**
   - *Concept:* Directing queries to lexical, vector, knowledge graph, or SQL/API stores based on intent.
   - *In the notebook:* Rule-based stub returning `"textual"` or `"vector"`.
3. **Hybrid / Fusion Retrieval (`fusion_retrieval`)**
   - Combines **dense search** (`all-MiniLM-L6-v2` + `chromadb`) with **sparse lexical search** (`Elasticsearch` BM25 match query).
   - *Engineering note from slides:* Merging heterogeneous ranked lists in production should deduplicate and use Reciprocal Rank Fusion (RRF) rather than raw list concatenation.
4. **Cross-Encoder Reranking (`rerank_documents`)**
   - Encodes `(query, document)` pairs jointly using `BertTokenizer` and `BertForSequenceClassification` (`bert-base-uncased`) and sorts by softmax positive-class probability.
   - *Engineering note from slides:* `bert-base-uncased` ships with an untrained classification head; for production relevance scoring, swap in a trained cross-encoder such as `cross-encoder/ms-marco-MiniLM-L-6-v2`.
5. **Context Selection & Compression (`select_and_compress_context`)**
   - Summarizes retrieved documents with `facebook/bart-large-cnn` to reduce token noise and mitigate "lost in the middle" effects.
6. **Grounded Generation (`generate_answer`)**
   - Prompts `ChatGroq` (`openai/gpt-oss-120b`, `temperature=0`) with the compressed chunks.

---

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -q transformers faiss-cpu langchain_huggingface langchain_elasticsearch torch sentence-transformers chromadb langchain_groq
   ```
2. Configure environment variables (hardcoded keys/endpoints have been removed):
   ```bash
   export HF_TOKEN="your-huggingface-token"
   export GROQ_API_KEY="your-groq-api-key"
   export ELASTICSEARCH_API_KEY="your-elasticsearch-api-key"
   ```
   Update the Elasticsearch host URL in the notebook to point to your own Elastic Cloud or local Elasticsearch instance.
