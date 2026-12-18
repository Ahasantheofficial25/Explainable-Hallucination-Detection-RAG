# Architecture

1. `pdf_extractor`: extract page-level text and source metadata.
2. `text_cleaner`: normalize Unicode and whitespace.
3. `chunker`: split pages into overlapping word windows.
4. `embedding`: encode chunks and questions with normalized Sentence Transformer vectors.
5. `faiss_index`: persist exact inner-product index and JSON metadata.
6. `retriever`: return top-k chunks with similarity scores.
7. `llm`: call the local Ollama HTTP API.
8. `claim_extractor`: split answer into deduplicated sentence-level claims.
9. `nli_verifier`: classify premise/context against claim as entailment, contradiction or neutral.
10. `explanation`: turn the verdict and evidence metadata into a readable rationale.
11. `self_correction`: ask Qwen to revise unsupported statements using the same retrieved context and re-verify.
12. `evaluation`: calculate labelled classification metrics.
