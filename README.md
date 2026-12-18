\# Explainable Hallucination Detection and Self-Correction in RAG using LLMs



An explainable Retrieval-Augmented Generation (RAG) framework that detects unsupported or contradictory claims in LLM-generated answers and attempts to correct them using retrieved evidence.



\## Project Overview



Large Language Models can generate hallucinated information even when producing seemingly accurate answers.



This project combines RAG, claim-level verification and Natural Language Inference (NLI) to identify potential hallucinations, explain verification results and support answer self-correction.



\## Key Features



\- PDF document processing and text extraction.

\- Semantic search using FAISS and Sentence Transformers.

\- Answer generation using Qwen through Ollama.

\- Claim extraction and NLI-based verification.

\- Evidence-based explanations.

\- Self-correction of unsupported answers.

\- Streamlit web interface.

\- Evaluation using the RAGTruth dataset.



\## Technology Stack



Python | Streamlit | PyTorch | FAISS | Sentence Transformers | Transformers | Ollama | Qwen 2.5 | Scikit-learn



\## System Workflow



PDF Documents → Text Chunking → Embeddings → FAISS Retrieval → LLM Answer Generation → Claim Extraction → NLI Verification → Explanation → Self-Correction



\## Evaluation Results



\*\*RAGTruth Dataset — Train Split\*\*



| Metric | Result |

|---|---:|

| Responses Evaluated | 1,000 |

| Claims Evaluated | 4,275 |

| Covered Responses | 104 |

| Abstained Responses | 896 |

| Covered Accuracy | 87.50% |

| Covered Precision | 60.00% |

| Covered Recall | 21.43% |

| Covered F1-Score | 31.58% |



\*Note: Classification metrics are calculated only on the 104 covered responses, not all 1,000 responses.\*



\## Installation and Execution



```bash

git clone https://github.com/Ahasantheofficial25/Explainable-Hallucination-Detection-RAG.git

cd Explainable-Hallucination-Detection-RAG



python -m venv venv

venv\\Scripts\\activate



pip install -r requirements.txt

```



Install Ollama and download the configured model:



```bash

ollama pull qwen2.5-coder:3b

```



Configure your `.env` using `.env.example`, then run:



```bash

streamlit run app.py

```



\## Author



\*\*Ahasan\*\*



GitHub: https://github.com/Ahasantheofficial25



\---

