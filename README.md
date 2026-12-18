\# Explainable Hallucination Detection and Self-Correction in RAG



\*\*An Explainable Retrieval-Augmented Generation Framework using Large Language Models and Natural Language Inference.\*\*



\## Overview



Large Language Models (LLMs) can produce unsupported or factually inconsistent information. This project explores an explainable framework for detecting and reducing such hallucinations in Retrieval-Augmented Generation (RAG) systems.



The framework combines document retrieval, claim-level verification, Natural Language Inference (NLI), evidence-based explanations and self-correction to improve the reliability of generated responses.



\## Key Features



\- PDF-based knowledge extraction and processing.

\- Semantic retrieval using Sentence Transformers and FAISS.

\- LLM-based answer generation using Qwen through Ollama.

\- Claim-level hallucination detection.

\- NLI-based evidence verification.

\- Explainable verification results.

\- Self-correction of unsupported responses.

\- Interactive Streamlit application.

\- Evaluation using the RAGTruth benchmark.



\## System Workflow



`PDF Documents → Text Processing → Embeddings → FAISS Retrieval → Answer Generation → Claim Extraction → NLI Verification → Explanation → Self-Correction`



\## Technology Stack



\*\*Language:\*\* Python



\*\*LLM:\*\* Qwen 2.5, Ollama



\*\*NLP \& Deep Learning:\*\* Transformers, Sentence Transformers, PyTorch



\*\*Retrieval:\*\* FAISS



\*\*Interface:\*\* Streamlit



\*\*Evaluation:\*\* RAGTruth, Scikit-learn



\## Experimental Results



\*\*RAGTruth Dataset — Train Split\*\*



| Evaluation Metric | Result |

|---|---:|

| Responses Evaluated | 1,000 |

| Claims Evaluated | 4,275 |

| Covered Responses | 104 |

| Abstained Responses | 896 |

| Covered Accuracy | 87.50% |

| Covered Precision | 60.00% |

| Covered Recall | 21.43% |

| Covered F1-Score | 31.58% |



\*Note: Classification metrics are calculated on the 104 covered responses only. They do not represent overall accuracy across all 1,000 responses.\*



\## Installation \& Usage



\*\*1. Clone the repository\*\*



```bash

git clone https://github.com/Ahasantheofficial25/Explainable-Hallucination-Detection-RAG.git

cd Explainable-Hallucination-Detection-RAG

```



\*\*2. Install dependencies\*\*



```bash

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

```



\*\*3. Configure Ollama\*\*



Install Ollama and download the configured model:



```bash

ollama pull qwen2.5-coder:3b

```



Configure environment variables using `.env.example`.



\*\*4. Launch the application\*\*



```bash

streamlit run app.py

```



\## Repository Structure



```text

├── app.py

├── src/

├── evaluation/

├── docs/

├── requirements.txt

├── .env.example

└── README.md

```



\## Research References



\- Lewis et al. (2020) — Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.

\- Yan et al. (2024) — Corrective Retrieval Augmented Generation.

\- RAGTruth (ACL 2024) — A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models.



\## Author



\*\*Ahasan\*\*



\[GitHub Profile](https://github.com/Ahasantheofficial25)



\---

