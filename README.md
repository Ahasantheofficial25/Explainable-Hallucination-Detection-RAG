\# Explainable Hallucination Detection and Self-Correction in RAG



\*\*An explainable framework for identifying and reducing hallucinations in Large Language Model (LLM) responses using Retrieval-Augmented Generation (RAG) and Natural Language Inference (NLI).\*\*



\## Overview



This project explores a framework that verifies LLM-generated answers against retrieved document evidence. It performs claim-level hallucination detection, generates explanations for verification results, and attempts to correct unsupported responses.



\## Key Features



\- PDF document ingestion and processing.

\- Semantic search using Sentence Transformers and FAISS.

\- Answer generation using Qwen 2.5 through Ollama.

\- Claim-level hallucination detection.

\- NLI-based evidence verification.

\- Explainable verification results.

\- Self-correction of unsupported responses.

\- Interactive Streamlit interface.

\- Evaluation using the RAGTruth dataset.



\## System Workflow



`PDF Documents → Text Processing → Embeddings → FAISS Retrieval → Answer Generation → Claim Extraction → NLI Verification → Explanation → Self-Correction`



\## Technology Stack



| Area | Technologies |

|---|---|

| Language | Python |

| LLM | Qwen 2.5, Ollama |

| NLP | Transformers, Sentence Transformers |

| Deep Learning | PyTorch |

| Vector Search | FAISS |

| Interface | Streamlit |

| Evaluation | RAGTruth, Scikit-learn |



\## Experimental Results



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



\*Note: Classification metrics are calculated only on the 104 covered responses, not across all 1,000 responses.\*



\## Installation \& Execution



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



\*\*4. Run the application\*\*



```bash

streamlit run app.py

```



\## Author



\*\*Ahasan\*\*



\[GitHub Profile](https://github.com/Ahasantheofficial25)



\---





