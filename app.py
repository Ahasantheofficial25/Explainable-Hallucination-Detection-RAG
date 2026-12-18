import json
from pathlib import Path
import streamlit as st
from src import config
from src.embedding import get_device
from src.knowledge_base import build_knowledge_base, get_knowledge_base
from src.llm import list_models, choose_model
from src.rag_pipeline import run_pipeline
from src.report_writer import save_report

st.set_page_config(page_title="Explainable RAG Hallucination Detection", page_icon="🔎", layout="wide")
st.title("Explainable Hallucination Detection & Self-Correction in RAG")
st.caption("PDF knowledge base · Local Qwen · FAISS · NLI verification · Explainable correction")

with st.sidebar:
    st.subheader("System status")
    st.write("Embedding device:", get_device().upper())
    available = list_models()
    st.write("Ollama:", "Connected" if available else "Not connected")
    st.write("Selected model:", choose_model() or "No model detected")
    if available:
        st.caption("Installed models: " + ", ".join(available))
    st.caption("GTX 1650 4 GB may require CPU fallback if Ollama occupies most VRAM.")

tab_kb, tab_ask, tab_eval, tab_about = st.tabs(
    ["Knowledge Base", "Ask & Verify", "Evaluation", "About"]
)

with tab_kb:
    st.subheader("Upload Pdfs")
    uploaded = st.file_uploader("Select PDF files", type=["pdf"], accept_multiple_files=True)
    if st.button("Build / Update Knowledge Base", type="primary", disabled=not uploaded):
        paths = []
        for file in uploaded:
            path = config.PDF_DIR / Path(file.name).name
            path.write_bytes(file.getbuffer())
            paths.append(path)
        with st.spinner("Extracting, cleaning, chunking and indexing PDFs..."):
            try:
                stats = build_knowledge_base(paths)
                st.success(
                    f"Indexed {stats['chunk_count']} chunks from {stats['pdf_count']} PDF(s), "
                    f"{stats['page_count']} text pages."
                )
            except Exception as exc:
                st.error(str(exc))
    try:
        index, chunks = get_knowledge_base()
        st.metric("Indexed chunks", len(chunks))
        st.caption("Files are stored locally under data/pdfs and data/processed.")
    except Exception:
        st.info("No knowledge base found. Upload PDFs and build it first.")

with tab_ask:
    question = st.text_area("Enter question", placeholder="Enter your question here", height=100)
    correction_enabled = st.checkbox("Enable self-correction and re-verification", value=True)
    if st.button("Generate, Verify & Explain", type="primary", disabled=not question.strip()):
        with st.spinner("Generating answer and verifying each factual claim..."):
            try:
                result = run_pipeline(question.strip(), correction_enabled)
                st.subheader("Generated answer")
                st.write(result["answer"])
                st.caption("Generation model: " + result["generation_model"])
                question_check = result.get("question_proposition_verification")
                if question_check:
                    st.subheader("Question proposition verification")
                    st.markdown(
                        f"**{question_check.get('verdict', 'INSUFFICIENT EVIDENCE')}** · "
                        f"confidence {float(question_check.get('confidence', 0.0)):.3f}"
                    )
                    if question_check.get("proposition"):
                        st.write("Proposition checked:", question_check["proposition"])
                    st.caption(question_check.get("explanation", ""))
                    for evidence in question_check.get("evidence", []):
                        st.caption(
                            f"{evidence.get('source', 'Unknown source')} · "
                            f"page {evidence.get('page', 'Unknown')} · "
                            f"similarity {float(evidence.get('similarity', 0.0)):.3f}"
                        )
                        st.write(evidence.get("text", ""))
                st.subheader("Claim-level verification")
                if not result["claim_verification"]:
                    st.info("No complete factual claims were extracted.")
                for n, item in enumerate(result["claim_verification"], 1):
                    st.markdown(f"**{n}. {item['verdict']}** · confidence {item['confidence']:.3f}")
                    st.write(item["claim"])
                    st.caption(item["explanation"])
                    for evidence in item["evidence"]:
                        st.caption(f"{evidence['source']} · page {evidence['page']} · similarity {evidence['similarity']:.3f}")
                        st.write(evidence["text"])
                if result["correction"]:
                    st.subheader("Self-corrected answer")
                    correction_obj = result["correction"]
                    if isinstance(correction_obj, dict):
                        st.write(correction_obj.get("text", ""))
                        st.caption("Correction status: " + str(correction_obj.get("status", "UNKNOWN")))
                    else:
                        st.write(correction_obj)
                    st.subheader("Re-verification")
                    for n, item in enumerate(result["correction_verification"], 1):
                        st.markdown(f"**{n}. {item['verdict']}** · confidence {item['confidence']:.3f}")
                        st.write(item["claim"])
                        st.caption(item["explanation"])
                report_path = save_report(result)
                st.success(f"Report saved: {report_path.name}")
                st.download_button(
                    "Download JSON report",
                    data=json.dumps(result, ensure_ascii=False, indent=2),
                    file_name="rag_verification_report.json",
                    mime="application/json"
                )
            except Exception as exc:
                st.error(str(exc))
                st.info("Check the indexed PDFs and that Ollama is running with an installed local model.")

with tab_eval:
    st.subheader("1. Three-way NLI verifier check")
    st.write("This uses your own labelled claim/context JSONL. The included sample is only a schema example.")
    st.code(r'.\.venv\Scripts\python.exe -m evaluation.evaluate_nli --input evaluation\sample_claims.jsonl', language="powershell")
    st.caption("Do not report sample-file scores as research benchmark results.")

    st.divider()
    st.subheader("2. RAGTruth response-level benchmark")
    st.write("Download the official RAGTruth dataset and place response.jsonl and source_info.jsonl in data/ragtruth/.")
    st.code(
        r'.\.venv\Scripts\python.exe -m evaluation.evaluate_ragtruth --responses data\ragtruth\response.jsonl --sources data\ragtruth\source_info.jsonl --split test --limit 100',
        language="powershell"
    )
    st.caption("Start with 100 test responses. Use --limit 0 for the full test split after confirming runtime and memory. This is binary response-level evaluation derived from span annotations, not a three-class NLI gold standard.")

with tab_about:
    st.markdown("""
**Research objective:** Explainable hallucination detection and self-correction in Retrieval-Augmented Generation.

**System stages:** PDF extraction → preprocessing → chunking → embeddings → FAISS retrieval → Qwen generation → claim extraction → NLI verification → explanation → correction → re-verification.

**Verdicts:** SUPPORTED, CONTRADICTED, INSUFFICIENT EVIDENCE.

**Limitations:** NLI scores are not calibrated probabilities. Retrieval may miss evidence. Results depend on source quality, extraction, chunking, model versions and thresholds. Benchmark metrics must be measured on a labelled held-out dataset.
""")
