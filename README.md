# RAG PDF Chat

Local RAG experiment for chatting with a PDF using LangChain, Ollama models, and a Chroma vector store. The notebook walks through loading a PDF, chunking it, embedding the text locally, and preparing an LLM for retrieval-augmented answers.

## Project layout
- `notebooks/Rag.ipynb` — step-by-step notebook to build the RAG pipeline.
- `data/Self-Tracking_for_Health_and_the_Quantified_Self_R.pdf` — sample document used in the notebook.
- `requiremnets.txt` — Python dependencies (note the filename typo is intentional to match the repo).

## Prerequisites
- Python 3.10+ and `pip`.
- [Ollama](https://ollama.ai) running locally with the models used in the notebook:
  - `ollama pull nomic-embed-text`
  - `ollama pull llama3.5`
- Enough disk space for Chroma's local vector store (created automatically in the working directory).

## Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requiremnets.txt
```


## Customizing
- Replace the sample PDF in `data/` with your own documents (and point the loader at them).
- Adjust chunk sizes (`chunk_size` / `chunk_overlap`) for denser or sparser context.
- Swap in a different Ollama model name if you prefer another LLM or embedding model.

## Notes
- The repo currently centers on the notebook workflow; a Streamlit app is not wired up yet despite dependencies being present.
- Tests are not included; if you add modules, consider `pytest` for quick regression coverage.
