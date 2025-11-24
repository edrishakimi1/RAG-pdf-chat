# RAG PDF Chat

A local Retrieval-Augmented Generation application that allows you to upload a PDF, build a vector database from it, and chat with the document using Ollama-powered local language models. The project includes both a Streamlit web interface and a Jupyter notebook demonstrating the full RAG pipeline.

## Features

* Local, privacy-preserving PDF question answering
* PDF upload and page preview
* Text extraction, chunking, and embedding
* Chroma-based vector database
* Retrieval‑augmented responses using Ollama LLMs
* Streamlit chat interface

## Project Structure

```
RAG-pdf-chat/
├── src/Streamlit_app.py # Streamlit app       
├── notebooks/           # RAG pipeline notebook
│   └── Rag.ipynb
├── data/                # Sample PDF and vector data
│   └── Sample.pdf
├── requiremnets.txt     # Dependencies
└── README.md
```

## Requirements

* Python 3.10+
* Ollama installed and running locally

Required models:

```
ollama pull nomic-embed-text
ollama pull llama3.5
```

## Installation

```
python3 -m venv venv
source venv/bin/activate
pip install -r requiremnets.txt
```

## Running the Streamlit App

```
streamlit run src/Streamlit_app.py
```

## Notebook

The full step-by-step RAG process is demonstrated in:

```
notebooks/Rag.ipynb
```

## Customization

* Replace the sample PDF in `data/`
* Adjust chunking parameters
* Switch to any Ollama-supported LLM or embedding model
