# LLM Evaluation System

A framework for evaluating Retrieval-Augmented Generation (RAG) systems using DeepEval metrics.

## Overview

This project evaluates RAG pipeline performance on a penguin fact dataset using four key metrics:

- **Answer Relevancy** - Does the answer address the question?
- **Faithfulness** - Is the answer grounded in retrieved context?
- **Context Relevancy** - Is retrieved context relevant to the question?
- **Correctness** - Does the answer match the expected output?

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  RAG Agent  │────▶│  Evaluator  │────▶│  Summary    │
│ (LangChain) │     │ (DeepEval)  │     │ (Statistics)│
└─────────────┘     └─────────────┘     └─────────────┘
```

- **RAG Agent**: LangChain agent with any LLM + PDF retrieval
- **Evaluator**: DeepEval with any LLM for LLM-as-judge
- **Dataset**: 20 Q&A pairs about penguins (from `Penguins_ACL.pdf`)

## Supported Models

**Not limited to Ollama** — use any model supported by LangChain/DeepEval:

| Provider | RAG Agent (LangChain) | Evaluator (DeepEval) |
|----------|----------------------|---------------------|
| Ollama | `ChatOllama` | `OllamaModel` |
| OpenAI | `ChatOpenAI` | `GPTModel` |
| Anthropic | `ChatAnthropic` | `AnthropicModel` |
| Google | `ChatGoogleGenerativeAI` | `GeminiModel` |
| Azure OpenAI | `AzureChatOpenAI` | `AzureOpenAIModel` |
| HuggingFace | `HuggingFacePipeline` | Custom wrapper |
| Local (llama.cpp) | `LlamaCpp` | Custom wrapper |

## Quick Start

### Prerequisites

- Python 3.12+
- UV package manager (`pip install uv`)
- **At least one LLM provider** configured (Ollama, OpenAI, Anthropic, etc.)

### Install

```bash
uv sync
```

### Configure Your Model

#### Option 1: Ollama (local)
```bash
ollama serve
ollama pull llama3.1
```
Edit `RAG/agent.py` and `version/v1/eval_metrics.py` — already configured for Ollama.

#### Option 2: OpenAI
```bash
export OPENAI_API_KEY="your-key"
```
Update `RAG/agent.py`:
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
```

Update `version/v1/eval_metrics.py`:
```python
from deepeval.models import GPTModel
eval_model = GPTModel(model="gpt-4o-mini")
```

#### Option 3: Anthropic
```bash
export ANTHROPIC_API_KEY="your-key"
```
Update similarly with `ChatAnthropic` and `AnthropicModel`.

#### Option 4: Google Gemini
```bash
export GOOGLE_API_KEY="your-key"
```
Use `ChatGoogleGenerativeAI` and `GeminiModel`.

### Run Evaluation

```bash
# 1. Generate RAG responses on test dataset
python version/v1/eval_runner_1.py

# 2. Evaluate with DeepEval metrics
python version/v1/eval_metrics.py

# 3. View summary statistics
python version/v1/evaluation_summary1.py
```

## Project Structure

```
LLM_Evaluation_System/
├── RAG/                    # RAG pipeline
│   ├── agent.py           # LangChain agent with tool calling
│   ├── indexing.py        # PDF indexing/vector store
│   ├── tools.py           # Retrieval tools
│   └── prompts.py         # System prompts
├── version/v1/            # Evaluation scripts
│   ├── eval_runner_1.py   # Run RAG on test dataset
│   ├── eval_metrics.py    # DeepEval metric computation
│   └── evaluation_summary1.py  # Aggregate results
├── eval_dataset.jsonl     # Test questions + expected answers
├── pdfs/                  # Source documents
└── pyproject.toml         # Dependencies
```

## Output Files

| File | Description |
|------|-------------|
| `result1.jsonl` | Raw RAG responses with retrieved context |
| `evaluated_result1.jsonl` | Responses with metric scores |
| Console output | Per-test and aggregate metrics |

## Configuration

Edit these files to customize:

| File | Purpose |
|------|---------|
| `RAG/agent.py` | RAG agent LLM, tools, prompt |
| `version/v1/eval_metrics.py` | Evaluator LLM, metric thresholds (default: 0.7) |
| `eval_dataset.jsonl` | Test questions + expected answers |
| `RAG/indexing.py` | Vector store, chunking, embedding model |

## Customizing the Dataset

Replace `eval_dataset.jsonl` with your own Q&A pairs:
```jsonl
{"question": "Your question?", "expected_answer": "Expected answer."}
```

Add source documents to `pdfs/` and rebuild index via `RAG/indexing.py`.

## Requirements

Core dependencies (see `pyproject.toml`):
- `deepeval` — Evaluation framework
- `langchain*` — RAG pipeline
- `pymupdf`, `pypdf` — PDF processing
- Provider-specific: `langchain-openai`, `langchain-anthropic`, `langchain-google-genai`, `langchain-ollama`, etc.

Install additional providers as needed:
```bash
uv add langchain-openai      # OpenAI
uv add langchain-anthropic   # Anthropic
uv add langchain-google-genai # Google
```