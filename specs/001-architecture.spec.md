# Spec 001: Private RAG Knowledge Base — Citation Grounding & Refusal Guardrails

## 1. Context & Problem Statement
Enterprise safety manuals require grounded Q&A with exact source chunk attribution and strict refusal on out-of-scope or prompt-injection queries.

## 2. Goals
- `bge-small-zh-v1.5` + Milvus Lite dense retrieval over `data/kb/`.
- `30`-question automated benchmark (`100%` retrieval hit, `28/28` answer hit, `2/2` out-of-scope refusal).
- Prompt injection guardrail on `POST /ask`.
