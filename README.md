# Multi-Agent Code Review Assistant

A LangGraph-based multi-agent system for automated code review. Three specialist agents (Security, Style, Logic) analyze pull requests under a supervisor agent, with GitHub Actions integration and human-in-the-loop approval gates.

## Architecture

```
┌─────────────────┐
│   Supervisor    │  (LangGraph StateGraph)
│  (Router/Coordinator)  │
└────────┬────────┘
         │
    ┌────┼────┐
    ▼    ▼    ▼
┌──────┐┌──────┐┌──────┐
│Security│ Style │ Logic │  Specialist Agents
└──────┘└──────┘└──────┘
    │    │    │
    └────┼────┘
         ▼
    ┌──────────┐
    │  RAG     │  Hybrid retrieval (BM25 + bge-small) over codebase
    └──────────┘
         │
         ▼
┌─────────────────┐
│ GitHub Actions  │  Automated PR comments + HITL approval gate
└─────────────────┘
```

## Agents

| Agent | Role | Tools | Output |
|-------|------|-------|--------|
| **Security** | Vulnerability detection, secrets, injection risks | GitHub API (file content), semantic grep, RAG | Structured findings with CWE IDs, severity, fix suggestions |
| **Style** | Code conventions, formatting, naming, complexity | Ruff, black, custom rules, RAG for project conventions | Auto-fixable issues + convention violations |
| **Logic** | Bug patterns, edge cases, type safety, test coverage | Type checking (mypy), static analysis, RAG | Logic errors, missing guards, test suggestions |

## Features

- **LangGraph supervisor** with conditional routing and state checkpointing
- **Hybrid RAG** over codebase: BM25 (keywords) + bge-small embeddings (semantic) in Qdrant
- **GitHub Actions integration** for automated PR reviews on push/PR
- **Human-in-the-loop (HITL)** approval gate for high-severity security findings
- **Evaluation harness** with labeled eval set tracking false-positive rates
- **Structured output** via Pydantic models for reliable parsing

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Set up Qdrant (vector DB)
docker run -d -p 6333:6333 qdrant/qdrant

# Index your codebase
python rag/index.py --repo-path /path/to/repo --collection my-repo

# Run locally on a PR
python agents/supervisor.py --pr-number 123 --repo owner/repo --token $GITHUB_TOKEN

# Or use GitHub Actions (see .github/workflows/code-review.yml)
```

## Project Structure

```
multi-agent-code-review/
├── agents/
│   ├── supervisor.py          # LangGraph StateGraph supervisor
│   ├── security_agent.py      # Security vulnerability detection
│   ├── style_agent.py         # Code style & conventions
│   └── logic_agent.py         # Logic bugs & type safety
├── tools/
│   ├── github_tools.py        # GitHub API wrappers (PR diff, comments, files)
│   ├── static_analysis.py     # Ruff, mypy, bandit integrations
│   └── rag_tools.py           # Hybrid retrieval (BM25 + dense)
├── rag/
│   ├── index.py               # Codebase indexing pipeline
│   ├── embeddings.py          # bge-small embedding generation
│   └── bm25.py                # BM25 index building
├── eval/
│   ├── eval_set.py            # Labeled evaluation cases
│   ├── harness.py             # Evaluation runner
│   └── metrics.py             # Precision/recall/F1 per agent
├── github_actions/
│   └── code-review.yml        # GitHub Actions workflow
├── schemas/
│   └── findings.py            # Pydantic models for structured output
├── config/
│   └── settings.yaml          # Agent prompts, thresholds, routing rules
├── requirements.txt
└── pyproject.toml
```

## Configuration

Key settings in `config/settings.yaml`:

```yaml
supervisor:
  max_iterations: 5
  routing:
    security_keywords: ["auth", "password", "token", "sql", "xss", "csrf", "secret"]
    style_keywords: ["format", "lint", "naming", "import", "type"]
    logic_keywords: ["bug", "edge", "null", "exception", "test", "coverage"]

agents:
  security:
    severity_threshold: "high"  # HITL gate triggers on high/critical
    cwe_categories: ["CWE-79", "CWE-89", "CWE-798", "CWE-200", "CWE-352"]
  style:
    tools: ["ruff", "black", "isort"]
    custom_rules: "project_conventions.md"
  logic:
    type_check: true
    suggest_tests: true

rag:
  embedding_model: "BAAI/bge-small-en-v1.5"
  bm25_weight: 0.4
  dense_weight: 0.6
  rerank_top_k: 10
  collection: "codebase"

hitl:
  enabled: true
  approvers: ["@security-team", "@tech-leads"]
  timeout_hours: 24
```

## Evaluation

```bash
# Run evaluation on labeled dataset
python eval/harness.py --eval-set eval/security_eval.json --agent security
python eval/harness.py --eval-set eval/style_eval.json --agent style
python eval/harness.py --eval-set eval/logic_eval.json --agent logic

# Metrics tracked per agent:
# - Precision / Recall / F1
# - False positive rate (target: <15%)
# - Mean time to review
# - HITL escalation rate
```

## Example Output

### GitHub PR Comment (Security Agent)

> **🔒 Security Review** — 3 findings
> 
> | File | Line | Severity | CWE | Description |
> |------|------|----------|-----|-------------|
> | `auth/login.py` | 42 | **HIGH** | CWE-798 | Hardcoded JWT secret in source code |
> | `api/users.py` | 15 | **MEDIUM** | CWE-89 | Potential SQL injection via f-string query |
> | `utils/crypto.py` | 8 | LOW | CWE-326 | MD5 used for password hashing |
> 
> *High-severity findings require human approval before merge.*

### GitHub PR Comment (Style Agent)

> **🎨 Style Review** — 7 suggestions (5 auto-fixable)
> 
> - `models/user.py:12` — Line too long (120 > 100) `[ruff:E501]`
> - `services/auth.py:3` — Unused import `typing.List` `[ruff:F401]`
> - `tests/test_auth.py` — Missing type hints on test functions `[custom]`
> 
> Run `ruff check --fix` to auto-resolve 5 issues.

## Requirements

- Python 3.10+
- LangGraph 0.2+
- Qdrant (vector DB)
- GitHub token with `repo` scope
- Optional: Ruff, mypy, bandit for static analysis

```bash
pip install langgraph langchain-openai qdrant-client github-py github-actions ruff mypy bandit sentence-transformers rank-bm25 pydantic pyyaml
```

## License

MIT

## Related

- [LLM Inference Benchmarking Suite](../llm-inference-benchmark) — used to select optimal local models for agents