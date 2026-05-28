# Ollama Model Comparison for LLM Simulation

Models evaluated for the social discrimination simulation. Key requirements: reliable JSON schema output, character/persona consistency, non-reasoning (no thinking tokens).

## Current recommendation: qwen2.5:14b

Avoid reasoning models (`gpt-oss:20b`, `deepseek-r1:*`) — their thinking tokens count against `max_tokens` and exhaust the budget before the visible JSON output is written.

`phi4:14b` was also tested but its ideology questionnaire call (60 questions, max_tokens=2048) exceeded the 60s HTTP timeout at local inference speed (~25 tok/s). Requires `request_timeout_seconds = 300` workaround.

## Non-reasoning models — ranked

| Model | Size | Speed (M-series) | JSON reliability | Roleplay | Notes |
|---|---|---|---|---|---|
| **qwen2.5:14b** | 9.8GB Q4 | ~40–50 tok/s | Excellent | Good | **Recommended** — native structured output, best JSON of the group |
| **qwen2.5:7b** | 4.7GB Q4 | ~80–100 tok/s | Excellent | Good | Fastest good-quality option; use if speed matters more than depth |
| **mistral-nemo:12b** | 8.1GB Q4 | ~60–80 tok/s | Very good | Moderate | 128K context, strong instruction following |
| **dolphin3:8b** | 5.4GB Q4 | ~90–120 tok/s | Very good | Excellent | Llama3.1-based, fine-tuned for agentic/character tasks |
| **openhermes:7b** | 4.7GB Q4 | ~100–130 tok/s | Good | Excellent | Mistral-based, community favorite for roleplay |
| **phi4:14b** | 14.7B Q4_K_M | ~25 tok/s | Excellent | Good | Slower; needs `request_timeout_seconds = 300` |
| **llama3.1:8b** | 8B Q4_K_M | ~90 tok/s | Good | Good | Already installed; solid fallback |
| **mistral:7b** | 7.2B Q4_K_M | ~100 tok/s | Good | Moderate | Already installed; fastest fallback |

## Reasoning models (avoid for simulation)

| Model | Size | Issue |
|---|---|---|
| gpt-oss:20b | 20.9B MXFP4 | Thinking tokens exhaust `max_tokens` before JSON output |
| deepseek-r1:32b | 32.8B Q4_K_M | Same issue, even larger |
| deepseek-r1:8b | 8.2B Q4_K_M | Same issue |

## Manifest settings for Ollama

```toml
[llm]
provider = "openai_compat"
model = "qwen2.5:14b"
base_url = "http://localhost:11434/v1"
api_key_env = "OLLAMA_API_KEY"        # set to "ollama" in .env (dummy value)
temperature = 0.7
max_tokens = 512
use_strict_schema = false
max_inflight_requests = 1             # Ollama processes one request at a time
request_timeout_seconds = 300         # needed for 60-question ideology call at local speed

[runtime]
parallelism = 1                        # one run at a time to avoid overloading local GPU
```
