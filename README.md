# Kaggle Ollama LLM

Run a large language model on Kaggle's GPU infrastructure, expose it through an Ollama-compatible API, and access it remotely with ngrok.

This project provides two Python scripts:

- `main.py` installs dependencies, starts Ollama, downloads and prepares a model, starts an optional authenticated proxy, creates an ngrok tunnel, and runs a remote connectivity test.
- `monitor.py` displays Ollama status, loaded models, GPU memory usage, GPU utilization, and the ngrok public URL in a continuously refreshing terminal view.

## Features

- Starts Ollama with GPU acceleration on Kaggle
- Downloads the configured base model when it is not already present
- Creates a persistent custom model with an increased context window
- Optionally protects Ollama behind a FastAPI bearer-token proxy
- Exposes the Ollama API and OpenAI-compatible `/v1` endpoint through ngrok
- Includes a live status monitor for Ollama and NVIDIA GPU resources
- Supports the Kaggle Secrets service for sensitive configuration

## Architecture

```text
Client
  |
  | HTTPS
  v
ngrok public URL
  |
  +--> Optional FastAPI bearer-token proxy (:8080)
  |      |
  |      v
  +--> Ollama (:11434)
           |
           v
       NVIDIA GPU 0 and GPU 1
```

The default setup sends public traffic directly to Ollama on port `11434`. When authentication is enabled, ngrok forwards traffic to the proxy on port `8080`, and the proxy forwards authorized requests to Ollama.

## Requirements

- A Kaggle notebook configured for a GPU runtime
- Internet access enabled for the notebook
- An ngrok account and authentication token
- Optional: a Kaggle static or reserved ngrok domain

The scripts use `apt-get`, `pip`, Ollama, NVIDIA management tools, FastAPI, Uvicorn, and ngrok. They are intended to run in a Kaggle Linux environment rather than a standard local workstation.

## Configuration

Edit the configuration block near the top of `main.py` before running the notebook:

| Setting | Purpose | Default |
|---|---|---|
| `MODEL` | Ollama model downloaded before custom-model creation | `qwen3.8:27b` |
| `OLLAMA_PORT` | Local Ollama port | `11434` |
| `PROXY_PORT` | Local authentication proxy port | `8080` |
| `USE_AUTH` | Enables the bearer-token proxy | `False` |
| `NGROK_DOMAIN` | Optional reserved ngrok domain | `<your domain>.ngrok-free.dev` |

Set `USE_AUTH = True` for a protected public endpoint. When authentication is enabled, configure the optional `PROXY_KEY` Kaggle secret. If `PROXY_KEY` is absent, the script generates a random key for the current run and prints it after setup.

### Kaggle Secrets

Add these secrets through Kaggle's Secrets add-on:

| Secret name | Required | Description |
|---|---|---|
| `NGROK_TOKEN` | Yes | ngrok authentication token |
| `PROXY_KEY` | Only with authentication | Bearer token accepted by the proxy |

The script also supports environment variables with the same names. Kaggle Secrets take precedence when the Kaggle Secrets client is available.

## Setup

1. Open Kaggle and create or open a GPU-enabled notebook.
2. Enable Internet access in the notebook settings.
3. Add `NGROK_TOKEN` under Kaggle Secrets.
4. Upload or clone this repository in the notebook environment.
5. Update `NGROK_DOMAIN` and `USE_AUTH` in `main.py`, if required.
6. Run `main.py`.

Example notebook cell:

```python
%run main.py
```

The setup process performs the following operations:

1. Installs `zstd` and Ollama if they are missing.
2. Installs Python packages for ngrok and the authentication proxy.
3. Displays available NVIDIA GPU information.
4. Starts Ollama on all interfaces with GPU devices 0 and 1 visible.
5. Downloads the configured model if it is not already cached.
6. Creates a custom model named `qwen3.8-uncensored-200k` with up to 200,000 context tokens, limited by the base model's supported context length.
7. Optionally starts the bearer-token authentication proxy.
8. Starts ngrok and reports the public URL.
9. Verifies both native Ollama and public endpoint connectivity.

The model is configured to stay loaded indefinitely for the lifetime of the Ollama process.

## Using the API

At setup completion, `main.py` prints:

- The public native Ollama URL
- The OpenAI-compatible API base URL
- The optional bearer key
- The required ngrok browser-warning header

The base URL normally has the form:

```text
https://your-domain.ngrok-free.dev/v1
```

### OpenAI-Compatible Chat Completions

```bash
curl https://your-domain.ngrok-free.dev/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "ngrok-skip-browser-warning: true" \
  -H "Authorization: Bearer YOUR_PROXY_KEY" \
  -d '{
    "model": "qwen3.8-uncensored-200k",
    "messages": [
      {"role": "user", "content": "Explain quantized model inference in simple terms."}
    ],
    "stream": false
  }'
```

The `Authorization` header is required only when `USE_AUTH = True`.

### OpenAI-Compatible Python Client

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://your-domain.ngrok-free.dev/v1",
    api_key="YOUR_PROXY_KEY",  # Use "ollama" when USE_AUTH is False
)

response = client.chat.completions.create(
    model="qwen3.8-uncensored-200k",
    messages=[
        {"role": "user", "content": "Summarize the benefits of local inference."}
    ],
)

print(response.choices[0].message.content)
```

If authentication is enabled, replace the placeholder API key with `PROXY_KEY`. If authentication is disabled, an arbitrary non-empty API key is sufficient for clients that require one.

### Native Ollama Generate API

```bash
curl https://your-domain.ngrok-free.dev/api/generate \
  -H "Content-Type: application/json" \
  -H "ngrok-skip-browser-warning: true" \
  -H "Authorization: Bearer YOUR_PROXY_KEY" \
  -d '{
    "model": "qwen3.8-uncensored-200k",
    "prompt": "Write a short explanation of GPU memory.",
    "stream": false
  }'
```

### Free ngrok Header

Free ngrok tunnels may return a browser warning response. Clients that access Ollama's JSON endpoints should include:

```text
ngrok-skip-browser-warning: true
```

## Monitoring

Run `monitor.py` in a Kaggle notebook or another environment that can reach the local Ollama and ngrok services:

```python
%run monitor.py
```

The monitor refreshes every two seconds and reports:

- Ollama availability
- Loaded model names
- Model size and estimated GPU VRAM usage
- Context length and model expiration time
- ngrok public URL
- NVIDIA GPU memory consumption
- GPU utilization

Press `Ctrl+C` to stop the monitor.

The script is intended to run in the same environment as `main.py`, because it reads local Ollama and ngrok APIs at `127.0.0.1`.

## Ollama Configuration

`main.py` starts Ollama with these environment settings:

| Variable | Value | Effect |
|---|---|---|
| `OLLAMA_CONTEXT_LENGTH` | `262144` | Sets the server context ceiling |
| `OLLAMA_KEEP_ALIVE` | `-1` | Keeps models loaded |
| `OLLAMA_SCHED_SPREAD` | `1` | Allows model scheduling across visible GPUs |
| `OLLAMA_FLASH_ATTENTION` | `1` | Enables flash attention |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Uses quantized KV cache storage |
| `CUDA_VISIBLE_DEVICES` | `0,1` | Exposes GPUs 0 and 1 to Ollama |

The custom model is created with a requested context of 200,000 tokens. The script uses the smaller of 200,000 and the base model's reported context length.

## Security

Opening Ollama directly on the network is not protected when `USE_AUTH = False`. Because the public URL is tunneled to Ollama, any party with the URL can invoke the native Ollama API.

Recommended setup:

1. Set `USE_AUTH = True`.
2. Store a strong random value in the Kaggle `PROXY_KEY` secret.
3. Send the key using `Authorization: Bearer <key>`.
4. Do not publish API logs or notebook output containing the key.
5. Use a reserved ngrok domain only if its availability and access controls meet your requirements.

The proxy validates bearer tokens using constant-time comparison and forwards streaming and non-streaming HTTP responses from Ollama.

## Stopping the Services

Because the services run in a persistent Kaggle process, stop them explicitly when finished:

```python
ngrok.kill()
ollama_process.terminate()
```

If the notebook restarts or the Kaggle session ends, stop and start from the beginning of `main.py`. Model files downloaded by Ollama may persist in a session according to Kaggle storage and runtime state.

## Troubleshooting

### `Set NGROK_TOKEN in Kaggle Secrets or the environment.`

Add `NGROK_TOKEN` to Kaggle Secrets or set it in the process environment. Restart `main.py` after configuring the secret.

### ngrok does not start

Confirm that:

- The token belongs to a valid ngrok account.
- Internet access is enabled.
- `NGROK_DOMAIN` is correct and reserved for the same ngrok account.
- The ngrok log at `/tmp/ngrok.log` does not contain an authorization or domain error.

You can inspect the final log lines from a notebook cell:

```python
print(open("/tmp/ngrok.log").read()[-2000:])
```

### Ollama does not become available

Inspect the Ollama process log:

```python
print(open("/tmp/ollama.log").read()[-2000:])
```

The startup wait is 120 seconds. GPU driver issues, insufficient memory, or an unavailable model tag can prevent successful startup.

### Model download or creation fails

Verify that the `MODEL` value is an exact Ollama model tag and that the Kaggle runtime has sufficient disk and GPU memory. Model availability and memory requirements vary by model and Ollama release.

### Authentication requests return 401

Check that the client sends:

```text
Authorization: Bearer <PROXY_KEY>
```

The key must match the `PROXY_KEY` secret or the randomly generated key printed by `main.py`. Free ngrok browser-warning headers are separate from bearer authentication.

### Unusual GPU memory or model-loading behavior

Run `nvidia-smi` or `monitor.py` to inspect GPU state:

```python
%run monitor.py
```
