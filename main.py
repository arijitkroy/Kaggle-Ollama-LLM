import os, sys, time, json, shutil, subprocess, secrets, requests

# ============================ CONFIG ============================
MODEL        = "qwen3.8:27b"
OLLAMA_PORT  = 11434
PROXY_PORT   = 8080
USE_AUTH     = False          # Bearer-key proxy in front of Ollama (recommended)
NGROK_DOMAIN = "<your domain>.ngrok-free.dev"          # e.g. "your-name.ngrok-free.dev" (free static domain)
# Kaggle Secrets (Add-ons -> Secrets): NGROK_TOKEN (required), PROXY_KEY (optional)
# ================================================================

OLLAMA_HOST = f"127.0.0.1:{OLLAMA_PORT}"
PROXY_LOG   = "/tmp/proxy.log"


def run(cmd, check=True):
    return subprocess.run(cmd, check=check, text=True)


def get_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return os.environ.get(name)


def wait_for_server(url, timeout=120, headers=None):
    for _ in range(timeout):
        try:
            r = requests.get(url, timeout=3, headers=headers)
            if r.ok:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError(f"Server failed to start: {url}")


print("=== 1. Installing dependencies ===")

if not shutil.which("zstd"):
    run(["apt-get", "update", "-qq"])
    run(["apt-get", "install", "-y", "-qq", "zstd"])

if not shutil.which("ollama"):
    run(["bash", "-lc", "curl -fsSL https://ollama.com/install.sh | sh"])

run([sys.executable, "-m", "pip", "install", "-q",
     "pyngrok", "fastapi", "uvicorn", "httpx"])

print("\n=== 2. Checking GPUs ===")
run(["nvidia-smi"])

print("\n=== 3. Starting Ollama ===")

env = os.environ.copy()
env["OLLAMA_HOST"] = f"0.0.0.0:{OLLAMA_PORT}"
env["CUDA_VISIBLE_DEVICES"] = "0,1"
env["OLLAMA_CONTEXT_LENGTH"] = "262144"
env["OLLAMA_KEEP_ALIVE"] = "-1"
env["OLLAMA_SCHED_SPREAD"] = "1"
env["OLLAMA_FLASH_ATTENTION"] = "1"
env["OLLAMA_KV_CACHE_TYPE"] = "q8_0"

subprocess.run(["pkill", "-x", "ollama"],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)

ollama_process = subprocess.Popen(
    ["ollama", "serve"], env=env,
    stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT,
    start_new_session=True
)

print("Ollama:", wait_for_server(f"http://{OLLAMA_HOST}/api/version"))

print("\n=== 4. Checking model ===")

models = requests.get(f"http://{OLLAMA_HOST}/api/tags", timeout=30).json()
available = [m["name"] for m in models.get("models", [])]

if MODEL not in available:
    print(f"Downloading {MODEL}...")
    run(["ollama", "pull", MODEL], )
else:
    print("Model already downloaded.")

print("\n=== 4b. Creating large-context model ===")
WANT_CTX = 200000
BASE_MODEL = MODEL

info = requests.post(f"http://{OLLAMA_HOST}/api/show", json={"model": BASE_MODEL}).json()
trained = [v for k, v in info["model_info"].items() if k.endswith("context_length")]
ctx = min(WANT_CTX, trained[0]) if trained else WANT_CTX
print("Model trained context:", trained, "-> using num_ctx =", ctx)

open("/tmp/Modelfile", "w").write(f"FROM {BASE_MODEL}\nPARAMETER num_ctx {ctx}\n")
run(["ollama", "create", "qwen3.8-uncensored-200k", "-f", "/tmp/Modelfile"])
MODEL = "qwen3.8-uncensored-200k"   # everything below (preload, tests) now uses this
print("Preloading model...")
requests.post(f"http://{OLLAMA_HOST}/api/generate",
              json={"model": MODEL, "keep_alive": -1}, timeout=900)

print("\n=== 5. Starting auth proxy ===")

API_KEY = None
tunnel_port = OLLAMA_PORT
proxy_process = None

if USE_AUTH:
    API_KEY = get_secret("PROXY_KEY") or secrets.token_urlsafe(32)
    tunnel_port = PROXY_PORT

    proxy_code = f'''
import os, hmac, httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

API_KEY = os.environ["PROXY_KEY"]
app = FastAPI()
client = httpx.AsyncClient(base_url="http://{OLLAMA_HOST}", timeout=None)

@app.api_route("/{{path:path}}", methods=["GET", "POST", "DELETE", "HEAD"])
async def proxy(path: str, request: Request):
    auth = request.headers.get("authorization", "")
    if not hmac.compare_digest(auth, "Bearer " + API_KEY):
        raise HTTPException(status_code=401, detail="Unauthorized")
    url = "/" + path
    if request.url.query:
        url += "?" + request.url.query
    req = client.build_request(
        request.method, url,
        content=await request.body(),
        headers={{"content-type": request.headers.get("content-type", "application/json")}},
    )
    r = await client.send(req, stream=True)
    return StreamingResponse(
        r.aiter_raw(),
        status_code=r.status_code,
        media_type=r.headers.get("content-type"),
        background=BackgroundTask(r.aclose),
    )
'''
    with open("/tmp/proxy.py", "w") as f:
        f.write(proxy_code)

    subprocess.run(["pkill", "-f", "uvicorn proxy:app"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)

    penv = os.environ.copy()
    penv["PROXY_KEY"] = API_KEY
    proxy_process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "proxy:app",
         "--host", "127.0.0.1", "--port", str(PROXY_PORT), "--log-level", "warning"],
        cwd="/tmp", env=penv,
        stdout=open(PROXY_LOG, "w"), stderr=subprocess.STDOUT,
    )

    auth_headers = {"Authorization": f"Bearer {API_KEY}"}
    print("Proxy:", wait_for_server(f"http://127.0.0.1:{PROXY_PORT}/api/version",
                                    timeout=30, headers=auth_headers))
else:
    print("Skipped (USE_AUTH=False) - endpoint will be PUBLIC and UNAUTHENTICATED.")

print("\n=== 6. Starting ngrok tunnel ===")

from pyngrok import ngrok, conf

NGROK_TOKEN = get_secret("NGROK_TOKEN")
if not NGROK_TOKEN:
    raise RuntimeError("Set NGROK_TOKEN in Kaggle Secrets or the environment.")

pcfg = conf.get_default()
ngrok.install_ngrok(pcfg)            # downloads the agent binary if missing
NGROK_BIN = pcfg.ngrok_path

subprocess.run(["pkill", "-x", "ngrok"],
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(2)

run([NGROK_BIN, "config", "add-authtoken", NGROK_TOKEN])

cmd = [NGROK_BIN, "http", str(tunnel_port)]
if NGROK_DOMAIN:
    cmd += ["--url", f"https://{NGROK_DOMAIN}"]

ngrok_process = subprocess.Popen(
    cmd,
    stdout=open("/tmp/ngrok.log", "w"), stderr=subprocess.STDOUT,
    start_new_session=True
)

public_url = None
for _ in range(30):
    try:
        t = requests.get("http://127.0.0.1:4040/api/tunnels", timeout=2).json()
        if t.get("tunnels"):
            public_url = t["tunnels"][0]["public_url"].replace("http://", "https://")
            break
    except requests.RequestException:
        pass
    time.sleep(1)

if not public_url:
    raise RuntimeError("ngrok did not start:\n" + open("/tmp/ngrok.log").read()[-2000:])

print("Public URL:", public_url)
REQ_HEADERS = {"ngrok-skip-browser-warning": "true"}

print("\n=== 7. Testing public endpoint ===")

result = wait_for_server(f"{public_url}/api/version", timeout=60, headers=REQ_HEADERS)
print("Remote Ollama:", result)

if USE_AUTH:
    bad = requests.get(f"{public_url}/api/version",
                       headers={"ngrok-skip-browser-warning": "true"}, timeout=15)
    print("Unauthenticated request status (expect 401):", bad.status_code)

print("\n=== SETUP COMPLETE ===")
print("Model:", MODEL)
print("API Base URL (OpenAI-compatible):", public_url + "/v1")
print("Native Ollama API:", public_url)
if API_KEY:
    print("API key (send as 'Authorization: Bearer <key>'):", API_KEY)
print("Required header on free ngrok: ngrok-skip-browser-warning: true")
print("\nKeep this Kaggle session running while using the API.")
print("To stop: ngrok.kill(); ollama_process.terminate()")