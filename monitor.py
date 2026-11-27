import time, subprocess, requests
from IPython.display import clear_output

HOST = "http://127.0.0.1:11434"
INTERVAL = 2

def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

try:
    while True:
        lines = [time.strftime("%H:%M:%S"), ""]

        # Ollama server + loaded models
        try:
            ps = requests.get(f"{HOST}/api/ps", timeout=3).json().get("models", [])
            lines.append("Ollama: UP")
            if not ps:
                lines.append("  no model loaded")
            for m in ps:
                size, vram = m.get("size", 0), m.get("size_vram", 0)
                gpu = vram / size * 100 if size else 0
                lines.append(
                    f"  {m['name']}  {size/1e9:.1f} GB  GPU {gpu:.0f}%  "
                    f"ctx {m.get('context_length', '?')}  until {m.get('expires_at', '?')[:19]}"
                )
        except requests.RequestException:
            lines.append("Ollama: DOWN")
            lines.append(sh("tail -5 /tmp/ollama.log 2>/dev/null"))

        # ngrok tunnel
        try:
            t = requests.get("http://127.0.0.1:4040/api/tunnels", timeout=2).json().get("tunnels", [])
            lines.append("")
            lines.append("Tunnel: " + (t[0]["public_url"] if t else "no tunnel"))
        except requests.RequestException:
            lines.append("")
            lines.append("Tunnel: DOWN")

        # GPU memory
        gpus = sh("nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu "
                  "--format=csv,noheader,nounits")
        lines.append("")
        for g in gpus.splitlines():
            i, used, total, util = [x.strip() for x in g.split(",")]
            lines.append(f"GPU{i}: {used}/{total} MiB  util {util}%")

        clear_output(wait=True)
        print("\n".join(lines))
        time.sleep(INTERVAL)
except KeyboardInterrupt:
    print("Monitor stopped.")