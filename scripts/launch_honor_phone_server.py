"""
ECOVision 4.0 — Zero-Firewall Honor Smartphone Launcher (60-Minute Stable HTTPS Tunnel + Local Server)

Uses Windows' built-in OpenSSH (`ssh.exe -p 443 ... a.pinggy.io`) to open a stable 60-minute
HTTPS tunnel with a valid TLS certificate (no 2-minute domain rotation, no firewall port needed,
works on any Wi-Fi or 4G/5G network!).
"""

import argparse
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def list_all_lan_ips() -> list[str]:
    ips = []
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        primary = s.getsockname()[0]
        if primary and not primary.startswith(("127.", "192.168.56.")):
            ips.append(primary)
    except Exception:
        pass
    finally:
        s.close()
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if not ip.startswith(("127.", "192.168.56.", "172.28.")) and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    return ips or ["127.0.0.1"]


def pick_free_port(preferred: int = 8088) -> int:
    for p in [preferred, 8089, 8090, 8095, 8765]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("0.0.0.0", p))
                return p
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("0.0.0.0", 0))
        return s.getsockname()[1]


def ensure_ssh_key(ssl_dir: Path) -> Path:
    ssl_dir.mkdir(parents=True, exist_ok=True)
    key = ssl_dir / "id_ed25519"
    if not key.exists():
        keygen = shutil.which("ssh-keygen") or r"C:\Windows\System32\OpenSSH\ssh-keygen.exe"
        subprocess.run([keygen, "-t", "ed25519", "-f", str(key), "-N", ""], check=True, capture_output=True)
    return key


def start_pinggy_https_tunnel(local_port: int):
    ssh_bin = shutil.which("ssh") or r"C:\Windows\System32\OpenSSH\ssh.exe"
    if not Path(ssh_bin).exists():
        print("  [Tunnel] Windows ssh.exe not found; using local LAN mode only.")
        return

    ssl_dir = ROOT / "outputs" / "ssl"
    key = ensure_ssh_key(ssl_dir)
    kh = ssl_dir / "known_hosts"

    def _runner():
        # Wait until local FastAPI server is actively answering HTTP 200 before opening tunnel!
        for _ in range(40):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{local_port}/honor", timeout=1.5)
                break
            except Exception:
                time.sleep(0.5)

        cmd = [
            ssh_bin,
            "-p", "443",
            "-i", str(key),
            "-o", "StrictHostKeyChecking=no",
            "-o", f"UserKnownHostsFile={kh}",
            "-o", "ServerAliveInterval=30",
            "-o", "ExitOnForwardFailure=yes",
            "-T",
            f"-R0:127.0.0.1:{local_port}",
            "a.pinggy.io",
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        url_re = re.compile(r"(https://[a-zA-Z0-9.-]+pinggy[a-zA-Z0-9.-]*)")
        urls = []
        announced = False
        for line in proc.stdout:
            s = line.strip()
            if "dashboard.pinggy.io" in s:
                continue
            m = url_re.search(s)
            if m:
                u = m.group(1).rstrip("/")
                if u not in urls:
                    urls.append(u)
                if len(urls) >= 1 and not announced:
                    announced = True
                    honor_url = f"{urls[0]}/honor"
                    (ROOT / "outputs" / "live_honor_url.txt").write_text(honor_url, encoding="utf-8")
                    print("\n" + "#" * 74)
                    print("  60-MINUTE STABLE HONOR PHONE HTTPS LINK READY (WIFI OR 4G/5G!):")
                    print(f"\n       >>>  {honor_url}  <<<\n")
                    print("  • Open that link in Chrome on your Honor phone (if shown a splash button, tap 'Enter Site').")
                    print("  • Valid HTTPS -> WebGPU + Live Rear Camera work immediately!")
                    print("#" * 74 + "\n", flush=True)

    t = threading.Thread(target=_runner, daemon=True)
    t.start()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Launch ECOVision 4.0 Honor Smartphone Edge AI Server + 60m HTTPS Tunnel")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--no-tunnel", action="store_true", help="Disable automatic SSH HTTPS tunnel")
    args = ap.parse_args()

    port = pick_free_port(args.port)
    import uvicorn

    ips = list_all_lan_ips()
    print("\n" + "=" * 74)
    print("  ECOVision 4.0 — HONOR SMARTPHONE EDGE AI SERVER")
    print("=" * 74)
    print(f"  • Local PC Browser : http://127.0.0.1:{port}/honor")
    for ip in ips:
        print(f"  • Local LAN HTTP   : http://{ip}:{port}/honor")
    if not args.no_tunnel:
        print("  • Opening 60-minute stable HTTPS tunnel over port 443...")
        start_pinggy_https_tunnel(port)
    print("=" * 74 + "\n", flush=True)

    uvicorn.run("app.server:app", host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
