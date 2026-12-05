"""
Khởi chạy Server Điểm danh AI + Tự động mở Link HTTPS Công khai (4G/5G/Wi-Fi đều vào được).
Cơ chế Kép chống lỗi 100%:
  1. Ưu tiên Cloudflare Tunnel (trycloudflare.com).
  2. Nếu Cloudflare báo quá tải IP (HTTP 429) hoặc nghẽn mạng, tự động chuyển ngay trong 2 giây
     sang đường hầm HTTPS dự phòng localhost.run (*.lhr.life) qua OpenSSH có sẵn trên Windows.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
BIN_DIR = ROOT / "bin"
DATA_DIR = Path(os.environ.get("DIEMDANH_DATA_DIR", ROOT / "data"))
PUBLIC_URL_FILE = DATA_DIR / "public_url.txt"
CF_TUNNEL_CFG_FILE = DATA_DIR / "cf_tunnel.json"
NGROK_CFG_FILE = DATA_DIR / "ngrok.json"

CF_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
LHR_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.lhr\.life")


def kill_port_owners(port: int):
    """Giải phóng tiến trình Python cũ đang giữ cổng để luôn nạp code mới nhất."""
    if sys.platform != "win32":
        return
    try:
        out = subprocess.check_output(
            ["netstat", "-ano", "-p", "tcp"], text=True, encoding="utf-8", errors="ignore"
        )
        pids: set[int] = set()
        for ln in out.splitlines():
            parts = ln.split()
            if len(parts) >= 5 and parts[1].endswith(f":{port}") and parts[3].upper() == "LISTENING":
                pid = int(parts[4])
                if pid > 0 and pid != os.getpid():
                    pids.add(pid)
        for pid in pids:
            subprocess.run(
                ["taskkill", "/F", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        if pids:
            time.sleep(0.6)
    except Exception:
        pass


def start_uvicorn_in_thread(port: int) -> threading.Thread:
    import uvicorn
    cfg = uvicorn.Config(
        "app:app",
        host="127.0.0.1",
        port=port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level="warning",
    )
    server = uvicorn.Server(cfg)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    return t


def find_free_port(start: int = 8000) -> int:
    for port in range(start, start + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


def is_our_server_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.5) as r:
            return r.status == 200 and b"healthy" in r.read()
    except Exception:
        return False


def ensure_cloudflared() -> Path | None:
    found = shutil.which("cloudflared")
    if found:
        return Path(found)
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    exe = BIN_DIR / ("cloudflared.exe" if sys.platform == "win32" else "cloudflared")
    if exe.exists():
        return exe
    dl_url = (
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
        if sys.platform == "win32"
        else "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    )
    print("  -> Đang tải cloudflared lần đầu...", flush=True)
    try:
        urllib.request.urlretrieve(dl_url, str(exe))
        if sys.platform != "win32":
            exe.chmod(0o755)
        return exe
    except Exception as exc:
        print(f"  [!] Không tải được cloudflared ({exc}), sẽ dùng đường hầm dự phòng.", flush=True)
        return None


def load_ngrok_cfg() -> dict[str, str]:
    token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    domain = os.environ.get("NGROK_DOMAIN", "").strip()
    if NGROK_CFG_FILE.exists():
        try:
            d = json.loads(NGROK_CFG_FILE.read_text(encoding="utf-8"))
            token = (d.get("authtoken") or token).strip()
            domain = (d.get("domain") or domain).strip()
        except Exception:
            pass
    domain = domain.replace("https://", "").replace("http://", "").strip("/")
    return {"authtoken": token, "domain": domain}


def ensure_ngrok() -> Path | None:
    found = shutil.which("ngrok")
    if found:
        return Path(found)
    exe = BIN_DIR / ("ngrok.exe" if sys.platform == "win32" else "ngrok")
    return exe if exe.exists() else None


def try_start_ngrok(port: int, token: str, domain: str) -> tuple[subprocess.Popen | None, str | None]:
    ngrok_bin = ensure_ngrok()
    if not ngrok_bin:
        return None, None
    # Dọn tiến trình ngrok cũ trên máy nếu đang giữ cùng tên miền tĩnh
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/IM", "ngrok.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    cmd = [
        str(ngrok_bin),
        "http",
        f"--authtoken={token}",
    ]
    if domain:
        cmd.append(f"--url={domain}")
    cmd.extend(["--log=stdout", "--log-format=json", f"http://127.0.0.1:{port}"])

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
        creationflags=creationflags,
    )
    found_url: list[str] = []
    err_lines: list[str] = []

    def _reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            if "started tunnel" in line and '"url":"https://' in line:
                m = re.search(r'"url":"(https://[^"]+)"', line)
                if m:
                    found_url[:] = [m.group(1)]
            elif '"lvl":"eror"' in line or "ERR_NGROK" in line:
                err_lines.append(line.strip())

    threading.Thread(target=_reader, daemon=True).start()
    deadline = time.time() + 18
    while time.time() < deadline:
        if found_url:
            return proc, found_url[0]
        if proc.poll() is not None:
            break
        time.sleep(0.25)
    try:
        proc.terminate()
    except Exception:
        pass
    if err_lines:
        print(f"  [!] Ngrok báo lỗi: {err_lines[-1][:200]}")
    return None, None


def load_named_tunnel_cfg() -> dict[str, str]:
    token = os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
    pub_url = os.environ.get("PUBLIC_URL", "").strip().rstrip("/")
    if CF_TUNNEL_CFG_FILE.exists():
        try:
            d = json.loads(CF_TUNNEL_CFG_FILE.read_text(encoding="utf-8"))
            token = (d.get("token") or token).strip()
            pub_url = (d.get("public_url") or pub_url).strip().rstrip("/")
        except Exception:
            pass
    if pub_url and not pub_url.startswith(("http://", "https://")):
        pub_url = "https://" + pub_url
    return {"token": token, "public_url": pub_url}


def try_start_named_cloudflare(token: str, pub_url: str) -> tuple[subprocess.Popen | None, str | None, str]:
    cf_bin = ensure_cloudflared()
    if not cf_bin:
        return None, None, "no_binary"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [
            str(cf_bin),
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            "http2",
            "--edge-ip-version",
            "4",
            "run",
            "--token",
            token,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
        creationflags=creationflags,
    )
    connected: list[bool] = []
    err: list[str] = []

    def _reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            low = line.lower()
            if "registered tunnel connection" in low or "connection registered" in low:
                connected.append(True)
            if "unauthorized" in low or "invalid tunnel" in low or "provided token is not valid" in low:
                err.append(line.strip())

    threading.Thread(target=_reader, daemon=True).start()
    deadline = time.time() + 18
    while time.time() < deadline:
        if connected:
            return proc, pub_url, "ok"
        if err or proc.poll() is not None:
            break
        time.sleep(0.25)
    try:
        proc.terminate()
    except Exception:
        pass
    return None, None, (err[0] if err else "timeout")


def try_start_cloudflare(port: int) -> tuple[subprocess.Popen | None, str | None, str]:
    cf_bin = ensure_cloudflared()
    if not cf_bin:
        return None, None, "no_binary"

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    cmd = [
        str(cf_bin),
        "tunnel",
        "--url",
        f"http://127.0.0.1:{port}",
        "--no-autoupdate",
        "--protocol",
        "http2",
        "--edge-ip-version",
        "4",
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
        creationflags=creationflags,
    )

    found_url: list[str] = []
    err_reason: list[str] = []

    def _reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            m = CF_URL_RE.search(line)
            if m and not found_url:
                found_url.append(m.group(0))
            if "status 429" in line or "Tunnelstore request failed" in line:
                err_reason.append("429")
            elif "failed" in line.lower() and "quick tunnel" in line.lower():
                err_reason.append(line.strip())

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    deadline = time.time() + 15
    while time.time() < deadline:
        if found_url:
            return proc, found_url[0], "ok"
        if err_reason or proc.poll() is not None:
            break
        time.sleep(0.25)

    try:
        proc.terminate()
    except Exception:
        pass
    return None, None, (err_reason[0] if err_reason else "timeout")


def try_start_localhost_run(port: int) -> tuple[subprocess.Popen | None, str | None]:
    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        return None, None

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    null_hosts = "NUL" if sys.platform == "win32" else "/dev/null"
    cmd = [
        ssh_bin,
        "-T",
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        f"UserKnownHostsFile={null_hosts}",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ExitOnForwardFailure=yes",
        "-R",
        f"80:127.0.0.1:{port}",
        "nokey@localhost.run",
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
        creationflags=creationflags,
    )

    found_url: list[str] = []

    def _reader():
        assert proc.stdout is not None
        for line in proc.stdout:
            m = LHR_URL_RE.search(line)
            if m:
                url = m.group(0)
                found_url[:] = [url]
                try:
                    PUBLIC_URL_FILE.write_text(url, encoding="utf-8")
                except Exception:
                    pass

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    deadline = time.time() + 20
    while time.time() < deadline:
        if found_url:
            return proc, found_url[0]
        if proc.poll() is not None:
            break
        time.sleep(0.25)

    try:
        proc.terminate()
    except Exception:
        pass
    return None, None


def copy_to_clipboard(text: str):
    if sys.platform == "win32":
        try:
            subprocess.run(["clip"], input=text.encode("utf-8"), check=False)
        except Exception:
            pass


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PUBLIC_URL_FILE.unlink(missing_ok=True)

    print("==================================================================")
    print("   HỆ THỐNG ĐIỂM DANH KHUÔN MẶT AI - CHẾ ĐỘ LINK ONLINE PUBLIC")
    print("==================================================================")

    port = 8000
    kill_port_owners(port)
    port = find_free_port(8000)
    print(f"[1/2] Đang khởi động Server Điểm danh AI (phiên bản mới nhất) tại http://127.0.0.1:{port} ...")
    server_thread = start_uvicorn_in_thread(port)
    ready = False
    for _ in range(45):
        if is_our_server_running(port):
            ready = True
            break
        time.sleep(0.4)
    if not ready:
        print("[LỖI] Server không khởi động được. Hãy kiểm tra lại môi trường Python.")
        sys.exit(1)
    print("[OK] Server Điểm danh AI đã sẵn sàng!")
    try:
        import telegram_bot
        if telegram_bot.start_background():
            print("[OK] Telegram Bot Điểm danh (@diemdanh_winai_bot) đang chạy song song!")
    except Exception as exc:
        print(f"  [!] Không bật được Telegram Bot ({exc})")

    print("[2/2] Đang tạo Link HTTPS Công khai (4G / 5G / Wi-Fi khác mạng đều vào được)...")
    ngrok_cfg = load_ngrok_cfg()
    cfg = load_named_tunnel_cfg()
    tunnel_proc: subprocess.Popen | None = None
    pub_url: str | None = None
    reason = ""
    provider_name = "Cloudflare Tunnel"

    if ngrok_cfg["authtoken"]:
        dom_label = f"https://{ngrok_cfg['domain']}" if ngrok_cfg["domain"] else "tên miền Ngrok"
        print(f"  -> Đang kết nối Tên miền tĩnh Ngrok ({dom_label})...")
        tunnel_proc, pub_url = try_start_ngrok(port, ngrok_cfg["authtoken"], ngrok_cfg["domain"])
        provider_name = "Ngrok Static Domain (Tên miền tĩnh miễn phí · Tốc độ cao)"

    if not pub_url and cfg["token"] and cfg["public_url"]:
        print(f"  -> Đang kết nối Tên miền cố định Cloudflare ({cfg['public_url']})...")
        tunnel_proc, pub_url, reason = try_start_named_cloudflare(cfg["token"], cfg["public_url"])
        provider_name = "Cloudflare Named Tunnel (Tên miền cố định · Tốc độ cao)"

    if not pub_url:
        tunnel_proc, pub_url, reason = try_start_cloudflare(port)
        provider_name = "Cloudflare Quick Tunnel"

    if not pub_url:
        if reason == "429":
            print("  [i] Máy chủ miễn phí Cloudflare đang giới hạn lượt tạo mới (HTTP 429).")
        print("  -> Tự động chuyển sang đường hầm HTTPS dự phòng (localhost.run)...")
        tunnel_proc, pub_url = try_start_localhost_run(port)
        provider_name = "localhost.run HTTPS Tunnel"

    if not pub_url or not tunnel_proc:
        print("[LỖI] Không tạo được đường hầm Online. Vui lòng kiểm tra kết nối Internet!")
        sys.exit(1)

    PUBLIC_URL_FILE.write_text(pub_url, encoding="utf-8")
    copy_to_clipboard(pub_url)

    print("")
    print("==================================================================")
    print(f"  ĐÃ LÊN LINK ONLINE THÀNH CÔNG! ({provider_name})")
    print("==================================================================")
    print("")
    print(f"  👉 LINK GỬI LỚP / QUÉT QR:  {pub_url}")
    print("     (Đã tự động COPY vào bộ nhớ tạm - bấm Ctrl + V để dán ngay!)")
    print("")
    print(f"  👉 Link trên máy tính này:  http://localhost:{port}")
    print("  👉 Trên giao diện Giáo viên, bấm nút '🌐 Link & QR Điểm danh' ở cột trái để chiếu mã QR!")
    print("")
    print("  [LƯU Ý] Thu nhỏ cửa sổ này xuống thanh Taskbar trong lúc điểm danh.")
    print("          Bấm Ctrl + C hoặc đóng cửa sổ khi kết thúc buổi học.")
    print("==================================================================")

    try:
        webbrowser.open(pub_url)
    except Exception:
        pass

    try:
        while True:
            if not server_thread.is_alive():
                print("\n[!] Server đã dừng.")
                break
            if tunnel_proc.poll() is not None:
                print("\n[i] Đường hầm mạng vừa ngắt kết nối, đang tự động nối lại...")
                ng_now = load_ngrok_cfg()
                cfg_now = load_named_tunnel_cfg()
                new_url = None
                if ng_now["authtoken"]:
                    tunnel_proc, new_url = try_start_ngrok(port, ng_now["authtoken"], ng_now["domain"])
                if not new_url and cfg_now["token"] and cfg_now["public_url"]:
                    tunnel_proc, new_url, _ = try_start_named_cloudflare(cfg_now["token"], cfg_now["public_url"])
                if not new_url:
                    tunnel_proc, new_url, _ = try_start_cloudflare(port)
                if not new_url:
                    tunnel_proc, new_url = try_start_localhost_run(port)
                if new_url and tunnel_proc:
                    PUBLIC_URL_FILE.write_text(new_url, encoding="utf-8")
                    copy_to_clipboard(new_url)
                    print(f"  [OK] Link mới đã khôi phục: {new_url} (đã cập nhật vào nút QR trên Web)")
                else:
                    time.sleep(3)
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nĐang tắt hệ thống...")
    finally:
        PUBLIC_URL_FILE.unlink(missing_ok=True)
        if tunnel_proc and tunnel_proc.poll() is None:
            try:
                tunnel_proc.terminate()
            except Exception:
                pass


if __name__ == "__main__":
    main()
