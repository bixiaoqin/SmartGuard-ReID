# -*- coding: utf-8 -*-
"""
权重自举：weights/ 下缺哪个大文件就从 GitHub Release 下载哪个。
本机开发（下载一次后永久使用）与云端沙箱（部署安装阶段拉取）通用。
用法：python scripts/ensure_weights.py
"""
import sys
import threading
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import WEIGHTS_DIR, YOLO_WEIGHTS, REID_WEIGHTS

BASE = "https://github.com/bixiaoqin/SmartGuard-ReID/releases/download/weights-v1"
FILES = {
    YOLO_WEIGHTS: f"{BASE}/yolov8n.pt",
    REID_WEIGHTS: f"{BASE}/market_bot_R50.pth",
}


def download(path: Path, url: str):
    """分块下载 + 断点续传；系统代理失败自动切换直连，共重试 6 次"""
    tmp = path.with_suffix(path.suffix + ".part")
    openers = [
        ("系统代理", urllib.request.build_opener()),
        ("直连", urllib.request.build_opener(urllib.request.ProxyHandler({}))),
    ]
    for attempt in range(6):
        tag, opener = openers[attempt % 2]
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            if have:
                print(f"[权重] 断点续传 {path.name}：已有 {have / 1e6:.0f} MB（{tag}）")
            else:
                print(f"[权重] 下载 {path.name}（{tag}）")
            req = urllib.request.Request(url)
            if have:
                req.add_header("Range", f"bytes={have}-")
            resp = opener.open(req, timeout=60)
            total = have + int(resp.headers.get("Content-Length") or 0)
            mode = "ab" if have else "wb"
            done, last_report = have, have - (have % (50 * 1e6))
            with open(tmp, mode) as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total and done - last_report >= 50 * 1e6:
                        last_report = done
                        print(f"[权重]   {done / 1e6:.0f} / {total / 1e6:.0f} MB")
            tmp.replace(path)
            print(f"[权重] 完成 {path.name}（{done / 1e6:.0f} MB）")
            return
        except Exception as e:
            print(f"[权重]   失败：{e}")
    if tmp.exists() and tmp.stat().st_size == 0:
        tmp.unlink()
    if not tmp.exists():
        raise RuntimeError(f"权重下载失败（代理/直连共 6 次均不通）：{url}")
    raise RuntimeError(f"权重下载失败，已有断点 {tmp}（下次运行自动续传）")


_lock = threading.Lock()


def ensure_all():
    with _lock:   # 防止启动后台线程与首个请求并发触发重复下载
        WEIGHTS_DIR.mkdir(exist_ok=True)
        for path, url in FILES.items():
            if not path.exists():
                download(path, url)
        print("[权重] 全部就绪")


if __name__ == "__main__":
    ensure_all()
