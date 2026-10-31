"""Off-site storage through rclone (https://rclone.org), for servers with little disk space.

After each month, the month's raw-HTML file(s) are *moved* to the remote (freeing local disk)
and the main database is *copied* there as a backup. rclone supports Google Drive, Google Cloud
Storage, OneDrive, Dropbox, S3 and many more; configure a remote once with `rclone config`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Callable


# 找出 rclone 執行檔：先用指定路徑，再找 PATH，最後找家目錄下的 ~/bin/rclone。
def find_rclone(path: str | None = None) -> str:
    candidates = [path] if path else ["rclone", os.path.expanduser("~/bin/rclone")]
    for c in candidates:
        found = shutil.which(c) or (c if os.path.isfile(c) and os.access(c, os.X_OK) else None)
        if found:
            return found
    raise RuntimeError("rclone not found. Install it (see README, 'Off-site storage') "
                       "or pass --rclone /path/to/rclone")


# 執行一個 rclone 指令；失敗時回傳錯誤訊息的最後幾行，成功時回傳 None。
def _run(cmd: list[str]) -> str | None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
        return f"exit {r.returncode}: " + " | ".join(tail)
    return None


# 開始收集前確認遠端可以寫入（建立目標資料夾），以免跑完一個月才發現設定錯誤。
def check_remote(rclone: str, remote: str) -> None:
    err = _run([rclone, "mkdir", remote.rstrip("/")])
    if err:
        raise RuntimeError(f"cannot write to {remote}: {err}")


# 一個月收集完後：把 HTML 檔搬到遠端（刪除本機檔），並把主資料庫備份到遠端。
def upload_after_month(rclone: str, remote: str, html_dir: str | None, db_path: str,
                       log: Callable[[str], None]) -> bool:
    """Move every file in `html_dir` to <remote>/html/ and copy the database to <remote>/.
    Files from an earlier failed upload are retried too. Returns True if everything worked;
    on failure the local files are kept, so nothing is lost."""
    remote = remote.rstrip("/")
    ok = True
    if html_dir and os.path.isdir(html_dir) and os.listdir(html_dir):
        size = sum(os.path.getsize(os.path.join(html_dir, f)) for f in os.listdir(html_dir))
        log(f"uploading raw HTML ({size / 1e6:.0f} MB) to {remote}/html/ ...")
        err = _run([rclone, "move", html_dir, f"{remote}/html"])
        if err:
            log(f"UPLOAD FAILED, raw HTML kept in {html_dir}/: {err}")
            ok = False
    log(f"backing up {db_path} ({os.path.getsize(db_path) / 1e6:.0f} MB) to {remote}/ ...")
    err = _run([rclone, "copyto", db_path, f"{remote}/{os.path.basename(db_path)}"])
    if err:
        log(f"DATABASE BACKUP FAILED: {err}")
        ok = False
    if ok:
        log("upload done")
    return ok
