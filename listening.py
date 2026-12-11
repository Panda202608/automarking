import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import json
import os
import io
import gc
import uuid
import time
import threading
from collections import deque
import cv2
import numpy as np
from PIL import Image, ImageOps
from datetime import datetime
from zoneinfo import ZoneInfo
import plotly.graph_objects as go
from filelock import FileLock

# 2 vCPU環境で複数リクエストが同時にOpenCVを呼んだ際のスレッド競合・CPU渋滞を防ぐ
cv2.setNumThreads(1)

JST = ZoneInfo("Asia/Tokyo")

def get_jst_now_str(fmt='%Y-%m-%d %H:%M:%S'):
    return datetime.now(JST).strftime(fmt)

ZEN_TO_HAN_TRANS = str.maketrans("０１２３４５６７８９ ", "0123456789 ")

def to_halfwidth_str(val):
    if val is None:
        return ""
    return str(val).translate(ZEN_TO_HAN_TRANS).strip()

def normalize_manual_answer(raw_val, max_opt=9):
    """手動入力された解答文字列の全角数字・空白を半角に変換し、(正規化後の値, エラー有無) を返す"""
    s = to_halfwidth_str(raw_val)
    if s == "":
        return "未マーク/無効", False
    if s.isdigit():
        num = int(s)
        if 0 <= num <= max_opt:
            return num, False
    return s, True

def normalize_admin_answer(raw_val, max_opt=9):
    """管理者用の正答直接入力文字列の全角数字・空白を半角に変換し、(整数値またはNone, エラー有無) を返す"""
    s = to_halfwidth_str(raw_val)
    if s.isdigit():
        num = int(s)
        if 0 <= num <= max_opt:
            return num, False
    return None, True

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

try:
    import openpyxl
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# --- データ保存用ファイルパス ---
DATA_DIR = "/app/data" if os.path.exists("/app/data") else "data"
os.makedirs(DATA_DIR, exist_ok=True)

# 同時アクセス時の上書き消失を防ぐため、生徒の採点結果は1人1ファイルで個別保存する
RESULTS_DIR = os.path.join(DATA_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

DATA_FILE = os.path.join(DATA_DIR, "test_results.csv")  # 旧一括CSV（既存データ互換用）
LOCK_FILE = "/tmp/test_results.csv.lock"
ANSWER_KEY_FILE = os.path.join(DATA_DIR, "answer_keys.json")
POINTS_KEY_FILE = os.path.join(DATA_DIR, "points_keys.json")
TEST_CONFIG_FILE = os.path.join(DATA_DIR, "test_configs.json")
RULES_KEY_FILE = os.path.join(DATA_DIR, "special_rules.json")
SECTIONS_KEY_FILE = os.path.join(DATA_DIR, "sections_keys.json")
CONFIG_FILE = os.path.join(DATA_DIR, "config.json")
PASSWORD_FILE = os.path.join(DATA_DIR, "password.json")
GEMINI_KEY_FILE = os.path.join(DATA_DIR, "gemini_key.json")

st.set_page_config(page_title="共通テスト採点・集計システム", layout="wide")

# ---------------------------------------------------------
# 画像解析用バックグラウンド順番待ち預かりシステム（FIFOキュー＋リアルタイム待ち人数表示）
# ---------------------------------------------------------
MAX_CONCURRENT_ANALYSIS = 2
MAX_QUEUE_WAIT_SEC = 180.0
JOB_HEARTBEAT_TIMEOUT_SEC = 18.0
JOB_RETENTION_SEC = 180.0

class AnalysisQueueManager:
    def __init__(self, max_concurrent=MAX_CONCURRENT_ANALYSIS):
        self.max_concurrent = max_concurrent
        self._cond = threading.Condition()
        self._queue = deque()
        self._jobs = {}
        self._active_count = 0
        self._workers = []
        for idx in range(max_concurrent):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"omr-worker-{idx}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)

    def _cleanup_stale_jobs_locked(self, now_ts):
        stale_ids = []
        for jid, job in self._jobs.items():
            st_val = job["status"]
            if st_val in ("done", "error", "expired", "cancelled"):
                finished_at = job.get("finished_at", job["created_at"])
                if now_ts - finished_at > JOB_RETENTION_SEC:
                    stale_ids.append(jid)
            elif st_val == "queued":
                if (now_ts - job["last_seen"] > JOB_HEARTBEAT_TIMEOUT_SEC) or (now_ts - job["created_at"] > MAX_QUEUE_WAIT_SEC):
                    job["status"] = "expired"
                    job["error"] = "待機時間の超過または画面離脱のためスキップされました。"
                    job["args"] = None
                    job["kwargs"] = None
                    job["finished_at"] = now_ts
        for jid in stale_ids:
            self._jobs.pop(jid, None)

    def _worker_loop(self):
        while True:
            job = None
            with self._cond:
                while True:
                    now_ts = time.time()
                    self._cleanup_stale_jobs_locked(now_ts)
                    while self._queue:
                        cand_id = self._queue.popleft()
                        cand = self._jobs.get(cand_id)
                        if cand is None:
                            continue
                        if cand["status"] != "queued":
                            continue
                        if (now_ts - cand["last_seen"] > JOB_HEARTBEAT_TIMEOUT_SEC) or (now_ts - cand["created_at"] > MAX_QUEUE_WAIT_SEC):
                            cand["status"] = "expired"
                            cand["error"] = "待機時間の超過または画面離脱のためスキップされました。"
                            cand["args"] = None
                            cand["kwargs"] = None
                            cand["finished_at"] = now_ts
                            continue
                        job = cand
                        job["status"] = "running"
                        job["started_at"] = now_ts
                        self._active_count += 1
                        break
                    if job is not None:
                        break
                    self._cond.wait(timeout=2.0)

            fn = job["fn"]
            args = job["args"] or ()
            kwargs = job["kwargs"] or {}
            try:
                res = fn(*args, **kwargs)
                with self._cond:
                    if job["status"] == "cancelled":
                        job["args"] = None
                        job["kwargs"] = None
                        job["finished_at"] = time.time()
                    else:
                        job["status"] = "done"
                        job["result"] = res
                        job["args"] = None
                        job["kwargs"] = None
                        job["finished_at"] = time.time()
            except Exception as exc:
                with self._cond:
                    job["status"] = "error"
                    job["error"] = str(exc)
                    job["args"] = None
                    job["kwargs"] = None
                    job["finished_at"] = time.time()
            finally:
                with self._cond:
                    self._active_count = max(0, self._active_count - 1)
                gc.collect()

    def enqueue(self, fn, *args, **kwargs):
        now_ts = time.time()
        job_id = uuid.uuid4().hex
        job = {
            "id": job_id,
            "fn": fn,
            "args": args,
            "kwargs": kwargs,
            "status": "queued",
            "created_at": now_ts,
            "last_seen": now_ts,
            "result": None,
            "error": None,
        }
        with self._cond:
            self._cleanup_stale_jobs_locked(now_ts)
            self._jobs[job_id] = job
            self._queue.append(job_id)
            waiting_ahead = sum(
                1 for qid in self._queue
                if qid != job_id and self._jobs.get(qid, {}).get("status") == "queued"
            )
            ahead_count = self._active_count + waiting_ahead
            self._cond.notify()
        return job_id, ahead_count

    def get_status(self, job_id):
        now_ts = time.time()
        with self._cond:
            job = self._jobs.get(job_id)
            if job is None:
                return {"status": "not_found", "ahead_count": 0, "waiting_ahead": 0, "active_count": self._active_count}
            job["last_seen"] = now_ts
            st_val = job["status"]
            if st_val == "queued":
                waiting_ahead = 0
                for qid in self._queue:
                    if qid == job_id:
                        break
                    q_job = self._jobs.get(qid)
                    if q_job and q_job["status"] == "queued":
                        waiting_ahead += 1
                ahead_count = self._active_count + waiting_ahead
                return {
                    "status": "queued",
                    "ahead_count": ahead_count,
                    "waiting_ahead": waiting_ahead,
                    "active_count": self._active_count,
                }
            elif st_val == "running":
                return {
                    "status": "running",
                    "ahead_count": 0,
                    "waiting_ahead": 0,
                    "active_count": self._active_count,
                }
            else:
                return {
                    "status": st_val,
                    "ahead_count": 0,
                    "waiting_ahead": 0,
                    "active_count": self._active_count,
                    "error": job.get("error", ""),
                }

    def consume_result(self, job_id):
        with self._cond:
            job = self._jobs.pop(job_id, None)
        if job is None:
            raise RuntimeError("解析結果の有効期限が切れました。もう一度撮影してください。")
        if job["status"] == "error":
            raise RuntimeError(job.get("error") or "画像解析中にエラーが発生しました。")
        if job["status"] != "done":
            raise RuntimeError(job.get("error") or "解析が完了しませんでした。もう一度お試しください。")
        return job["result"]

    def cancel(self, job_id):
        if not job_id:
            return
        with self._cond:
            job = self._jobs.get(job_id)
            if job is not None:
                job["status"] = "cancelled"
                job["args"] = None
                job["kwargs"] = None
                job["result"] = None
                job["finished_at"] = time.time()

    def get_stats(self):
        with self._cond:
            waiting = sum(1 for qid in self._queue if self._jobs.get(qid, {}).get("status") == "queued")
            return self._active_count, waiting

@st.cache_resource
def get_analysis_queue_manager():
    return AnalysisQueueManager(max_concurrent=MAX_CONCURRENT_ANALYSIS)

# ---------------------------------------------------------
# 自動切断設定：
#   1) 5分間操作がなければ強制切断 (IDLE_TIMEOUT_SEC)
#   2) 接続開始から10分経過で無条件に強制切断 (MAX_SESSION_SEC)
#   ※ 管理者用（ログイン済み）のみ作業中のデータ消失防止のため除外＋キープアライブ維持
# ---------------------------------------------------------
IDLE_TIMEOUT_SEC = 5 * 60   # 5分（300秒）
MAX_SESSION_SEC = 10 * 60   # 10分（600秒）

def enforce_server_idle_timeout(is_admin_exempt: bool = False):
    prev_exempt = st.session_state.get("prev_is_admin_exempt", False)
    st.session_state["prev_is_admin_exempt"] = is_admin_exempt
    now_ts = time.time()

    if is_admin_exempt:
        st.session_state.pop("idle_timed_out", None)
        st.session_state.pop("timeout_reason", None)
        st.session_state["last_user_action_ts"] = now_ts
        st.session_state["session_start_ts"] = now_ts
        return

    if prev_exempt and not is_admin_exempt:
        st.session_state.pop("idle_timed_out", None)
        st.session_state.pop("timeout_reason", None)
        st.session_state["last_user_action_ts"] = now_ts
        st.session_state["session_start_ts"] = now_ts
        return

    if st.session_state.get("idle_timed_out", False):
        reason = st.session_state.get("timeout_reason", "5分間操作がなかったため、自動切断しました。")
        st.warning(f"⏱️ {reason}")
        st.info("再度利用する場合は、ブラウザの更新（再読み込み）ボタンを押してください。")
        st.stop()

    if "session_start_ts" not in st.session_state:
        st.session_state["session_start_ts"] = now_ts
    elif now_ts - st.session_state["session_start_ts"] >= MAX_SESSION_SEC:
        st.session_state.clear()
        st.session_state["idle_timed_out"] = True
        st.session_state["timeout_reason"] = "接続開始から10分が経過したため、自動切断しました。"
        st.rerun()

    if "last_user_action_ts" not in st.session_state:
        st.session_state["last_user_action_ts"] = now_ts
    else:
        if now_ts - st.session_state["last_user_action_ts"] >= IDLE_TIMEOUT_SEC:
            st.session_state.clear()
            st.session_state["idle_timed_out"] = True
            st.session_state["timeout_reason"] = "5分間操作がなかったため、自動切断しました。"
            st.rerun()
        st.session_state["last_user_action_ts"] = now_ts

def render_client_idle_watchdog(is_admin_exempt: bool = False):
    exempt_js = "true" if is_admin_exempt else "false"
    components.html(
        f"""
        <script>
        (function() {{
            let targetWin = window;
            try {{
                if (window.top && window.top.document) {{
                    targetWin = window.top;
                }} else if (window.parent && window.parent.document) {{
                    targetWin = window.parent;
                }}
            }} catch (e) {{
                targetWin = window;
            }}
            const targetDoc = targetWin.document;
            const isAdminExempt = {exempt_js};
            const IDLE_TIMEOUT_MS = {IDLE_TIMEOUT_SEC} * 1000;
            const MAX_SESSION_MS = {MAX_SESSION_SEC} * 1000;

            function isBlocked() {{
                return Boolean(targetWin._isTimedOut && !targetWin._adminExempt);
            }}

            if (!targetWin._wsHooked && targetWin.WebSocket) {{
                targetWin._wsHooked = true;
                targetWin._activeSockets = targetWin._activeSockets || new Set();
                const OrigWebSocket = targetWin.WebSocket;

                function trackSocket(ws) {{
                    if (!ws) return;
                    targetWin._activeSockets.add(ws);
                    try {{
                        ws.addEventListener('close', function() {{
                            targetWin._activeSockets.delete(ws);
                        }});
                    }} catch (e) {{}}
                }}

                const origWsSend = OrigWebSocket.prototype.send;
                OrigWebSocket.prototype.send = function(data) {{
                    if (isBlocked()) {{
                        try {{ this.close(1000, "Session timed out"); }} catch (e) {{}}
                        return;
                    }}
                    trackSocket(this);
                    return origWsSend.apply(this, arguments);
                }};

                targetWin.WebSocket = function(url, protocols) {{
                    if (isBlocked()) {{
                        throw new Error("Session disconnected due to timeout");
                    }}
                    const ws = protocols !== undefined ? new OrigWebSocket(url, protocols) : new OrigWebSocket(url);
                    trackSocket(ws);
                    return ws;
                }};
                targetWin.WebSocket.prototype = OrigWebSocket.prototype;
                targetWin.WebSocket.CONNECTING = OrigWebSocket.CONNECTING;
                targetWin.WebSocket.OPEN = OrigWebSocket.OPEN;
                targetWin.WebSocket.CLOSING = OrigWebSocket.CLOSING;
                targetWin.WebSocket.CLOSED = OrigWebSocket.CLOSED;
            }}

            if (!targetWin._fetchHooked && targetWin.fetch) {{
                targetWin._fetchHooked = true;
                targetWin._activeFetchControllers = targetWin._activeFetchControllers || new Set();
                const origFetch = targetWin.fetch.bind(targetWin);

                targetWin.fetch = function(input, init) {{
                    if (isBlocked()) {{
                        return Promise.reject(new DOMException("Session disconnected due to timeout", "AbortError"));
                    }}
                    const controller = new AbortController();
                    targetWin._activeFetchControllers.add(controller);

                    const nextInit = Object.assign({{}}, init || {{}});
                    if (nextInit.signal && typeof nextInit.signal.addEventListener === "function") {{
                        if (nextInit.signal.aborted) {{
                            controller.abort();
                        }} else {{
                            nextInit.signal.addEventListener("abort", function() {{
                                controller.abort();
                            }}, {{ once: true }});
                        }}
                    }}
                    nextInit.signal = controller.signal;

                    return origFetch(input, nextInit).finally(function() {{
                        targetWin._activeFetchControllers.delete(controller);
                    }});
                }};
            }}

            if (!targetWin._xhrHooked && targetWin.XMLHttpRequest) {{
                targetWin._xhrHooked = true;
                targetWin._activeXhrs = targetWin._activeXhrs || new Set();
                const OrigXHR = targetWin.XMLHttpRequest;
                const origXhrOpen = OrigXHR.prototype.open;
                const origXhrSend = OrigXHR.prototype.send;

                OrigXHR.prototype.open = function() {{
                    if (isBlocked()) {{
                        throw new Error("Session disconnected due to timeout");
                    }}
                    return origXhrOpen.apply(this, arguments);
                }};

                OrigXHR.prototype.send = function() {{
                    if (isBlocked()) {{
                        try {{ this.abort(); }} catch (e) {{}}
                        throw new Error("Session disconnected due to timeout");
                    }}
                    const xhr = this;
                    targetWin._activeXhrs.add(xhr);
                    try {{
                        xhr.addEventListener("loadend", function() {{
                            targetWin._activeXhrs.delete(xhr);
                        }}, {{ once: true }});
                    }} catch (e) {{}}
                    return origXhrSend.apply(this, arguments);
                }};
            }}

            if (!targetWin._beaconHooked && targetWin.navigator && typeof targetWin.navigator.sendBeacon === "function") {{
                targetWin._beaconHooked = true;
                const origSendBeacon = targetWin.navigator.sendBeacon.bind(targetWin.navigator);
                targetWin.navigator.sendBeacon = function(url, data) {{
                    if (isBlocked()) {{
                        return false;
                    }}
                    return origSendBeacon(url, data);
                }};
            }}

            function disconnectSession(reasonText) {{
                if (targetWin._isTimedOut || targetWin._adminExempt) return;
                targetWin._isTimedOut = true;

                if (targetWin._watchdogInterval) {{
                    targetWin.clearInterval(targetWin._watchdogInterval);
                    targetWin._watchdogInterval = null;
                }}

                if (targetWin._activeFetchControllers) {{
                    targetWin._activeFetchControllers.forEach(function(ctrl) {{
                        try {{ ctrl.abort(); }} catch (e) {{}}
                    }});
                    targetWin._activeFetchControllers.clear();
                }}

                if (targetWin._activeXhrs) {{
                    targetWin._activeXhrs.forEach(function(xhr) {{
                        try {{ xhr.abort(); }} catch (e) {{}}
                    }});
                    targetWin._activeXhrs.clear();
                }}

                if (targetWin._activeSockets) {{
                    targetWin._activeSockets.forEach(function(ws) {{
                        try {{ ws.close(1000, "Timeout"); }} catch (e) {{}}
                    }});
                    targetWin._activeSockets.clear();
                }}

                for (let i = 1; i < 50000; i++) {{
                    try {{ targetWin.clearTimeout(i); }} catch (e) {{}}
                    try {{ targetWin.clearInterval(i); }} catch (e) {{}}
                }}

                try {{ targetWin.stop(); }} catch (e) {{}}

                const baseUrl = (targetWin.location.origin && targetWin.location.origin !== "null")
                    ? (targetWin.location.origin + targetWin.location.pathname)
                    : targetWin.location.href.split("?")[0].split("#")[0];
                const reconnectUrl = baseUrl + "?reconnect=" + Date.now();
                const safeReconnectUrl = reconnectUrl
                    .replace(/&/g, "&amp;")
                    .replace(/"/g, "&quot;")
                    .replace(/</g, "&lt;")
                    .replace(/>/g, "&gt;");

                const offlineHtml = `<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>自動切断しました</title>
</head>
<body style="font-family: sans-serif; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; background: #f8fafc; color: #1e293b; text-align: center;">
  <div style="background: white; padding: 2rem; border-radius: 12px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); max-width: 420px; margin: 1rem;">
    <h2 style="margin-top: 0; color: #0f172a;">⏱️ 自動切断しました</h2>
    <p style="color: #475569; line-height: 1.6;">${{reasonText}}</p>
    <a href="${{safeReconnectUrl}}" style="display: inline-block; background: #2563eb; color: white; text-decoration: none; padding: 0.85rem 1.8rem; font-size: 1rem; border-radius: 8px; font-weight: bold; margin-top: 0.5rem;">
      再接続する
    </a>
  </div>
</body>
</html>`;

                try {{
                    targetDoc.open();
                    targetDoc.write(offlineHtml);
                    targetDoc.close();
                }} catch (e) {{
                    const rootEl = targetDoc.getElementById("root");
                    if (rootEl) {{
                        try {{ rootEl.remove(); }} catch (err) {{}}
                    }}
                    targetDoc.body.style.margin = "0";
                    targetDoc.body.style.background = "#f8fafc";
                    targetDoc.body.innerHTML = offlineHtml;
                }}
            }}

            function checkTimeouts() {{
                if (targetWin._adminExempt) {{
                    targetWin._isTimedOut = false;
                    targetWin._lastActivityTime = Date.now();
                    targetWin._sessionStartTime = Date.now();
                    return false;
                }}
                if (targetWin._isTimedOut) return true;
                const now = Date.now();
                if (now - targetWin._sessionStartTime >= MAX_SESSION_MS) {{
                    disconnectSession("接続開始から10分が経過したため、サーバーとの通信を終了しました。");
                    return true;
                }}
                if (now - targetWin._lastActivityTime >= IDLE_TIMEOUT_MS) {{
                    disconnectSession("5分間操作がなかったため、サーバーとの通信を終了しました。");
                    return true;
                }}
                return false;
            }}

            function recordActivity() {{
                if (targetWin._adminExempt) {{
                    targetWin._lastActivityTime = Date.now();
                    targetWin._sessionStartTime = Date.now();
                    return;
                }}
                if (checkTimeouts()) return;
                targetWin._lastActivityTime = Date.now();
            }}

            if (!targetWin._strictIdleListenersBound) {{
                targetWin._strictIdleListenersBound = true;
                targetWin._isTimedOut = false;
                targetWin._sessionStartTime = Date.now();
                targetWin._lastActivityTime = Date.now();

                ['mousedown', 'touchstart', 'keydown', 'click', 'input', 'change'].forEach(evt => {{
                    targetDoc.addEventListener(evt, recordActivity, {{ passive: true, capture: true }});
                }});

                targetDoc.addEventListener('visibilitychange', checkTimeouts);
                targetWin.addEventListener('focus', checkTimeouts);
                targetWin.addEventListener('pageshow', checkTimeouts);
            }}

            if (isAdminExempt) {{
                targetWin._adminExempt = true;
                targetWin._isTimedOut = false;
                targetWin._lastActivityTime = Date.now();
                targetWin._sessionStartTime = Date.now();
                if (targetWin._watchdogInterval) {{
                    targetWin.clearInterval(targetWin._watchdogInterval);
                    targetWin._watchdogInterval = null;
                }}
                if (!targetWin._adminKeepAliveInterval) {{
                    const pingAdminHealth = function() {{
                        if (!targetWin._adminExempt) return;
                        targetWin._lastActivityTime = Date.now();
                        targetWin._sessionStartTime = Date.now();
                        try {{
                            const healthUrl = new URL('_stcore/health', targetWin.location.href).toString();
                            targetWin.fetch(healthUrl, {{ method: 'GET', cache: 'no-store', credentials: 'same-origin' }}).catch(function() {{}});
                        }} catch (e) {{}}
                    }};
                    pingAdminHealth();
                    targetWin._adminKeepAliveInterval = targetWin.setInterval(pingAdminHealth, 45000);
                }}
                return;
            }}

            if (targetWin._adminKeepAliveInterval) {{
                targetWin.clearInterval(targetWin._adminKeepAliveInterval);
                targetWin._adminKeepAliveInterval = null;
            }}

            if (targetWin._adminExempt) {{
                targetWin._adminExempt = false;
                targetWin._lastActivityTime = Date.now();
                targetWin._sessionStartTime = Date.now();
            }}

            if (!targetWin._watchdogInterval) {{
                targetWin._watchdogInterval = targetWin.setInterval(checkTimeouts, 2000);
            }}

            if (!targetWin._imgResizeHooked) {{
                targetWin._imgResizeHooked = true;
                const MAX_EDGE = 2200;
                const JPEG_QUALITY = 0.85;
                const SKIP_UNDER_BYTES = 450 * 1024;

                function showResizeToast(targetInput, origBytes, newBytes) {{
                    try {{
                        const container = targetInput.closest('[data-testid="stFileUploader"]') || targetInput.parentElement;
                        if (!container) return;
                        let badge = container.querySelector('.client-resize-badge');
                        if (!badge) {{
                            badge = targetDoc.createElement('div');
                            badge.className = 'client-resize-badge';
                            badge.style.cssText = 'font-size:0.82rem;color:#0369a1;background:#f0f9ff;border:1px solid #bae6fd;border-radius:6px;padding:4px 10px;margin-top:6px;';
                            container.appendChild(badge);
                        }}
                        const origMB = (origBytes / (1024 * 1024)).toFixed(2);
                        const newKB = Math.round(newBytes / 1024);
                        badge.textContent = `📉 アップロード高速化のため画像を自動軽量化しました (${{origMB}}MB → ${{newKB}}KB)`;
                    }} catch (e) {{}}
                }}

                function resizeImageFile(file) {{
                    return new Promise((resolve) => {{
                        if (!file || !file.type || !file.type.startsWith('image/')) {{
                            resolve(file);
                            return;
                        }}
                        const url = URL.createObjectURL(file);
                        const img = new Image();
                        img.onload = function() {{
                            try {{
                                let w = img.naturalWidth || img.width;
                                let h = img.naturalHeight || img.height;
                                if (!w || !h) {{
                                    URL.revokeObjectURL(url);
                                    resolve(file);
                                    return;
                                }}
                                if (file.size <= SKIP_UNDER_BYTES && Math.max(w, h) <= MAX_EDGE) {{
                                    URL.revokeObjectURL(url);
                                    resolve(file);
                                    return;
                                }}
                                const scale = Math.min(1.0, MAX_EDGE / Math.max(w, h));
                                const dstW = Math.max(1, Math.round(w * scale));
                                const dstH = Math.max(1, Math.round(h * scale));

                                const canvas = targetDoc.createElement('canvas');
                                canvas.width = dstW;
                                canvas.height = dstH;
                                const ctx = canvas.getContext('2d');
                                ctx.fillStyle = '#ffffff';
                                ctx.fillRect(0, 0, dstW, dstH);
                                ctx.drawImage(img, 0, 0, dstW, dstH);
                                URL.revokeObjectURL(url);

                                canvas.toBlob(function(blob) {{
                                    if (!blob) {{
                                        resolve(file);
                                        return;
                                    }}
                                    if (blob.size >= file.size && Math.max(w, h) <= MAX_EDGE) {{
                                        resolve(file);
                                        return;
                                    }}
                                    const baseName = (file.name || 'sheet.jpg').replace(/\.[^.]+$/, '');
                                    const resizedFile = new File([blob], baseName + '_opt.jpg', {{
                                        type: 'image/jpeg',
                                        lastModified: Date.now()
                                    }});
                                    resizedFile._autoResized = true;
                                    resizedFile._origSize = file.size;
                                    resolve(resizedFile);
                                }}, 'image/jpeg', JPEG_QUALITY);
                            }} catch (err) {{
                                try {{ URL.revokeObjectURL(url); }} catch (e) {{}}
                                resolve(file);
                            }}
                        }};
                        img.onerror = function() {{
                            try {{ URL.revokeObjectURL(url); }} catch (e) {{}}
                            resolve(file);
                        }};
                        img.src = url;
                    }});
                }}

                targetDoc.addEventListener('change', async function(e) {{
                    const input = e.target;
                    if (!input || input.tagName !== 'INPUT' || input.type !== 'file') return;
                    if (!input.files || input.files.length === 0) return;

                    const filesArr = Array.from(input.files);
                    if (filesArr.every(f => f._autoResized)) return;
                    if (!filesArr.some(f => f.type && f.type.startsWith('image/'))) return;

                    e.stopImmediatePropagation();
                    e.preventDefault();

                    try {{
                        const dt = new DataTransfer();
                        let resizedAny = false;
                        let totalOrig = 0;
                        let totalNew = 0;

                        for (const f of filesArr) {{
                            if (f.type && f.type.startsWith('image/') && !f._autoResized) {{
                                const rf = await resizeImageFile(f);
                                rf._autoResized = true;
                                dt.items.add(rf);
                                if (rf !== f) {{
                                    resizedAny = true;
                                    totalOrig += f.size;
                                    totalNew += rf.size;
                                }}
                            }} else {{
                                f._autoResized = true;
                                dt.items.add(f);
                            }}
                        }}

                        input.files = dt.files;
                        if (resizedAny && totalOrig > 0) {{
                            showResizeToast(input, totalOrig, totalNew);
                        }}
                    }} catch (err) {{
                        filesArr.forEach(f => {{ f._autoResized = true; }});
                    }}

                    input.dispatchEvent(new Event('change', {{ bubbles: true }}));
                }}, true);
            }}
        }})();
        </script>
        """,
        height=0,
    )

# ---------------------------------------------------------
# カスタムCSS
# ---------------------------------------------------------
st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
        font-family: 'Helvetica Neue', Arial, 'Hiragino Kaku Gothic ProN', 'Hiragino Sans', Meiryo, sans-serif;
    }
    .hero-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        color: white;
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 15px -3px rgba(30, 58, 138, 0.2);
    }
    .hero-header h1 {
        color: white !important;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0;
    }
    .hero-header p {
        color: #e0f2fe;
        margin-top: 0.4rem;
        font-size: 0.95rem;
    }
    .section-score-card {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
        border-left: 5px solid #0284c7;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .section-score-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #0369a1;
    }
    .section-score-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #0c4a6e;
    }
    div[data-testid="stHorizontalBlock"] {
        gap: 0.25rem !important;
        align-items: center;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] {
        gap: 0.45rem !important;
        flex-wrap: wrap;
    }
    div[data-testid="stRadio"] > div[role="radiogroup"] label {
        margin-right: 0.1rem !important;
        padding-right: 0.1rem !important;
    }
    .q-label-compact {
        font-weight: 700;
        font-size: 0.98rem;
        white-space: nowrap;
        padding-top: 0.1rem;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 設定・データ管理関数
# ---------------------------------------------------------
def load_json_file(filepath, default_data):
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return default_data

def save_json_file(filepath, data):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

def load_password():
    data = load_json_file(PASSWORD_FILE, {"password": "0000"})
    return data.get("password", "0000")

def save_password(new_pass):
    save_json_file(PASSWORD_FILE, {"password": new_pass})

def load_gemini_key():
    data = load_json_file(GEMINI_KEY_FILE, {"api_key": ""})
    return data.get("api_key", "")

def save_gemini_key(api_key):
    save_json_file(GEMINI_KEY_FILE, {"api_key": api_key})

def load_global_config():
    return load_json_file(CONFIG_FILE, {"max_questions": 50, "num_options": 9})

def save_global_config(max_q, num_opts):
    save_json_file(CONFIG_FILE, {"max_questions": int(max_q), "num_options": int(num_opts)})

def load_test_config(test_id):
    data = load_json_file(TEST_CONFIG_FILE, {})
    t_key = str(test_id).zfill(2)
    default_cfg = {"max_questions": 37, "total_score": 100}
    return data.get(t_key, default_cfg)

def save_test_config(test_id, max_q, total_score):
    data = load_json_file(TEST_CONFIG_FILE, {})
    t_key = str(test_id).zfill(2)
    data[t_key] = {"max_questions": int(max_q), "total_score": int(total_score)}
    save_json_file(TEST_CONFIG_FILE, data)

def load_sections_config(test_id):
    data = load_json_file(SECTIONS_KEY_FILE, {})
    t_key = str(test_id).zfill(2)
    return data.get(t_key, [])

def save_sections_config(test_id, sections_list):
    data = load_json_file(SECTIONS_KEY_FILE, {})
    t_key = str(test_id).zfill(2)
    data[t_key] = sections_list
    save_json_file(SECTIONS_KEY_FILE, data)

def clamp_session_int(key, min_val, max_val, default_val):
    safe_default = max(min_val, min(int(default_val), max_val))
    if key in st.session_state:
        try:
            curr = int(st.session_state[key])
            if curr < min_val or curr > max_val:
                st.session_state[key] = safe_default
        except Exception:
            st.session_state[key] = safe_default
    return safe_default

def set_admin_answer_state(tid, q_k, val):
    int_val = int(val)
    max_opt_limit = int(load_global_config().get("num_options", 9))
    if int_val < 1 or int_val > max_opt_limit:
        int_val = 1
    st.session_state[f"ans_{tid}_{q_k}"] = int_val
    st.session_state[f"ans_radio_{tid}_{q_k}"] = int_val
    st.session_state[f"ans_text_{tid}_{q_k}"] = str(int_val)

def sync_sections_to_session(test_id, sections_list, max_q):
    t_key = str(test_id).zfill(2)
    sec_count = max(1, min(len(sections_list), 10))
    st.session_state[f"num_sec_{t_key}"] = sec_count

    for idx in range(10):
        k_name = f"sec_name_{t_key}_{idx}"
        k_start = f"sec_start_{t_key}_{idx}"
        k_end = f"sec_end_{t_key}_{idx}"
        if idx < len(sections_list):
            sec = sections_list[idx]
            st.session_state[k_name] = str(sec.get("name", f"第{idx+1}問"))
            st.session_state[k_start] = max(1, min(int(sec.get("start", 1)), int(max_q)))
            st.session_state[k_end] = max(1, min(int(sec.get("end", min(5, max_q))), int(max_q)))
        else:
            if k_name in st.session_state:
                del st.session_state[k_name]
            if k_start in st.session_state:
                del st.session_state[k_start]
            if k_end in st.session_state:
                del st.session_state[k_end]

def load_answer_key(test_id, max_q):
    data = load_json_file(ANSWER_KEY_FILE, {})
    t_key = str(test_id).zfill(2)
    ans_data = data.get(t_key, {})
    return {f'Q{i}': int(ans_data.get(f'Q{i}', 1)) for i in range(1, max_q + 1)}

def save_answer_key(test_id, ans_dict):
    data = load_json_file(ANSWER_KEY_FILE, {})
    t_key = str(test_id).zfill(2)
    data[t_key] = {k: int(v) if str(v).isdigit() else v for k, v in ans_dict.items()}
    save_json_file(ANSWER_KEY_FILE, data)

def load_points_key(test_id, max_q):
    data = load_json_file(POINTS_KEY_FILE, {})
    t_key = str(test_id).zfill(2)
    pts_data = data.get(t_key, {})
    return {f'Q{i}': int(pts_data.get(f'Q{i}', 2)) for i in range(1, max_q + 1)}

def save_points_key(test_id, pts_dict):
    data = load_json_file(POINTS_KEY_FILE, {})
    t_key = str(test_id).zfill(2)
    data[t_key] = {k: int(v) for k, v in pts_dict.items()}
    save_json_file(POINTS_KEY_FILE, data)

def load_special_rules(test_id):
    data = load_json_file(RULES_KEY_FILE, {})
    t_key = str(test_id).zfill(2)
    return data.get(t_key, [])

def save_special_rules(test_id, rules_list):
    data = load_json_file(RULES_KEY_FILE, {})
    t_key = str(test_id).zfill(2)
    data[t_key] = rules_list
    save_json_file(RULES_KEY_FILE, data)

def get_rule_question_numbers(r):
    r_type = r.get("type", "range")
    if r_type in ("range", "unordered_only"):
        return list(range(int(r.get("start", 1)), int(r.get("end", 1)) + 1))
    elif r_type == "unordered_combo":
        qs = list(range(int(r.get("unordered_start", 1)), int(r.get("unordered_end", 1)) + 1))
        if int(r.get("extra_start", 0)) > 0 and int(r.get("extra_end", 0)) > 0:
            qs.extend(range(int(r.get("extra_start", 1)), int(r.get("extra_end", 1)) + 1))
        return qs
    return []

def get_rule_max_points(r):
    r_type = r.get("type", "range")
    if r_type == "unordered_only" and r.get("partial", False):
        q_cnt = max(0, int(r.get("end", 1)) - int(r.get("start", 1)) + 1)
        return int(r.get("points", 0)) * q_cnt
    return int(r.get("points", 0))

def evaluate_special_rule(r, user_answers, ans_key):
    r_type = r.get("type", "range")
    q_correct_map = {}

    if r_type == "range":
        s, e = int(r["start"]), int(r["end"])
        all_c = True
        for q_num in range(s, e + 1):
            q = f'Q{q_num}'
            is_c = (user_answers.get(q) == ans_key.get(q))
            q_correct_map[q] = is_c
            if not is_c:
                all_c = False
        earned = int(r["points"]) if all_c else 0
        return earned, all_c, q_correct_map

    elif r_type == "unordered_only":
        s, e = int(r["start"]), int(r["end"])
        is_partial = bool(r.get("partial", False))
        pts_unit = int(r.get("points", 0))

        remaining_correct = [str(ans_key.get(f'Q{i}')) for i in range(s, e + 1)]
        matched_count = 0
        for q_num in range(s, e + 1):
            q = f'Q{q_num}'
            u_str = str(user_answers.get(q))
            if u_str in remaining_correct:
                remaining_correct.remove(u_str)
                q_correct_map[q] = True
                matched_count += 1
            else:
                q_correct_map[q] = False

        total_qs = e - s + 1
        all_c = (matched_count == total_qs)
        if is_partial:
            earned = pts_unit * matched_count
        else:
            earned = pts_unit if all_c else 0
        return earned, all_c, q_correct_map

    elif r_type == "unordered_combo":
        u_start, u_end = int(r.get("unordered_start", 1)), int(r.get("unordered_end", 1))
        e_start, e_end = int(r.get("extra_start", 0)), int(r.get("extra_end", 0))

        remaining_u = [str(ans_key.get(f'Q{i}')) for i in range(u_start, u_end + 1)]
        u_matched = 0
        for q_num in range(u_start, u_end + 1):
            q = f'Q{q_num}'
            u_str = str(user_answers.get(q))
            if u_str in remaining_u:
                remaining_u.remove(u_str)
                q_correct_map[q] = True
                u_matched += 1
            else:
                q_correct_map[q] = False
        u_ok = (u_matched == (u_end - u_start + 1))

        e_ok = True
        if e_start > 0 and e_end > 0:
            for i in range(e_start, e_end + 1):
                q = f'Q{i}'
                is_c = (user_answers.get(q) == ans_key.get(q))
                q_correct_map[q] = is_c
                if not is_c:
                    e_ok = False

        all_c = u_ok and e_ok
        earned = int(r["points"]) if all_c else 0
        return earned, all_c, q_correct_map

    return 0, False, q_correct_map

def format_special_rule_label(r):
    r_type = r.get("type", "range")
    if r_type == "range":
        return f"・ **【通常完答】問 {r['start']} 〜 問 {r['end']}** ： 全問正解で **{r['points']} 点**"
    elif r_type == "unordered_only":
        if r.get("partial", False):
            q_cnt = int(r['end']) - int(r['start']) + 1
            return f"・ **【順不同（部分点あり）】問 {r['start']} 〜 問 {r['end']}** ： 順不同で1問正解ごとに **{r['points']} 点**（最大 {int(r['points']) * q_cnt} 点）"
        else:
            return f"・ **【順不同（完答）】問 {r['start']} 〜 問 {r['end']}** ： 順不同で全問正解のとき **{r['points']} 点**"
    elif r_type == "unordered_combo":
        base_txt = f"・ **【順不同＋完答】問 {r['unordered_start']} 〜 問 {r['unordered_end']}**（順不同）"
        e_s = int(r.get("extra_start", 0))
        e_e = int(r.get("extra_end", 0))
        if e_s > 0 and e_e > 0:
            if e_s == e_e:
                base_txt += f" ＋ **問 {e_s}**"
            else:
                base_txt += f" ＋ **問 {e_s} 〜 問 {e_e}**"
        return f"{base_txt} ： 全問正解で **{r['points']} 点**"
    return str(r)

def is_test_id_registered(test_id):
    t_key = str(test_id).strip().zfill(2)
    ans_all = load_json_file(ANSWER_KEY_FILE, {})
    ans_entry = ans_all.get(t_key, {})
    return isinstance(ans_entry, dict) and len(ans_entry) > 0

def get_registered_test_ids():
    ans_all = load_json_file(ANSWER_KEY_FILE, {})
    return sorted([k for k, v in ans_all.items() if isinstance(v, dict) and len(v) > 0])

def check_duplicate_submission(test_id, student_id):
    t_norm = str(test_id).strip().zfill(2)
    s_norm = str(student_id).strip().zfill(4)
    prefix = f"res_{t_norm}_{s_norm}_"
    if os.path.exists(RESULTS_DIR):
        for fname in os.listdir(RESULTS_DIR):
            if fname.startswith(prefix) and fname.endswith(".csv"):
                return True
    if os.path.exists(DATA_FILE):
        df_existing = _read_single_csv_file(DATA_FILE)
        if not df_existing.empty and 'TEST ID' in df_existing.columns and 'STUDENT ID' in df_existing.columns:
            t_col = df_existing['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
            s_col = df_existing['STUDENT ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(4)
            return bool(((t_col == t_norm) & (s_col == s_norm)).any())
    return False

def clear_step2_input_state():
    for k in ("step2_test_id_input", "step2_student_id_input", "_student_form_submitted"):
        st.session_state.pop(k, None)

def _on_student_form_submit():
    st.session_state["_student_form_submitted"] = True

def clear_image_session_cache():
    pending_jid = st.session_state.pop("pending_analysis_job_id", None)
    if pending_jid:
        try:
            get_analysis_queue_manager().cancel(pending_jid)
        except Exception:
            pass
    for k in ["img_exam", "img_q1", "img_q2"]:
        if k in st.session_state:
            st.session_state[k] = None
    st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
    clear_step2_input_state()
    for i in range(1, 51):
        for prefix in ("manual_ans_Q", "manual_radio_Q"):
            mk = f"{prefix}{i}"
            if mk in st.session_state:
                del st.session_state[mk]

# --- 生徒成績データの読み書き・管理関数（1人1ファイル個別保存方式） ---
def _read_single_csv_file(filepath):
    try:
        return pd.read_csv(filepath, encoding='utf-8-sig', dtype={'TEST ID': str, 'STUDENT ID': str})
    except Exception:
        try:
            return pd.read_csv(filepath, encoding='utf-8-sig', on_bad_lines='skip', dtype={'TEST ID': str, 'STUDENT ID': str})
        except Exception:
            return pd.DataFrame()

def _write_individual_result_file(row_dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t_norm = str(row_dict.get('TEST ID', '00')).strip().replace('.0', '').zfill(2)
    s_norm = str(row_dict.get('STUDENT ID', '0000')).strip().replace('.0', '').zfill(4)
    ts_part = get_jst_now_str('%Y%m%d%H%M%S')
    uid_part = uuid.uuid4().hex[:8]
    final_name = f"res_{t_norm}_{s_norm}_{ts_part}_{uid_part}.csv"
    final_path = os.path.join(RESULTS_DIR, final_name)
    tmp_path = os.path.join(RESULTS_DIR, f".tmp_{uid_part}.csv")

    clean_row = {k: v for k, v in row_dict.items() if not str(k).startswith('_')}
    df_one = pd.DataFrame([clean_row])
    df_one.to_csv(tmp_path, index=False, encoding='utf-8-sig')
    os.replace(tmp_path, final_path)
    return final_name

def _remove_matching_student_records(t_norm, s_norm):
    if os.path.exists(RESULTS_DIR):
        for fname in os.listdir(RESULTS_DIR):
            if not fname.endswith(".csv") or fname.startswith("."):
                continue
            fpath = os.path.join(RESULTS_DIR, fname)
            if fname.startswith(f"res_{t_norm}_{s_norm}_"):
                try:
                    os.remove(fpath)
                except OSError:
                    pass
            else:
                df_f = _read_single_csv_file(fpath)
                if not df_f.empty and 'TEST ID' in df_f.columns and 'STUDENT ID' in df_f.columns:
                    ft = df_f['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
                    fs = df_f['STUDENT ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(4)
                    if ((ft == t_norm) & (fs == s_norm)).any():
                        try:
                            os.remove(fpath)
                        except OSError:
                            pass

    if os.path.exists(DATA_FILE):
        lock = FileLock(LOCK_FILE, timeout=10)
        with lock:
            if os.path.exists(DATA_FILE):
                df_leg = _read_single_csv_file(DATA_FILE)
                if not df_leg.empty and 'TEST ID' in df_leg.columns and 'STUDENT ID' in df_leg.columns:
                    lt = df_leg['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
                    ls = df_leg['STUDENT ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(4)
                    mask = (lt == t_norm) & (ls == s_norm)
                    if mask.any():
                        df_rem = df_leg[~mask].reset_index(drop=True)
                        if df_rem.empty:
                            os.remove(DATA_FILE)
                        else:
                            df_rem.to_csv(DATA_FILE, index=False, encoding='utf-8-sig')

def _read_all_results_uncached():
    dfs = []
    if os.path.exists(DATA_FILE):
        df_leg = _read_single_csv_file(DATA_FILE)
        if not df_leg.empty:
            df_leg = df_leg.copy()
            df_leg['_record_uid'] = [f"legacy:{idx}" for idx in df_leg.index]
            dfs.append(df_leg)

    if os.path.exists(RESULTS_DIR):
        for fname in sorted(os.listdir(RESULTS_DIR)):
            if not fname.endswith(".csv") or fname.startswith("."):
                continue
            fpath = os.path.join(RESULTS_DIR, fname)
            df_item = _read_single_csv_file(fpath)
            if not df_item.empty:
                df_item = df_item.copy()
                df_item['_record_uid'] = [f"file:{fname}:{idx}" for idx in df_item.index]
                dfs.append(df_item)

    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)

@st.cache_data(ttl=15, show_spinner=False)
def safe_read_csv_cached():
    return _read_all_results_uncached()

def clear_results_read_cache():
    try:
        safe_read_csv_cached.clear()
    except Exception:
        pass

def safe_read_csv(filepath):
    if filepath != DATA_FILE:
        return _read_single_csv_file(filepath)
    return _read_all_results_uncached()

def get_clean_unique_test_ids(df):
    if df.empty or 'TEST ID' not in df.columns:
        return []
    clean_series = df['TEST ID'].dropna().astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
    clean_series = clean_series[clean_series != 'NAN']
    return sorted(list(clean_series.unique()))

def save_test_result_to_csv(row_data, overwrite=False):
    if overwrite:
        t_norm = str(row_data.get('TEST ID', '')).strip().replace('.0', '').zfill(2)
        s_norm = str(row_data.get('STUDENT ID', '')).strip().replace('.0', '').zfill(4)
        _remove_matching_student_records(t_norm, s_norm)
    _write_individual_result_file(row_data)

def delete_rows_from_csv(record_uids_to_delete):
    legacy_indices = []
    for uid in record_uids_to_delete:
        uid_str = str(uid)
        if uid_str.startswith("file:"):
            parts = uid_str.split(":")
            if len(parts) >= 2:
                fname = parts[1]
                fpath = os.path.join(RESULTS_DIR, fname)
                if os.path.exists(fpath):
                    try:
                        os.remove(fpath)
                    except OSError:
                        pass
        elif uid_str.startswith("legacy:"):
            parts = uid_str.split(":")
            if len(parts) >= 2 and parts[1].isdigit():
                legacy_indices.append(int(parts[1]))

    if legacy_indices and os.path.exists(DATA_FILE):
        lock = FileLock(LOCK_FILE, timeout=10)
        with lock:
            if os.path.exists(DATA_FILE):
                df_existing = _read_single_csv_file(DATA_FILE)
                if not df_existing.empty:
                    df_remaining = df_existing.drop(index=legacy_indices, errors='ignore').reset_index(drop=True)
                    if df_remaining.empty:
                        os.remove(DATA_FILE)
                    else:
                        df_remaining.to_csv(DATA_FILE, index=False, encoding='utf-8-sig')

def delete_all_results_by_test_id(target_test_id):
    t_norm = str(target_test_id).strip().zfill(2)
    deleted_count = 0

    if os.path.exists(RESULTS_DIR):
        for fname in os.listdir(RESULTS_DIR):
            if not fname.endswith(".csv") or fname.startswith("."):
                continue
            fpath = os.path.join(RESULTS_DIR, fname)
            df_f = _read_single_csv_file(fpath)
            if not df_f.empty and 'TEST ID' in df_f.columns:
                ft = df_f['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
                match_cnt = int((ft == t_norm).sum())
                if match_cnt > 0:
                    deleted_count += match_cnt
                    try:
                        os.remove(fpath)
                    except OSError:
                        pass

    lock = FileLock(LOCK_FILE, timeout=10)
    with lock:
        if os.path.exists(DATA_FILE):
            df_existing = _read_single_csv_file(DATA_FILE)
            if not df_existing.empty and 'TEST ID' in df_existing.columns:
                t_col = df_existing['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
                mask = (t_col == t_norm)
                deleted_count += int(mask.sum())
                df_remaining = df_existing[~mask].reset_index(drop=True)
                if df_remaining.empty:
                    os.remove(DATA_FILE)
                else:
                    df_remaining.to_csv(DATA_FILE, index=False, encoding='utf-8-sig')
    return deleted_count

def reset_all_academic_year_data():
    if os.path.exists(RESULTS_DIR):
        for fname in os.listdir(RESULTS_DIR):
            fpath = os.path.join(RESULTS_DIR, fname)
            if os.path.isfile(fpath):
                try:
                    os.remove(fpath)
                except OSError:
                    pass

    lock = FileLock(LOCK_FILE, timeout=10)
    with lock:
        if os.path.exists(DATA_FILE):
            os.remove(DATA_FILE)
    for filepath in [ANSWER_KEY_FILE, POINTS_KEY_FILE, TEST_CONFIG_FILE, RULES_KEY_FILE, SECTIONS_KEY_FILE]:
        if os.path.exists(filepath):
            os.remove(filepath)
    keys_to_clear = [k for k in st.session_state.keys() if k.startswith(("ans_", "pts_", "sec_", "num_sec_", "cfg_", "prev_target_test_id", "force_reload_", "bulk_pts_", "copy_"))]
    for k in keys_to_clear:
        del st.session_state[k]

# --- 生徒成績データのインポート用関数 ---
def import_student_results_file(uploaded_file, replace_existing=False):
    try:
        filename = uploaded_file.name.lower()
        if filename.endswith(".xlsx") or filename.endswith(".xls"):
            if not HAS_OPENPYXL:
                return False, "Excelファイルを読み込むライブラリ（openpyxl）がサーバーに入っていないため、CSV形式でアップロードしてください。"
            df_in = pd.read_excel(uploaded_file, dtype={'TEST ID': str, 'STUDENT ID': str})
        else:
            try:
                df_in = pd.read_csv(uploaded_file, encoding="utf-8-sig", dtype={'TEST ID': str, 'STUDENT ID': str})
            except Exception:
                uploaded_file.seek(0)
                df_in = pd.read_csv(uploaded_file, encoding="cp932", dtype={'TEST ID': str, 'STUDENT ID': str})

        if df_in.empty:
            return False, "アップロードされたファイルにデータが含まれていません。"

        drop_cols = [c for c in ['削除選択', '_orig_idx', '_record_uid'] if c in df_in.columns]
        if drop_cols:
            df_in = df_in.drop(columns=drop_cols)

        required_cols = {'TEST ID', 'STUDENT ID', '合計点'}
        if not required_cols.issubset(set(df_in.columns)):
            return False, f"ファイルの列名が一致しません。必須列: {', '.join(required_cols)}"

        df_in['TEST ID'] = df_in['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
        df_in['STUDENT ID'] = df_in['STUDENT ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(4)
        now_jst_str = get_jst_now_str()
        if '日時' not in df_in.columns:
            df_in.insert(0, '日時', now_jst_str)
        else:
            df_in['日時'] = df_in['日時'].fillna(now_jst_str).astype(str)

        target_tids = df_in['TEST ID'].unique().tolist()

        if replace_existing:
            for tid in target_tids:
                delete_all_results_by_test_id(tid)
            added_count = 0
            for _, r in df_in.iterrows():
                _write_individual_result_file(r.to_dict())
                added_count += 1
            clear_results_read_cache()
            return True, f"✅ TEST ID [{', '.join(target_tids)}] の成績データを {added_count} 件で入れ替え（復元）しました！"
        else:
            df_existing = safe_read_csv(DATA_FILE)
            existing_keys = set()
            if not df_existing.empty:
                et = df_existing['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
                es = df_existing['STUDENT ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(4)
                ed = df_existing.get('日時', '').astype(str)
                existing_keys = set(zip(et, es, ed))

            added_count = 0
            skipped_count = 0
            for _, r in df_in.iterrows():
                key = (r['TEST ID'], r['STUDENT ID'], str(r['日時']))
                if key in existing_keys:
                    skipped_count += 1
                else:
                    _write_individual_result_file(r.to_dict())
                    existing_keys.add(key)
                    added_count += 1

            clear_results_read_cache()
            msg = f"✅ {added_count} 件の生徒成績データを読み込みました！"
            if skipped_count > 0:
                msg += f"（重複していた {skipped_count} 件はスキップしました）"
            return True, msg

    except Exception as e:
        return False, f"成績データの読み込みエラー: {e}"

# ---------------------------------------------------------
# 4頂点の自動正規化ソート＆画像解析（超省メモリ・即時メモリ解放版）
# ---------------------------------------------------------
def encode_debug_jpeg(bgr_img, max_dim=850, quality=75):
    if bgr_img is None:
        return None
    h, w = bgr_img.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    if scale < 1.0:
        resized = cv2.resize(bgr_img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode('.jpg', resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        del resized
    else:
        ok, buf = cv2.imencode('.jpg', bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return bytes(buf) if ok else None

def order_points(pts):
    pts = np.array(pts, dtype="float32")
    x_sorted = pts[np.argsort(pts[:, 0])]
    left_two = x_sorted[:2]
    right_two = x_sorted[2:]

    tl, bl = left_two[np.argsort(left_two[:, 1])]
    tr, br = right_two[np.argsort(right_two[:, 1])]
    return np.array([tl, tr, bl, br], dtype="float32")


def _select_valid_12_grid(candidates, img_w, img_h):
    """候補点群から上下2列×6個の正規マーカー12個を幾何学条件で抽出する（10〜11個検出時の欠損補完対応）"""
    if len(candidates) < 10:
        return None

    pool = sorted(candidates, key=lambda item: item[2], reverse=True)[:40]
    pts = [(c[0], c[1]) for c in pool]

    pts_y = sorted(pts, key=lambda p: p[1])
    top_band = [p for p in pts_y if p[1] < img_h * 0.40]
    bot_band = [p for p in pts_y if p[1] > img_h * 0.60]

    if len(top_band) < 5 or len(bot_band) < 5 or (len(top_band) + len(bot_band)) < 10:
        return None

    top_med_y = float(np.median([p[1] for p in top_band]))
    bot_med_y = float(np.median([p[1] for p in bot_band]))

    top_sel = sorted(sorted(top_band, key=lambda p: abs(p[1] - top_med_y))[:6], key=lambda p: p[0])
    bot_sel = sorted(sorted(bot_band, key=lambda p: abs(p[1] - bot_med_y))[:6], key=lambda p: p[0])

    if len(top_sel) < 6 or len(bot_sel) < 6:
        if len(top_sel) == 6 and len(bot_sel) >= 4:
            rebuilt_bot = []
            for tx, _ in top_sel:
                matches = [bp for bp in bot_sel if abs(bp[0] - tx) < img_w * 0.08]
                if matches:
                    best_bp = min(matches, key=lambda bp: abs(bp[0] - tx))
                    rebuilt_bot.append(best_bp)
                else:
                    rebuilt_bot.append((tx, bot_med_y))
            bot_sel = rebuilt_bot
        elif len(bot_sel) == 6 and len(top_sel) >= 4:
            rebuilt_top = []
            for bx, _ in bot_sel:
                matches = [tp for tp in top_sel if abs(tp[0] - bx) < img_w * 0.08]
                if matches:
                    best_tp = min(matches, key=lambda tp: abs(tp[0] - bx))
                    rebuilt_top.append(best_tp)
                else:
                    rebuilt_top.append((bx, top_med_y))
            top_sel = rebuilt_top
        else:
            return None

    top_6 = top_sel[:6]
    bot_6 = bot_sel[:6]

    if max(p[1] for p in top_6) - min(p[1] for p in top_6) > img_h * 0.11:
        return None
    if max(p[1] for p in bot_6) - min(p[1] for p in bot_6) > img_h * 0.11:
        return None

    for idx in range(6):
        if abs(top_6[idx][0] - bot_6[idx][0]) > img_w * 0.08:
            return None

    w_exam = top_6[1][0] - top_6[0][0]
    w_q1 = top_6[3][0] - top_6[2][0]
    w_q2 = top_6[5][0] - top_6[4][0]
    if not (w_exam > img_w * 0.07 and w_q1 > w_exam * 1.10 and w_q2 > w_exam * 1.10):
        return None

    if (top_6[2][0] - top_6[1][0]) < img_w * 0.008 or (top_6[4][0] - top_6[3][0]) < img_w * 0.008:
        return None

    return top_6 + bot_6


def group_12_markers_robust(markers):
    markers_by_y = sorted(markers, key=lambda m: m[1])
    top_6 = sorted(markers_by_y[:6], key=lambda m: m[0])
    bot_6 = sorted(markers_by_y[6:], key=lambda m: m[0])

    group_exam = [top_6[0], top_6[1], bot_6[0], bot_6[1]]
    group_q1   = [top_6[2], top_6[3], bot_6[2], bot_6[3]]
    group_q2   = [top_6[4], top_6[5], bot_6[4], bot_6[5]]

    return group_exam, group_q1, group_q2


def detect_square_markers(gray_img, min_dist=11.0):
    norm_h, norm_w = gray_img.shape
    blurred = cv2.GaussianBlur(gray_img, (5, 5), 0)

    best_candidates = []
    for method_idx in range(3):
        if method_idx == 0:
            thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        elif method_idx == 1:
            thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 6)
        else:
            thresh = cv2.threshold(blurred, 95, 255, cv2.THRESH_BINARY_INV)[1]

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        del thresh

        candidates = []
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if bh == 0:
                continue
            aspect = float(bw) / bh
            area = cv2.contourArea(c)
            rect_area = float(bw * bh)
            solidity = area / rect_area if rect_area > 0 else 0

            if 0.68 < aspect < 1.45 and (norm_w * 0.0055) < bw < (norm_w * 0.045) and solidity > 0.74:
                cx, cy = x + bw / 2.0, y + bh / 2.0
                if not any(abs(cx - mx) < min_dist and abs(cy - my) < min_dist for mx, my, _ in candidates):
                    score = solidity - abs(1.0 - aspect) * 0.25
                    candidates.append((cx, cy, score))

        if len(candidates) > len(best_candidates):
            best_candidates = candidates

        valid_12 = _select_valid_12_grid(candidates, norm_w, norm_h)
        if valid_12 is not None:
            del blurred
            return valid_12, "マーカー12個検出成功"

    del blurred
    return [(c[0], c[1]) for c in best_candidates[:12]], f"検出数不十分 ({len(best_candidates)}個候補)"


def auto_orient_and_get_markers(image):
    orig_h, orig_w = image.shape[:2]
    max_side = max(orig_w, orig_h)
    scale_small = min(1.0, 1400.0 / float(max_side)) if max_side > 0 else 1.0
    sw = max(1, int(round(orig_w * scale_small)))
    sh = max(1, int(round(orig_h * scale_small)))
    small_img = cv2.resize(image, (sw, sh), interpolation=cv2.INTER_AREA) if scale_small < 1.0 else image.copy()

    last_markers = []
    last_msg = ""

    try:
        for rot in [0, 1, 2, 3]:
            if rot == 0:
                test_small = small_img
            elif rot == 1:
                test_small = cv2.rotate(small_img, cv2.ROTATE_90_CLOCKWISE)
            elif rot == 2:
                test_small = cv2.rotate(small_img, cv2.ROTATE_180)
            else:
                test_small = cv2.rotate(small_img, cv2.ROTATE_90_COUNTERCLOCKWISE)

            th, tw = test_small.shape[:2]
            if tw < th:
                if rot != 0:
                    del test_small
                continue

            gray_small = cv2.cvtColor(test_small, cv2.COLOR_BGR2GRAY)
            if rot != 0:
                del test_small

            markers_small, msg = detect_square_markers(gray_small, min_dist=11.0)
            del gray_small

            if rot == 0:
                oriented = image
            elif rot == 1:
                oriented = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            elif rot == 2:
                oriented = cv2.rotate(image, cv2.ROTATE_180)
            else:
                oriented = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

            oh, ow = oriented.shape[:2]
            sx = float(ow) / float(tw)
            sy = float(oh) / float(th)
            scaled_markers = [(mx * sx, my * sy) for mx, my in markers_small]
            last_markers, last_msg = scaled_markers, msg

            if len(scaled_markers) == 12 and msg == "マーカー12個検出成功":
                return oriented, scaled_markers, f"向き自動検出完了 (回転:{rot*90}度): {msg}"
            elif oriented is not image:
                del oriented
    finally:
        del small_img

    return image, last_markers, f"向き補正不可: {last_msg}"

# ---------------------------------------------------------
# メイン解析処理（別スレッド実行対応・超省メモリ＆影・斜め撮影耐性強化版）
# ---------------------------------------------------------
def analyze_mark_sheet(image_source, max_q=50, num_opts=9):
    logs = []
    recognized_test_id = "00"
    recognized_exam_id = "0000"
    recognized_answers = {f'Q{i}': "未マーク/無効" for i in range(1, max_q + 1)}
    img_exam_bytes, img_q1_bytes, img_q2_bytes = None, None, None

    pil_img = None
    image = None
    oriented_img = None
    gray = None

    try:
        if isinstance(image_source, (bytes, bytearray)):
            pil_img = Image.open(io.BytesIO(image_source))
        else:
            pil_img = Image.open(image_source)

        max_norm_edge = 2400
        try:
            pil_img.draft("RGB", (max_norm_edge, max_norm_edge))
        except Exception:
            pass

        pil_img = ImageOps.exif_transpose(pil_img)
        if max(pil_img.width, pil_img.height) > max_norm_edge:
            pil_img.thumbnail((max_norm_edge, max_norm_edge), Image.Resampling.BILINEAR)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")

        image = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        pil_img.close()
        pil_img = None

        oriented_img, markers, orient_msg = auto_orient_and_get_markers(image)
        if oriented_img is not image:
            del image
            image = None
        logs.append(orient_msg)

        gray = cv2.cvtColor(oriented_img, cv2.COLOR_BGR2GRAY)

        def warp_block(pts_4, target_w, target_h):
            ordered_pts = order_points(pts_4)
            pts_src = np.array(ordered_pts, dtype="float32")
            pts_dst = np.array([[0, 0], [target_w - 1, 0], [0, target_h - 1], [target_w - 1, target_h - 1]], dtype="float32")

            M = cv2.getPerspectiveTransform(pts_src, pts_dst)
            warped_g = cv2.warpPerspective(gray, M, (target_w, target_h))
            warped_c = cv2.warpPerspective(oriented_img, M, (target_w, target_h))

            morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
            bg_closed = cv2.morphologyEx(warped_g, cv2.MORPH_CLOSE, morph_kernel)
            bg = cv2.GaussianBlur(bg_closed, (71, 71), 0)

            norm_g = cv2.divide(warped_g, bg, scale=255)

            otsu_thresh, _ = cv2.threshold(norm_g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            safe_thresh = min(float(otsu_thresh), 195.0)
            _, bin_out = cv2.threshold(norm_g, safe_thresh, 255, cv2.THRESH_BINARY_INV)

            del warped_g, bg_closed, bg, norm_g
            return bin_out, warped_c

        if len(markers) == 12:
            try:
                g_exam, g_q1, g_q2 = group_12_markers_robust(markers)

                bin_exam, color_exam = warp_block(g_exam, 600, 1600)

                digits = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
                parsed_digits = []

                col_w = 600.0 / 6.0
                row_h = (1600.0 - 90.0) / 10.0
                y_offset = 45.0

                for col_idx in range(6):
                    cx = (col_idx + 0.5) * col_w
                    counts = []
                    boxes = []

                    for row_idx in range(10):
                        cy = y_offset + (row_idx + 0.5) * row_h
                        x1, x2 = int(cx - col_w * 0.2), int(cx + col_w * 0.2)
                        y1, y2 = int(cy - row_h * 0.2), int(cy + row_h * 0.2)

                        roi = bin_exam[y1:y2, x1:x2]
                        cnt = cv2.countNonZero(roi)
                        counts.append(cnt)
                        boxes.append((x1, y1, x2, y2))
                        cv2.rectangle(color_exam, (x1, y1), (x2, y2), (255, 165, 0), 1)

                    max_cnt = max(counts)
                    if max_cnt > 140:
                        best_idx = counts.index(max_cnt)
                        best_d = digits[best_idx]
                        best_box = boxes[best_idx]
                        cv2.rectangle(color_exam, (best_box[0], best_box[1]), (best_box[2], best_box[3]), (0, 255, 0), -1)
                    else:
                        best_d = "0"

                    parsed_digits.append(best_d)

                recognized_test_id = "".join(parsed_digits[:2])
                recognized_exam_id = "".join(parsed_digits[2:])
                logs.append(f"IDブロック読み取り完了 -> テストID: {recognized_test_id} / STUDENT ID: {recognized_exam_id}")
                img_exam_bytes = encode_debug_jpeg(color_exam, max_dim=500, quality=60)
                del bin_exam, color_exam

                if is_test_id_registered(recognized_test_id):
                    t_cfg = load_test_config(recognized_test_id)
                    reg_max_q = int(t_cfg.get("max_questions", max_q))
                    effective_max_q = max(1, min(reg_max_q, int(max_q)))
                    logs.append(f"登録済みテストID（{recognized_test_id}）を検出 -> 読み取り上限を {effective_max_q} 問に設定しました。")
                else:
                    effective_max_q = int(max_q)
                    logs.append(f"未登録のテストID（{recognized_test_id}）のため、予備として最大 {effective_max_q} 問まで読み取ります。")

                bin_q1, color_q1 = warp_block(g_q1, 950, 1600)
                if effective_max_q >= 26:
                    bin_q2, color_q2 = warp_block(g_q2, 950, 1600)
                else:
                    bin_q2, color_q2 = None, None

                if oriented_img is not None:
                    del oriented_img
                    oriented_img = None
                if image is not None:
                    del image
                    image = None
                if gray is not None:
                    del gray
                    gray = None

                def parse_q_range(bin_img, color_img, start_q_idx):
                    qw, qh = bin_img.shape[1], bin_img.shape[0]

                    usable_w = qw * 0.88
                    x_start_offset = qw * 0.08
                    col_w = usable_w / float(num_opts)
                    row_h = (qh - 70.0) / 25.0
                    y_offset = 35.0

                    roi_half_w = col_w * 0.13
                    roi_half_h = row_h * 0.16

                    MIN_FILL_RATIO = 0.34
                    DUP_SECOND_MIN_RATIO = 0.38
                    DUP_DIFF_MAX = 0.18
                    DUP_RELATIVE_RATIO = 0.65

                    for i in range(25):
                        q_num = start_q_idx + i
                        if q_num > effective_max_q:
                            break
                        q_key = f'Q{q_num}'

                        cy = y_offset + (i + 0.5) * row_h
                        ratios = []
                        boxes = []

                        for opt in range(1, num_opts + 1):
                            cx = x_start_offset + (opt - 0.5) * col_w
                            x1, x2 = int(cx - roi_half_w), int(cx + roi_half_w)
                            y1, y2 = int(cy - roi_half_h), int(cy + roi_half_h)

                            roi = bin_img[y1:y2, x1:x2]
                            roi_area = max(1, roi.size)
                            cnt = cv2.countNonZero(roi)
                            fill_ratio = float(cnt) / float(roi_area)

                            ratios.append(fill_ratio)
                            boxes.append((x1, y1, x2, y2))
                            cv2.rectangle(color_img, (x1, y1), (x2, y2), (200, 200, 200), 1)

                        max_ratio = max(ratios) if ratios else 0.0

                        if max_ratio < MIN_FILL_RATIO:
                            best_opt = "未マーク/無効"
                        else:
                            best_idx = ratios.index(max_ratio)
                            sorted_ratios = sorted(ratios, reverse=True)
                            second_ratio = sorted_ratios[1] if len(sorted_ratios) > 1 else 0.0

                            is_duplicate = (
                                second_ratio >= DUP_SECOND_MIN_RATIO
                                and (
                                    (max_ratio - second_ratio) < DUP_DIFF_MAX
                                    or second_ratio >= (max_ratio * DUP_RELATIVE_RATIO)
                                )
                            )

                            if is_duplicate:
                                best_opt = "重複マーク"
                                for idx_opt, r_val in enumerate(ratios):
                                    if r_val >= DUP_SECOND_MIN_RATIO and (
                                        (max_ratio - r_val) < DUP_DIFF_MAX
                                        or r_val >= (max_ratio * DUP_RELATIVE_RATIO)
                                    ):
                                        bx1, by1, bx2, by2 = boxes[idx_opt]
                                        cv2.rectangle(color_img, (bx1, by1), (bx2, by2), (0, 0, 255), -1)
                            else:
                                best_opt = best_idx + 1
                                bx1, by1, bx2, by2 = boxes[best_idx]
                                cv2.rectangle(color_img, (bx1, by1), (bx2, by2), (0, 255, 0), -1)

                        recognized_answers[q_key] = best_opt
                    return encode_debug_jpeg(color_img, max_dim=550, quality=60)

                img_q1_bytes = parse_q_range(bin_q1, color_q1, 1)
                del bin_q1, color_q1

                if bin_q2 is not None and color_q2 is not None:
                    img_q2_bytes = parse_q_range(bin_q2, color_q2, 26)
                    del bin_q2, color_q2

            except Exception as e:
                logs.append(f"解析エラー: {e}")
        else:
            logs.append("エラー: 四角マーカーが12個正しく検出されませんでした。")
    except Exception as outer_e:
        logs.append(f"画像読み込みエラー: {outer_e}")
    finally:
        if pil_img is not None:
            try:
                pil_img.close()
            except Exception:
                pass
        del pil_img, image, oriented_img, gray
        gc.collect()

    return recognized_test_id, recognized_exam_id, recognized_answers,            img_exam_bytes, img_q1_bytes, img_q2_bytes, logs

# ---------------------------------------------------------
# 模範解答 AI自動読み取り関数
# ---------------------------------------------------------
def analyze_master_answer_sheet_ai(image_file, api_key, max_q_limit=50, rotate_deg=0):
    if not HAS_GENAI:
        return None, "google-generativeai ライブラリがインストールされていません。"
    if not api_key:
        return None, "Gemini APIキーが設定されていません。"

    try:
        genai.configure(api_key=api_key)
        image_file.seek(0)
        pil_img = Image.open(image_file)
        pil_img = ImageOps.exif_transpose(pil_img)

        if rotate_deg == 90:
            pil_img = pil_img.rotate(-90, expand=True)
        elif rotate_deg == 270:
            pil_img = pil_img.rotate(90, expand=True)
        elif rotate_deg == 180:
            pil_img = pil_img.rotate(180, expand=True)

        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        pil_img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)

        model = genai.GenerativeModel(
            'gemini-3.8-flash',
            generation_config={
                "temperature": 0.0,
                "max_output_tokens": 4096,
                "response_mime_type": "application/json"
            }
        )

        prompt = f"""
        添付されたテストの模範解答・解答一覧表の画像を精密に解析し、Q1からQ{max_q_limit}までのすべての設問の「正答（正解の選択肢番号）」を省略せずにJSON形式で出力してください。
        配点や大問の情報は不要です。途中で「...」などで省略せず、全問分を1つずつ出力してください。

        【画像の種類ごとの正答判別ルール（どちらの形式にも対応してください）】
        1. **マーク黒塗り型（解答欄に 1 2 3 4 5 6 7 8 9 や 0 が並んでいる表）**:
           - **黒く塗りつぶされて数字が白抜きになっている（黒丸・黒地の）マス**の数字が正答です。
           - 白地に黒文字の丸数字は非選択ですので無視してください。
        2. **正解番号記載型（「解答番号」列と「正解」列が並んでいる表）**:
           - 画像が横向き（90度回転など）で撮影されている場合は、文字の向きを正しく頭の中で回転させてから読み取ってください。
           - 「正答率順設問番号」などの右側のランキング表ではなく、左側の「解答番号（1〜{max_q_limit}）」と「正解」の対応表を読み取ってください。
           - 「正解」欄に書かれている丸数字（例: ①→1, ②→2, ③→3, ④→4, ⑤→5, ⑥→6, ⓪→0）を半角整数に変換してください。
           - 「22-23 ③-⑤」のように1行に複数問がまとまっている場合は、Q22: 3, Q23: 5 のように個別の設問に分けて出力してください。
        3. 選択肢が「0」の場合（⓪や黒塗り0）は整数 `0` として出力してください。
        4. 解答番号は Q1 〜 Q{max_q_limit} の範囲で読み取ってください。

        出力するJSONスキーマ:
        {{
          "answers": {{"Q1": 1, "Q2": 3, "Q3": 4}}
        }}
        """

        response = model.generate_content([prompt, pil_img])
        text_resp = (response.text or "").strip()
        if not text_resp:
            return None, "AIからの応答が空でした。もう一度ボタンを押して再試行してください。"

        if "```json" in text_resp:
            text_resp = text_resp.split("```json")[1].split("```")[0].strip()
        elif "```" in text_resp:
            text_resp = text_resp.split("```")[1].split("```")[0].strip()

        start_idx = text_resp.find("{")
        end_idx = text_resp.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            text_resp = text_resp[start_idx:end_idx + 1]

        extracted_data = json.loads(text_resp)
        raw_answers = extracted_data.get("answers", {})
        if not isinstance(raw_answers, dict) or len(raw_answers) == 0:
            return None, "画像から正答データを読み取れませんでした。画像が鮮明か確認してください。"

        clean_answers = {}
        for k, v in raw_answers.items():
            q_str = str(k).strip().upper()
            if not q_str.startswith("Q"):
                if q_str.isdigit():
                    q_str = f"Q{int(q_str)}"
                else:
                    continue
            try:
                ans_int = int(str(v).strip())
                clean_answers[q_str] = ans_int
            except ValueError:
                pass

        if not clean_answers:
            return None, "有効な正答番号が抽出できませんでした。"

        return {"answers": clean_answers}, f"✨ AIによる正答の自動抽出が完了しました（{len(clean_answers)}問分）！下の正答欄を確認し、最後に「一括保存」を押してください。"

    except Exception as e:
        err_str = str(e)
        if "429" in err_str or "Quota exceeded" in err_str:
            return None, "⏳ APIのリクエスト上限に達しました。少し待ってからもう一度お試しください。"
        return None, f"Gemini APIによる解析エラー: {e}"

# --- 設定ロード ---
global_config = load_global_config()
MAX_Q = global_config.get("max_questions", 50)
NUM_OPTS = global_config.get("num_options", 9)
shared_password = load_password()
saved_gemini_key = load_gemini_key()

if "step" not in st.session_state: st.session_state.step = 1
if "is_authenticated" not in st.session_state: st.session_state.is_authenticated = False
if "manual_entry_mode" not in st.session_state: st.session_state.manual_entry_mode = False
if "uploader_nonce" not in st.session_state: st.session_state.uploader_nonce = 0

mode = st.sidebar.radio("モード選択", ["生徒用", "教員用", "管理者用"])

is_admin_exempt = (mode == "管理者用") and st.session_state.get("is_authenticated", False)
enforce_server_idle_timeout(is_admin_exempt=is_admin_exempt)
render_client_idle_watchdog(is_admin_exempt=is_admin_exempt)

if mode in ["教員用", "管理者用"]:
    if not st.session_state.is_authenticated:
        st.subheader(f"🔒 {mode}認証")
        input_pass = st.text_input("パスワードを入力してください", type="password", key="auth_shared_pass")
        if input_pass == shared_password:
            st.session_state.is_authenticated = True
            st.rerun()
        elif input_pass:
            st.error("パスワードが正しくありません。")
            st.stop()
        else:
            st.info(f"{mode}機能を利用するにはパスワードの入力が必要です。")
            st.stop()

# =========================================================
# 1. 生徒用モード
# =========================================================
if mode == "生徒用":
    st.markdown("""
    <div class="hero-header">
        <h1>✨ 共通テスト演習 自動採点・統計ポータル</h1>
        <p>マークシートの撮影・自動採点や、テストごとの平均点・正答率を確認できます。</p>
    </div>
    """, unsafe_allow_html=True)

    tab_student_1, tab_student_2 = st.tabs(["📷 マークシートの撮影・採点", "📊 テスト統計・正答率の確認"])

    with tab_student_1:
        if st.session_state.step == 1:
            st.subheader("STEP 1: マークシートの撮影・選択")
            q_mgr = get_analysis_queue_manager()
            pending_job_id = st.session_state.get("pending_analysis_job_id")

            if pending_job_id:
                # 順番待ち中はサーバー側・クライアント側のアイドルタイムアウトで切断されないよう活動時刻を維持
                st.session_state["last_user_action_ts"] = time.time()
                components.html(
                    "<script>try { (window.top || window.parent || window)._lastActivityTime = Date.now(); } catch(e) {}</script>",
                    height=0,
                )
                status_info = q_mgr.get_status(pending_job_id)
                job_state = status_info.get("status", "not_found")

                if job_state == "queued":
                    ahead_cnt = status_info.get("ahead_count", 0)
                    st.markdown(
                        f"""
                        <div style="background:#eff6ff;border:2px solid #3b82f6;border-radius:12px;padding:18px 20px;margin:12px 0;">
                            <div style="font-size:1.15rem;font-weight:700;color:#1e3a8a;margin-bottom:6px;">
                                ⏳ ただいま順番に処理しています。もう少しお待ちください。
                            </div>
                            <div style="font-size:1.05rem;font-weight:600;color:#1d4ed8;margin-bottom:8px;">
                                あなたの前にあと <span style="font-size:1.35rem;background:#dbeafe;padding:2px 10px;border-radius:8px;">{ahead_cnt}</span> 人待っています
                            </div>
                            <div style="font-size:0.88rem;color:#334155;">
                                送信された画像データはサーバーで安全にお預かりしています。画面を閉じずにそのままお待ちください（完了すると自動で次の画面に切り替わります）。
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if st.button("✖ 順番待ちをキャンセルして戻る", type="secondary"):
                        q_mgr.cancel(pending_job_id)
                        st.session_state.pop("pending_analysis_job_id", None)
                        st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
                        st.rerun()
                    time.sleep(0.8)
                    st.rerun()

                elif job_state == "running":
                    st.markdown(
                        """
                        <div style="background:#ecfdf5;border:2px solid #10b981;border-radius:12px;padding:18px 20px;margin:12px 0;">
                            <div style="font-size:1.15rem;font-weight:700;color:#065f46;margin-bottom:6px;">
                                🔍 あなたのマークシートを現在読み取り中です！
                            </div>
                            <div style="font-size:0.95rem;color:#047857;">
                                あと1〜2秒で結果確認画面へ自動的に切り替わります。そのままお待ちください...
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    time.sleep(0.5)
                    st.rerun()

                elif job_state == "done":
                    try:
                        test_id, exam_id, answers, img_exam, img_q1, img_q2, logs = q_mgr.consume_result(pending_job_id)
                        st.session_state.pop("pending_analysis_job_id", None)
                        clear_step2_input_state()
                        st.session_state.manual_entry_mode = False
                        st.session_state.recognized_test_id = test_id
                        st.session_state.recognized_exam_id = exam_id
                        st.session_state.recognized_answers = answers
                        st.session_state.img_exam = img_exam
                        st.session_state.img_q1 = img_q1
                        st.session_state.img_q2 = img_q2
                        st.session_state.logs = logs
                        st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
                        st.session_state.step = 2
                        st.rerun()
                    except Exception as consume_err:
                        st.session_state.pop("pending_analysis_job_id", None)
                        st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
                        st.error(f"⚠️ 読み取り結果の取得中にエラーが発生しました（{consume_err}）。もう一度お試しください。")

                else:
                    err_detail = status_info.get("error") or "待機時間が経過したか、通信が中断されました。"
                    st.session_state.pop("pending_analysis_job_id", None)
                    st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
                    st.error(f"⚠️ {err_detail} もう一度画像を選択するか、下の「手動で自分の解答を入力する」をご利用ください。")

            if not st.session_state.get("pending_analysis_job_id"):
                st.info("📱 下の枠から**撮影したマークシート画像を選択**（またはカメラ撮影）すると、自動軽量化後に順番に解析画面へ進みます。")

                uploaded_file = st.file_uploader(
                    "撮影するか、マークシート画像を選択してください",
                    type=["jpg", "jpeg", "png"],
                    key=f"sheet_uploader_{st.session_state.uploader_nonce}"
                )

                if uploaded_file is not None:
                    file_bytes = None
                    try:
                        file_bytes = uploaded_file.getvalue()
                        job_id, _ = q_mgr.enqueue(analyze_mark_sheet, file_bytes, MAX_Q, NUM_OPTS)
                        st.session_state["pending_analysis_job_id"] = job_id
                        st.session_state["last_user_action_ts"] = time.time()
                        st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
                        del file_bytes
                        file_bytes = None
                        gc.collect()
                        st.rerun()
                    except Exception as q_err:
                        if file_bytes is not None:
                            del file_bytes
                        st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
                        st.error(f"⚠️ 受付処理中にエラーが発生しました（{q_err}）。もう一度撮影するか、下の「手動で自分の解答を入力する」をご利用ください。")

            st.markdown("---")
            st.caption("📷 画像がうまく認識されない場合や、カメラを使えない場合はこちらから直接入力できます。")
            if st.button("✍️ 手動で自分の解答を入力する ▶", use_container_width=True):
                clear_image_session_cache()
                st.session_state.manual_entry_mode = True
                st.session_state.recognized_test_id = ""
                st.session_state.recognized_exam_id = ""
                st.session_state.recognized_answers = {f'Q{i}': "未マーク/無効" for i in range(1, MAX_Q + 1)}
                st.session_state.logs = []
                st.session_state.step = 2
                st.rerun()

        elif st.session_state.step == 2:
            raw_tid_state = st.session_state.get("recognized_test_id", "")
            raw_sid_state = st.session_state.get("recognized_exam_id", "")
            raw_test_id = raw_tid_state.zfill(2) if raw_tid_state else ""
            raw_student_id = raw_sid_state.zfill(4) if raw_sid_state else ""

            # フォーム送信を検知した場合、STEP 2 の画面描画をスキップして採点・保存を先行実行
            if st.session_state.pop("_student_form_submitted", False):
                sub_tid_raw = st.session_state.get("step2_test_id_input", raw_test_id)
                sub_sid_raw = st.session_state.get("step2_student_id_input", raw_student_id)
                sub_clean_tid = to_halfwidth_str(sub_tid_raw)
                sub_norm_tid = sub_clean_tid.zfill(2) if sub_clean_tid.isdigit() else sub_clean_tid
                sub_clean_sid = to_halfwidth_str(sub_sid_raw)
                sub_norm_sid = sub_clean_sid.zfill(4) if sub_clean_sid.isdigit() else sub_clean_sid

                sub_tid_ok = (
                    sub_clean_tid.isdigit()
                    and len(sub_clean_tid) <= 2
                    and is_test_id_registered(sub_norm_tid)
                )
                sub_sid_ok = (
                    sub_clean_sid.isdigit()
                    and len(sub_clean_sid) == 4
                    and (3101 <= int(sub_clean_sid) <= 3645)
                )
                sub_valid_ids = sub_tid_ok and sub_sid_ok
                sub_is_dup = check_duplicate_submission(sub_norm_tid, sub_norm_sid) if sub_valid_ids else False
                sub_confirm_ow = bool(st.session_state.get(f"overwrite_chk_{sub_norm_tid}_{sub_norm_sid}", False))

                if sub_valid_ids and (not sub_is_dup or sub_confirm_ow):
                    t_cfg_calc = load_test_config(sub_norm_tid)
                    t_max_q_calc = t_cfg_calc.get("max_questions", MAX_Q)

                    final_answers = {}
                    for q_num in range(1, t_max_q_calc + 1):
                        q_key = f'Q{q_num}'
                        picked = st.session_state.get(f"manual_radio_{q_key}")
                        if picked is None:
                            val = st.session_state.recognized_answers.get(q_key, "未マーク/無効")
                        elif picked == "未":
                            val = "未マーク/無効"
                        elif picked == "重複":
                            val = "重複マーク"
                        else:
                            val = int(picked)
                        st.session_state.recognized_answers[q_key] = val
                        final_answers[q_key] = val

                    st.session_state.final_test_id = sub_norm_tid
                    st.session_state.final_student_id = sub_norm_sid
                    st.session_state.final_answers = final_answers

                    t_id = st.session_state.final_test_id
                    s_id = st.session_state.final_student_id

                    ans_key_calc = load_answer_key(t_id, t_max_q_calc)
                    pts_key_calc = load_points_key(t_id, t_max_q_calc)
                    spec_rules_calc = load_special_rules(t_id)
                    sections_config = load_sections_config(t_id)

                    spec_q_map = {}
                    for r in spec_rules_calc:
                        for q_num in get_rule_question_numbers(r):
                            spec_q_map[f'Q{q_num}'] = r

                    rule_res = []
                    spec_q_correctness = {}
                    for r in spec_rules_calc:
                        earned_pts, all_c, q_corr_map = evaluate_special_rule(r, final_answers, ans_key_calc)
                        rule_res.append({"rule": r, "is_achieved": all_c, "earned": earned_pts})
                        spec_q_correctness.update(q_corr_map)

                    t_score = 0
                    res_list = []
                    question_scores = {}
                    row_d = {
                        '日時': get_jst_now_str(),
                        'TEST ID': t_id,
                        'STUDENT ID': s_id
                    }

                    for i in range(1, t_max_q_calc + 1):
                        q = f'Q{i}'
                        u_a = final_answers.get(q)
                        c_a = ans_key_calc.get(q)
                        pts = pts_key_calc.get(q, 2)

                        if q in spec_q_map:
                            is_c = spec_q_correctness.get(q, (u_a == c_a))
                            sc = 0
                        else:
                            is_c = (u_a == c_a)
                            sc = pts if is_c else 0

                        status = "〇" if is_c else "✕"

                        t_score += sc
                        question_scores[q] = sc
                        res_list.append({'問題': q, 'あなたのマーク': u_a, '正解': c_a, '判定': status, '獲得点数': int(sc)})
                        row_d[q] = u_a
                        row_d[f'{q}_正誤'] = 1 if is_c else 0

                    for rr in rule_res:
                        t_score += rr["earned"]

                    row_d['合計点'] = int(t_score)

                    section_summary = []
                    if sections_config:
                        for sec in sections_config:
                            s_name = sec.get("name", "大問")
                            s_start = sec.get("start", 1)
                            s_end = sec.get("end", 1)

                            sec_score = 0
                            sec_max_pts = 0

                            for q_num in range(s_start, s_end + 1):
                                q_k = f'Q{q_num}'
                                sec_score += question_scores.get(q_k, 0)
                                if q_k not in spec_q_map:
                                    sec_max_pts += pts_key_calc.get(q_k, 2)

                            for rr in rule_res:
                                r = rr["rule"]
                                r_qs = get_rule_question_numbers(r)
                                if r_qs:
                                    r_s, r_e = min(r_qs), max(r_qs)
                                    if r_s >= s_start and r_e <= s_end:
                                        sec_max_pts += get_rule_max_points(r)
                                        sec_score += rr["earned"]

                            sec_rate = round((sec_score / sec_max_pts * 100), 1) if sec_max_pts > 0 else 0.0

                            section_summary.append({
                                "name": s_name,
                                "range": f"問{s_start}〜問{s_end}",
                                "score": sec_score,
                                "max_score": sec_max_pts,
                                "rate": sec_rate
                            })

                    save_test_result_to_csv(row_d, overwrite=sub_is_dup)
                    clear_image_session_cache()
                    st.session_state.manual_entry_mode = False

                    st.session_state.result_total_score = int(t_score)
                    st.session_state.results_list = res_list
                    st.session_state.section_summary = section_summary
                    st.session_state.show_balloons = True
                    st.session_state.step = 3

            # 採点未完了（通常表示またはバリデーション未通過）の場合のみ STEP 2 を描画
            if st.session_state.step == 2:
                is_manual = st.session_state.get("manual_entry_mode", False)
                st.subheader("STEP 2: 解答の入力・確認・修正" if is_manual else "STEP 2: 読み取り結果の確認・修正")
                
                back_btn_label = "⬅️ 最初の画面に戻る" if is_manual else "🔄 再撮影（撮り直す）"
                col_top_btn1, col_top_btn2 = st.columns([1, 2])
                with col_top_btn1:
                    if st.button(back_btn_label, type="secondary", use_container_width=True):
                        clear_image_session_cache()
                        st.session_state.manual_entry_mode = False
                        st.session_state.step = 1
                        st.rerun()

                if is_manual:
                    st.info(f"✍️ 下の「TEST ID」と「STUDENT ID」を直接入力し、各問の番号（`1`〜`{NUM_OPTS}`）をタップして選択してください（未解答は「未」のままにします）。")
                else:
                    st.info(f"📱 「TEST ID」「STUDENT ID」に誤りがあれば直接入力で修正し、解答は間違いのある問題だけ正しい番号（`1`〜`{NUM_OPTS}`）をタップして直してください。")
                    with st.expander("🔍 デバッグ画像（タップして検出範囲と読み取り位置を確認）", expanded=False):
                        for l in st.session_state.get("logs", []): st.info(l)
                        c1, c2, c3 = st.columns([1, 1.5, 1.5])
                        with c1:
                            st.caption("【TEST ID & STUDENT ID】")
                            if st.session_state.img_exam is not None: st.image(st.session_state.img_exam, use_container_width=True)
                        with c2:
                            st.caption("【問 1 〜 25】")
                            if st.session_state.img_q1 is not None: st.image(st.session_state.img_q1, use_container_width=True)
                        with c3:
                            st.caption("【問 26 〜 50】")
                            if st.session_state.img_q2 is not None: st.image(st.session_state.img_q2, use_container_width=True)

                c_id1, c_id2 = st.columns(2)
                with c_id1:
                    test_id_val = st.text_input("TEST ID (2桁 例: 01)", value=raw_test_id, key="step2_test_id_input")
                with c_id2:
                    student_id_val = st.text_input("STUDENT ID (年・組・番・号: 3101〜3645)", value=raw_student_id, key="step2_student_id_input")

                clean_tid = to_halfwidth_str(test_id_val)
                norm_tid = clean_tid.zfill(2) if clean_tid.isdigit() else clean_tid
                clean_sid = to_halfwidth_str(student_id_val)
                norm_sid = clean_sid.zfill(4) if clean_sid.isdigit() else clean_sid

                validation_errors = []

                registered_tids = get_registered_test_ids()
                if not clean_tid.isdigit() or len(clean_tid) > 2:
                    validation_errors.append(
                        f"❌ **TEST ID エラー**: 「{test_id_val}」は正しくありません。2桁の半角数字（例: 01）を入力してください。"
                    )
                elif not is_test_id_registered(norm_tid):
                    hint_str = f"（現在登録済みの TEST ID: {', '.join(registered_tids)}）" if registered_tids else "（現在登録済みの TEST ID はありません）"
                    validation_errors.append(
                        f"❌ **未登録の TEST ID**: TEST ID「**{norm_tid}**」には解答が登録されていません。上の「TEST ID (2桁)」欄に正しい番号を入力してください。{hint_str}"
                    )

                if not clean_sid.isdigit() or len(clean_sid) != 4:
                    validation_errors.append(
                        f"❌ **STUDENT ID エラー**: 「{student_id_val}」は4桁の半角数字ではありません。**3101〜3645** の範囲で入力してください。"
                    )
                else:
                    sid_num = int(clean_sid)
                    if sid_num < 3101 or sid_num > 3645:
                        validation_errors.append(
                            f"❌ **STUDENT ID 範囲外エラー**: 「**{clean_sid}**」は有効範囲（**3101〜3645**）を逸脱しています。上の「STUDENT ID」欄に正しい出席番号を入力してください。"
                        )

                for err_msg in validation_errors:
                    st.error(err_msg)

                has_valid_ids = (len(validation_errors) == 0)
                is_duplicate = check_duplicate_submission(norm_tid, norm_sid) if has_valid_ids else False
                confirm_overwrite = True

                if is_duplicate:
                    st.warning(f"⚠️ **TEST ID: {norm_tid} / STUDENT ID: {norm_sid}** は既に採点結果が保存されています。上書きしますか？")
                    confirm_overwrite = st.checkbox(
                        "はい、既に保存されている採点結果を上書きします",
                        value=False,
                        key=f"overwrite_chk_{norm_tid}_{norm_sid}"
                    )

                t_cfg = load_test_config(norm_tid)
                current_test_max_q = t_cfg.get("max_questions", MAX_Q)

                st.markdown("---")
                has_dup = any(
                    st.session_state.recognized_answers.get(f'Q{i}') == "重複マーク"
                    for i in range(1, current_test_max_q + 1)
                )
                has_zero = any(
                    st.session_state.recognized_answers.get(f'Q{i}') == 0
                    for i in range(1, current_test_max_q + 1)
                )
                radio_options = ([0] if has_zero else []) + list(range(1, NUM_OPTS + 1)) + ["未"] + (["重複"] if has_dup else [])

                if has_dup:
                    st.warning("⚠️ 「重複マーク」と読み取られた問題があります（選択肢が「重複」になっています）。正しい番号をタップして直してください。")

                can_submit_pre = has_valid_ids and (not is_duplicate or confirm_overwrite)
                if not has_valid_ids:
                    st.info("👆 上部のエラー（TEST ID または STUDENT ID）を正しく修正すると確定ボタンが押せるようになります。")
                elif is_duplicate and not confirm_overwrite:
                    st.info("👆 上書き保存する場合は、上の「はい、既に保存されている採点結果を上書きします」にチェックを入れてください。")

                form_key_student = f"student_ans_form_{norm_tid}_{current_test_max_q}_{is_manual}"
                with st.form(key=form_key_student):
                    def render_student_radio_row(q_num):
                        q_key = f'Q{q_num}'
                        curr = st.session_state.recognized_answers.get(q_key, "未マーク/無効")
                        if curr == "重複マーク" and "重複" in radio_options:
                            default_idx = radio_options.index("重複")
                        elif curr in radio_options:
                            default_idx = radio_options.index(curr)
                        else:
                            default_idx = radio_options.index("未")

                        q_c1, q_c2 = st.columns([0.42, 5.58], gap="small")
                        q_c1.markdown(f'<div class="q-label-compact">問{q_num}</div>', unsafe_allow_html=True)
                        q_c2.radio(
                            f"問{q_num}",
                            options=radio_options,
                            index=default_idx,
                            horizontal=True,
                            key=f"manual_radio_{q_key}",
                            label_visibility="collapsed"
                        )

                    st.markdown("##### 📝 解答欄 (問1 〜 問25)")
                    for i in range(1, min(26, current_test_max_q + 1)):
                        render_student_radio_row(i)

                    if current_test_max_q >= 26:
                        st.markdown("---")
                        st.markdown(f"##### 📝 解答欄 (問26 〜 問{current_test_max_q})")
                        for i in range(26, current_test_max_q + 1):
                            render_student_radio_row(i)

                    st.markdown("---")
                    st.form_submit_button(
                        "この内容で確定して採点する ▶",
                        type="primary",
                        use_container_width=True,
                        disabled=not can_submit_pre,
                        on_click=_on_student_form_submit
                    )

                if st.button(back_btn_label, key="btn_re_take", use_container_width=True):
                    clear_image_session_cache()
                    st.session_state.manual_entry_mode = False
                    st.session_state.step = 1
                    st.rerun()

        # STEP 2 完了直後に st.rerun() を挟まずそのまま STEP 3 を描画できるよう if で判定
        if st.session_state.step == 3:
            st.subheader("STEP 3: 採点結果")
            test_id = st.session_state.final_test_id
            student_id = st.session_state.final_student_id
            total_score = st.session_state.get("result_total_score", 0)
            results_list = st.session_state.get("results_list", [])
            section_summary = st.session_state.get("section_summary", [])
            
            t_cfg = load_test_config(test_id)
            target_total = t_cfg.get("total_score", 100)
            t_max_q = t_cfg.get("max_questions", MAX_Q)

            if st.session_state.pop("show_balloons", False):
                st.balloons()
            st.metric(label=f"【TEST ID: {test_id} / STUDENT ID: {student_id}】 さんの総合点", value=f"{total_score} 点 / {target_total} 点")

            if section_summary:
                st.markdown("##### 📚 大問別 得点内訳（小計）")
                cols = st.columns(min(len(section_summary), 4))
                for idx, sec in enumerate(section_summary):
                    col_idx = idx % min(len(section_summary), 4)
                    with cols[col_idx]:
                        st.markdown(f"""
                        <div class="section-score-card">
                            <div class="section-score-title">{sec['name']} ({sec['range']})</div>
                            <div class="section-score-val">{sec['score']} / {sec['max_score']} 点 ({sec['rate']}%)</div>
                        </div>
                        """, unsafe_allow_html=True)
                
                st.markdown("---")
                col_chart1, col_chart2 = st.columns([1.2, 1])
                
                with col_chart1:
                    st.markdown("##### 📈 大問別 得点率バランス（レーダーチャート）")
                    categories = [sec['name'] for sec in section_summary]
                    rates = [sec['rate'] for sec in section_summary]
                    
                    categories_closed = categories + [categories[0]]
                    rates_closed = rates + [rates[0]]
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatterpolar(
                        r=rates_closed,
                        theta=categories_closed,
                        fill='toself',
                        fillcolor='rgba(59, 130, 246, 0.25)',
                        line=dict(color='#1e3a8a', width=3),
                        marker=dict(size=7, color='#3b82f6'),
                        name='得点率'
                    ))
                    
                    fig.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 100], ticksuffix="%", gridcolor="#cbd5e1"), angularaxis=dict(gridcolor="#cbd5e1")),
                        showlegend=False,
                        margin=dict(l=50, r=50, t=30, b=30),
                        height=360,
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)'
                    )
                    st.plotly_chart(fig, use_container_width=True, config={'staticPlot': True})
                    
                with col_chart2:
                    st.markdown("##### 📝 大問別 得点率一覧")
                    rate_df = pd.DataFrame([
                        {"大問": sec['name'], "範囲": sec['range'], "得点": f"{sec['score']} / {sec['max_score']} 点", "得点率": f"{sec['rate']}%"}
                        for sec in section_summary
                    ])
                    st.dataframe(rate_df, hide_index=True, height=280)

            df_all = safe_read_csv_cached()
            question_acc = {}
            submitter_count = 0
            if not df_all.empty and 'TEST ID' in df_all.columns:
                df_all['TEST ID'] = df_all['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
                df_test = df_all[df_all['TEST ID'] == test_id]
                submitter_count = len(df_test)
                if not df_test.empty:
                    for i in range(1, t_max_q + 1):
                        q = f'Q{i}'
                        corr_col = f'{q}_正誤'
                        if corr_col in df_test.columns:
                            acc = pd.to_numeric(df_test[corr_col], errors='coerce').mean() * 100
                            question_acc[q] = acc

            if submitter_count >= 10:
                st.markdown("---")
                st.markdown("##### ⚠️ 要注意問題（全体の正答率が80%以上であなたが間違えた問題）")
                caution_items = []
                for item in results_list:
                    q = item['問題']
                    status = item['判定']
                    acc = question_acc.get(q, 0.0)
                    if (status == '✕' or status == '×') and acc >= 80.0:
                        q_num_int = int(q.replace('Q', '')) if q.replace('Q', '').isdigit() else 999
                        caution_items.append({
                            '問題': q,
                            '全体正答率': f"{acc:.1f}%",
                            'あなたの解答': item['あなたのマーク'],
                            '正解': item['正解'],
                            '_acc_num': acc,
                            '_q_num': q_num_int
                        })
                if caution_items:
                    caution_items.sort(key=lambda x: (-x['_acc_num'], x['_q_num']))
                    caution_df = pd.DataFrame([
                        {'問題': x['問題'], '全体正答率': x['全体正答率'], 'あなたの解答': x['あなたの解答'], '正解': x['正解']}
                        for x in caution_items
                    ])
                    st.warning(f"多くの受験者が正解している問題（正答率80%以上）のうち、**{len(caution_df)} 問** でミスがあります。優先的に復習しましょう！")
                    st.dataframe(
                        caution_df.style.apply(lambda row: ['background-color: #ffebee; color: #b71c1c; font-weight: bold'] * len(row), axis=1),
                        hide_index=True,
                        use_container_width=True
                    )
                else:
                    st.success("🎉 全体の正答率が80%以上の問題で間違えたものはありませんでした！")

            st.markdown("---")
            st.write("**【設問別 正誤一覧】**")
            
            def highlight_rows(row):
                q = row['問題']
                status = row['判定']
                acc = question_acc.get(q, 0.0)
                if status == '✕' or status == '×':
                    if acc >= 80.0:
                        return ['background-color: #ffebee; color: #b71c1c'] * len(row)
                    else:
                        return ['background-color: #fff9c4; color: #f57f17'] * len(row)
                return [''] * len(row)

            res_df = pd.DataFrame(results_list)
            st.dataframe(res_df.style.apply(highlight_rows, axis=1), hide_index=True)

            st.markdown("---")
            if st.button("次の解答を採点する ▶", type="primary", use_container_width=True):
                clear_image_session_cache()
                st.session_state.manual_entry_mode = False
                st.session_state.step = 1
                st.rerun()

    with tab_student_2:
        st.subheader("📊 テスト別 統計・正答率の確認")
        df_all = safe_read_csv_cached()
        unique_test_ids = get_clean_unique_test_ids(df_all)
        
        if unique_test_ids:
            df_all['TEST ID'] = df_all['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)

            valid_candidates = []
            all_candidates = []
            for tid_cand in unique_test_ids:
                sub_cand = df_all[df_all['TEST ID'] == tid_cand]
                cnt_cand = len(sub_cand)
                latest_dt = ""
                if '日時' in sub_cand.columns and not sub_cand['日時'].dropna().empty:
                    latest_dt = str(sub_cand['日時'].dropna().astype(str).max())
                all_candidates.append((latest_dt, tid_cand))
                if cnt_cand >= 2:
                    valid_candidates.append((latest_dt, tid_cand))

            if valid_candidates:
                valid_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
                default_stat_tid = valid_candidates[0][1]
            elif all_candidates:
                all_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
                default_stat_tid = all_candidates[0][1]
            else:
                default_stat_tid = unique_test_ids[-1]

            default_stat_idx = unique_test_ids.index(default_stat_tid) if default_stat_tid in unique_test_ids else 0
            selected_stat_tid = st.selectbox(
                "📌 確認したい TEST ID を選択してください",
                unique_test_ids,
                index=default_stat_idx,
                key="student_stat_tid"
            )
            
            df_test = df_all[df_all['TEST ID'] == selected_stat_tid].copy()
            
            if not df_test.empty:
                stat_t_cfg = load_test_config(selected_stat_tid)
                stat_max_q = stat_t_cfg.get("max_questions", MAX_Q)
                stat_answer_key = load_answer_key(selected_stat_tid, stat_max_q)
                stat_total_score = stat_t_cfg.get("total_score", 100)

                df_test['合計点'] = pd.to_numeric(df_test['合計点'], errors='coerce')

                s1, s2, s3 = st.columns(3)
                s1.metric("解答提出者数", f"{len(df_test)} 人")
                s2.metric("全体平均点", f"{round(df_test['合計点'].mean(), 1)} 点 / {stat_total_score}点")
                s3.metric("最高点", f"{int(df_test['合計点'].max())} 点")
                
                st.markdown("---")
                st.write("**【各問の正答率一覧】**")

                stat_sort_opt = st.radio(
                    "🔄 並べ替え順序を選択：",
                    ["問題番号順（昇順）", "正答率の低い順", "正答率の高い順"],
                    horizontal=True,
                    key=f"stat_sort_{selected_stat_tid}"
                )
                
                stat_table = []
                for i in range(1, stat_max_q + 1):
                    q = f'Q{i}'
                    correct_val = str(stat_answer_key.get(q, "-"))
                    
                    corr_col = f'{q}_正誤'
                    if corr_col in df_test.columns:
                        acc_val = pd.to_numeric(df_test[corr_col], errors='coerce').mean() * 100
                        acc = 0.0 if pd.isna(acc_val) else float(acc_val)
                    else:
                        acc = 0.0

                    stat_table.append({
                        '問題': q,
                        '正解': correct_val,
                        '全体正答率': f"{acc:.1f}%",
                        '_q_num': i,
                        '_acc_num': acc
                    })

                if stat_sort_opt == "正答率の低い順":
                    stat_table.sort(key=lambda x: (x['_acc_num'], x['_q_num']))
                elif stat_sort_opt == "正答率の高い順":
                    stat_table.sort(key=lambda x: (-x['_acc_num'], x['_q_num']))
                else:
                    stat_table.sort(key=lambda x: x['_q_num'])

                df_stat_view = pd.DataFrame([
                    {'問題': x['問題'], '正解': x['正解'], '全体正答率': x['全体正答率']}
                    for x in stat_table
                ])

                col_stat_tbl, _ = st.columns([1.25, 2.75])
                with col_stat_tbl:
                    st.dataframe(
                        df_stat_view,
                        height=420,
                        hide_index=True,
                        use_container_width=True,
                        column_config={
                            "問題": st.column_config.TextColumn("問題", width="small"),
                            "正解": st.column_config.TextColumn("正解", width="small"),
                            "全体正答率": st.column_config.TextColumn("全体正答率", width="small"),
                        }
                    )
            else:
                st.info("選択された TEST ID のデータはまだありません。")
        else:
            st.warning("まだ採点データが登録されていません。")

# =========================================================
# 2. 教員用モード（集計・Excel出力）
# =========================================================
elif mode == "教員用":
    st.header("■ 教員用 集計・Excel出力ダッシュボード")

    with st.expander("📥 生徒の成績データ（CSV / Excel）をインポート（読み込み・復元）", expanded=False):
        st.caption("以前この画面から出力したCSVまたはExcelファイルをアップロードすると、生徒の採点データを一括復元・追加できます。")
        col_imp1, col_imp2 = st.columns([2, 1.5])
        with col_imp1:
            uploaded_res_file = st.file_uploader(
                "成績データファイルを選択（.csv / .xlsx）",
                type=["csv", "xlsx", "xls"],
                key="student_results_uploader"
            )
        with col_imp2:
            import_mode = st.radio(
                "読み込み方法",
                ["既存データに追加（重複はスキップ）", "同じTEST IDのデータを入れ替え（完全復元）"],
                key="import_res_mode"
            )
        if uploaded_res_file is not None:
            if st.button("📤 このファイルの生徒成績を読み込む", type="primary", use_container_width=True):
                is_replace = ("入れ替え" in import_mode)
                ok, res_msg = import_student_results_file(uploaded_res_file, replace_existing=is_replace)
                if ok:
                    st.success(res_msg)
                    st.rerun()
                else:
                    st.error(res_msg)

    df = safe_read_csv(DATA_FILE)
    unique_test_ids = get_clean_unique_test_ids(df)
    
    if unique_test_ids:
        df['TEST ID'] = df['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
        if 'STUDENT ID' in df.columns:
            df['STUDENT ID'] = df['STUDENT ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(4)
        
        selected_test_id = st.selectbox("📌 集計対象の TEST ID を選択してください", unique_test_ids)
        df_display = df[df['TEST ID'] == selected_test_id].copy()
        df_display['合計点'] = pd.to_numeric(df_display['合計点'], errors='coerce')

        st.info(f"現在 **TEST ID: {selected_test_id}** の集計結果を表示しています。")
        st.markdown("---")
        
        ref_t_cfg = load_test_config(selected_test_id)
        ref_total_score = ref_t_cfg.get("total_score", 100)
        ref_max_q = int(ref_t_cfg.get("max_questions", MAX_Q))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("提出枚数", f"{len(df_display)} 枚")
        m2.metric("全平均点", f"{round(df_display['合計点'].mean(), 1)} 点" if not df_display.empty else "0 点")
        max_score = int(df_display['合計点'].max()) if not df_display.empty and not pd.isna(df_display['合計点'].max()) else 0
        m3.metric("最高点", f"{max_score} 点 / {ref_total_score} 点")
        m4.metric("最低点", f"{int(df_display['合計点'].min())} 点" if not df_display.empty and not pd.isna(df_display['合計点'].min()) else "0 点")

        # -----------------------------------------------------
        # 誤登録・不要データの検索・削除
        # -----------------------------------------------------
        with st.expander("🧹 誤登録・不要データの検索・削除", expanded=False):
            st.caption("生徒が別の TEST ID に誤って登録したデータや不要な送信データを、クラス・STUDENT ID・提出日時から探して削除できます。")
            if not df_display.empty:
                f_col1, f_col2, f_col3 = st.columns([1.2, 1.3, 1.5])
                with f_col1:
                    cls_filter_opt = st.selectbox(
                        "クラスで絞り込み",
                        ["全クラス", "31組", "32組", "33組", "34組", "35組", "36組", "その他 (31〜36以外)"],
                        key=f"cleanup_cls_{selected_test_id}"
                    )
                with f_col2:
                    sid_search_txt = st.text_input(
                        "STUDENT ID 検索（例: 3215）",
                        value="",
                        key=f"cleanup_sid_{selected_test_id}"
                    ).strip()
                with f_col3:
                    cleanup_sort_opt = st.selectbox(
                        "並べ替え順序",
                        ["提出日時順（新しい順）", "生徒ID順（昇順）", "低得点順（昇順）", "高得点順（降順）"],
                        key=f"cleanup_sort_{selected_test_id}"
                    )

                df_cand = df_display.copy()
                df_cand['_cls_code'] = df_cand['STUDENT ID'].astype(str).str[:2] if 'STUDENT ID' in df_cand.columns else ""

                if cls_filter_opt != "全クラス":
                    if cls_filter_opt == "その他 (31〜36以外)":
                        df_cand = df_cand[~df_cand['_cls_code'].isin(["31", "32", "33", "34", "35", "36"])]
                    else:
                        target_c = cls_filter_opt.replace("組", "")
                        df_cand = df_cand[df_cand['_cls_code'] == target_c]

                if sid_search_txt:
                    sid_norm_q = to_halfwidth_str(sid_search_txt)
                    df_cand = df_cand[df_cand['STUDENT ID'].astype(str).str.contains(sid_norm_q, na=False)]

                if cleanup_sort_opt == "提出日時順（新しい順）" and '日時' in df_cand.columns:
                    df_cand = df_cand.sort_values(by='日時', ascending=False).reset_index(drop=True)
                elif cleanup_sort_opt == "生徒ID順（昇順）" and 'STUDENT ID' in df_cand.columns:
                    df_cand = df_cand.sort_values(by=['STUDENT ID', '日時'], ascending=[True, True]).reset_index(drop=True)
                elif cleanup_sort_opt == "低得点順（昇順）":
                    df_cand = df_cand.sort_values(by=['合計点', 'STUDENT ID'], ascending=[True, True]).reset_index(drop=True)
                elif cleanup_sort_opt == "高得点順（降順）":
                    df_cand = df_cand.sort_values(by=['合計点', 'STUDENT ID'], ascending=[False, True]).reset_index(drop=True)

                if df_cand.empty:
                    st.info("条件に一致するデータは見つかりませんでした。")
                else:
                    st.caption(f"表示件数: **{len(df_cand)} 件**（削除したい行の「削除選択」にチェックを入れて下の削除ボタンを押してください）")

                    sel_all_key = f"cleanup_sel_all_{selected_test_id}"
                    if sel_all_key not in st.session_state:
                        st.session_state[sel_all_key] = False

                    cleanup_editor_key = f"cleanup_editor_{selected_test_id}_{cls_filter_opt}_{sid_search_txt}_{cleanup_sort_opt}"

                    b_col1, b_col2, _ = st.columns([1.3, 1.3, 2.4])
                    with b_col1:
                        if st.button("☑️ 表示中をすべて選択", key=f"btn_chk_all_{selected_test_id}", use_container_width=True):
                            st.session_state[sel_all_key] = True
                            st.session_state.pop(cleanup_editor_key, None)
                            st.rerun()
                    with b_col2:
                        if st.button("⬜ 選択をすべて解除", key=f"btn_unchk_all_{selected_test_id}", use_container_width=True):
                            st.session_state[sel_all_key] = False
                            st.session_state.pop(cleanup_editor_key, None)
                            st.rerun()

                    preview_rows = []
                    for _, r_cand in df_cand.iterrows():
                        c_code = str(r_cand.get('_cls_code', ''))
                        cls_disp = f"{c_code}組" if c_code in ["31", "32", "33", "34", "35", "36"] else "その他"
                        sample_ans = " / ".join([f"Q{qi}:{r_cand.get(f'Q{qi}', '-')}" for qi in range(1, 6) if f'Q{qi}' in df_cand.columns])
                        preview_rows.append({
                            "削除選択": bool(st.session_state[sel_all_key]),
                            "STUDENT ID": str(r_cand.get("STUDENT ID", "")),
                            "クラス": cls_disp,
                            "合計点": int(r_cand["合計点"]) if pd.notna(r_cand["合計点"]) else 0,
                            "提出日時": str(r_cand.get("日時", "")),
                            "解答例 (Q1〜Q5)": sample_ans,
                        })

                    edited_cleanup_df = st.data_editor(
                        pd.DataFrame(preview_rows),
                        use_container_width=True,
                        hide_index=True,
                        disabled=["STUDENT ID", "クラス", "合計点", "提出日時", "解答例 (Q1〜Q5)"],
                        column_config={
                            "削除選択": st.column_config.CheckboxColumn("削除選択", width="small"),
                            "STUDENT ID": st.column_config.TextColumn("STUDENT ID", width="small"),
                            "クラス": st.column_config.TextColumn("クラス", width="small"),
                            "合計点": st.column_config.NumberColumn("合計点", format="%d 点", width="small"),
                            "提出日時": st.column_config.TextColumn("提出日時", width="medium"),
                            "解答例 (Q1〜Q5)": st.column_config.TextColumn("解答例 (Q1〜Q5)", width="medium"),
                        },
                        key=cleanup_editor_key
                    )

                    cleanup_mask = edited_cleanup_df["削除選択"] == True
                    if cleanup_mask.any():
                        del_n = int(cleanup_mask.sum())
                        if st.button(f"🗑️ 選択した {del_n} 件の誤登録・不要データを削除する", type="primary", key=f"btn_exec_cleanup_{selected_test_id}"):
                            uids_cleanup = df_cand.loc[cleanup_mask, "_record_uid"].tolist()
                            delete_rows_from_csv(uids_cleanup)
                            clear_results_read_cache()
                            st.session_state[sel_all_key] = False
                            st.session_state.pop(cleanup_editor_key, None)
                            st.success(f"✅ {del_n} 件の不要データを削除しました（平均点・正答率に即時反映されます）。")
                            st.rerun()

        st.markdown("---")
        tab_t_cls, tab_t1, tab_t2 = st.tabs([
            "🏫 クラス別集計・ワースト5問題",
            "📋 生徒別 成績一覧・Excel出力",
            "📊 設問別 正答率・分析（全体）"
        ])

        # -----------------------------------------------------
        # タブ1: クラス別平均点 & クラス別 正答率ワースト5問題
        # -----------------------------------------------------
        with tab_t_cls:
            st.subheader("1. クラス別平均点（STUDENT ID 左2桁: 31〜36）")
            if 'STUDENT ID' in df_display.columns and not df_display.empty:
                df_cls = df_display.copy()
                df_cls['クラスコード'] = df_cls['STUDENT ID'].astype(str).str[:2]
                target_classes = ["31", "32", "33", "34", "35", "36"]
                
                class_rows = []
                for c_code in target_classes:
                    sub_df = df_cls[df_cls['クラスコード'] == c_code]
                    cnt = len(sub_df)
                    if cnt > 0:
                        avg_sc = round(sub_df['合計点'].mean(), 1)
                        max_sc = int(sub_df['合計点'].max()) if not pd.isna(sub_df['合計点'].max()) else 0
                        min_sc = int(sub_df['合計点'].min()) if not pd.isna(sub_df['合計点'].min()) else 0
                        class_rows.append({"クラス": f"{c_code}組", "提出人数": f"{cnt} 人", "平均点": f"{avg_sc} 点", "最高点": f"{max_sc} 点", "最低点": f"{min_sc} 点"})
                    else:
                        class_rows.append({"クラス": f"{c_code}組", "提出人数": "0 人", "平均点": "-", "最高点": "-", "最低点": "-"})

                other_df = df_cls[~df_cls['クラスコード'].isin(target_classes)]
                if len(other_df) > 0:
                    class_rows.append({
                        "クラス": "その他 (31〜36以外)",
                        "提出人数": f"{len(other_df)} 人",
                        "平均点": f"{round(other_df['合計点'].mean(), 1)} 点",
                        "最高点": f"{int(other_df['合計点'].max())} 点",
                        "最低点": f"{int(other_df['合計点'].min())} 点"
                    })

                st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)

                st.markdown("---")
                st.subheader("2. クラス別 正答率ワースト5問題")
                ref_ans_key = load_answer_key(selected_test_id, ref_max_q)

                def get_class_worst5(sub_df, max_q, ans_key):
                    if sub_df.empty:
                        return []
                    q_stats = []
                    for i in range(1, max_q + 1):
                        q = f'Q{i}'
                        corr_col = f'{q}_正誤'
                        wrong_mask = None
                        if corr_col in sub_df.columns:
                            corr_series = pd.to_numeric(sub_df[corr_col], errors='coerce')
                            acc_val = corr_series.mean() * 100
                            wrong_mask = (corr_series == 0)
                        elif q in sub_df.columns:
                            c_ans = str(ans_key.get(q, "")).strip()
                            u_ser = sub_df[q].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
                            acc_val = (u_ser == c_ans).mean() * 100
                            wrong_mask = (u_ser != c_ans)
                        else:
                            continue
                        if pd.isna(acc_val):
                            continue

                        most_common_wrong = "-"
                        if q in sub_df.columns and wrong_mask is not None:
                            wrong_raw = (
                                sub_df.loc[wrong_mask, q]
                                .dropna()
                                .astype(str)
                                .str.strip()
                                .str.replace(r'\.0$', '', regex=True)
                            )
                            valid_wrong = wrong_raw[~wrong_raw.isin(['', '-', '0', 'nan', 'None', 'NaN'])]
                            if not valid_wrong.empty:
                                vc = valid_wrong.value_counts()
                                max_cnt = vc.max()
                                top_nums = sorted(
                                    vc[vc == max_cnt].index.tolist(),
                                    key=lambda x: int(x) if x.isdigit() else 999
                                )
                                most_common_wrong = ", ".join(top_nums)
                            elif not wrong_raw.empty:
                                most_common_wrong = "未解答"

                        q_stats.append({
                            '問題番号': q,
                            '正答率': f"{float(acc_val):.1f}%",
                            '最多の誤答': most_common_wrong,
                            '_acc_num': float(acc_val),
                            '_q_num': i
                        })
                    q_stats.sort(key=lambda x: (x['_acc_num'], x['_q_num']))
                    return [
                        {
                            '順位': f"{rank_idx + 1}位",
                            '問題番号': item['問題番号'],
                            '正答率': item['正答率'],
                            '最多の誤答': item['最多の誤答']
                        }
                        for rank_idx, item in enumerate(q_stats[:5])
                    ]

                display_class_groups = [(f"{c_code}組", df_cls[df_cls['クラスコード'] == c_code]) for c_code in target_classes]
                if len(other_df) > 0:
                    display_class_groups.append(("その他 (31〜36以外)", other_df))

                for row_start in range(0, len(display_class_groups), 3):
                    cols_w = st.columns(3)
                    for col_offset in range(3):
                        idx_cls = row_start + col_offset
                        if idx_cls >= len(display_class_groups):
                            break
                        cls_label, sub_cls_df = display_class_groups[idx_cls]
                        with cols_w[col_offset]:
                            with st.container(border=True):
                                st.markdown(f"**🏫 {cls_label}**（提出: {len(sub_cls_df)} 人）")
                                worst5_rows = get_class_worst5(sub_cls_df, ref_max_q, ref_ans_key)
                                if worst5_rows:
                                    st.dataframe(
                                        pd.DataFrame(worst5_rows),
                                        use_container_width=True,
                                        hide_index=True,
                                        column_config={
                                            "順位": st.column_config.TextColumn("順位", width="small"),
                                            "問題番号": st.column_config.TextColumn("問題番号", width="small"),
                                            "正答率": st.column_config.TextColumn("正答率", width="small"),
                                            "最多の誤答": st.column_config.TextColumn("最多の誤答", width="small"),
                                        }
                                    )
                                else:
                                    st.caption("提出データがまだありません。")
            else:
                st.info("提出データがまだありません。")

        # -----------------------------------------------------
        # タブ2: 生徒別 成績一覧・Excel出力
        # -----------------------------------------------------
        with tab_t1:
            sort_option = st.radio(
                "🔄 並べ替え順序を選択：",
                ["生徒ID順（昇順）", "入力日時順（新しい順）", "高得点順（降順）", "低得点順（昇順）"],
                horizontal=True,
                key=f"sort_opt_{selected_test_id}"
            )

            df_sorted = df_display.copy()
            if sort_option == "生徒ID順（昇順）" and 'STUDENT ID' in df_sorted.columns:
                df_sorted = df_sorted.sort_values(by=['STUDENT ID', '日時'], ascending=[True, True]).reset_index(drop=True)
            elif sort_option == "入力日時順（新しい順）" and '日時' in df_sorted.columns:
                df_sorted = df_sorted.sort_values(by='日時', ascending=False).reset_index(drop=True)
            elif sort_option == "高得点順（降順）":
                df_sorted = df_sorted.sort_values(by=['合計点', 'STUDENT ID'], ascending=[False, True]).reset_index(drop=True)
            elif sort_option == "低得点順（昇順）":
                df_sorted = df_sorted.sort_values(by=['合計点', 'STUDENT ID'], ascending=[True, True]).reset_index(drop=True)

            drop_internal = [c for c in df_sorted.columns if str(c).startswith('_')]
            df_export = df_sorted.drop(columns=drop_internal).copy()

            base_cols = ['日時', 'TEST ID', 'STUDENT ID', '合計点']
            q_cols = [f'Q{i}' for i in range(1, ref_max_q + 1) if f'Q{i}' in df_export.columns]
            c_cols = [f'Q{i}_正誤' for i in range(1, ref_max_q + 1) if f'Q{i}_正誤' in df_export.columns]
            ordered_cols = [c for c in base_cols if c in df_export.columns] + q_cols + c_cols
            extra_cols = [c for c in df_export.columns if c not in ordered_cols]
            df_export = df_export[ordered_cols + extra_cols]

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                csv_bytes = df_export.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
                st.download_button(
                    label=f"📥 CSV形式でダウンロード (TEST_{selected_test_id}.csv)",
                    data=csv_bytes,
                    file_name=f"TEST_{selected_test_id}_results_{get_jst_now_str('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            with col_dl2:
                if HAS_OPENPYXL:
                    excel_buf = io.BytesIO()
                    with pd.ExcelWriter(excel_buf, engine='openpyxl') as writer:
                        df_export.to_excel(writer, index=False, sheet_name=f"TEST_{selected_test_id}")
                    st.download_button(
                        label=f"📥 Excel形式でダウンロード (TEST_{selected_test_id}.xlsx)",
                        data=excel_buf.getvalue(),
                        file_name=f"TEST_{selected_test_id}_results_{get_jst_now_str('%Y%m%d')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True
                    )
                else:
                    st.caption("※ Excel出力には openpyxl が必要です（CSVダウンロードをご利用ください）。")

            st.caption("💡 テストデータや重複登録されたデータなど、不要な行の左端にある「削除選択」にチェックを入れて「削除する」を押すとデータを消去できます。")
            df_edit = df_export.copy()
            df_edit.insert(0, '削除選択', False)

            edited_df = st.data_editor(
                df_edit,
                use_container_width=True,
                hide_index=True,
                disabled=[col for col in df_edit.columns if col != '削除選択'],
                key=f"editor_{selected_test_id}_{sort_option}"
            )

            selected_rows_mask = edited_df['削除選択'] == True
            if selected_rows_mask.any():
                num_selected = int(selected_rows_mask.sum())
                if st.button(f"🗑️ チェックした {num_selected} 件のデータを削除する", type="primary", key=f"btn_del_list_{selected_test_id}"):
                    uids_to_remove = df_sorted.loc[selected_rows_mask, '_record_uid'].tolist()
                    delete_rows_from_csv(uids_to_remove)
                    clear_results_read_cache()
                    st.success(f"{num_selected} 件のデータを削除しました。")
                    st.rerun()

        # -----------------------------------------------------
        # タブ3: 設問別 正答率・分析（全体）
        # -----------------------------------------------------
        with tab_t2:
            ans_key_t = load_answer_key(selected_test_id, ref_max_q)
            pts_key_t = load_points_key(selected_test_id, ref_max_q)
            q_sort_t = st.radio(
                "並べ替え順序",
                ["問題番号順（昇順）", "正答率の低い順", "正答率の高い順"],
                horizontal=True,
                key=f"teacher_q_sort_{selected_test_id}"
            )
            q_stats_rows = []
            for i in range(1, ref_max_q + 1):
                q = f'Q{i}'
                corr_col = f'{q}_正誤'
                if corr_col in df_display.columns:
                    acc_val = pd.to_numeric(df_display[corr_col], errors='coerce').mean() * 100
                    acc = 0.0 if pd.isna(acc_val) else round(float(acc_val), 1)
                else:
                    acc = 0.0
                q_stats_rows.append({
                    '問題': q,
                    '正解': ans_key_t.get(q, '-'),
                    '配点': pts_key_t.get(q, 0),
                    '正答率 (%)': acc,
                    '_q_num': i
                })
            if q_sort_t == "正答率の低い順":
                q_stats_rows.sort(key=lambda x: (x['正答率 (%)'], x['_q_num']))
            elif q_sort_t == "正答率の高い順":
                q_stats_rows.sort(key=lambda x: (-x['正答率 (%)'], x['_q_num']))
            df_q_stats = pd.DataFrame([{k: v for k, v in r.items() if k != '_q_num'} for r in q_stats_rows])
            st.dataframe(df_q_stats, hide_index=True, use_container_width=True)
    else:
        st.info("まだ採点データが登録されていません。")

# =========================================================
# 3. 管理者用モード（模範解答・配点・大問・データ管理）
# =========================================================
elif mode == "管理者用":
    col_adm_h1, col_adm_h2 = st.columns([4, 1])
    with col_adm_h1:
        st.header("■ 管理者用 テスト設定・データ管理")
    with col_adm_h2:
        if st.button("🔓 ログアウト", use_container_width=True):
            st.session_state.is_authenticated = False
            st.rerun()

    tab_adm1, tab_adm2, tab_adm3 = st.tabs([
        "📝 模範解答・配点・大問・特殊ルール設定",
        "🗂️ 生徒採点データの確認・削除",
        "⚙️ システム設定・パスワード・リセット"
    ])

    with tab_adm1:
        reg_ids = get_registered_test_ids()
        if reg_ids:
            st.caption(f"現在登録済みの TEST ID: **{', '.join(reg_ids)}**")

        col_tid_sel1, col_tid_sel2 = st.columns([1.2, 2.8])
        with col_tid_sel1:
            target_tid_raw = st.text_input("設定・編集する TEST ID (2桁 例: 01)", value="01", max_chars=2, key="admin_target_tid_input")
        target_tid = to_halfwidth_str(target_tid_raw).zfill(2) if to_halfwidth_str(target_tid_raw).isdigit() else "01"

        prev_tid = st.session_state.get("prev_target_test_id")
        force_reload = st.session_state.pop(f"force_reload_{target_tid}", False)

        t_cfg = load_test_config(target_tid)
        saved_max_q = int(t_cfg.get("max_questions", 37))
        saved_total_score = int(t_cfg.get("total_score", 100))

        if prev_tid != target_tid or force_reload:
            st.session_state["prev_target_test_id"] = target_tid
            st.session_state[f"cfg_max_q_{target_tid}"] = max(1, min(saved_max_q, MAX_Q))
            st.session_state[f"cfg_total_score_{target_tid}"] = saved_total_score

            loaded_ans = load_answer_key(target_tid, MAX_Q)
            loaded_pts = load_points_key(target_tid, MAX_Q)
            for i in range(1, MAX_Q + 1):
                q_k = f"Q{i}"
                set_admin_answer_state(target_tid, q_k, loaded_ans.get(q_k, 1))
                st.session_state[f"pts_{target_tid}_{q_k}"] = int(loaded_pts.get(q_k, 2))

            loaded_secs = load_sections_config(target_tid)
            sync_sections_to_session(target_tid, loaded_secs, max(1, min(saved_max_q, MAX_Q)))

        other_reg_ids = [tid for tid in reg_ids if tid != target_tid]
        with st.expander("📋 他のテストIDから設定を直接読み込む（コピーする）", expanded=False):
            if not other_reg_ids:
                st.info("コピー元として選択できる他の登録済み TEST ID がまだありません。")
            else:
                st.caption("登録済みの他の TEST ID を選んでボタンを押すと、出題数・テスト満点・大問区分・特殊採点ルール・各問の配点を現在の TEST ID に直接コピーして反映します。")
                c_cp1, c_cp2 = st.columns([1.8, 2.2])
                with c_cp1:
                    src_tid = st.selectbox(
                        "コピー元の TEST ID を選択",
                        options=other_reg_ids,
                        key=f"copy_src_tid_{target_tid}"
                    )
                with c_cp2:
                    copy_with_answers = st.checkbox(
                        "正答（解答番号）も一緒にコピーする",
                        value=False,
                        key=f"copy_with_ans_{target_tid}"
                    )
                if st.button(f"📥 TEST ID [{src_tid}] の設定を [{target_tid}] にコピーして反映", type="secondary", use_container_width=True, key=f"btn_copy_tid_{target_tid}"):
                    src_cfg = load_test_config(src_tid)
                    cp_max_q = max(1, min(int(src_cfg.get("max_questions", 37)), MAX_Q))
                    cp_total_score = int(src_cfg.get("total_score", 100))
                    cp_sections = load_sections_config(src_tid)
                    cp_rules = load_special_rules(src_tid)
                    cp_pts = load_points_key(src_tid, MAX_Q)

                    st.session_state[f"cfg_max_q_{target_tid}"] = cp_max_q
                    st.session_state[f"cfg_total_score_{target_tid}"] = cp_total_score
                    sync_sections_to_session(target_tid, cp_sections, cp_max_q)
                    save_special_rules(target_tid, cp_rules)

                    for qi in range(1, MAX_Q + 1):
                        qk = f"Q{qi}"
                        st.session_state[f"pts_{target_tid}_{qk}"] = int(cp_pts.get(qk, 2))

                    if copy_with_answers:
                        cp_ans = load_answer_key(src_tid, MAX_Q)
                        for qi in range(1, MAX_Q + 1):
                            qk = f"Q{qi}"
                            set_admin_answer_state(target_tid, qk, cp_ans.get(qk, 1))

                    st.session_state[f"copy_done_msg_{target_tid}"] = (
                        f"✅ TEST ID [{src_tid}] から設定（出題数 {cp_max_q}問・満点 {cp_total_score}点・大問区分・特殊ルール・配点"
                        + ("・正答" if copy_with_answers else "")
                        + "）をコピーして反映しました！内容を確認して下の「一括保存」を押してください。"
                    )
                    st.rerun()

            if f"copy_done_msg_{target_tid}" in st.session_state:
                st.success(st.session_state.pop(f"copy_done_msg_{target_tid}"))

        with st.expander("✨ AI（Gemini）で模範解答画像から正答を自動読み取り", expanded=False):
            if not saved_gemini_key:
                st.warning("「⚙️ システム設定・パスワード・リセット」タブで Gemini API キーを設定すると利用できます。")
            else:
                col_ai1, col_ai2 = st.columns([2, 1])
                with col_ai1:
                    master_img = st.file_uploader("模範解答・解答一覧の画像を選択", type=["jpg", "jpeg", "png"], key=f"master_ai_img_{target_tid}")
                with col_ai2:
                    rot_deg = st.selectbox("画像の回転補正（度）", [0, 90, 180, 270], key=f"master_ai_rot_{target_tid}")
                if master_img is not None:
                    if st.button("🤖 AIで正答を自動抽出する", type="primary", key=f"btn_ai_extract_{target_tid}"):
                        curr_q_lim = int(st.session_state.get(f"cfg_max_q_{target_tid}", saved_max_q))
                        with st.spinner("Gemini AIが画像を解析中..."):
                            ai_res, ai_msg = analyze_master_answer_sheet_ai(master_img, saved_gemini_key, max_q_limit=curr_q_lim, rotate_deg=rot_deg)
                        if ai_res and "answers" in ai_res:
                            for q_k, a_val in ai_res["answers"].items():
                                set_admin_answer_state(target_tid, q_k, a_val)
                            st.success(ai_msg)
                            st.rerun()
                        else:
                            st.error(ai_msg)

        st.markdown("---")
        st.subheader(f"1. 基本設定（TEST ID: {target_tid}）")
        clamp_session_int(f"cfg_max_q_{target_tid}", 1, MAX_Q, saved_max_q)
        if f"cfg_total_score_{target_tid}" not in st.session_state:
            st.session_state[f"cfg_total_score_{target_tid}"] = saved_total_score
        c_cfg1, c_cfg2 = st.columns(2)
        with c_cfg1:
            edit_max_q = st.number_input("出題数（問）", min_value=1, max_value=MAX_Q, key=f"cfg_max_q_{target_tid}")
        with c_cfg2:
            edit_total_score = st.number_input("テスト満点（点）", min_value=1, max_value=1000, key=f"cfg_total_score_{target_tid}")

        st.markdown("---")
        st.subheader("2. 大問区分（小計・レーダーチャート用）")
        sec_key_num = f"num_sec_{target_tid}"
        if sec_key_num not in st.session_state:
            st.session_state[sec_key_num] = max(1, len(load_sections_config(target_tid)))
        num_sections = st.number_input("大問の数（0〜10）", min_value=0, max_value=10, key=sec_key_num)

        edited_sections = []
        for idx in range(int(num_sections)):
            sc1, sc2, sc3 = st.columns([2, 1, 1])
            s_name = sc1.text_input(f"大問{idx+1} 名称", value=st.session_state.get(f"sec_name_{target_tid}_{idx}", f"第{idx+1}問"), key=f"sec_name_{target_tid}_{idx}")
            s_start = sc2.number_input(f"開始問", min_value=1, max_value=int(edit_max_q), value=min(st.session_state.get(f"sec_start_{target_tid}_{idx}", 1), int(edit_max_q)), key=f"sec_start_{target_tid}_{idx}")
            s_end = sc3.number_input(f"終了問", min_value=1, max_value=int(edit_max_q), value=min(st.session_state.get(f"sec_end_{target_tid}_{idx}", int(edit_max_q)), int(edit_max_q)), key=f"sec_end_{target_tid}_{idx}")
            edited_sections.append({"name": s_name, "start": int(s_start), "end": int(s_end)})

        st.markdown("---")
        st.subheader("3. 特殊採点ルール（完答・順不同など）")
        current_rules = load_special_rules(target_tid)
        if current_rules:
            for r_idx, r_item in enumerate(current_rules):
                rc1, rc2 = st.columns([4.5, 0.8])
                rc1.markdown(format_special_rule_label(r_item))
                if rc2.button("削除", key=f"del_rule_{target_tid}_{r_idx}"):
                    current_rules.pop(r_idx)
                    save_special_rules(target_tid, current_rules)
                    st.rerun()
        else:
            st.caption("現在登録されている特殊ルールはありません。")

        with st.expander("➕ 新しい特殊ルールを追加する", expanded=False):
            rule_type_choice = st.selectbox(
                "ルールの種類",
                ["通常完答（指定範囲がすべて正解で得点）", "順不同のみ（指定範囲内で順不同正解）", "順不同＋完答（順不同範囲と通常範囲の複合）"],
                key=f"new_rule_type_{target_tid}"
            )
            if rule_type_choice.startswith("通常完答"):
                nr1, nr2, nr3 = st.columns(3)
                r_s = nr1.number_input("開始問", min_value=1, max_value=int(edit_max_q), value=1, key=f"nr_s_{target_tid}")
                r_e = nr2.number_input("終了問", min_value=1, max_value=int(edit_max_q), value=min(2, int(edit_max_q)), key=f"nr_e_{target_tid}")
                r_p = nr3.number_input("完答時の配点", min_value=1, max_value=100, value=4, key=f"nr_p_{target_tid}")
                if st.button("この通常完答ルールを追加", key=f"add_r1_{target_tid}"):
                    current_rules.append({"type": "range", "start": int(r_s), "end": int(r_e), "points": int(r_p)})
                    save_special_rules(target_tid, current_rules)
                    st.rerun()
            elif rule_type_choice.startswith("順不同のみ"):
                nr1, nr2, nr3, nr4 = st.columns(4)
                r_s = nr1.number_input("開始問", min_value=1, max_value=int(edit_max_q), value=1, key=f"nr_uo_s_{target_tid}")
                r_e = nr2.number_input("終了問", min_value=1, max_value=int(edit_max_q), value=min(2, int(edit_max_q)), key=f"nr_uo_e_{target_tid}")
                r_partial = nr3.checkbox("1問ごとに部分点を与える", value=False, key=f"nr_uo_part_{target_tid}")
                r_p = nr4.number_input("配点（完答または1問あたり）", min_value=1, max_value=100, value=4, key=f"nr_uo_p_{target_tid}")
                if st.button("この順不同ルールを追加", key=f"add_r2_{target_tid}"):
                    current_rules.append({"type": "unordered_only", "start": int(r_s), "end": int(r_e), "partial": bool(r_partial), "points": int(r_p)})
                    save_special_rules(target_tid, current_rules)
                    st.rerun()
            else:
                nr1, nr2, nr3, nr4, nr5 = st.columns(5)
                u_s = nr1.number_input("順不同 開始問", min_value=1, max_value=int(edit_max_q), value=1, key=f"nr_uc_us_{target_tid}")
                u_e = nr2.number_input("順不同 終了問", min_value=1, max_value=int(edit_max_q), value=min(2, int(edit_max_q)), key=f"nr_uc_ue_{target_tid}")
                e_s = nr3.number_input("追加完答 開始問 (0でなし)", min_value=0, max_value=int(edit_max_q), value=0, key=f"nr_uc_es_{target_tid}")
                e_e = nr4.number_input("追加完答 終了問 (0でなし)", min_value=0, max_value=int(edit_max_q), value=0, key=f"nr_uc_ee_{target_tid}")
                r_p = nr5.number_input("全問正解時の配点", min_value=1, max_value=100, value=6, key=f"nr_uc_p_{target_tid}")
                if st.button("この複合ルールを追加", key=f"add_r3_{target_tid}"):
                    current_rules.append({
                        "type": "unordered_combo",
                        "unordered_start": int(u_s),
                        "unordered_end": int(u_e),
                        "extra_start": int(e_s),
                        "extra_end": int(e_e),
                        "points": int(r_p)
                    })
                    save_special_rules(target_tid, current_rules)
                    st.rerun()

        st.markdown("---")
        st.subheader("4. 各設問の正答・配点設定")

        clamp_session_int(f"bulk_pts_start_{target_tid}", 1, int(edit_max_q), 1)
        clamp_session_int(f"bulk_pts_end_{target_tid}", 1, int(edit_max_q), min(5, int(edit_max_q)))
        if f"bulk_pts_start_{target_tid}" not in st.session_state:
            st.session_state[f"bulk_pts_start_{target_tid}"] = 1
        if f"bulk_pts_end_{target_tid}" not in st.session_state:
            st.session_state[f"bulk_pts_end_{target_tid}"] = min(5, int(edit_max_q))
        if f"bulk_pts_val_{target_tid}" not in st.session_state:
            st.session_state[f"bulk_pts_val_{target_tid}"] = 2

        with st.container(border=True):
            st.markdown("**📌 配点をまとめて設定する（範囲一括変更）**")
            bp1, bp2, bp3, bp4 = st.columns([1.1, 1.1, 1.1, 1.7])
            with bp1:
                bulk_start_q = st.number_input(
                    "開始問",
                    min_value=1,
                    max_value=int(edit_max_q),
                    key=f"bulk_pts_start_{target_tid}"
                )
            with bp2:
                bulk_end_q = st.number_input(
                    "終了問",
                    min_value=1,
                    max_value=int(edit_max_q),
                    key=f"bulk_pts_end_{target_tid}"
                )
            with bp3:
                bulk_pts_val = st.number_input(
                    "配点（点）",
                    min_value=0,
                    max_value=100,
                    key=f"bulk_pts_val_{target_tid}"
                )
            with bp4:
                st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
                if st.button(
                    f"問{int(bulk_start_q)}〜問{int(bulk_end_q)}の配点を一括反映",
                    type="secondary",
                    use_container_width=True,
                    key=f"btn_bulk_pts_{target_tid}"
                ):
                    if int(bulk_start_q) > int(bulk_end_q):
                        st.error("開始問は終了問以下の番号を指定してください。")
                    else:
                        for q_idx in range(int(bulk_start_q), int(bulk_end_q) + 1):
                            st.session_state[f"pts_{target_tid}_Q{q_idx}"] = int(bulk_pts_val)
                        st.session_state[f"bulk_pts_msg_{target_tid}"] = f"✅ 問{int(bulk_start_q)} 〜 問{int(bulk_end_q)} の配点を {int(bulk_pts_val)} 点に一括更新しました！"
                        st.rerun()

            if f"bulk_pts_msg_{target_tid}" in st.session_state:
                st.success(st.session_state.pop(f"bulk_pts_msg_{target_tid}"))

        spec_covered_qs = set()
        for r_item in current_rules:
            spec_covered_qs.update(get_rule_question_numbers(r_item))

        ans_options_admin = list(range(1, NUM_OPTS + 1))

        for i in range(1, int(edit_max_q) + 1):
            q_k = f"Q{i}"
            r_key = f"ans_radio_{target_tid}_{q_k}"
            p_key = f"pts_{target_tid}_{q_k}"
            if r_key not in st.session_state or st.session_state[r_key] not in ans_options_admin:
                fallback_a = int(st.session_state.get(f"ans_{target_tid}_{q_k}", 1))
                st.session_state[r_key] = fallback_a if fallback_a in ans_options_admin else 1
            if p_key not in st.session_state:
                st.session_state[p_key] = 2

        with st.form(key=f"admin_questions_form_{target_tid}"):
            for i in range(1, int(edit_max_q) + 1):
                q_k = f"Q{i}"
                r_key = f"ans_radio_{target_tid}_{q_k}"
                p_key = f"pts_{target_tid}_{q_k}"

                ac1, ac2, ac3 = st.columns([0.8, 3.2, 1.2])
                ac1.markdown(f"**{q_k}**" + (" 🔒" if i in spec_covered_qs else ""))
                ac2.radio(
                    f"{q_k} 正答",
                    options=ans_options_admin,
                    horizontal=True,
                    key=r_key,
                    label_visibility="collapsed"
                )

                if i in spec_covered_qs:
                    ac3.caption("特殊ルール配点")
                else:
                    ac3.number_input(
                        f"{q_k} 配点",
                        min_value=0,
                        max_value=100,
                        key=p_key,
                        label_visibility="collapsed"
                    )

            st.markdown("---")
            submitted_admin_cfg = st.form_submit_button(
                f"💾 TEST ID [{target_tid}] の設定を一括保存する",
                type="primary",
                use_container_width=True
            )

        edited_ans_dict = {}
        edited_pts_dict = {}
        for i in range(1, int(edit_max_q) + 1):
            q_k = f"Q{i}"
            r_key = f"ans_radio_{target_tid}_{q_k}"
            p_key = f"pts_{target_tid}_{q_k}"
            picked_a = int(st.session_state.get(r_key, 1))
            if picked_a not in ans_options_admin:
                picked_a = 1
            st.session_state[f"ans_{target_tid}_{q_k}"] = picked_a
            edited_ans_dict[q_k] = picked_a

            if i in spec_covered_qs:
                edited_pts_dict[q_k] = 0
            else:
                edited_pts_dict[q_k] = int(st.session_state.get(p_key, 2))

        normal_sum = sum(v for k, v in edited_pts_dict.items() if int(k.replace("Q", "")) not in spec_covered_qs)
        rule_sum = sum(get_rule_max_points(r) for r in current_rules)
        calc_total = normal_sum + rule_sum

        if calc_total == int(edit_total_score):
            st.success(f"✅ 配点合計: **{calc_total} 点**（設定満点 {edit_total_score} 点と一致しています）")
        else:
            st.warning(f"⚠️ 配点合計: **{calc_total} 点**（設定満点 {edit_total_score} 点と {calc_total - int(edit_total_score):+d} 点の差があります）")

        if submitted_admin_cfg:
            save_test_config(target_tid, int(edit_max_q), int(edit_total_score))
            save_sections_config(target_tid, edited_sections)
            save_answer_key(target_tid, edited_ans_dict)
            save_points_key(target_tid, edited_pts_dict)
            st.session_state[f"save_done_msg_{target_tid}"] = f"✅ TEST ID [{target_tid}] の設定を一括保存しました！"
            st.rerun()

        if f"save_done_msg_{target_tid}" in st.session_state:
            st.success(st.session_state.pop(f"save_done_msg_{target_tid}"))

    with tab_adm2:
        st.subheader("🗂️ 保存済み生徒採点データの確認・削除")
        df_adm = safe_read_csv(DATA_FILE)
        if not df_adm.empty:
            adm_tids = ["すべて"] + get_clean_unique_test_ids(df_adm)
            filter_tid = st.selectbox("表示する TEST ID で絞り込み", adm_tids, key="adm_filter_tid")

            df_view = df_adm.copy()
            df_view['TEST ID'] = df_view['TEST ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(2)
            if 'STUDENT ID' in df_view.columns:
                df_view['STUDENT ID'] = df_view['STUDENT ID'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True).str.zfill(4)

            if filter_tid != "すべて":
                df_view = df_view[df_view['TEST ID'] == filter_tid].copy()

            df_view.insert(0, '削除選択', False)
            disp_cols = [c for c in ['削除選択', '日時', 'TEST ID', 'STUDENT ID', '合計点', '_record_uid'] if c in df_view.columns]
            edited_df = st.data_editor(
                df_view[disp_cols],
                hide_index=True,
                use_container_width=True,
                disabled=[c for c in disp_cols if c != '削除選択'],
                key="adm_records_editor"
            )

            selected_uids = edited_df[edited_df['削除選択'] == True]['_record_uid'].tolist() if '_record_uid' in edited_df.columns else []
            if selected_uids:
                if st.button(f"🗑️ チェックした {len(selected_uids)} 件のデータを削除する", type="primary"):
                    delete_rows_from_csv(selected_uids)
                    clear_results_read_cache()
                    st.success(f"{len(selected_uids)} 件のデータを削除しました。")
                    st.rerun()

            st.markdown("---")
            st.markdown("##### ⚠️ TEST ID 単位での一括削除")
            del_tids = get_clean_unique_test_ids(df_adm)
            if del_tids:
                c_del1, c_del2 = st.columns([2, 1.5])
                target_del_tid = c_del1.selectbox("一括削除する TEST ID", del_tids, key="bulk_del_tid_sel")
                if c_del2.button(f"TEST ID [{target_del_tid}] の全データを削除", type="secondary", use_container_width=True):
                    cnt_del = delete_all_results_by_test_id(target_del_tid)
                    clear_results_read_cache()
                    st.success(f"TEST ID [{target_del_tid}] の生徒データ {cnt_del} 件をすべて削除しました。")
                    st.rerun()
        else:
            st.info("現在保存されている生徒の採点データはありません。")

    with tab_adm3:
        st.subheader("⚙️ システム基本設定・認証・年度リセット")
        c_sys1, c_sys2 = st.columns(2)
        with c_sys1:
            new_max_q = st.number_input("システム最大設問数上限", min_value=10, max_value=100, value=int(MAX_Q))
        with c_sys2:
            new_num_opts = st.number_input("マーク選択肢の最大番号（例: 9 または 0〜9の最大値）", min_value=4, max_value=10, value=int(NUM_OPTS))
        if st.button("システム上限設定を保存"):
            save_global_config(new_max_q, new_num_opts)
            st.success("システム上限設定を保存しました。")
            st.rerun()

        st.markdown("---")
        new_pass_val = st.text_input("教員用・管理者用 共通パスワード変更", value=shared_password, type="password")
        if st.button("パスワードを更新"):
            if new_pass_val.strip():
                save_password(new_pass_val.strip())
                st.success("パスワードを更新しました。")
            else:
                st.error("空のパスワードは設定できません。")

        st.markdown("---")
        new_api_val = st.text_input("Gemini API キー（模範解答自動読み取り用）", value=saved_gemini_key, type="password")
        if st.button("Gemini API キーを保存"):
            save_gemini_key(new_api_val.strip())
            st.success("Gemini API キーを保存しました。")

        st.markdown("---")
        st.subheader("🚨 年度更新用：全データ一括リセット")
        st.warning("すべての生徒採点データ・模範解答・配点・大問・特殊ルール設定を完全に消去します（パスワードとAPIキーは保持されます）。")
        confirm_reset = st.checkbox("本当にすべてのテスト設定と生徒成績データを削除することに同意します", key="confirm_full_reset")
        if st.button("🔥 全データを完全に初期化する", disabled=not confirm_reset):
            reset_all_academic_year_data()
            clear_results_read_cache()
            st.success("すべてのテスト設定と生徒成績データを初期化しました。")
            st.rerun()
