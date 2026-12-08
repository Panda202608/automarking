import os
import re
import glob
import json
import uuid
import unicodedata
from datetime import datetime, timezone, timedelta

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

# ==========================================
# 基本設定・ディレクトリ構成
# ==========================================
st.set_page_config(
    page_title="マークシート自動採点システム",
    page_icon="📝",
    layout="wide",
)

JST = timezone(timedelta(hours=9))

# Cloud Storage マウント先 (/app/data) を優先使用
DATA_DIR = "/app/data" if os.path.exists("/app/data") else "./data"
CONFIG_DIR = os.path.join(DATA_DIR, "configs")
RESULTS_DIR = os.path.join(DATA_DIR, "results")
PASSWORDS_FILE = os.path.join(DATA_DIR, "passwords.json")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CONFIG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

DEFAULT_TEACHER_PW = os.environ.get("TEACHER_PASSWORD", "teacher123")
DEFAULT_ADMIN_PW = os.environ.get("ADMIN_PASSWORD", "admin123")


# ==========================================
# 待機課金ゼロ化：無操作15分で通信遮断＋案内画面表示
# ==========================================
def inject_idle_disconnect_script(idle_minutes: int = 15):
    """
    操作がある間はタイマーをリセットし続け、
    無操作が idle_minutes 分続いた場合のみ WebSocket / fetch / XHR を遮断して
    再読み込みボタン付きの画面を表示する。
    """
    idle_ms = idle_minutes * 60 * 1000
    html_code = f"""
    <script>
    (function() {{
        const parentWin = window.parent;
        if (!parentWin || parentWin.__autoDisconnectInstalled) return;
        parentWin.__autoDisconnectInstalled = true;

        const IDLE_LIMIT_MS = {idle_ms};
        let lastActivity = Date.now();
        let isDisconnected = false;
        const activeSockets = new Set();

        const OrigWebSocket = parentWin.WebSocket;
        parentWin.WebSocket = function(url, protocols) {{
            if (isDisconnected) {{
                throw new Error("Session disconnected due to inactivity.");
            }}
            const ws = protocols ? new OrigWebSocket(url, protocols) : new OrigWebSocket(url);
            activeSockets.add(ws);
            ws.addEventListener("close", () => activeSockets.delete(ws));
            return ws;
        }};
        parentWin.WebSocket.prototype = OrigWebSocket.prototype;
        parentWin.WebSocket.OPEN = OrigWebSocket.OPEN;
        parentWin.WebSocket.CLOSED = OrigWebSocket.CLOSED;
        parentWin.WebSocket.CLOSING = OrigWebSocket.CLOSING;
        parentWin.WebSocket.CONNECTING = OrigWebSocket.CONNECTING;

        const origFetch = parentWin.fetch.bind(parentWin);
        parentWin.fetch = function(...args) {{
            if (isDisconnected) {{
                return Promise.reject(new Error("Session disconnected."));
            }}
            return origFetch(...args);
        }};

        const origXHROpen = parentWin.XMLHttpRequest.prototype.open;
        parentWin.XMLHttpRequest.prototype.open = function(...args) {{
            if (isDisconnected) {{
                throw new Error("Session disconnected.");
            }}
            return origXHROpen.apply(this, args);
        }};

        const resetTimer = () => {{
            if (!isDisconnected) {{
                lastActivity = Date.now();
            }}
        }};
        ["mousemove", "mousedown", "keydown", "touchstart", "scroll", "input"].forEach(evt => {{
            parentWin.document.addEventListener(evt, resetTimer, {{ passive: true }});
        }});

        function triggerDisconnect() {{
            if (isDisconnected) return;
            isDisconnected = true;

            activeSockets.forEach(ws => {{
                try {{ ws.close(1000, "Idle timeout"); }} catch (e) {{}}
            }});
            activeSockets.clear();

            const overlay = parentWin.document.createElement("div");
            overlay.style.cssText = `
                position: fixed; inset: 0; z-index: 999999;
                background: rgba(15, 23, 42, 0.92); color: #ffffff;
                display: flex; flex-direction: column; align-items: center; justify-content: center;
                font-family: sans-serif; text-align: center; padding: 24px;
            `;
            overlay.innerHTML = `
                <div style="max-width: 480px; background: #1e293b; padding: 32px; border-radius: 12px; border: 1px solid #334155;">
                    <h2 style="margin: 0 0 12px 0; font-size: 22px;">⏱️ 自動切断しました</h2>
                    <p style="margin: 0 0 24px 0; font-size: 15px; color: #cbd5e1; line-height: 1.6;">
                        {idle_minutes}分間操作がなかったため、サーバーとの接続を終了しました。<br>
                        続けて利用する場合は下のボタンを押してください。
                    </p>
                    <button onclick="window.location.reload()" style="
                        background: #2563eb; color: white; border: none; border-radius: 8px;
                        padding: 12px 28px; font-size: 16px; font-weight: bold; cursor: pointer;
                    ">再読み込みして再開する</button>
                </div>
            `;
            parentWin.document.body.appendChild(overlay);
        }}

        setInterval(() => {{
            if (!isDisconnected && (Date.now() - lastActivity >= IDLE_LIMIT_MS)) {{
                triggerDisconnect();
            }}
        }}, 10000);
    }})();
    </script>
    """
    components.html(html_code, height=0, width=0)


# ==========================================
# ユーティリティ・認証関数
# ==========================================
def normalize_answer(val) -> str:
    """全角英数字・記号を半角に統一し、前後の空白を除去する"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = unicodedata.normalize("NFKC", str(val)).strip()
    if s in ["", "未選択", "－", "-"]:
        return ""
    return s.upper()


def load_passwords() -> dict:
    if os.path.exists(PASSWORDS_FILE):
        try:
            with open(PASSWORDS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {
                    "teacher": data.get("teacher", DEFAULT_TEACHER_PW),
                    "admin": data.get("admin", DEFAULT_ADMIN_PW),
                }
        except Exception:
            pass
    return {"teacher": DEFAULT_TEACHER_PW, "admin": DEFAULT_ADMIN_PW}


def save_passwords(teacher_pw: str, admin_pw: str):
    with open(PASSWORDS_FILE, "w", encoding="utf-8") as f:
        json.dump({"teacher": teacher_pw, "admin": admin_pw}, f, ensure_ascii=False, indent=2)


# ==========================================
# テスト設定の読み込み・保存（キャッシュ付き）
# ==========================================
def _standardize_config_df(df: pd.DataFrame) -> pd.DataFrame:
    """日本語・英語どちらの列名CSVでも統一フォーマットに変換する"""
    col_map = {}
    for col in df.columns:
        c = str(col).strip().lower()
        if c in ["section", "大問", "だいもん"]:
            col_map[col] = "section"
        elif c in ["question_no", "q_no", "no", "問題番号", "設問", "番号"]:
            col_map[col] = "question_no"
        elif c in ["answer", "correct", "correct_answer", "正答", "正解", "解答"]:
            col_map[col] = "answer"
        elif c in ["points", "score", "point", "配点", "点数"]:
            col_map[col] = "points"
        elif c in ["choices", "options", "選択肢", "マーク欄"]:
            col_map[col] = "choices"

    df = df.rename(columns=col_map).copy()
    if "section" not in df.columns:
        df["section"] = "1"
    if "question_no" not in df.columns:
        df["question_no"] = [str(i + 1) for i in range(len(df))]
    if "answer" not in df.columns:
        df["answer"] = ""
    if "points" not in df.columns:
        df["points"] = 1
    if "choices" not in df.columns:
        df["choices"] = "0,1,2,3,4,5,6,7,8,9"

    df["section"] = df["section"].fillna("").astype(str)
    df["question_no"] = df["question_no"].fillna("").astype(str)
    df["answer"] = df["answer"].apply(normalize_answer)
    df["points"] = pd.to_numeric(df["points"], errors="coerce").fillna(0).astype(int)
    df["choices"] = df["choices"].fillna("0,1,2,3,4,5,6,7,8,9").astype(str)
    return df[["section", "question_no", "answer", "points", "choices"]]


@st.cache_data(ttl=60)
def list_available_tests() -> dict:
    """利用可能な TEST ID と設定ファイルパスの辞書を返す"""
    tests = {}
    patterns = [
        os.path.join(CONFIG_DIR, "test_config_*.csv"),
        os.path.join(DATA_DIR, "test_config_*.csv"),
    ]
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            fname = os.path.basename(path)
            m = re.match(r"test_config_(.+)\.csv$", fname)
            if m:
                tid = m.group(1)
                if tid not in tests:
                    tests[tid] = path
    return tests


@st.cache_data(ttl=60)
def load_test_config(test_id: str) -> pd.DataFrame:
    tests = list_available_tests()
    if test_id not in tests:
        return pd.DataFrame(columns=["section", "question_no", "answer", "points", "choices"])
    df = pd.read_csv(tests[test_id], dtype=str)
    return _standardize_config_df(df)


def save_test_config(test_id: str, df: pd.DataFrame):
    clean_id = re.sub(r"[^a-zA-Z0-9_\-]", "_", test_id.strip())
    std_df = _standardize_config_df(df)
    save_path = os.path.join(CONFIG_DIR, f"test_config_{clean_id}.csv")
    std_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    list_available_tests.clear()
    load_test_config.clear()


# ==========================================
# 成績データの個別保存・結合読み込み（同時保存消失ゼロ）
# ==========================================
def save_student_result(
    test_id: str,
    class_name: str,
    student_no: str,
    student_name: str,
    total_score: int,
    max_score: int,
    user_answers: dict,
    question_nos: list,
):
    """生徒1人・1提出につき1ファイルで保存し、同時提出での上書き消失を完全に防ぐ"""
    test_res_dir = os.path.join(RESULTS_DIR, test_id)
    os.makedirs(test_res_dir, exist_ok=True)

    now_str = datetime.now(JST).strftime("%Y%m%d_%H%M%S")
    submitted_at = datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
    safe_class = re.sub(r"[^a-zA-Z0-9_\-ぁ-んァ-ヶ一-龠]", "", str(class_name)) or "none"
    safe_no = re.sub(r"[^a-zA-Z0-9_\-]", "", str(student_no)) or "0"
    short_uid = uuid.uuid4().hex[:6]

    record = {
        "提出日時": submitted_at,
        "テストID": test_id,
        "クラス": str(class_name).strip(),
        "出席番号": str(student_no).strip(),
        "氏名": str(student_name).strip(),
        "得点": int(total_score),
        "満点": int(max_score),
    }
    for q_no in question_nos:
        record[f"Q{q_no}"] = user_answers.get(str(q_no), "")

    df_single = pd.DataFrame([record])
    filename = f"res_{safe_class}_{safe_no}_{now_str}_{short_uid}.csv"
    df_single.to_csv(os.path.join(test_res_dir, filename), index=False, encoding="utf-8-sig")


def load_all_results(test_id: str) -> pd.DataFrame:
    """個別保存された全生徒のCSVと、過去の統合CSVをすべて結合して返す"""
    dfs = []
    test_res_dir = os.path.join(RESULTS_DIR, test_id)
    if os.path.exists(test_res_dir):
        for fpath in sorted(glob.glob(os.path.join(test_res_dir, "*.csv"))):
            try:
                dfs.append(pd.read_csv(fpath, dtype=str))
            except Exception:
                continue

    for fpath in sorted(glob.glob(os.path.join(DATA_DIR, f"test_{test_id}_results*.csv"))):
        try:
            dfs.append(pd.read_csv(fpath, dtype=str))
        except Exception:
            continue

    if not dfs:
        return pd.DataFrame()

    merged = pd.concat(dfs, ignore_index=True)
    if "得点" in merged.columns:
        merged["得点"] = pd.to_numeric(merged["得点"], errors="coerce").fillna(0).astype(int)
    if "満点" in merged.columns:
        merged["満点"] = pd.to_numeric(merged["満点"], errors="coerce").fillna(0).astype(int)
    if "提出日時" in merged.columns:
        merged = merged.sort_values("提出日時", ascending=False).reset_index(drop=True)
    return merged


# ==========================================
# 画像認識（自動リサイズ軽量化＋四隅基準マーカー検出）
# ==========================================
def resize_image_if_needed(pil_img: Image.Image, max_width: int = 1200) -> np.ndarray:
    """高画質画像を横幅 max_width に縮小してメモリ・CPU負荷を抑える"""
    w, h = pil_img.size
    if w > max_width:
        new_h = int(h * (max_width / w))
        pil_img = pil_img.resize((max_width, new_h), Image.Resampling.LANCZOS)
    rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def recognize_marksheet(bgr_img: np.ndarray, config_df: pd.DataFrame) -> tuple[dict, bool, str]:
    """
    マークシート画像を解析して {question_no: 判定値} を返す。
    四隅の黒マーカーを検出して台形補正を行い、各設問のマーク領域の黒画素率を判定する。
    """
    try:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h_img, w_img = gray.shape
        img_area = h_img * w_img

        markers = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if img_area * 0.0002 < area < img_area * 0.02:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect = w / float(h)
                if 0.7 <= aspect <= 1.35:
                    fill_ratio = area / float(w * h)
                    if fill_ratio > 0.65:
                        markers.append((x + w / 2.0, y + h / 2.0))

        if len(markers) >= 4:
            pts = np.array(markers, dtype=np.float32)
            s = pts.sum(axis=1)
            diff = np.diff(pts, axis=1).flatten()
            tl = pts[np.argmin(s)]
            br = pts[np.argmax(s)]
            tr = pts[np.argmin(diff)]
            bl = pts[np.argmax(diff)]

            src_pts = np.array([tl, tr, br, bl], dtype=np.float32)
            dst_w, dst_h = 1000, 1400
            dst_pts = np.array(
                [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
                dtype=np.float32,
            )
            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(thresh, M, (dst_w, dst_h))
        else:
            warped = cv2.resize(thresh, (1000, 1400))

        total_q = len(config_df)
        if total_q == 0:
            return {}, False, "テスト設定が空です。"

        cols_per_sheet = 2 if total_q > 30 else 1
        rows_per_col = int(np.ceil(total_q / cols_per_sheet))

        top_y, bottom_y = 350, 1300
        row_h = (bottom_y - top_y) / max(rows_per_col, 1)

        recognized = {}
        for idx, row in config_df.iterrows():
            q_no = str(row["question_no"])
            choice_list = [c.strip() for c in str(row["choices"]).split(",") if c.strip()]
            if not choice_list or choice_list == ["number"]:
                choice_list = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

            col_idx = idx // rows_per_col
            row_idx = idx % rows_per_col

            if cols_per_sheet == 1:
                x_start, x_end = 220, 880
            else:
                x_start = 140 if col_idx == 0 else 560
                x_end = 470 if col_idx == 0 else 890

            y1 = int(top_y + row_idx * row_h + row_h * 0.15)
            y2 = int(top_y + (row_idx + 1) * row_h - row_h * 0.15)
            cell_w = (x_end - x_start) / len(choice_list)

            best_choice = ""
            best_ratio = 0.0
            for c_i, ch in enumerate(choice_list):
                x1 = int(x_start + c_i * cell_w + cell_w * 0.15)
                x2 = int(x_start + (c_i + 1) * cell_w - cell_w * 0.15)
                roi = warped[max(0, y1):min(1400, y2), max(0, x1):min(1000, x2)]
                if roi.size > 0:
                    black_ratio = cv2.countNonZero(roi) / float(roi.size)
                    if black_ratio > best_ratio:
                        best_ratio = black_ratio
                        best_choice = ch

            recognized[q_no] = best_choice if best_ratio >= 0.28 else ""

        msg = (
            "四隅のマーカーを検出して読み取りました。下のラジオボタンで内容を確認・修正してから送信してください。"
            if len(markers) >= 4
            else "画像を読み取りました（基準マーカーの一部が不明瞭なため、下のラジオボタンで必ず確認・修正してください）。"
        )
        return recognized, True, msg

    except Exception as e:
        return {}, False, f"画像解析中にエラーが発生しました（手入力で回答できます）: {e}"


# ==========================================
# 採点処理
# ==========================================
def grade_answers(config_df: pd.DataFrame, user_answers: dict) -> tuple[int, int, pd.DataFrame]:
    total_score = 0
    max_score = 0
    details = []

    for _, row in config_df.iterrows():
        q_no = str(row["question_no"])
        sec = str(row["section"])
        correct = normalize_answer(row["answer"])
        pts = int(row["points"])
        ans = normalize_answer(user_answers.get(q_no, ""))

        is_correct = (ans != "") and (ans == correct)
        earned = pts if is_correct else 0
        total_score += earned
        max_score += pts

        details.append({
            "大問": sec,
            "問題番号": q_no,
            "あなたの解答": ans if ans else "（未入力）",
            "正答": correct,
            "判定": "⭕" if is_correct else "❌",
            "得点": f"{earned} / {pts}",
        })

    return total_score, max_score, pd.DataFrame(details)


# ==========================================
# 画面1：生徒用（マークはラジオボタン ＋ 数字入力設問はExcel風）
# ==========================================
def render_student_view():
    st.header("📝 マークシート採点・提出（生徒用）")

    tests = list_available_tests()
    if not tests:
        st.warning("現在公開されているテスト設定がありません。先生にテスト設定の登録を依頼してください。")
        return

    col1, col2, col3, col4 = st.columns([2, 1, 1, 2])
    with col1:
        selected_test_id = st.selectbox("テストIDを選択", list(tests.keys()), key="stu_test_id")
    with col2:
        class_name = st.text_input("クラス（例: 3-1）", key="stu_class")
    with col3:
        student_no = st.text_input("出席番号（例: 15）", key="stu_no")
    with col4:
        student_name = st.text_input("氏名", key="stu_name")

    config_df = load_test_config(selected_test_id)
    if config_df.empty:
        st.error("テスト設定の読み込みに失敗しました。")
        return

    st.divider()

    # 画像アップロード（任意）：認識結果を下のラジオボタンに自動反映
    ocr_state_key = f"ocr_answers_{selected_test_id}"
    if ocr_state_key not in st.session_state:
        st.session_state[ocr_state_key] = {}

    with st.expander("📷 マークシートの写真から自動入力する（手入力のみの場合は開かなくてOK）", expanded=False):
        uploaded_file = st.file_uploader(
            "マークシートの画像をアップロード（JPG / PNG）",
            type=["jpg", "jpeg", "png"],
            key=f"uploader_{selected_test_id}",
        )
        if uploaded_file is not None:
            if st.button("画像を読み取って下の解答欄に反映する", type="secondary"):
                with st.spinner("画像を軽量化してマークを解析中..."):
                    pil_img = Image.open(uploaded_file)
                    bgr_img = resize_image_if_needed(pil_img, max_width=1200)
                    rec_dict, ok, msg = recognize_marksheet(bgr_img, config_df)
                    if ok:
                        st.session_state[ocr_state_key] = rec_dict
                        st.success(msg)
                    else:
                        st.warning(msg)

    st.subheader("🔘 解答入力（選択しても途中リロードは起きません）")
    st.caption("各問題のマークを選択し、一番下の「採点・保存する」ボタンを押してください。")

    prefilled = st.session_state.get(ocr_state_key, {})

    # マーク選択問題（ラジオボタン）と数値直接入力問題（choices == "number" の場合）を分離
    mark_rows = []
    num_rows = []
    for _, r in config_df.iterrows():
        c_raw = str(r["choices"]).strip().lower()
        if c_raw in ["number", "num", "数値", "数字"]:
            num_rows.append(r)
        else:
            mark_rows.append(r)

    # 【重要】st.form で囲むことでラジオボタンを1問押すたびのリロードを完全に防止
    with st.form(key=f"student_radio_form_{selected_test_id}"):
        radio_selections = {}
        current_sec = None

        for r in mark_rows:
            sec = str(r["section"])
            q_no = str(r["question_no"])
            pts = int(r["points"])
            choice_list = [normalize_answer(c) for c in str(r["choices"]).split(",") if c.strip()]
            if not choice_list:
                choice_list = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]

            if sec != current_sec:
                st.markdown(f"#### ■ 大問 {sec}")
                current_sec = sec

            options = ["未選択"] + choice_list
            rec_val = normalize_answer(prefilled.get(q_no, ""))
            default_idx = options.index(rec_val) if rec_val in options else 0

            radio_selections[q_no] = st.radio(
                f"第 {q_no} 問（{pts}点）",
                options=options,
                index=default_idx,
                horizontal=True,
                format_func=lambda x: "－" if x == "未選択" else x,
                key=f"radio_{selected_test_id}_{q_no}",
            )

        # 数値直接入力の設問が設定されている場合のみ Excel風テーブルを表示
        edited_num_df = None
        if num_rows:
            st.markdown("#### ■ 数字入力問題（Excelのように連続入力できます）")
            num_input_list = []
            for r in num_rows:
                q_no = str(r["question_no"])
                num_input_list.append({
                    "大問": str(r["section"]),
                    "問題番号": q_no,
                    "配点": int(r["points"]),
                    "あなたの解答": prefilled.get(q_no, ""),
                })
            edited_num_df = st.data_editor(
                pd.DataFrame(num_input_list),
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                column_config={
                    "大問": st.column_config.TextColumn("大問", disabled=True, width="small"),
                    "問題番号": st.column_config.TextColumn("問題番号", disabled=True, width="small"),
                    "配点": st.column_config.NumberColumn("配点", disabled=True, width="small"),
                    "あなたの解答": st.column_config.TextColumn("数字を入力（全角自動変換）", width="medium"),
                },
                key=f"num_editor_{selected_test_id}",
            )

        st.divider()
        submitted = st.form_submit_button(
            "✅ この内容で採点・保存する",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        if not class_name.strip() or not student_no.strip() or not student_name.strip():
            st.error("⚠️ 「クラス」「出席番号」「氏名」をすべて入力してから送信してください。")
            return

        user_answers = {}
        for q_no, val in radio_selections.items():
            user_answers[q_no] = normalize_answer(val)

        if edited_num_df is not None:
            for _, r in edited_num_df.iterrows():
                user_answers[str(r["問題番号"])] = normalize_answer(r["あなたの解答"])

        total_score, max_score, detail_df = grade_answers(config_df, user_answers)

        try:
            save_student_result(
                test_id=selected_test_id,
                class_name=class_name,
                student_no=student_no,
                student_name=student_name,
                total_score=total_score,
                max_score=max_score,
                user_answers=user_answers,
                question_nos=config_df["question_no"].tolist(),
            )
            st.success(f"🎉 提出・保存が完了しました！　得点： **{total_score} 点 / {max_score} 点**")
            st.dataframe(detail_df, use_container_width=True, hide_index=True)
        except Exception as e:
            st.error(f"保存中にエラーが発生しました。もう一度「採点・保存する」を押してください: {e}")


# ==========================================
# 画面2：教員用（成績集計・グラフ・CSV入出力）
# ==========================================
def render_teacher_view():
    st.header("📊 成績集計・確認（教員用）")

    pws = load_passwords()
    if not st.session_state.get("teacher_authed", False):
        pw_input = st.text_input("教員用パスワードを入力", type="password", key="teacher_pw_input")
        if st.button("ログイン", key="teacher_login_btn"):
            if pw_input == pws["teacher"] or pw_input == pws["admin"]:
                st.session_state["teacher_authed"] = True
                st.rerun()
            else:
                st.error("パスワードが違います。")
        return

    tests = list_available_tests()
    if not tests:
        st.info("登録されているテスト設定がありません。「管理者用」からテスト設定を作成してください。")
        return

    selected_test_id = st.selectbox("集計するテストIDを選択", list(tests.keys()), key="tea_test_id")
    results_df = load_all_results(selected_test_id)

    if results_df.empty:
        st.info("このテストIDの提出データはまだありません。")
    else:
        classes = ["すべて"] + sorted(results_df["クラス"].dropna().unique().tolist()) if "クラス" in results_df.columns else ["すべて"]
        sel_class = st.selectbox("クラスで絞り込み", classes, key="tea_class_filter")

        filtered_df = results_df.copy()
        if sel_class != "すべて":
            filtered_df = filtered_df[filtered_df["クラス"] == sel_class]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("提出件数", f"{len(filtered_df)} 件")
        if "得点" in filtered_df.columns and len(filtered_df) > 0:
            m2.metric("平均点", f"{filtered_df['得点'].mean():.1f} 点")
            m3.metric("最高点", f"{filtered_df['得点'].max()} 点")
            m4.metric("最低点", f"{filtered_df['得点'].min()} 点")

        if "得点" in filtered_df.columns and len(filtered_df) > 0:
            fig = px.histogram(filtered_df, x="得点", nbins=15, title="得点分布", color_discrete_sequence=["#2563eb"])
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("生徒別 成績一覧")
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        csv_bytes = filtered_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        now_tag = datetime.now(JST).strftime("%Y%m%d_%H%M")
        st.download_button(
            label="📥 成績一覧をCSVでダウンロード",
            data=csv_bytes,
            file_name=f"test_{selected_test_id}_results_{now_tag}.csv",
            mime="text/csv",
        )

    st.divider()
    with st.expander("📤 既存の成績CSVをインポートする（バックアップ復元用）"):
        imp_file = st.file_uploader("成績CSVファイルを選択", type=["csv"], key="tea_import_csv")
        if imp_file is not None and st.button("成績データをインポート", key="tea_import_btn"):
            try:
                imp_df = pd.read_csv(imp_file, dtype=str)
                test_res_dir = os.path.join(RESULTS_DIR, selected_test_id)
                os.makedirs(test_res_dir, exist_ok=True)
                save_name = f"imported_{datetime.now(JST).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.csv"
                imp_df.to_csv(os.path.join(test_res_dir, save_name), index=False, encoding="utf-8-sig")
                st.success(f"{len(imp_df)} 件の成績データをインポートしました。")
                st.rerun()
            except Exception as e:
                st.error(f"インポートに失敗しました: {e}")


# ==========================================
# 画面3：管理者用（正答・配点などの数字入力はExcel風表で一括編集）
# ==========================================
def render_admin_view():
    st.header("⚙️ テスト設定・システム管理（管理者用）")

    pws = load_passwords()
    if not st.session_state.get("admin_authed", False):
        pw_input = st.text_input("管理者用パスワードを入力", type="password", key="admin_pw_input")
        if st.button("ログイン", key="admin_login_btn"):
            if pw_input == pws["admin"]:
                st.session_state["admin_authed"] = True
                st.rerun()
            else:
                st.error("管理者パスワードが違います。")
        return

    tab1, tab2, tab3 = st.tabs(["📝 テスト設定の編集・新規作成（Excel風入力）", "📂 CSVインポート / エクスポート", "🔑 パスワード設定"])

    with tab1:
        tests = list_available_tests()
        mode = st.radio("操作を選択", ["既存テストを編集", "新規テストを作成"], horizontal=True)

        if mode == "既存テストを編集" and tests:
            target_id = st.selectbox("編集するテストID", list(tests.keys()), key="adm_edit_id")
            base_df = load_test_config(target_id)
        else:
            target_id = st.text_input("新しいテストID（半角英数字・例: 2026_mock_01）", key="adm_new_id")
            q_count = st.number_input("初期問題数", min_value=1, max_value=150, value=20, key="adm_q_count")
            base_df = pd.DataFrame({
                "section": ["1"] * int(q_count),
                "question_no": [str(i + 1) for i in range(int(q_count))],
                "answer": [""] * int(q_count),
                "points": [2] * int(q_count),
                "choices": ["0,1,2,3,4,5,6,7,8,9"] * int(q_count),
            })

        st.caption(
            "Excelのようにセルをクリックして正答や配点の数字を連続入力できます（選択肢列に「number」と入れると生徒側も数字入力欄になります）。"
        )
        with st.form("admin_config_form"):
            edited_cfg = st.data_editor(
                base_df,
                use_container_width=True,
                num_rows="dynamic",
                hide_index=True,
                column_config={
                    "section": st.column_config.TextColumn("大問"),
                    "question_no": st.column_config.TextColumn("問題番号"),
                    "answer": st.column_config.TextColumn("正答（半角自動変換）"),
                    "points": st.column_config.NumberColumn("配点", min_value=0, step=1),
                    "choices": st.column_config.TextColumn("選択肢（カンマ区切り / 数字入力は number）"),
                },
            )
            save_cfg_btn = st.form_submit_button("💾 テスト設定を保存する", type="primary")

        if save_cfg_btn:
            if not target_id.strip():
                st.error("テストIDを入力してください。")
            else:
                save_test_config(target_id, edited_cfg)
                st.success(f"テストID「{target_id}」の設定を保存しました！")

    with tab2:
        tests = list_available_tests()
        if tests:
            exp_id = st.selectbox("CSV出力するテストID", list(tests.keys()), key="adm_exp_id")
            exp_df = load_test_config(exp_id)
            st.download_button(
                label=f"📥 test_config_{exp_id}.csv をダウンロード",
                data=exp_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig"),
                file_name=f"test_config_{exp_id}.csv",
                mime="text/csv",
            )

        st.divider()
        st.subheader("CSVからテスト設定を読み込む")
        imp_tid = st.text_input("登録先のテストID（例: 01）", key="adm_imp_tid")
        imp_cfg_file = st.file_uploader("テスト設定CSVファイルを選択", type=["csv"], key="adm_imp_file")
        if imp_cfg_file is not None and st.button("CSVを反映して保存", key="adm_imp_btn"):
            if not imp_tid.strip():
                st.error("登録先のテストIDを入力してください。")
            else:
                try:
                    raw_df = pd.read_csv(imp_cfg_file, dtype=str)
                    save_test_config(imp_tid, raw_df)
                    st.success(f"テストID「{imp_tid}」として設定をインポートしました。")
                except Exception as e:
                    st.error(f"CSV読み込みエラー: {e}")

    with tab3:
        with st.form("pw_change_form"):
            new_t_pw = st.text_input("新しい教員用パスワード", value=pws["teacher"])
            new_a_pw = st.text_input("新しい管理者用パスワード", value=pws["admin"])
            if st.form_submit_button("パスワードを更新"):
                save_passwords(new_t_pw.strip(), new_a_pw.strip())
                st.success("パスワードを更新しました。")


# ==========================================
# メインナビゲーション
# ==========================================
def main():
    inject_idle_disconnect_script(idle_minutes=15)

    with st.sidebar:
        st.title("メニュー")
        mode = st.radio(
            "モード選択",
            ["生徒用（採点・提出）", "教員用（成績集計）", "管理者用（テスト設定）"],
            key="nav_mode",
        )
        st.divider()
        st.caption("※ 15分間操作がないと課金防止のため自動切断されます。")

    if mode == "生徒用（採点・提出）":
        render_student_view()
    elif mode == "教員用（成績集計）":
        render_teacher_view()
    else:
        render_admin_view()


if __name__ == "__main__":
    main()
