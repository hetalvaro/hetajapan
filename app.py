import json
import os
import random
import sqlite3
import string
from datetime import datetime
from flask import Flask, Response, g, jsonify, render_template, request
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import DefaultCredentialsError
from google.cloud import texttospeech

app = Flask(__name__)
DATABASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vocab_dojo.db")


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(error):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = sqlite3.connect(DATABASE)
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS groups (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            invite_code TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cards (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            group_id INTEGER NOT NULL,
            creator_name TEXT NOT NULL,
            japanese TEXT NOT NULL,
            reading TEXT NOT NULL,
            meaning TEXT NOT NULL,
            custom_voice_url TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (group_id) REFERENCES groups (id)
        );

        CREATE TABLE IF NOT EXISTS sentences (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            card_id INTEGER NOT NULL,
            jp_sentence TEXT NOT NULL,
            zh_sentence TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'manual',
            created_at TEXT NOT NULL,
            FOREIGN KEY (card_id) REFERENCES cards (id)
        );
        """
    )

    # 若尚無任何群組，建立示範群組與範例單字卡
    count = db.execute("SELECT COUNT(*) FROM groups").fetchone()[0]
    if count == 0:
        now = datetime.now().isoformat(timespec="seconds")
        db.execute(
            "INSERT INTO groups (name, invite_code, created_at) VALUES (?, ?, ?)",
            ("黑搭魅力不可黨", "HTJP701", now),
        )
        group_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]

        sample_cards = [
            (
                "雰囲気",
                "ふんいき",
                "氣氛、氛圍",
                "このカフェは落ち着いた雰囲気ですね。",
                "這間咖啡廳的氣氛很讓人放鬆呢。",
                "ai",
            ),
            (
                "頑張る",
                "がんばる",
                "加油、努力撐下去",
                "今日も無理せず頑張ろう！",
                "今天也不要勉強，一起加油吧！",
                "manual",
            ),
        ]
        for jp, rd, mg, ex_jp, ex_zh, src in sample_cards:
            db.execute(
                """
                INSERT INTO cards (group_id, creator_name, japanese, reading, meaning, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (group_id, "組長", jp, rd, mg, now),
            )
            card_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]
            db.execute(
                """
                INSERT INTO sentences (card_id, jp_sentence, zh_sentence, source, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (card_id, ex_jp, ex_zh, src, now),
            )
    else:
        db.execute(
            "UPDATE groups SET name = ? WHERE invite_code = ?",
            ("黑搭魅力不可黨", "HTJP701"),
        )

    db.commit()
    db.close()


def generate_invite_code(length=6):
    chars = string.ascii_uppercase + string.digits
    return "".join(random.choices(chars, k=length))


def ai_generate_sentence_logic(japanese: str, reading: str, meaning: str):
    """
    若有設定 GEMINI_API_KEY 則呼叫 Gemini API 生成自然日文例句；
    否則回傳本地範例句，方便無金鑰時直接測試流程。
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            import requests

            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.5-flash:generateContent?key={api_key}"
            )
            prompt = (
                f"請針對日文單字「{japanese}」（讀音：{reading}，意思：{meaning}），"
                "寫出一句自然、實用的日常日文例句與繁體中文翻譯。"
                '請嚴格只回傳 JSON 格式，不要加 markdown 標記：{"jp": "...", "zh": "..."}'
            )
            resp = requests.post(
                url,
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=12,
            )
            resp.raise_for_status()
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            data = json.loads(text)
            if data.get("jp") and data.get("zh"):
                return {"jp": data["jp"], "zh": data["zh"], "mode": "gemini"}
        except Exception as e:
            app.logger.warning(f"Gemini 造句改用本地備援: {e}")

    # 離線／無金鑰時的示範造句
    return {
        "jp": f"今日は「{japanese}」を使って練習しています。",
        "zh": f"今天正在練習使用「{japanese}」（{meaning}）這個詞。",
        "mode": "mock",
    }


def ai_generate_word_info_logic(japanese: str):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("尚未設定 GEMINI_API_KEY，無法自動查詢讀音與中文意思。")

    try:
        import requests
    except ImportError as exc:
        raise RuntimeError("缺少 requests 套件，無法查詢 Gemini。") from exc

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
    )
    prompt = (
        f"請查詢日文單字「{japanese}」的常見假名讀音與繁體中文意思。"
        "若有多個常見意思，請用頓號簡短列出。"
        '只回傳 JSON，不要附加說明或 Markdown：{"reading": "...", "meaning": "..."}'
    )
    try:
        response = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=12,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        app.logger.warning("Gemini 單字查詢失敗: %s", exc)
        raise RuntimeError("Gemini 查詢失敗，請稍後再試。") from exc

    try:
        text = response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Gemini 回傳格式無法辨識，請稍後再試。") from exc

    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Gemini 未回傳有效的讀音與意思資料，請稍後再試。") from exc

    reading_value = data.get("reading") if isinstance(data, dict) else None
    meaning_value = data.get("meaning") if isinstance(data, dict) else None
    reading = reading_value.strip() if isinstance(reading_value, str) else ""
    meaning = meaning_value.strip() if isinstance(meaning_value, str) else ""
    if not reading or not meaning:
        raise RuntimeError("Gemini 未提供完整的讀音與意思，請稍後再試。")
    return {"reading": reading, "meaning": meaning}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/groups", methods=["GET"])
def list_groups():
    db = get_db()
    rows = db.execute("SELECT id, name, invite_code, created_at FROM groups ORDER BY id DESC").fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/groups", methods=["POST"])
def create_group():
    data = request.get_json(force=True)
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "請輸入群組名稱"}), 400

    db = get_db()
    now = datetime.now().isoformat(timespec="seconds")
    for _ in range(10):
        code = generate_invite_code()
        try:
            db.execute(
                "INSERT INTO groups (name, invite_code, created_at) VALUES (?, ?, ?)",
                (name, code, now),
            )
            db.commit()
            row = db.execute(
                "SELECT id, name, invite_code, created_at FROM groups WHERE invite_code = ?",
                (code,),
            ).fetchone()
            return jsonify(dict(row)), 201
        except sqlite3.IntegrityError:
            continue

    return jsonify({"error": "無法產生邀請碼，請重試"}), 500


@app.route("/api/groups/join", methods=["POST"])
def join_group():
    data = request.get_json(force=True)
    code = (data.get("invite_code") or "").strip().upper()
    if not code:
        return jsonify({"error": "請輸入邀請碼"}), 400

    db = get_db()
    row = db.execute(
        "SELECT id, name, invite_code, created_at FROM groups WHERE invite_code = ?",
        (code,),
    ).fetchone()
    if not row:
        return jsonify({"error": "找不到此邀請碼對應的群組"}), 404

    return jsonify(dict(row))


@app.route("/api/groups/<int:group_id>/cards", methods=["GET"])
def get_group_cards(group_id):
    db = get_db()
    card_rows = db.execute(
        """
        SELECT id, group_id, creator_name, japanese, reading, meaning, custom_voice_url, created_at
        FROM cards
        WHERE group_id = ?
        ORDER BY id DESC
        """,
        (group_id,),
    ).fetchall()

    result = []
    for c in card_rows:
        card_dict = dict(c)
        s_rows = db.execute(
            """
            SELECT id, card_id, jp_sentence, zh_sentence, source, created_at
            FROM sentences
            WHERE card_id = ?
            ORDER BY id ASC
            """,
            (c["id"],),
        ).fetchall()
        card_dict["sentences"] = [dict(s) for s in s_rows]
        result.append(card_dict)

    return jsonify(result)


@app.route("/api/groups/<int:group_id>/cards", methods=["POST"])
def create_card(group_id):
    data = request.get_json(force=True)
    role = data.get("role", "leader")
    if role != "leader":
        return jsonify({"error": "目前為組員身分，只有組長可以新增單字卡片"}), 403

    japanese = (data.get("japanese") or "").strip()
    reading = (data.get("reading") or "").strip()
    meaning = (data.get("meaning") or "").strip()
    custom_voice_url = (data.get("custom_voice_url") or "").strip()
    creator_name = (data.get("creator_name") or "組長").strip()
    initial_sentences = data.get("sentences") or []

    if not japanese or not meaning:
        return jsonify({"error": "日文單字與中文意思為必填"}), 400

    db = get_db()
    now = datetime.now().isoformat(timespec="seconds")
    db.execute(
        """
        INSERT INTO cards (group_id, creator_name, japanese, reading, meaning, custom_voice_url, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (group_id, creator_name, japanese, reading or japanese, meaning, custom_voice_url, now),
    )
    card_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]

    for s in initial_sentences:
        jp_s = (s.get("jp_sentence") or "").strip()
        zh_s = (s.get("zh_sentence") or "").strip()
        src = s.get("source") if s.get("source") in ("ai", "manual") else "manual"
        if jp_s:
            db.execute(
                """
                INSERT INTO sentences (card_id, jp_sentence, zh_sentence, source, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (card_id, jp_s, zh_s, src, now),
            )

    db.commit()
    return jsonify({"id": card_id, "message": "單字卡已建立"}), 201


@app.route("/api/cards/<int:card_id>/sentences", methods=["POST"])
def add_sentence(card_id):
    data = request.get_json(force=True)
    role = data.get("role", "leader")
    if role != "leader":
        return jsonify({"error": "只有組長可以新增例句"}), 403

    jp_sentence = (data.get("jp_sentence") or "").strip()
    zh_sentence = (data.get("zh_sentence") or "").strip()
    source = data.get("source") if data.get("source") in ("ai", "manual") else "manual"

    if not jp_sentence:
        return jsonify({"error": "請輸入日文例句"}), 400

    db = get_db()
    now = datetime.now().isoformat(timespec="seconds")
    db.execute(
        """
        INSERT INTO sentences (card_id, jp_sentence, zh_sentence, source, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (card_id, jp_sentence, zh_sentence, source, now),
    )
    db.commit()
    s_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]
    return jsonify({"id": s_id, "jp_sentence": jp_sentence, "zh_sentence": zh_sentence, "source": source}), 201


@app.route("/api/cards/<int:card_id>", methods=["PATCH"])
def update_card(card_id):
    data = request.get_json(force=True)
    if data.get("role") != "leader":
        return jsonify({"error": "只有組長可以編輯單字卡片"}), 403

    japanese = (data.get("japanese") or "").strip()
    reading = (data.get("reading") or "").strip()
    meaning = (data.get("meaning") or "").strip()
    custom_voice_url = (data.get("custom_voice_url") or "").strip()
    sentences = data.get("sentences")

    if not japanese or not meaning:
        return jsonify({"error": "日文單字與中文意思為必填"}), 400

    db = get_db()
    card = db.execute("SELECT id FROM cards WHERE id = ?", (card_id,)).fetchone()
    if not card:
        return jsonify({"error": "找不到此單字卡"}), 404

    db.execute(
        """
        UPDATE cards
        SET japanese = ?, reading = ?, meaning = ?, custom_voice_url = ?
        WHERE id = ?
        """,
        (japanese, reading or japanese, meaning, custom_voice_url, card_id),
    )

    if isinstance(sentences, list):
        for sentence in sentences:
            sentence_id = sentence.get("id")
            jp_sentence = (sentence.get("jp_sentence") or "").strip()
            zh_sentence = (sentence.get("zh_sentence") or "").strip()
            if not sentence_id or not jp_sentence:
                continue
            db.execute(
                """
                UPDATE sentences
                SET jp_sentence = ?, zh_sentence = ?
                WHERE id = ? AND card_id = ?
                """,
                (jp_sentence, zh_sentence, sentence_id, card_id),
            )

    db.commit()
    return jsonify({"message": "單字卡已更新"})


@app.route("/api/cards/<int:card_id>", methods=["DELETE"])
def delete_card(card_id):
    data = request.get_json(force=True)
    if data.get("role") != "leader":
        return jsonify({"error": "只有組長可以刪除單字卡片"}), 403

    db = get_db()
    card = db.execute("SELECT id FROM cards WHERE id = ?", (card_id,)).fetchone()
    if not card:
        return jsonify({"error": "找不到此單字卡"}), 404

    db.execute("DELETE FROM sentences WHERE card_id = ?", (card_id,))
    db.execute("DELETE FROM cards WHERE id = ?", (card_id,))
    db.commit()
    return jsonify({"message": "單字卡已刪除"})


@app.route("/api/ai/sentence", methods=["POST"])
def ai_sentence():
    data = request.get_json(force=True)
    japanese = (data.get("japanese") or "").strip()
    reading = (data.get("reading") or "").strip()
    meaning = (data.get("meaning") or "").strip()
    if not japanese:
        return jsonify({"error": "請先輸入日文單字"}), 400

    out = ai_generate_sentence_logic(japanese, reading, meaning)
    return jsonify(out)


@app.route("/api/ai/word-info", methods=["POST"])
def ai_word_info():
    data = request.get_json(force=True)
    japanese = (data.get("japanese") or "").strip()
    if not japanese:
        return jsonify({"error": "請先輸入日文單字"}), 400
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return jsonify({"error": "尚未設定 GEMINI_API_KEY，無法自動查詢讀音與中文意思。"}), 503

    try:
        return jsonify(ai_generate_word_info_logic(japanese))
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 502


@app.route("/api/tts/custom-voice", methods=["POST"])
def custom_voice_hook():
    """
    自製聲線擴充接口：
    之後若接上自製聲線（例如 GPT-SoVITS / Fish Audio / ElevenLabs），
    可在此接收 text 與 voice_profile，回傳生成的音檔網址 audio_url。
    """
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    voice_profile = (data.get("voice_profile") or "default_custom").strip()
    return jsonify(
        {
            "status": "placeholder",
            "message": f"已收到自製聲線請求（聲線：{voice_profile}，文字：{text}）。目前使用瀏覽器日文語音，接上自製聲線後可回傳音檔 URL。",
            "audio_url": "",
        }
    )


@app.route("/api/tts/google", methods=["POST"])
def google_text_to_speech():
    data = request.get_json(force=True)
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "請輸入要朗讀的日文"}), 400

    try:
        client = texttospeech.TextToSpeechClient()
        response = client.synthesize_speech(
            input=texttospeech.SynthesisInput(text=text),
            voice=texttospeech.VoiceSelectionParams(
                language_code="ja-JP",
                name="ja-JP-Neural2-B",
            ),
            audio_config=texttospeech.AudioConfig(
                audio_encoding=texttospeech.AudioEncoding.MP3,
                speaking_rate=0.95,
            ),
        )
    except DefaultCredentialsError as exc:
        app.logger.warning("Google TTS credentials are unavailable: %s", exc)
        return jsonify({"error": "尚未設定 Google Cloud 認證，無法使用 Google 語音。"}), 503
    except GoogleAPIError as exc:
        app.logger.warning("Google TTS request failed: %s", exc)
        return jsonify({"error": "Google 語音服務目前無法使用，請稍後再試。"}), 502

    return Response(response.audio_content, mimetype="audio/mpeg")


if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=True)