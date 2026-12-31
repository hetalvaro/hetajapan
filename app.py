import json
import os
import random
import re
import string
from datetime import datetime
from flask import Flask, Response, g, jsonify, render_template, request
from google.api_core.exceptions import GoogleAPIError
from google.auth.exceptions import DefaultCredentialsError
from google.cloud import texttospeech
from pykakasi import kakasi
from supabase import create_client

app = Flask(__name__)
japanese_kakasi = kakasi()
kanji_pattern = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def get_db():
    if "supabase" not in g:
        url = os.environ.get("SUPABASE_URL", "").strip()
        key = os.environ.get("SUPABASE_KEY", "").strip()
        if not url or not key:
            raise RuntimeError(
                "請設定 SUPABASE_URL 與 SUPABASE_KEY 環境變數。"
            )
        g.supabase = create_client(url, key)
    return g.supabase


def init_db():
    """Supabase tables are initialized in the Supabase dashboard."""


def generate_invite_code(length=6):
    chars = string.ascii_uppercase + string.digits
    return "".join(random.choices(chars, k=length))


def japanese_sentence_parts(sentence: str):
    return [
        {
            "text": item["orig"],
            "reading": item["hira"]
            if item["orig"] != item["hira"] and kanji_pattern.search(item["orig"])
            else "",
        }
        for item in japanese_kakasi.convert(sentence)
    ]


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


def ai_translate_sentence_logic(japanese: str):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("尚未設定 GEMINI_API_KEY，無法自動翻譯例句。")

    import requests

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.5-flash:generateContent?key={api_key}"
    )
    prompt = (
        f"請將以下日文例句翻譯成自然、忠實的繁體中文：\n{japanese}\n"
        '只回傳 JSON，不要附加說明或 Markdown：{"translation": "..."}'
    )
    try:
        response = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=12,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        app.logger.warning("Gemini 例句翻譯失敗: %s", exc)
        raise RuntimeError("Gemini 翻譯失敗，請稍後再試。") from exc

    try:
        text = response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        data = json.loads(text)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Gemini 回傳的翻譯格式無法辨識，請稍後再試。") from exc

    translation = data.get("translation") if isinstance(data, dict) else None
    if not isinstance(translation, str) or not translation.strip():
        raise RuntimeError("Gemini 未回傳有效的繁體中文翻譯，請稍後再試。")
    return {"translation": translation.strip()}


JLPT_LEVELS = {"N5", "N4", "N3", "N2", "N1", "未分類"}
CARD_TYPES = {"word", "grammar"}


def normalize_card_type(value):
    return value if value in CARD_TYPES else "word"


def normalize_jlpt_level(value):
    if not isinstance(value, str):
        return "未分類"
    value = value.strip().upper()
    if value in JLPT_LEVELS:
        return value
    match = re.search(r"\b(N[1-5])\b", value)
    return match.group(1) if match else "未分類"


def ai_generate_word_info_logic(japanese: str, card_type: str = "word"):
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
    if card_type == "grammar":
        prompt = (
            f"請分析日語語法「{japanese}」。"
            "提供：常見假名讀音（若語法本身沒有讀音可回傳空字串）、繁體中文意思、"
            "以及最適合的 JLPT 等級。"
            "等級只能是 N5、N4、N3、N2、N1 或未分類；遇到無法可靠判定時回傳未分類。"
            "只回傳 JSON，不要附加說明或 Markdown："
            '{"reading":"...","meaning":"...","jlpt_level":"..."}'
        )
    else:
        prompt = (
            f"請查詢日文單字「{japanese}」的常見假名讀音與繁體中文意思，"
            "並判斷最適合的 JLPT 等級。"
            "若有多個常見意思，請用頓號簡短列出。"
            "等級只能是 N5、N4、N3、N2、N1 或未分類；遇到無法可靠判定時回傳未分類。"
            '只回傳 JSON，不要附加說明或 Markdown：'
            '{"reading":"...","meaning":"...","jlpt_level":"..."}'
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
    level_value = data.get("jlpt_level") if isinstance(data, dict) else None
    reading = reading_value.strip() if isinstance(reading_value, str) else ""
    meaning = meaning_value.strip() if isinstance(meaning_value, str) else ""
    jlpt_level = normalize_jlpt_level(level_value.strip().upper() if isinstance(level_value, str) else "")
    if card_type == "word" and (not reading or not meaning):
        raise RuntimeError("Gemini 未提供完整的讀音與意思，請稍後再試。")
    if not meaning:
        raise RuntimeError("Gemini 未提供完整的中文意思，請稍後再試。")
    return {"reading": reading, "meaning": meaning, "jlpt_level": jlpt_level}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/groups", methods=["GET"])
def list_groups():
    db = get_db()
    response = (
        db.table("groups")
        .select("id,name,invite_code,created_at")
        .order("id", desc=True)
        .execute()
    )
    return jsonify(response.data)


@app.route("/api/groups", methods=["POST"])
def create_group():
    data = request.get_json(force=True)
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"error": "請輸入群組名稱"}), 400

    db = get_db()
    now = datetime.now().isoformat(timespec="seconds")
    last_error = None
    for _ in range(10):
        code = generate_invite_code()
        try:
            response = (
                db.table("groups")
                .insert({"name": name, "invite_code": code, "created_at": now})
                .execute()
            )
            if response.data:
                return jsonify(response.data[0]), 201
        except Exception as exc:
            last_error = exc
            app.logger.warning("Supabase create group failed: %s", exc)
            if "row-level security" in str(exc).lower():
                break
            continue

    if last_error and "row-level security" in str(last_error).lower():
        return jsonify({"error": "Supabase 寫入權限不足（RLS）。請設定 groups 的 INSERT policy。"}), 503
    return jsonify({"error": "無法建立群組，請確認 Supabase 連線與 groups 表格。"}), 500


@app.route("/api/groups/join", methods=["POST"])
def join_group():
    data = request.get_json(force=True)
    code = (data.get("invite_code") or "").strip().upper()
    if not code:
        return jsonify({"error": "請輸入邀請碼"}), 400

    db = get_db()
    response = (
        db.table("groups")
        .select("id,name,invite_code,created_at")
        .eq("invite_code", code)
        .limit(1)
        .execute()
    )
    if not response.data:
        return jsonify({"error": "找不到此邀請碼對應的群組"}), 404

    return jsonify(response.data[0])


@app.route("/api/groups/<int:group_id>/cards", methods=["GET"])
def get_group_cards(group_id):
    db = get_db()
    cards_response = (
        db.table("cards")
        .select("id,group_id,creator_name,japanese,reading,meaning,custom_voice_url,card_type,jlpt_level,created_at")
        .eq("group_id", group_id)
        .order("id", desc=True)
        .execute()
    )

    result = []
    for card in cards_response.data:
        card_dict = dict(card)
        sentences_response = (
            db.table("sentences")
            .select("id,card_id,jp_sentence,zh_sentence,source,created_at")
            .eq("card_id", card["id"])
            .order("id", desc=False)
            .execute()
        )
        card_dict["sentences"] = [
            {
                **sentence,
                "jp_sentence_parts": japanese_sentence_parts(sentence["jp_sentence"]),
            }
            for sentence in sentences_response.data
        ]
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
    card_type = normalize_card_type(data.get("card_type"))
    jlpt_level = normalize_jlpt_level(data.get("jlpt_level"))
    creator_name = (data.get("creator_name") or "被那隻鳥情勒又被那隻貓黑搭的組長").strip()
    initial_sentences = data.get("sentences") or []

    if not japanese or not meaning:
        return jsonify({"error": "日文單字與中文意思為必填"}), 400

    db = get_db()
    group_response = (
        db.table("groups")
        .select("id")
        .eq("id", group_id)
        .limit(1)
        .execute()
    )
    if not group_response.data:
        return jsonify({"error": "找不到此群組，請重新載入頁面。"}), 404

    now = datetime.now().isoformat(timespec="seconds")
    try:
        card_response = (
            db.table("cards")
            .insert({
                "group_id": group_id,
                "creator_name": creator_name,
                "japanese": japanese,
                "reading": reading or japanese,
                "meaning": meaning,
                "custom_voice_url": custom_voice_url,
                "card_type": card_type,
                "jlpt_level": jlpt_level,
                "created_at": now,
            })
            .execute()
        )
    except Exception as exc:
        app.logger.warning("Supabase create card failed: %s", exc)
        if "row-level security" in str(exc).lower():
            return jsonify({"error": "Supabase cards 表寫入權限不足（RLS）。"}), 503
        return jsonify({"error": "無法建立單字卡，請確認 Supabase cards 表格。"}), 500
    if not card_response.data:
        return jsonify({"error": "無法建立單字卡"}), 500
    card_id = card_response.data[0]["id"]

    for s in initial_sentences:
        jp_s = (s.get("jp_sentence") or "").strip()
        zh_s = (s.get("zh_sentence") or "").strip()
        src = s.get("source") if s.get("source") in ("ai", "manual") else "manual"
        if jp_s:
            db.table("sentences").insert({
                "card_id": card_id,
                "jp_sentence": jp_s,
                "zh_sentence": zh_s,
                "source": src,
                "created_at": now,
            }).execute()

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
    response = (
        db.table("sentences")
        .insert({
            "card_id": card_id,
            "jp_sentence": jp_sentence,
            "zh_sentence": zh_sentence,
            "source": source,
            "created_at": now,
        })
        .execute()
    )
    if not response.data:
        return jsonify({"error": "無法新增例句"}), 500
    s_id = response.data[0]["id"]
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
    card_type = normalize_card_type(data.get("card_type"))
    jlpt_level = normalize_jlpt_level(data.get("jlpt_level"))
    sentences = data.get("sentences")

    if not japanese or not meaning:
        return jsonify({"error": "日文單字與中文意思為必填"}), 400

    db = get_db()
    card_response = (
        db.table("cards")
        .select("id")
        .eq("id", card_id)
        .limit(1)
        .execute()
    )
    if not card_response.data:
        return jsonify({"error": "找不到此單字卡"}), 404

    (
        db.table("cards")
        .update({
            "japanese": japanese,
            "reading": reading or japanese,
            "meaning": meaning,
            "custom_voice_url": custom_voice_url,
            "card_type": card_type,
            "jlpt_level": jlpt_level,
        })
        .eq("id", card_id)
        .execute()
    )

    if isinstance(sentences, list):
        for sentence in sentences:
            sentence_id = sentence.get("id")
            jp_sentence = (sentence.get("jp_sentence") or "").strip()
            zh_sentence = (sentence.get("zh_sentence") or "").strip()
            if not sentence_id or not jp_sentence:
                continue
            (
                db.table("sentences")
                .update({
                    "jp_sentence": jp_sentence,
                    "zh_sentence": zh_sentence,
                })
                .eq("id", sentence_id)
                .eq("card_id", card_id)
                .execute()
            )

    return jsonify({"message": "單字卡已更新"})


@app.route("/api/cards/<int:card_id>", methods=["DELETE"])
def delete_card(card_id):
    data = request.get_json(force=True)
    if data.get("role") != "leader":
        return jsonify({"error": "只有組長可以刪除單字卡片"}), 403

    db = get_db()
    card_response = (
        db.table("cards")
        .select("id")
        .eq("id", card_id)
        .limit(1)
        .execute()
    )
    if not card_response.data:
        return jsonify({"error": "找不到此單字卡"}), 404

    db.table("sentences").delete().eq("card_id", card_id).execute()
    db.table("cards").delete().eq("id", card_id).execute()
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


@app.route("/api/ai/translate-sentence", methods=["POST"])
def ai_translate_sentence():
    data = request.get_json(force=True)
    japanese = (data.get("japanese") or "").strip()
    if not japanese:
        return jsonify({"error": "請輸入日文例句"}), 400
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return jsonify({"error": "尚未設定 GEMINI_API_KEY，無法自動翻譯例句。"}), 503

    try:
        return jsonify(ai_translate_sentence_logic(japanese))
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 502


@app.route("/api/ai/word-info", methods=["POST"])
def ai_word_info():
    data = request.get_json(force=True)
    japanese = (data.get("japanese") or "").strip()
    card_type = normalize_card_type(data.get("card_type"))
    if not japanese:
        return jsonify({"error": "請先輸入日文單字"}), 400
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return jsonify({"error": "尚未設定 GEMINI_API_KEY，無法自動查詢讀音與中文意思。"}), 503

    try:
        return jsonify(ai_generate_word_info_logic(japanese, card_type))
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
    app.run(host="127.0.0.1", port=5000, debug=True)