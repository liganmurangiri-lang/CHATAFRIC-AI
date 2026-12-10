import os
import uuid
import sqlite3
import base64
import io
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import requests
from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv

load_dotenv()

APP_NAME = "CHATAFRIC AI"
DATABASE_PATH = os.getenv(
    "DATABASE_PATH", "database/chatafric.db"
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL", "openai/gpt-4o-mini"
)
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

IMAGE_MODEL = os.getenv(
    "IMAGE_MODEL", "google/gemini-2.5-flash-image"
)
IMAGE_GENERATION_ENABLED = (
    os.getenv("IMAGE_GENERATION_ENABLED", "false").lower() == "true"
)

SYSTEM_PROMPT = """
You are CHATAFRIC AI, an intelligent assistant developed in Kenya,
East Africa, by Ligan Murangiri.

You communicate in Kiswahili and English.
Answer clearly, helpfully and accurately.
You can help with education, technology, coding, business,
writing, research and general questions.

CHATAFRIC AI is the application. The AI models are provided
by external providers through OpenRouter.
Never claim that the underlying AI model was trained in Kenya.
"""

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


def get_db():
    os.makedirs(os.path.dirname(DATABASE_PATH) or ".", exist_ok=True)
    db = sqlite3.connect(DATABASE_PATH)
    db.row_factory = sqlite3.Row
    return db


def init_db():
    with get_db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                created_at TEXT
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT,
                role TEXT,
                content TEXT,
                created_at TEXT
            )
        """)


def extract_document_text(filename, file_bytes):
    name = filename.lower()

    if name.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")

    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(file_bytes))
            return "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )
        except Exception:
            return "[Could not read this PDF file.]"

    if name.endswith(".docx"):
        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes)) as archive:
                xml_data = archive.read("word/document.xml")

            root = ET.fromstring(xml_data)
            namespace = {
                "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            }

            paragraphs = []
            for paragraph in root.findall(".//w:p", namespace):
                words = [
                    node.text or ""
                    for node in paragraph.findall(".//w:t", namespace)
                ]
                paragraphs.append("".join(words))

            return "\n".join(paragraphs)
        except Exception:
            return "[Could not read this Word document.]"

    return "[Unsupported document format.]"


def openrouter_headers():
    return {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "X-Title": APP_NAME
    }


@app.route("/")
def home():
    return render_template("index.html")



@app.route("/sw.js")
def service_worker():
    response = app.send_static_file("sw.js")
    response.headers["Service-Worker-Allowed"] = "/"
    response.headers["Content-Type"] = "application/javascript"
    return response

@app.route("/health")
def health():
    return jsonify({
        "status": "online",
        "app": APP_NAME,
        "database": os.path.exists(DATABASE_PATH),
        "api_key_configured": bool(OPENROUTER_API_KEY)
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    if request.is_json:
        data = request.get_json(silent=True) or {}
        message = (data.get("message") or "").strip()
        conversation_id = (
            data.get("conversation_id") or str(uuid.uuid4())
        )
        uploaded_files = []
    else:
        data = request.form
        message = (data.get("message") or "").strip()
        conversation_id = (
            data.get("conversation_id") or str(uuid.uuid4())
        )
        uploaded_files = request.files.getlist("files")

    if not message and not uploaded_files:
        return jsonify({"error": "Message is required"}), 400

    if len(message) > 12000:
        return jsonify({"error": "Message is too long"}), 400

    if not OPENROUTER_API_KEY:
        return jsonify({
            "error": "OPENROUTER_API_KEY is not configured"
        }), 503

    if len(uploaded_files) > 5:
        return jsonify({"error": "Maximum 5 files allowed"}), 400

    image_parts = []
    document_parts = []

    for uploaded in uploaded_files:
        if not uploaded or not uploaded.filename:
            continue

        file_bytes = uploaded.read()

        if len(file_bytes) > 6 * 1024 * 1024:
            return jsonify({
                "error": f"{uploaded.filename} is larger than 6 MB"
            }), 400

        filename = uploaded.filename.lower()

        if filename.endswith((".png", ".jpg", ".jpeg", ".webp")):
            mime = (
                "image/png" if filename.endswith(".png")
                else "image/webp" if filename.endswith(".webp")
                else "image/jpeg"
            )

            encoded = base64.b64encode(file_bytes).decode("utf-8")

            image_parts.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime};base64,{encoded}"
                }
            })

        elif filename.endswith((".pdf", ".docx", ".txt")):
            text_content = extract_document_text(
                uploaded.filename, file_bytes
            )
            document_parts.append(
                f"\n\nDOCUMENT: {uploaded.filename}\n{text_content[:30000]}"
            )

        else:
            return jsonify({
                "error": f"Unsupported file: {uploaded.filename}"
            }), 400

    if not message:
        message = "Please analyze the attached files."

    full_message = message + "".join(document_parts)

    if image_parts:
        current_content = [
            {"type": "text", "text": full_message}
        ] + image_parts
    else:
        current_content = full_message

    now = datetime.now(timezone.utc).isoformat()

    try:
        with get_db() as db:
            db.execute("""
                INSERT OR IGNORE INTO conversations
                (id, created_at)
                VALUES (?, ?)
            """, (conversation_id, now))

            db.execute("""
                INSERT INTO messages
                (conversation_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
            """, (
                conversation_id,
                "user",
                full_message,
                now
            ))

            history = db.execute("""
                SELECT role, content FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC LIMIT 10
            """, (conversation_id,)).fetchall()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        previous_messages = list(reversed(history[:-1]))

        for item in previous_messages:
            messages.append({
                "role": item["role"],
                "content": item["content"]
            })

        messages.append({
            "role": "user",
            "content": current_content
        })

        response = requests.post(
            OPENROUTER_URL,
            headers=openrouter_headers(),
            json={
                "model": OPENROUTER_MODEL,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 2000
            },
            timeout=90
        )

        if response.status_code != 200:
            app.logger.error(
                "OpenRouter error: %s", response.text[:1000]
            )
            return jsonify({
                "error": "AI provider request failed",
                "status": response.status_code
            }), 502

        result = response.json()
        answer = result["choices"][0]["message"]["content"]

        if isinstance(answer, list):
            answer = " ".join(
                part.get("text", "")
                for part in answer
                if isinstance(part, dict)
            )

        if not isinstance(answer, str):
            answer = str(answer)

        with get_db() as db:
            db.execute("""
                INSERT INTO messages
                (conversation_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
            """, (
                conversation_id,
                "assistant",
                answer,
                datetime.now(timezone.utc).isoformat()
            ))

        return jsonify({
            "success": True,
            "app": APP_NAME,
            "conversation_id": conversation_id,
            "reply": answer,
            "model": OPENROUTER_MODEL
        })

    except requests.Timeout:
        return jsonify({"error": "AI request timed out"}), 504

    except requests.RequestException:
        app.logger.exception("OpenRouter connection error")
        return jsonify({
            "error": "Could not connect to AI provider"
        }), 502

    except Exception:
        app.logger.exception("Chat error")
        return jsonify({
            "error": "An internal server error occurred"
        }), 500


@app.route("/api/generate-image", methods=["POST"])
def generate_image():
    if not IMAGE_GENERATION_ENABLED:
        return jsonify({
            "error": "Image generation is disabled"
        }), 503

    if not OPENROUTER_API_KEY:
        return jsonify({
            "error": "OPENROUTER_API_KEY is not configured"
        }), 503

    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()

    if not prompt:
        return jsonify({"error": "Image prompt is required"}), 400

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/images",
            headers=openrouter_headers(),
            json={
                "model": IMAGE_MODEL,
                "prompt": prompt
            },
            timeout=120
        )

        if response.status_code != 200:
            app.logger.error(
                "Image generation error: %s",
                response.text[:1000]
            )
            return jsonify({
                "error": "Image generation request failed"
            }), 502

        result = response.json()
        image_data = result.get("data", [{}])[0]

        if image_data.get("b64_json"):
            image_url = (
                "data:image/png;base64,"
                + image_data["b64_json"]
            )
        else:
            image_url = image_data.get("url")

        if not image_url:
            return jsonify({
                "error": "No image was returned by the provider"
            }), 502

        return jsonify({
            "success": True,
            "image_url": image_url
        })

    except requests.RequestException:
        app.logger.exception("Image API connection error")
        return jsonify({
            "error": "Could not connect to image provider"
        }), 502


@app.route("/api/history/<conversation_id>")
def history(conversation_id):
    with get_db() as db:
        rows = db.execute("""
            SELECT role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
        """, (conversation_id,)).fetchall()

    return jsonify({
        "conversation_id": conversation_id,
        "messages": [dict(row) for row in rows]
    })


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Uploaded files are too large"
    }), 413


init_db()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
PY
