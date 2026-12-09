import os
from dotenv import load_dotenv

load_dotenv()
import uuid
import sqlite3
import requests

from datetime import datetime, timezone
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

APP_NAME = "CHATAFRIC AI"
DATABASE_PATH = os.getenv(
    "DATABASE_PATH",
    "database/chatafric.db"
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "openai/gpt-4o-mini"
)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = """
You are CHATAFRIC AI, an intelligent and helpful AI assistant.

Your responsibilities:
- Answer questions accurately and clearly.
- Support English and Kiswahili.
- Help with programming, technology, education and creativity.
- Explain difficult topics in simple language.
- Never pretend to know information you do not know.
- Be respectful, friendly and professional.
"""


def get_db():
    os.makedirs(os.path.dirname(DATABASE_PATH) or ".", exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL
            )
        """)

        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
            )
        """)

        db.execute("""
            CREATE INDEX IF NOT EXISTS
            idx_messages_conversation
            ON messages(conversation_id, id)
        """)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "app": APP_NAME,
        "database": os.path.exists(DATABASE_PATH),
        "api_key_configured": bool(OPENROUTER_API_KEY)
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}

    message = data.get("message", "").strip()
    conversation_id = data.get("conversation_id") or str(uuid.uuid4())

    if not message:
        return jsonify({"error": "Message is required"}), 400

    if len(message) > 12000:
        return jsonify({"error": "Message is too long"}), 400

    if not OPENROUTER_API_KEY:
        return jsonify({
            "error": "OPENROUTER_API_KEY is not configured"
        }), 503

    now = datetime.now(timezone.utc).isoformat()

    try:
        with get_db() as db:
            conversation = db.execute(
                "SELECT id FROM conversations WHERE id = ?",
                (conversation_id,)
            ).fetchone()

            if not conversation:
                db.execute(
                    "INSERT INTO conversations (id, created_at) VALUES (?, ?)",
                    (conversation_id, now)
                )

            db.execute("""
                INSERT INTO messages
                (conversation_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
            """, (conversation_id, "user", message, now))

            history = db.execute("""
                SELECT role, content FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC LIMIT 10
            """, (conversation_id,)).fetchall()

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        for item in reversed(history):
            messages.append({
                "role": item["role"],
                "content": item["content"]
            })

        response = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "X-Title": APP_NAME
            },
            json={
                "model": OPENROUTER_MODEL,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 1500
            },
            timeout=90
        )

        if response.status_code != 200:
            return jsonify({
                "error": "AI provider request failed",
                "details": response.text[:1000]
            }), 502

        result = response.json()
        answer = result["choices"][0]["message"]["content"]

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
        return jsonify({"error": "Could not connect to AI provider"}), 502

    except Exception:
        app.logger.exception("Chat processing error")
        return jsonify({"error": "Internal server error"}), 500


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


initialize_database()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=False
    )
