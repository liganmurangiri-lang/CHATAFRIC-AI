
import os
import uuid
import sqlite3
import requests
import base64
import io
import zipfile
import xml.etree.ElementTree as ET

from dotenv import load_dotenv
from datetime import datetime, timezone
from flask import Flask, request, jsonify, render_template

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

APP_NAME = "CHATAFRIC AI"

DATABASE_PATH = os.getenv(
    "DATABASE_PATH", "database/chatafric.db"
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL", "openai/gpt-4o-mini"
)

IMAGE_MODEL = os.getenv(
    "IMAGE_MODEL", "google/gemini-2.5-flash-image"
)

IMAGE_GENERATION_ENABLED = (
    os.getenv("IMAGE_GENERATION_ENABLED", "false").lower()
    in ("true", "1", "yes")
)

OPENROUTER_URL = (
    "https://openrouter.ai/api/v1/chat/completions"
)

OPENROUTER_IMAGE_URL = (
    "https://openrouter.ai/api/v1/images"
)

SYSTEM_PROMPT = """
You are CHATAFRIC AI, an intelligent and helpful AI assistant.

Your responsibilities:
- Answer questions accurately and clearly.
- Support English and Kiswahili.
- Help with programming, technology, education and creativity.
- Explain difficult topics in simple language.
- Read and analyze user-provided documents and images.
- Never pretend to know information you do not know.
- Be respectful, friendly and professional.
"""


def get_db():
    os.makedirs(
        os.path.dirname(DATABASE_PATH) or ".",
        exist_ok=True
    )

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


def extract_document_text(filename, file_bytes):
    extension = os.path.splitext(filename)[1].lower()

    if extension == ".txt":
        return file_bytes.decode("utf-8", errors="replace")

    if extension == ".docx":
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as docx:
            xml_content = docx.read("word/document.xml")

        root = ET.fromstring(xml_content)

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

    if extension == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(file_bytes))

            pages = [
                page.extract_text() or ""
                for page in reader.pages
            ]

            return "\n".join(pages)

        except ImportError:
            raise ValueError(
                "PDF reading requires pypdf. Install it first."
            )

        except Exception:
            raise ValueError(
                "Could not read this PDF file."
            )

    raise ValueError("Unsupported file type: " + extension)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "app": APP_NAME,
        "database": os.path.exists(DATABASE_PATH),
        "api_key_configured": bool(OPENROUTER_API_KEY),
        "image_generation_enabled": IMAGE_GENERATION_ENABLED,
        "chat_model": OPENROUTER_MODEL,
        "image_model": IMAGE_MODEL
    })


@app.route("/api/chat", methods=["POST"])
def chat():

    conversation_id = (
        request.form.get("conversation_id")
        or str(uuid.uuid4())
    )

    uploaded_files = request.files.getlist("files")

    if request.is_json:
        data = request.get_json(silent=True) or {}
        message = data.get("message", "").strip()
        conversation_id = (
            data.get("conversation_id") or conversation_id
        )
        uploaded_files = []
    else:
        message = request.form.get("message", "").strip()

    if not message and not uploaded_files:
        return jsonify({
            "error": "Message or attachment is required"
        }), 400

    if len(message) > 12000:
        return jsonify({
            "error": "Message is too long"
        }), 400

    if len(uploaded_files) > 5:
        return jsonify({
            "error": "Maximum 5 files are allowed"
        }), 400

    if not OPENROUTER_API_KEY:
        return jsonify({
            "error": "OPENROUTER_API_KEY is not configured"
        }), 503

    image_parts = []
    document_parts = []
    attachment_names = []

    allowed_images = {
        ".png", ".jpg", ".jpeg", ".webp"
    }

    allowed_documents = {
        ".pdf", ".docx", ".txt"
    }

    try:
        for uploaded in uploaded_files:

            if not uploaded or not uploaded.filename:
                continue

            filename = os.path.basename(uploaded.filename)
            extension = os.path.splitext(filename)[1].lower()

            file_bytes = uploaded.read()

            if len(file_bytes) > 6 * 1024 * 1024:
                return jsonify({
                    "error": filename + " is larger than 6 MB"
                }), 413

            attachment_names.append(filename)

            if extension in allowed_images:

                mime_types = {
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".webp": "image/webp"
                }

                encoded = base64.b64encode(
                    file_bytes
                ).decode("utf-8")

                image_parts.append({
                    "type": "image_url",
                    "image_url": {
                        "url": (
                            f"data:{mime_types[extension]};"
                            f"base64,{encoded}"
                        )
                    }
                })

            elif extension in allowed_documents:

                extracted = extract_document_text(
                    filename, file_bytes
                )

                document_parts.append(
                    f"\n\nDOCUMENT: {filename}\n{extracted}"
                )

            else:
                return jsonify({
                    "error": (
                        "Unsupported file: " + filename
                    )
                }), 400

        full_message = message

        if document_parts:
            full_message += "\n\nAttached document contents:\n"
            full_message += "\n".join(document_parts)

        if attachment_names:
            if not full_message:
                full_message = (
                    "Please analyze the attached files."
                )

            full_message += (
                "\n\nAttached files: "
                + ", ".join(attachment_names)
            )

        if not full_message.strip():
            full_message = "Please analyze the attached image."

        now = datetime.now(timezone.utc).isoformat()

        with get_db() as db:

            conversation = db.execute(
                "SELECT id FROM conversations WHERE id = ?",
                (conversation_id,)
            ).fetchone()

            if not conversation:
                db.execute(
                    """
                    INSERT INTO conversations (id, created_at)
                    VALUES (?, ?)
                    """,
                    (conversation_id, now)
                )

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

        messages = [{
            "role": "system",
            "content": SYSTEM_PROMPT
        }]

        previous_messages = list(reversed(history[:-1]))

        for item in previous_messages:
            messages.append({
                "role": item["role"],
                "content": item["content"]
            })

        current_content = [{
            "type": "text",
            "text": full_message
        }]

        current_content.extend(image_parts)

        messages.append({
            "role": "user",
            "content": (
                current_content if image_parts
                else full_message
            )
        })

        response = requests.post(
            OPENROUTER_URL,
            headers={
                "Authorization": (
                    f"Bearer {OPENROUTER_API_KEY}"
                ),
                "Content-Type": "application/json",
                "X-Title": APP_NAME
            },
            json={
                "model": OPENROUTER_MODEL,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 1500
            },
            timeout=120
        )

        if response.status_code != 200:
            app.logger.error(
                "OpenRouter chat error: %s",
                response.text[:1000]
            )

            return jsonify({
                "error": "AI provider request failed. Check the model and API credits."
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
            "model": OPENROUTER_MODEL,
            "attachments": attachment_names
        })

    except ValueError as error:
        return jsonify({
            "error": str(error)
        }), 400

    except requests.Timeout:
        return jsonify({
            "error": "AI request timed out"
        }), 504

    except requests.RequestException:
        app.logger.exception("OpenRouter connection error")

        return jsonify({
            "error": "Could not connect to AI provider"
        }), 502

    except Exception:
        app.logger.exception("Chat processing error")

        return jsonify({
            "error": "Internal server error"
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
    prompt = data.get("prompt", "").strip()

    if not prompt:
        return jsonify({
            "error": "Please describe the image you want"
        }), 400

    if len(prompt) > 4000:
        return jsonify({
            "error": "Image prompt is too long"
        }), 400

    try:
        response = requests.post(
            OPENROUTER_IMAGE_URL,
            headers={
                "Authorization": (
                    f"Bearer {OPENROUTER_API_KEY}"
                ),
                "Content-Type": "application/json",
                "X-Title": APP_NAME
            },
            json={
                "model": IMAGE_MODEL,
                "prompt": prompt
            },
            timeout=180
        )

        if response.status_code != 200:
            app.logger.error(
                "OpenRouter image error: %s",
                response.text[:1000]
            )

            return jsonify({
                "error": "Image generation failed. Check your image model and OpenRouter credits."
            }), 502

        result = response.json()
        image_data = result.get("data", [])

        if not image_data:
            return jsonify({
                "error": "No image was returned"
            }), 502

        image = image_data[0]

        image_base64 = image.get("b64_json")
        image_url = image.get("url")
        media_type = image.get("media_type", "image/png")

        if image_base64:
            final_image_url = (
                f"data:{media_type};base64,{image_base64}"
            )
        elif image_url:
            final_image_url = image_url
        else:
            return jsonify({
                "error": "Image data was not returned"
            }), 502

        return jsonify({
            "success": True,
            "prompt": prompt,
            "image_url": final_image_url,
            "model": IMAGE_MODEL,
            "cost": result.get("usage", {}).get("cost")
        })

    except requests.Timeout:
        return jsonify({
            "error": "Image generation timed out"
        }), 504

    except requests.RequestException:
        app.logger.exception(
            "Image generation connection error"
        )

        return jsonify({
            "error": "Could not connect to image provider"
        }), 502

    except Exception:
        app.logger.exception(
            "Image generation processing error"
        )

        return jsonify({
            "error": "Internal image generation error"
        }), 500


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
        "error": "Upload is too large. Maximum request size is 12 MB."
    }), 413


initialize_database()


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=False
    )
        
