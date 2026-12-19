"""Askora HelpMate - Flask server.

Serves the chat UI from ../docs and answers questions at POST /api/chat.
Run:  python backend/app.py   then open http://127.0.0.1:5000
"""
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from chatbot import FAQChatbot

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"
app = Flask(__name__, static_folder=str(DOCS_DIR), static_url_path="")
bot = FAQChatbot()


@app.get("/")
def home():
    return send_from_directory(DOCS_DIR, "index.html")


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    return jsonify(bot.get_response(data.get("message", "")))


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "faqs": len(bot.faqs)})


if __name__ == "__main__":
    app.run(debug=True)
