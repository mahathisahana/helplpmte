# Askora HelpMate – FAQ Chatbot

An NLP-based FAQ chatbot that understands a user's question and replies with the most relevant answer from a predefined set of FAQs. The demo topic is **Askora Learn**, a fictional online learning platform (courses, payments, certificates, accounts).

## How it works

1. **FAQ data** – `backend/faqs.json` holds 25 entries (question, alternative phrasings, answer).
2. **Preprocessing (NLTK)** – lowercase, tokenize, remove stop words, Porter stemming.
3. **Matching** – TF-IDF vectors (unigrams + bigrams) and **cosine similarity**. The best-scoring FAQ wins.
4. **Unmatched questions** – if the best score is below `0.30`, the bot says it is unsure and offers the closest FAQs as tap-able suggestions.
5. **Chat UI** – responsive HTML/CSS/JS interface with a lavender, sage and cream palette.

## Folder structure

```
askora-helpmate/
├── README.md
├── requirements.txt
├── backend/
│   ├── app.py          # Flask server + /api/chat endpoint
│   ├── chatbot.py      # NLTK preprocessing + cosine-similarity matcher
│   └── faqs.json       # FAQ knowledge base
└── docs/               # Front end (named "docs" so GitHub Pages can serve it)
    ├── index.html
    ├── style.css
    ├── script.js
    └── faqs.json       # copy of the FAQs for browser-only mode
```

## Run in VS Code

1. Install **Python 3.9+** and open the `askora-helpmate` folder in VS Code (File > Open Folder).
2. Open a terminal (Terminal > New Terminal) and create a virtual environment:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the server:
   ```bash
   python backend/app.py
   ```
   The first run downloads the NLTK stop-word list automatically (needs internet once).
5. Open **http://127.0.0.1:5000** in your browser and start chatting.

## Deploy on GitHub (GitHub Pages)

GitHub Pages only hosts static files, so it cannot run Python. The front end handles this: when it cannot reach `api/chat`, it switches to **browser mode** and runs the same TF-IDF + cosine-similarity matching in JavaScript using `docs/faqs.json`.

1. Create a repository and push this whole folder to it.
2. Go to **Settings > Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**, select `main` and the **/docs** folder, then **Save**.
4. After a minute, your site is live at `https://<your-username>.github.io/<repo-name>/`.

To keep the Python backend running online, deploy `backend/app.py` to a Python host (Render, Railway or PythonAnywhere) instead.

## Customize

- Edit `backend/faqs.json` for your own topic, then copy it to `docs/faqs.json`.
- Add several `variants` per FAQ: more phrasings mean better matching.
- Change `MATCH_THRESHOLD` in `backend/chatbot.py` (and `script.js`) to make the bot stricter or more lenient.
- Colours live in the `:root` block at the top of `docs/style.css`.

## Tech stack

Python, Flask, NLTK, scikit-learn, HTML, CSS, JavaScript.
