from flask import Flask, jsonify, render_template, request

from solver import normalize_lang, solve_question

app = Flask(__name__)


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/solve")
def solve():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    lang = normalize_lang(data.get("lang"))
    payload = solve_question(question, lang)
    status = 200 if payload["ok"] else 400
    return jsonify(payload), status


if __name__ == "__main__":
    app.run(debug=True, port=5001)
