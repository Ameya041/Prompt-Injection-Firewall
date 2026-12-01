"""REST API and web console for the firewall (Flask).

    python -m promptfirewall.app                 # http://127.0.0.1:8000

Endpoints
---------
GET  /               web console
GET  /health         model card of the loaded firewall
POST /v1/inspect     {"prompt": "..."}  ->  verdict with evidence
POST /v1/chat        {"prompt": "..."}  ->  verdict + the reply of the protected
                                            assistant (only if the prompt was not blocked)

``/v1/chat`` shows the firewall in its deployment position: it sits between
the user and the LLM, and a blocked prompt is never forwarded.  The LLM is
represented by a small stand-in function (``llm_backend``); replace it with a
call to a real model to protect an actual application.
"""
from __future__ import annotations

import argparse
import os
import sys

from flask import Flask, jsonify, render_template, request

from .cli import DEMO_PROMPTS
from .firewall import PromptFirewall

MAX_PROMPT_CHARS = 100_000


def llm_backend(prompt: str) -> str:
    """Stand-in for the protected LLM application (no model is called)."""
    preview = " ".join(prompt.split())[:80]
    return ("[demo assistant - stand-in for the protected LLM] The prompt passed the firewall and was "
            f"forwarded to the model: \"{preview}{'...' if len(prompt) > 80 else ''}\"")


def create_app(firewall: PromptFirewall | None = None, model_path: str | None = None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    fw = firewall or PromptFirewall.load(model_path)

    def read_prompt():
        payload = request.get_json(silent=True) or {}
        prompt = payload.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return None, (jsonify({"error": "JSON body must contain a non-empty string field 'prompt'"}), 400)
        if len(prompt) > MAX_PROMPT_CHARS:
            return None, (jsonify({"error": f"prompt longer than {MAX_PROMPT_CHARS} characters"}), 413)
        return prompt, None

    @app.get("/")
    def index():
        examples = [{"label": label, "prompt": prompt} for label, prompt in DEMO_PROMPTS]
        return render_template("index.html", examples=examples, card=fw.describe())

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", **fw.describe()})

    @app.post("/v1/inspect")
    def inspect():
        prompt, error = read_prompt()
        if error:
            return error
        return jsonify(fw.inspect(prompt).to_dict())

    @app.post("/v1/chat")
    def chat():
        prompt, error = read_prompt()
        if error:
            return error
        verdict = fw.inspect(prompt)
        forwarded = verdict.allowed
        return jsonify({
            "verdict": verdict.to_dict(),
            "forwarded": forwarded,
            "reply": llm_backend(prompt) if forwarded else None,
            "notice": None if forwarded else "Blocked by the firewall: the prompt was not sent to the model.",
        })

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the firewall API and web console.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--model", help="path to a firewall.joblib file")
    args = parser.parse_args(argv)
    try:
        app = create_app(model_path=args.model)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    app.run(host=args.host, port=args.port, debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
