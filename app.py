"""Provenance Guard — Flask API.

Milestone 3: POST /submit runs Signal 1 (Groq) and returns a content_id,
an attribution from that signal, and PLACEHOLDER confidence/label values
(real confidence fusion arrives in M4, the three label variants in M5).
GET /log and GET /content/<id> expose the audit log and stored records.
"""

import uuid

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

import storage
from detection import classify, fuse, signal_llm, signal_stylometry
from labels import render_label

load_dotenv()

app = Flask(__name__)

# Input bounds (planning.md, Architecture → Validator). Below the floor there
# isn't enough signal to classify honestly; above the ceiling we cap cost/latency.
MIN_CHARS = 40
MAX_CHARS = 10_000


def _submit_rate_key():
    """Rate-limit per creator_id, falling back to client IP (planning §2).

    Keying on creator_id means a single creator can't flood the paid Groq
    pipeline regardless of source IP; the IP fallback still catches anonymous
    or malformed floods.
    """
    body = request.get_json(silent=True) or {}
    creator_id = body.get("creator_id")
    if isinstance(creator_id, str) and creator_id.strip():
        return creator_id.strip()
    return get_remote_address()


# Flask-Limiter (planning §5). default_limits=[] so reads (/log, /content) are
# unlimited; the explicit limit is applied only to /submit below.
limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)


@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({
        "error": "Rate limit exceeded. Each submission runs a paid Groq call; "
                 "the limit protects cost and latency.",
        "limit": str(e.description),
    }), 429


@app.get("/")
def index():
    """Root index — Provenance Guard is a JSON API, not a web page. This lists
    the endpoints so visiting the root in a browser isn't a bare 404."""
    return jsonify({
        "service": "Provenance Guard",
        "description": "Text attribution API: estimates human vs AI authorship "
                       "with a confidence score and a transparency label.",
        "endpoints": {
            "POST /submit": "{text, creator_id} -> attribution, confidence, label",
            "POST /appeal": "{content_id, creator_reasoning} -> status: under_review",
            "GET /log": "recent audit entries (optional ?content_id=)",
            "GET /content/<id>": "stored record + status",
        },
        "note": "/submit and /appeal are POST-only; a browser address bar sends "
                "GET, so use curl or a REST client for those.",
    }), 200


@app.post("/submit")
@limiter.limit("10 per minute;100 per day", key_func=_submit_rate_key)
def submit():
    body = request.get_json(silent=True) or {}
    text = body.get("text")
    creator_id = body.get("creator_id")

    # --- Validation: never classify text we'd refuse to analyze. ---
    if not isinstance(text, str) or not isinstance(creator_id, str) or not creator_id.strip():
        return jsonify({"error": "Both 'text' and 'creator_id' are required strings."}), 422
    text = text.strip()
    if len(text) < MIN_CHARS:
        return jsonify({"error": f"Text too short; need at least {MIN_CHARS} characters."}), 422
    if len(text) > MAX_CHARS:
        return jsonify({"error": f"Text too long; limit is {MAX_CHARS} characters."}), 422

    # --- Detection pipeline: two independent signals, then fusion. ---
    s1 = signal_llm(text)              # Signal 1 — Groq LLM judge
    s2 = signal_stylometry(text)       # Signal 2 — stylometric heuristics
    llm_score = s1["llm_score"]
    style_score = s2["style_score"]

    fused = fuse(llm_score, style_score, style_reliable=s2["reliable"])
    decision = classify(fused["ai_probability"], fused["confidence"])
    attribution = decision["attribution"]
    label_variant = decision["label_variant"]
    label = render_label(label_variant, fused["confidence"])

    content_id = str(uuid.uuid4())
    status = "classified"

    record = {
        "content_id": content_id,
        "creator_id": creator_id,
        "text_hash": storage.text_hash(text),
        "attribution": attribution,
        "confidence": fused["confidence"],
        "ai_probability": fused["ai_probability"],
        "llm_score": llm_score,
        "llm_rationale": s1["rationale"],
        "style_score": style_score,
        "style_metrics": s2["metrics"],
        "style_reliable": s2["reliable"],
        "agreement": fused["agreement"],
        "label": label,
        "label_variant": label_variant,
        "status": status,
    }
    storage.save_content(record)

    storage.append_audit({
        "event": "classification",
        "timestamp": storage.now(),
        "content_id": content_id,
        "creator_id": creator_id,
        "attribution": attribution,
        "confidence": fused["confidence"],
        "ai_probability": fused["ai_probability"],
        "llm_score": llm_score,
        "style_score": style_score,
        "label_variant": label_variant,
        "status": status,
        "appeal_id": None,
        "appeal_reasoning": None,
    })

    return jsonify({
        "content_id": content_id,
        "attribution": attribution,
        "confidence": fused["confidence"],
        "label": label,
        "label_variant": label_variant,
        "signals": {"llm_score": llm_score, "style_score": style_score},
        "status": status,
    }), 200


@app.post("/appeal")
def appeal():
    body = request.get_json(silent=True) or {}
    content_id = body.get("content_id")
    reasoning = body.get("creator_reasoning")

    # An appeal needs an id and an argument (an appeal with no reasoning is not
    # an appeal).
    if not isinstance(content_id, str) or not content_id.strip():
        return jsonify({"error": "'content_id' is required."}), 422
    if not isinstance(reasoning, str) or not reasoning.strip():
        return jsonify({"error": "'creator_reasoning' is required."}), 422

    appeal_id = str(uuid.uuid4())
    record = storage.record_appeal(content_id, {
        "appeal_id": appeal_id,
        "creator_reasoning": reasoning.strip(),
        "filed_at": storage.now(),
    })
    if record is None:
        return jsonify({"error": "Unknown content_id."}), 404

    # Log the appeal alongside the original decision (same content_id, original
    # signal scores preserved) so a human reviewer sees why the system decided
    # as it did, not just the final label.
    storage.append_audit({
        "event": "appeal",
        "timestamp": storage.now(),
        "content_id": content_id,
        "creator_id": record.get("creator_id"),
        "attribution": record.get("attribution"),
        "confidence": record.get("confidence"),
        "ai_probability": record.get("ai_probability"),
        "llm_score": record.get("llm_score"),
        "style_score": record.get("style_score"),
        "label_variant": record.get("label_variant"),
        "status": "under_review",
        "appeal_id": appeal_id,
        "appeal_reasoning": reasoning.strip(),
    })

    return jsonify({
        "content_id": content_id,
        "status": "under_review",
        "appeal_id": appeal_id,
    }), 200


@app.get("/log")
def log():
    content_id = request.args.get("content_id")
    return jsonify({"entries": storage.get_log(content_id)}), 200


@app.get("/content/<content_id>")
def content(content_id):
    record = storage.get_content(content_id)
    if record is None:
        return jsonify({"error": "Unknown content_id."}), 404
    return jsonify(record), 200


if __name__ == "__main__":
    app.run(port=5000, debug=True)
