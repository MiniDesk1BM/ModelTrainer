"""ModelTrainer - application locale pour personnaliser des modèles Ollama.

Ollama ne réentraîne pas les poids : un "entraînement" consiste à créer un
nouveau modèle à partir d'un modèle de base avec un prompt système, des
exemples (few-shot) et des paramètres. Un vrai fine-tuning LoRA est aussi
possible avec Unsloth (finetune.py, GPU NVIDIA ou AMD requis).
"""
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

import requests
from flask import Flask, Response, jsonify, render_template, request

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "projects.json")

PROJECT_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}$")
HF_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FT_DIR = os.path.join(BASE_DIR, "data", "finetune")
MAX_EXAMPLES = 500
MAX_TEXT = 8000
MAX_MESSAGES = 100

logging.basicConfig(level=logging.INFO, format='{"level":"%(levelname)s","msg":"%(message)s"}')
log = logging.getLogger("modeltrainer")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
_lock = threading.Lock()


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


# ---------- stockage ----------
def load_projects():
    if not os.path.exists(DATA_FILE):
        return {}
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_projects(projects):
    os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(DATA_FILE), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(projects, f, ensure_ascii=False, indent=2)
    os.replace(tmp, DATA_FILE)


# ---------- validation ----------
def _text(value, field, required=True):
    if not isinstance(value, str):
        raise ApiError(f"Champ invalide : {field}")
    value = value.strip()
    if required and not value:
        raise ApiError(f"Champ requis : {field}")
    if len(value) > MAX_TEXT:
        raise ApiError(f"Champ trop long : {field}")
    return value


def _number(value, field, lo, hi, cast):
    try:
        number = cast(value)
    except (TypeError, ValueError):
        raise ApiError(f"Valeur invalide : {field}")
    if not lo <= number <= hi:
        raise ApiError(f"Valeur hors limites : {field}")
    return number


def validate_project(name, data):
    if not PROJECT_RE.match(name):
        raise ApiError("Nom invalide (minuscules, chiffres, '_', '-', '.' ; 64 max)")
    if not isinstance(data, dict):
        raise ApiError("Requête invalide")
    base = data.get("base_model", "")
    if not isinstance(base, str) or not MODEL_RE.match(base):
        raise ApiError("Modèle de base invalide")
    params = data.get("parameters") or {}
    examples = data.get("examples") or []
    if not isinstance(params, dict) or not isinstance(examples, list):
        raise ApiError("Requête invalide")
    if len(examples) > MAX_EXAMPLES:
        raise ApiError(f"Maximum {MAX_EXAMPLES} exemples")
    clean_examples = []
    for ex in examples:
        if not isinstance(ex, dict):
            raise ApiError("Exemple invalide")
        clean_examples.append({
            "user": _text(ex.get("user"), "question"),
            "assistant": _text(ex.get("assistant"), "réponse"),
        })
    return {
        "base_model": base,
        "system": _text(data.get("system", ""), "prompt système", required=False),
        "parameters": {
            "temperature": _number(params.get("temperature", 0.7), "temperature", 0, 2, float),
            "top_p": _number(params.get("top_p", 0.9), "top_p", 0, 1, float),
            "num_ctx": _number(params.get("num_ctx", 4096), "num_ctx", 256, 131072, int),
        },
        "examples": clean_examples,
    }


# ---------- Ollama ----------
def ollama(method, path, timeout=(5, 600), **kwargs):
    try:
        resp = requests.request(method, OLLAMA_URL + path, timeout=timeout, **kwargs)
    except requests.RequestException:
        log.exception("Ollama injoignable")
        raise ApiError("Ollama est injoignable. Est-il démarré ?", 502)
    if resp.status_code >= 400:
        log.error("Erreur Ollama %s %s -> %s %s", method, path, resp.status_code, resp.text[:300])
        raise ApiError("Ollama a refusé la requête (modèle introuvable ou invalide ?)", 502)
    return resp.json() if resp.content else {}


def build_messages(examples):
    msgs = []
    for ex in examples:
        msgs.append({"role": "user", "content": ex["user"]})
        msgs.append({"role": "assistant", "content": ex["assistant"]})
    return msgs


# ---------- routes ----------
@app.errorhandler(ApiError)
def handle_api_error(err):
    return jsonify({"error": err.message}), err.status


@app.errorhandler(Exception)
def handle_unexpected(err):
    if hasattr(err, "code") and isinstance(err.code, int):  # HTTPException
        return jsonify({"error": "Requête invalide"}), err.code
    log.exception("Erreur interne")
    return jsonify({"error": "Erreur interne"}), 500


@app.after_request
def security_headers(resp):
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Content-Security-Policy"] = "default-src 'self'"
    return resp


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/models")
def list_models():
    data = ollama("GET", "/api/tags", timeout=(5, 15))
    return jsonify([m["name"] for m in data.get("models", [])])


@app.delete("/api/models/<path:name>")
def delete_model(name):
    if not MODEL_RE.match(name):
        raise ApiError("Nom de modèle invalide")
    ollama("DELETE", "/api/delete", timeout=(5, 30), json={"model": name})
    return jsonify({"ok": True})


@app.get("/api/projects")
def list_projects():
    return jsonify(load_projects())


@app.put("/api/projects/<name>")
def save_project(name):
    project = validate_project(name, request.get_json(silent=True))
    with _lock:
        projects = load_projects()
        old = projects.get(name, {})
        project["trained"] = old.get("trained", False)
        if old.get("lora_model"):
            project["lora_model"] = old["lora_model"]
        projects[name] = project
        save_projects(projects)
    return jsonify(project)


@app.delete("/api/projects/<name>")
def delete_project(name):
    with _lock:
        projects = load_projects()
        projects.pop(name, None)
        save_projects(projects)
    return jsonify({"ok": True})


@app.post("/api/projects/<name>/train")
def train(name):
    with _lock:
        projects = load_projects()
    project = projects.get(name)
    if not project:
        raise ApiError("Projet introuvable", 404)
    if not project["examples"] and not project["system"]:
        raise ApiError("Ajoutez un prompt système ou des exemples")
    body = {
        "model": name,
        "from": project["base_model"],
        "parameters": project["parameters"],
        "messages": build_messages(project["examples"]),
        "stream": False,
    }
    if project["system"]:
        body["system"] = project["system"]
    ollama("POST", "/api/create", timeout=(5, 900), json=body)
    with _lock:
        projects = load_projects()
        if name in projects:
            projects[name]["trained"] = True
            save_projects(projects)
    log.info("Modèle créé : %s", name)
    return jsonify({"ok": True})


def dataset_lines(project):
    lines = []
    for ex in project["examples"]:
        messages = []
        if project["system"]:
            messages.append({"role": "system", "content": project["system"]})
        messages += build_messages([ex])
        lines.append(json.dumps({"messages": messages}, ensure_ascii=False))
    return lines


@app.get("/api/projects/<name>/export")
def export(name):
    project = load_projects().get(name)
    if not project:
        raise ApiError("Projet introuvable", 404)
    return Response(
        "\n".join(dataset_lines(project)) + "\n",
        mimetype="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{name}.jsonl"'},
    )


# ---------- fine-tuning LoRA (Unsloth) ----------
_job = {"proc": None, "project": None, "model": None, "log": None, "handled": True}


_GPU_PROBE = (
    "import torch\n"
    "ok = torch.cuda.is_available()\n"
    "print(torch.cuda.get_device_name(0) if ok else '')\n"
    "print('ROCm' if getattr(torch.version, 'hip', None) else 'CUDA')\n"
)
_gpu_cache = {"time": 0.0, "value": None}


def gpu_info():
    """GPU utilisable par PyTorch (NVIDIA CUDA ou AMD ROCm), mis en cache 30 s."""
    now = time.monotonic()
    if now - _gpu_cache["time"] < 30:
        return _gpu_cache["value"]
    value = None
    try:
        out = subprocess.run([sys.executable, "-c", _GPU_PROBE], capture_output=True,
                             text=True, timeout=90, check=True).stdout.strip().splitlines()
        if len(out) >= 2 and out[0]:
            value = f"{out[0]} ({out[1]})"
    except (subprocess.SubprocessError, OSError):
        value = None
    _gpu_cache.update(time=now, value=value)
    return value


def job_returncode():
    """Retourne le code de sortie du job (None si en cours) et enregistre le résultat."""
    proc = _job["proc"]
    if proc is None:
        return None
    rc = proc.poll()
    if rc is not None and not _job["handled"]:
        _job["handled"] = True
        log.info("Fine-tuning terminé : %s (code %s)", _job["project"], rc)
        if rc == 0:
            with _lock:
                projects = load_projects()
                if _job["project"] in projects:
                    projects[_job["project"]]["lora_model"] = _job["model"]
                    save_projects(projects)
    return rc


def read_tail(path, size=8000):
    if not path or not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - size))
        return f.read().decode("utf-8", errors="replace").replace("\r", "\n")


@app.get("/api/finetune/status")
def finetune_status():
    rc = job_returncode()
    return jsonify({
        "gpu": gpu_info(),
        "unsloth": importlib.util.find_spec("unsloth") is not None,
        "running": _job["proc"] is not None and rc is None,
        "project": _job["project"],
        "returncode": rc,
        "log": read_tail(_job["log"]),
    })


@app.post("/api/projects/<name>/finetune")
def finetune_start(name):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        raise ApiError("Requête invalide")
    hf_model = data.get("hf_model", "")
    if not isinstance(hf_model, str) or not HF_MODEL_RE.match(hf_model):
        raise ApiError("Modèle Hugging Face invalide (ex. unsloth/Llama-3.2-3B-Instruct)")
    epochs = _number(data.get("epochs", 3), "epochs", 1, 50, int)
    rank = _number(data.get("rank", 16), "rank", 1, 256, int)
    lr = _number(data.get("learning_rate", 2e-4), "learning_rate", 1e-6, 1e-2, float)
    seq = _number(data.get("max_seq_length", 2048), "max_seq_length", 256, 32768, int)

    project = load_projects().get(name)
    if not project:
        raise ApiError("Projet introuvable", 404)
    if not project["examples"]:
        raise ApiError("Ajoutez des exemples d'entraînement")
    if gpu_info() is None:
        raise ApiError("Aucun GPU utilisable détecté (PyTorch CUDA ou ROCm requis)")
    if importlib.util.find_spec("unsloth") is None:
        raise ApiError("Unsloth n'est pas installé (pip install -r requirements-finetune.txt)")
    if job_returncode() is None and _job["proc"] is not None:
        raise ApiError("Un fine-tuning est déjà en cours", 409)

    out_dir = os.path.join(FT_DIR, name)
    os.makedirs(out_dir, exist_ok=True)
    dataset = os.path.join(out_dir, "dataset.jsonl")
    with open(dataset, "w", encoding="utf-8") as f:
        f.write("\n".join(dataset_lines(project)) + "\n")
    log_path = os.path.join(out_dir, "train.log")
    model_name = f"{name}-lora"
    cmd = [sys.executable, os.path.join(BASE_DIR, "finetune.py"),
           "--dataset", dataset, "--base-model", hf_model, "--output", os.path.join(out_dir, "out"),
           "--ollama-name", model_name, "--epochs", str(epochs), "--rank", str(rank),
           "--lr", str(lr), "--max-seq-length", str(seq)]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8",
           "HF_HUB_DISABLE_XET": "1"}  # corrige les échecs de téléchargement HF sur AMD
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=BASE_DIR)
    _job.update(proc=proc, project=name, model=model_name, log=log_path, handled=False)
    log.info("Fine-tuning démarré : %s (%s)", name, hf_model)
    return jsonify({"ok": True})


@app.post("/api/finetune/stop")
def finetune_stop():
    if _job["proc"] is not None and job_returncode() is None:
        _job["proc"].terminate()
    return jsonify({"ok": True})


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    model = data.get("model", "")
    messages = data.get("messages")
    if not isinstance(model, str) or not MODEL_RE.match(model):
        raise ApiError("Modèle invalide")
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise ApiError("Messages invalides")
    clean = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            raise ApiError("Messages invalides")
        clean.append({"role": m["role"], "content": _text(m.get("content"), "message")})
    try:
        upstream = requests.post(OLLAMA_URL + "/api/chat", timeout=(5, 300), stream=True,
                                 json={"model": model, "messages": clean, "stream": True})
    except requests.RequestException:
        log.exception("Ollama injoignable")
        raise ApiError("Ollama est injoignable. Est-il démarré ?", 502)
    if upstream.status_code >= 400:
        log.error("Erreur Ollama chat -> %s %s", upstream.status_code, upstream.text[:300])
        upstream.close()
        raise ApiError("Ollama a refusé la requête (modèle introuvable ?)", 502)

    def generate():
        try:
            for line in upstream.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    log.error("Erreur Ollama en cours de flux : %s", str(chunk["error"])[:300])
                    break
                yield chunk.get("message", {}).get("content", "")
                if chunk.get("done"):
                    break
        except (requests.RequestException, ValueError):
            log.exception("Flux Ollama interrompu")
        finally:
            upstream.close()

    return Response(generate(), mimetype="text/plain",
                    headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
