"""Unsloth merge LoRA -> vLLM serve -> Gradio chat -> ngrok tunnel."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time
import urllib.request

LOG_DIR = pathlib.Path("/tmp/unsloth-merge-vllm")
LOG_FILES = [
    LOG_DIR / "merge.log",
    LOG_DIR / "vllm.log",
    LOG_DIR / "gradio.log",
    LOG_DIR / "ngrok.log",
]


def _ensure_logs():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for p in LOG_FILES:
        p.touch(exist_ok=True)


def _dump(path: pathlib.Path):
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            print(f"=== START {path.name} ===", flush=True)
            print(text, flush=True)
            print(f"=== END {path.name} ===", flush=True)
    except Exception as e:
        print(f"Error reading {path.name}: {e}", flush=True)


def _wait_http(url: str, timeout_s: int = 600) -> bool:
    start = time.time()
    while time.time() - start < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if 200 <= r.status < 500:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main():
    _ensure_logs()
    adapter_path = os.environ["ADAPTER_PATH"]
    base_model = os.environ.get("BASE_MODEL", "unsloth/Qwen2.5-0.5B-Instruct")
    ngrok_token = os.environ["NGROK_AUTHTOKEN"]
    # Treat empty MERGED_DIR (user left the field blank in the UI) as
    # "use default". os.environ.get returns '' when the var is set but
    # empty, which then causes os.makedirs('') to raise FileNotFoundError.
    merged_dir = (
        os.environ.get("MERGED_DIR", "").strip()
        or f"/root/lanyun-fs/transformerlab_home/merged_models/{os.environ.get('_TFL_JOB_ID', 'adhoc')}"
    )
    os.makedirs(merged_dir, exist_ok=True)

    # 1) Merge LoRA + base -> full model.
    # `merged_4bit_forced` keeps the base's bnb-4bit NF4 weights and merges
    # the LoRA deltas into them. `merged_16bit` would work for a 16-bit base,
    # but `unsloth/Qwen2.5-0.5B-Instruct` is a bnb-4bit model: Unsloth silently
    # warns "Base model should be a 16bits or mxfp4 base model for a 16bit
    # model merge" and writes only LoRA adapter files (no config.json), which
    # vLLM then rejects. vLLM auto-detects bnb-4bit from quantization_config
    # in config.json so no extra `--quantization bitsandbytes` flag needed.
    merge_log = open(LOG_FILES[0], "a", buffering=1)
    merge = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"""
import os
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained('{base_model}')
model.load_adapter('{adapter_path}')
model.save_pretrained_merged('{merged_dir}', tokenizer, save_method='merged_4bit_forced')
print('MERGE_DONE')
""",
        ],
        stdout=merge_log,
        stderr=subprocess.STDOUT,
    )
    rc = merge.wait()
    if rc != 0:
        _dump(LOG_FILES[0])
        sys.exit(f"merge failed rc={rc}")
    # Sanity check: ensure config.json was written. If only adapter files are
    # present, Unsloth silently fell back to LoRA-only save (rc=0) and vLLM
    # will fail. Surface this clearly instead of letting vLLM fail with a
    # cryptic pydantic ValidationError.
    if not (pathlib.Path("{merged_dir}") / "config.json").exists():
        _dump(LOG_FILES[0])
        sys.exit(
            "merge produced no config.json: Unsloth fell back to LoRA-only save. "
            "Check that base model and adapter are compatible with merged_4bit_forced."
        )

    # 2) vLLM OpenAI server
    vllm_log = open(LOG_FILES[1], "a", buffering=1)
    vllm = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            merged_dir,
            "--port",
            "8000",
            "--host",
            "0.0.0.0",
            "--served-model-name",
            base_model.split("/")[-1],
        ],
        stdout=vllm_log,
        stderr=subprocess.STDOUT,
    )

    if not _wait_http("http://127.0.0.1:8000/v1/models", 600):
        _dump(LOG_FILES[1])
        vllm.terminate()
        sys.exit("vLLM failed to start")

    # 3) Gradio chat
    gradio_log = open(LOG_FILES[2], "a", buffering=1)
    gradio = subprocess.Popen(
        [sys.executable, "interactive-unsloth-merge-vllm/gradio_chat.py"],
        stdout=gradio_log,
        stderr=subprocess.STDOUT,
    )

    # 4) ngrok
    ngrok_log = open(LOG_FILES[3], "a", buffering=1)
    ngrok = subprocess.Popen(
        [
            "ngrok",
            "http",
            "7860",
            "--authtoken",
            ngrok_token,
            "--log",
            str(LOG_FILES[3]),
        ],
        stdout=ngrok_log,
        stderr=subprocess.STDOUT,
    )

    print("ngrok started; tail /tmp/unsloth-merge-vllm/ngrok.log for URL", flush=True)
    print(f"API server listening at http://127.0.0.1:8000", flush=True)

    try:
        while True:
            time.sleep(60)
            for p in [vllm, gradio, ngrok]:
                if p.poll() is not None:
                    sys.exit(f"subprocess {p.args} died")
    except KeyboardInterrupt:
        pass
    finally:
        for p in [vllm, gradio, ngrok]:
            try:
                p.terminate()
            except Exception:
                pass


if __name__ == "__main__":
    main()
