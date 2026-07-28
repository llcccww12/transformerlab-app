"""Unsloth merge LoRA -> vLLM serve -> Gradio chat -> ngrok tunnel."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import time
import urllib.request

# Logs go to the data disk. /tmp is on the system disk which is permanently
# 100% full, and any buffered write to a /tmp log file would silently fail.
# That made vLLM appear to die without writing anything — its stdout/stderr
# were going to /tmp/unsloth-merge-vllm/vllm.log which couldn't accept new
# bytes, so the subprocess hung or crashed with no visible error.
LOG_DIR = pathlib.Path("/root/lanyun-fs/transformerlab_home/logs/unsloth-merge-vllm")
LOG_FILES = [
    LOG_DIR / "merge.log",
    LOG_DIR / "vllm.log",
    LOG_DIR / "gradio.log",
]


def _ensure_logs():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for p in LOG_FILES:
        p.touch(exist_ok=True)


def _data_disk_env() -> dict:
    """Env vars that redirect every disk cache we know of onto the data disk.

    The lab's system disk (overlay on /) is permanently 100% full. Anything
    that defaults to /root/.cache/... or /tmp/... blows up immediately. We
    cannot fix the system disk from inside the task, so we point every cache
    we control at /root/lanyun-fs/transformerlab_home instead.
    """
    return {
        # HuggingFace
        "HF_HOME": "/root/lanyun-fs/hf-cache",
        "TRANSFORMERS_CACHE": "/root/lanyun-fs/hf-cache",
        "HF_ENDPOINT": "https://hf-mirror.com",
        # pip / uv
        "PIP_CACHE_DIR": "/root/lanyun-fs/pip-cache",
        "UV_CACHE_DIR": "/root/lanyun-fs/uv-cache",
        # Tempfiles
        "TMPDIR": "/root/lanyun-fs/transformerlab_home/tmp",
        # pyngrok + ngrok
        "XDG_CONFIG_HOME": "/root/lanyun-fs/transformerlab_home",
        "NGROK_CONFIG": "/root/lanyun-fs/transformerlab_home/ngrok/ngrok.yml",
        # Unsloth
        "UNSLOTH_COMPILED_CACHE": "/root/lanyun-fs/transformerlab_home/unsloth_compiled_cache",
        # flashinfer (vLLM's topk_topp sampler). Defaults to
        # ~/.cache/flashinfer which lives on the system disk and is full.
        # FLASHINFER_WORKSPACE_BASE changes the base dir used for both the
        # cache and the workspace, so the makedirs() in flashinfer.jit.core
        # succeeds instead of throwing ENOSPC.
        "FLASHINFER_WORKSPACE_BASE": "/root/lanyun-fs/transformerlab_home",
        # vLLM itself. Defaults to ~/.cache/vllm and ~/.config/vllm on the
        # system disk. Without overrides, registry._save_modelinfo_to_cache
        # fails with ENOSPC during model resolution.
        "VLLM_CACHE_ROOT": "/root/lanyun-fs/transformerlab_home/.cache/vllm",
        "VLLM_CONFIG_ROOT": "/root/lanyun-fs/transformerlab_home/.config/vllm",
        # Triton (the topk_topp_sampler kernel). Defaults to ~/.triton/cache
        # on the system disk and ENOSPCs when the sampler fires. Set this
        # before the first inference, not after.
        "TRITON_CACHE_DIR": "/root/lanyun-fs/transformerlab_home/.triton/cache",
        # XDG cache home for any tool that respects it (vLLM config etc).
        "XDG_CACHE_HOME": "/root/lanyun-fs/transformerlab_home/.cache",
    }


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
    # Treat empty MERGED_DIR (user left the field blank in the UI) as
    # "use default". os.environ.get returns '' when the var is set but
    # empty, which then causes os.makedirs('') to raise FileNotFoundError.
    merged_dir = (
        os.environ.get("MERGED_DIR", "").strip()
        or f"/root/lanyun-fs/transformerlab_home/merged_models/{os.environ.get('_TFL_JOB_ID', 'adhoc')}"
    )
    os.makedirs(merged_dir, exist_ok=True)

    # 1) Merge LoRA + base -> full model.
    # Unsloth's `save_pretrained_merged` for bnb-4bit bases is buggy in this
    # version: even with `merged_4bit_forced` it silently writes only LoRA
    # adapter files (adapter_config.json + adapter_model.safetensors) without
    # config.json or the actual merged weights. The merge "succeeds" with
    # rc=0 and "MERGE_DONE", but vLLM then fails to load the directory.
    #
    # Workaround: do the merge ourselves with plain transformers + peft.
    # Use the *original* 16-bit base (not Unsloth's bnb-4bit pre-quantized
    # variant) and load the LoRA adapter on top, then merge_and_unload.
    # The LoRA was trained against the bnb-4bit base but the deltas apply
    # to the underlying weights regardless of representation, so a 16-bit
    # base produces equivalent outputs.
    #
    # We ignore the `base_model` env var because the bnb-4bit variants
    # (`unsloth/Qwen2.5-0.5B-Instruct-unsloth-bnb-4bit`) cause the Unsloth
    # merge path to misbehave; using the upstream Qwen org repo gives us a
    # clean 16-bit base that PEFT can merge cleanly.
    merge_base = "Qwen/Qwen2.5-0.5B-Instruct"

    # Build the env the merge subprocess needs. We strip the proxy because
    # the lab's `academic-proxy` blocks hf-mirror.com with 403, and we add
    # every cache redirect we know of (see _data_disk_env) so nothing tries
    # to write to /root/.cache or /tmp on the full system disk.
    merge_env = os.environ.copy()
    merge_env.update(_data_disk_env())
    for _k in ("https_proxy", "http_proxy", "HTTPS_PROXY", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        merge_env.pop(_k, None)

    merge_log = open(LOG_FILES[0], "a", buffering=1)
    merge = subprocess.Popen(
        [
            sys.executable,
            "-c",
            f"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

print("Loading 16-bit base from HF mirror:", '{merge_base}')
base = AutoModelForCausalLM.from_pretrained(
    '{merge_base}',
    dtype=torch.bfloat16,
)
tokenizer = AutoTokenizer.from_pretrained('{merge_base}')

print("Attaching LoRA adapter:", '{adapter_path}')
peft_model = PeftModel.from_pretrained(base, '{adapter_path}')

print("Merging LoRA into base...")
merged = peft_model.merge_and_unload()
del peft_model

print("Saving merged model to", '{merged_dir}')
merged.save_pretrained('{merged_dir}', safe_serialization=True)
tokenizer.save_pretrained('{merged_dir}')
print('MERGE_DONE')
""",
        ],
        stdout=merge_log,
        stderr=subprocess.STDOUT,
        env=merge_env,
    )
    rc = merge.wait()
    if rc != 0:
        _dump(LOG_FILES[0])
        sys.exit(f"merge failed rc={rc}")
    # Sanity check: ensure config.json was written. If only adapter files are
    # present, the merge silently fell back to LoRA-only save and vLLM will
    # fail. Surface this clearly instead of letting vLLM fail with a
    # cryptic pydantic ValidationError.
    if not (pathlib.Path(merged_dir) / "config.json").exists():
        _dump(LOG_FILES[0])
        sys.exit("merge produced no config.json. Check merge.log above for errors.")

    # 2) vLLM OpenAI server. Pass the data-disk env so flashinfer's JIT
    # workspace, vLLM's own compile cache, and the HF cache all live on
    # /root/lanyun-fs. Without this, vLLM 0.23 hits ENOSPC on
    # /root/.cache/flashinfer during the sampler init and the EngineCore
    # subprocess dies with no clear error.
    vllm_env = os.environ.copy()
    vllm_env.update(_data_disk_env())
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
            merge_base.split("/")[-1],
        ],
        stdout=vllm_log,
        stderr=subprocess.STDOUT,
        env=vllm_env,
    )

    if not _wait_http("http://127.0.0.1:8000/v1/models", 600):
        _dump(LOG_FILES[1])
        vllm.terminate()
        sys.exit("vLLM failed to start")

    # 3) Gradio chat
    gradio_env = os.environ.copy()
    gradio_env.update(_data_disk_env())
    gradio_log = open(LOG_FILES[2], "a", buffering=1)
    gradio = subprocess.Popen(
        [sys.executable, "interactive-unsloth-merge-vllm/gradio_chat.py"],
        stdout=gradio_log,
        stderr=subprocess.STDOUT,
        env=gradio_env,
    )

    # 4) ngrok is already running — the SSH provider's wrapper script
    # (`tfl-remote-trap`) launches ngrok before invoking this script, using
    # `~/ngrok-unsloth-merge-vllm.yml` with both `vllm_api` and
    # `gradio_chat_ui` tunnels. Its public URL lands in `/tmp/ngrok.log`.
    # Starting a second ngrok here would race for the same fixed domain
    # and, worse, would inherit our `https_proxy` env var, which corrupts
    # ngrok's CRL fetch with "asn1: structure error" and bricks auth.
    print("ngrok URL is in /tmp/ngrok.log (started by wrapper)", flush=True)
    print(f"API server listening at http://127.0.0.1:8000", flush=True)

    try:
        while True:
            time.sleep(60)
            for p in [vllm, gradio]:
                if p.poll() is not None:
                    sys.exit(f"subprocess {p.args} died")
    except KeyboardInterrupt:
        pass
    finally:
        for p in [vllm, gradio]:
            try:
                p.terminate()
            except Exception:
                pass


if __name__ == "__main__":
    main()
