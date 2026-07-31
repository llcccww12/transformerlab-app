"""SSH compute provider: runs tasks on a remote server via SSH."""

import getpass
import hashlib
import json
import logging
import os
import paramiko
import tempfile
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Union

# Shared cache: maps job_id -> local job directory (where SSH-synced
# stdout.log lives). Rebuilt at most every 60s, so the cost of scanning
# /Users/<user>/.transformerlab/orgs/*/experiments/*/jobs/ is amortized.
_LOCAL_JOB_DIR_CACHE: Dict[str, str] = {}
_LOCAL_JOB_DIR_CACHE_TS: float = 0.0
_LOCAL_JOB_DIR_CACHE_TTL = 60.0


def _local_orgs_root() -> str:
    """Return the local app orgs root, independent of macOS /Users/<user> layout.

    Uses TFL_HOME_DIR (set by the lab SDK at startup) when available, otherwise
    falls back to ~/.transformerlab/orgs. This lets the SSH provider run on
    Linux/Ubuntu where /Users/<user> doesn't exist.
    """
    home = os.environ.get("TFL_HOME_DIR")
    if home:
        return os.path.join(home, "orgs")
    return os.path.expanduser("~/.transformerlab/orgs")


def _find_local_job_dir(job_id: str) -> Optional[str]:
    """Return the local job directory for a given job_id, or None.

    SSH provider jobs run on a remote host; their stdout.log is synced
    back to the local workspace by run.sh. This locates that local copy.
    """
    global _LOCAL_JOB_DIR_CACHE, _LOCAL_JOB_DIR_CACHE_TS
    now = time.time()
    if (
        now - _LOCAL_JOB_DIR_CACHE_TS > _LOCAL_JOB_DIR_CACHE_TTL
        or not _LOCAL_JOB_DIR_CACHE
    ):
        _LOCAL_JOB_DIR_CACHE.clear()
        root = _local_orgs_root()
        try:
            import glob as _glob

            for path in _glob.glob(f"{root}/*/workspace/experiments/*/jobs/*/"):
                jid = os.path.basename(path.rstrip("/"))
                _LOCAL_JOB_DIR_CACHE[jid] = path
        except Exception:
            pass
        _LOCAL_JOB_DIR_CACHE_TS = now

    path = _LOCAL_JOB_DIR_CACHE.get(job_id)
    if path and os.path.exists(os.path.join(path, "stdout.log")):
        return path
    return None


from .base import ComputeProvider
from .models import (
    ClusterConfig,
    GpuInfo,
    JobConfig,
    ClusterStatus,
    JobInfo,
    ResourceInfo,
    ClusterState,
    JobState,
)

logger = logging.getLogger(__name__)


class SSHProvider(ComputeProvider):
    """
    Provider that runs tasks on a remote server via SSH.

    This provider connects to a remote Linux server via SSH and executes
    commands there. It does not require any scheduler like SLURM - it
    simply runs commands in the background on the remote server.

    Use cases:
    - Connecting to a single GPU server
    - Running training jobs on a remote machine
    - Simple remote execution without scheduler overhead
    """

    def __init__(
        self,
        ssh_host: str,
        ssh_user: Optional[str] = None,
        ssh_key_path: Optional[str] = None,
        ssh_port: int = 22,
        ssh_password: Optional[str] = None,
        extra_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize SSH provider.

        Args:
            ssh_host: SSH hostname or IP address
            ssh_user: SSH username (defaults to current user)
            ssh_key_path: Path to SSH private key
            ssh_port: SSH port (default: 22)
            ssh_password: SSH password (optional, prefer key-based auth)
            extra_config: Additional provider-specific configuration
        """
        self.ssh_host = ssh_host
        self.ssh_user = ssh_user or os.getenv("USER", "root")
        self.ssh_key_path = ssh_key_path
        self.ssh_port = ssh_port
        self.ssh_password = ssh_password
        self.extra_config = extra_config or {}
        self._jobs: Dict[str, Dict[str, Any]] = {}  # In-memory job tracking
        self._sync_threads: Dict[str, threading.Event] = {}  # Track sync stop events
        # Persistent job registry (shared across provider instances on the same host).
        # The provider is instantiated per-request, so we need a place to persist
        # job metadata so get_cluster_status/cancel_job can find jobs started by
        # other requests. Use stable hashlib-based hash so all instances on the
        # same host share the same registry file.
        registry_key = f"{ssh_host}:{ssh_port}:{ssh_user}"
        registry_hash = hashlib.md5(registry_key.encode()).hexdigest()[:8]
        self._registry_path = os.path.join(
            tempfile.gettempdir(),
            f"ssh_provider_jobs_{registry_hash}.json",
        )
        self._load_registry()

    def _get_ssh_client(self):
        """Create and return a paramiko SSH client."""
        try:
            import paramiko
        except ImportError:
            raise ImportError(
                "paramiko is required for SSH provider. Install with: pip install paramiko"
            )

        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

        connect_kwargs: Dict[str, Any] = {
            "hostname": self.ssh_host,
            "port": self.ssh_port,
            "username": self.ssh_user,
        }

        if self.ssh_key_path:
            key_path = os.path.expanduser(self.ssh_key_path)
            if not os.path.exists(key_path):
                raise FileNotFoundError(f"SSH key file not found: {key_path}")
            connect_kwargs["key_filename"] = key_path

        if self.ssh_password:
            connect_kwargs["password"] = self.ssh_password

        connect_kwargs["allow_agent"] = False
        connect_kwargs["look_for_keys"] = self.ssh_key_path is not None

        ssh.connect(**connect_kwargs, timeout=10)
        return ssh

    # ------------------------------------------------------------------
    # Data-disk auto-detection
    # ------------------------------------------------------------------
    _DISK_PATHS_TO_CHECK = (
        "/root/lanyun-fs",  # lanyun.net private storage (200GB)
        "/root/lanyun-tmp",  # lanyun.net temporary storage (50GB)
        "/data",
        "/mnt/data",
        "/tmp",
    )

    REMOTE_HOME_DIR = "/root/lanyun-fs/transformerlab_home"

    def _remote_env_overrides(self, local_job_dir: str | None = None) -> dict:
        """Env vars set on every remote SSH session so the lab SDK writes
        to the data disk instead of the remote system disk.

        The lab SDK (lab/dirs.py:16) reads TFL_HOME_DIR exactly once at import
        time, then derives every path (workspace, experiments, jobs, models)
        from it. By overriding TFL_HOME_DIR here we point all remote writes at
        the private data disk (/root/lanyun-fs, 200 GB) without touching the
        remote machine's system overlay (which is 100% full on lanyun.net).

        We also override TFL_WORKSPACE_DIR (which get_workspace_dir() prefers
        over TFL_HOME_DIR derivation) so that the lab SDK's workspace and
        home stay consistent on the remote. Without this, lab.save_model()
        writes to the Mac local path stored in TFL_WORKSPACE_DIR, which is
        wrong because that path doesn't exist on the remote.

        Args:
            local_job_dir: Local Mac path for this job, e.g.
                /Users/<user>/.transformerlab/orgs/<org>/workspace/experiments/<exp>/jobs/<id>.
                Used to derive the remote workspace suffix.
        """
        overrides = {
            "TFL_HOME_DIR": self.REMOTE_HOME_DIR,
            "TFL_STORAGE_PROVIDER": "local",
        }
        if local_job_dir:
            local_anchor = os.path.expanduser("~/.transformerlab")
            if not local_job_dir.startswith(local_anchor):
                # Fallback to TFL_HOME_DIR (set by lab SDK)
                tfl_home = os.environ.get("TFL_HOME_DIR")
                if tfl_home:
                    local_anchor = tfl_home
            if local_job_dir.startswith(local_anchor):
                # Strip the trailing /experiments/<exp>/jobs/<id> segment
                # so TFL_WORKSPACE_DIR points at the workspace root, not
                # the job directory. lab SDK derives the job path from
                # <workspace>/experiments/<exp>/jobs/<id> and would
                # otherwise produce ".../workspace/experiments/<exp>/jobs/<id>/experiments/<exp>/jobs/<id>/..."
                # with the wrong suffix.
                suffix = local_job_dir[
                    len(local_anchor) :
                ]  # "/orgs/<org_id>/workspace/experiments/<exp>/jobs/<id>"
                # Walk back to the workspace root
                marker = "/experiments/"
                idx = suffix.find(marker)
                if idx >= 0:
                    workspace_suffix = suffix[:idx]  # "/orgs/<org_id>/workspace"
                    overrides["TFL_WORKSPACE_DIR"] = (
                        f"{self.REMOTE_HOME_DIR}{workspace_suffix}"
                    )
        return overrides

    def describe_remote_path(self, remote_path: str) -> dict:
        """SFTP listdir + per-file stat to describe a remote directory.

        Returns:
            {"files": [name, ...], "size_bytes": int}

        Stat failures (e.g. one file is unreadable) are skipped; the rest
        still contribute to size_bytes. Best-effort: callers should treat
        size_bytes as approximate.
        """
        ssh = self._get_ssh_client()
        try:
            sftp = ssh.open_sftp()
            try:
                entries = sftp.listdir(remote_path)
                total = 0
                for name in entries:
                    try:
                        total += sftp.stat(f"{remote_path}/{name}").st_size
                    except Exception:
                        pass
                return {"files": sorted(entries), "size_bytes": total}
            finally:
                sftp.close()
        finally:
            ssh.close()

    def _resolve_remote_job_dir(self, local_job_dir: str) -> str:
        """Pick where to put the remote job dir. If the system disk is
        >90% full, redirect to a writable data disk so installs don't
        fail due to "No space left on device".

        Args:
            local_job_dir: The path the local sync uses (e.g.
                /Users/laiweichao/.transformerlab/.../jobs/<job_id>)

        Returns:
            Path on the remote host where the job should run.
        """
        try:
            ssh = self._get_ssh_client()
            try:
                # Get the system disk usage
                stdin, stdout, stderr = ssh.exec_command(
                    "df / --output=pcent 2>/dev/null | tail -1", timeout=5
                )
                pct = stdout.read().decode("utf-8").strip().rstrip("%")
                if pct.isdigit() and int(pct) < 90:
                    # System disk has plenty of space; use the original path
                    return local_job_dir
            finally:
                ssh.close()
        except Exception:
            # If anything fails, just use the original path
            return local_job_dir

        # System disk is full. Find a writable data disk.
        ssh = self._get_ssh_client()
        try:
            for candidate in self._DISK_PATHS_TO_CHECK:
                # Check if the path exists and is writable
                check_cmd = (
                    f"[ -d '{candidate}' ] && [ -w '{candidate}' ] "
                    f"&& echo OK || echo NO"
                )
                stdin, stdout, stderr = ssh.exec_command(check_cmd, timeout=5)
                result = stdout.read().decode("utf-8").strip()
                if result == "OK":
                    # Map the local path under the remote home dir so the
                    # path layout matches TFL_HOME_DIR / TFL_WORKSPACE_DIR
                    # that _remote_env_overrides sets. Strip the local
                    # /Users/<user>/.transformerlab prefix so we don't
                    # embed the Mac username on the remote.
                    local_anchor = os.path.expanduser("~/.transformerlab")
                    if not local_job_dir.startswith(local_anchor):
                        tfl_home = os.environ.get("TFL_HOME_DIR")
                        if tfl_home:
                            local_anchor = tfl_home
                    rel_path = local_job_dir
                    if rel_path.startswith(local_anchor):
                        rel_path = rel_path[len(local_anchor) :]
                    new_path = f"{self.REMOTE_HOME_DIR}{rel_path}"
                    logger.info(
                        f"System disk >=90% full; redirecting remote job "
                        f"from {local_job_dir} to {new_path}"
                    )
                    return new_path
        finally:
            ssh.close()

        # Fall back to original path (will likely fail, but no better option)
        return local_job_dir

    # ------------------------------------------------------------------
    # Global registry of running SSH providers so the server can clean up
    # ------------------------------------------------------------------

    def _load_registry(self) -> None:
        """Load jobs from the persistent registry file."""
        try:
            if os.path.exists(self._registry_path):
                with open(self._registry_path) as f:
                    self._jobs = json.load(f)
        except Exception:
            self._jobs = {}
        # Sync with filesystem: jobs whose index.json has been soft-deleted
        # (status=DELETED) should not appear in the active registry, otherwise
        # get_clusters_detailed wastes SSH round-trips on every page load.
        self._purge_deleted_jobs()

    def _purge_deleted_jobs(self) -> None:
        """Remove registry entries whose filesystem index.json is DELETED."""
        try:
            import glob as _glob

            deleted_ids: set = set()
            for index_path in _glob.glob(
                os.path.join(
                    _local_orgs_root(), "*/workspace/experiments/*/jobs/*/index.json"
                )
            ):
                try:
                    with open(index_path) as f:
                        data = json.load(f)
                    if data.get("status") == "DELETED":
                        deleted_ids.add(data.get("id", ""))
                except Exception:
                    pass
            if not deleted_ids:
                return
            before = len(self._jobs)
            self._jobs = {k: v for k, v in self._jobs.items() if k not in deleted_ids}
            if len(self._jobs) != before:
                self._save_registry()
                logger.info(
                    f"SSH registry: purged {before - len(self._jobs)} DELETED job(s)"
                )
        except Exception as e:
            logger.debug(f"purge_deleted_jobs failed: {e}")

    def _save_registry(self) -> None:
        """Save jobs to the persistent registry file."""
        try:
            # Only persist serializable fields
            serializable = {}
            for k, v in self._jobs.items():
                serializable[k] = {
                    "cluster_name": v.get("cluster_name"),
                    "job_dir": v.get("job_dir"),
                    "status": v.get("status"),
                    "started_at": v.get("started_at"),
                    "internal_job_id": v.get("internal_job_id"),
                }
            with open(self._registry_path, "w") as f:
                json.dump(serializable, f)
        except Exception as e:
            logger.debug(f"Failed to save SSH job registry: {e}")

    def _find_job_by_cluster(self, cluster_name: str) -> Optional[Dict[str, Any]]:
        """Find a job in the registry by cluster_name."""
        for job_id, job_info in self._jobs.items():
            if job_info.get("cluster_name") == cluster_name:
                return {"job_id": job_id, **job_info}
        return None

    def _ssh_execute(self, command: str, timeout: int = 2) -> tuple[str, str, int]:
        """
        Execute command via SSH. Default timeout is 2s — callers that need a
        long-running command must pass timeout explicitly. Connection errors
        are returned as empty output with a non-zero exit code so callers
        can degrade gracefully when the remote is unreachable.

        Returns:
            Tuple of (stdout, stderr, exit_code). On connection failure,
            exit_code is -1 and stderr holds the error message.
        """
        try:
            ssh = self._get_ssh_client()
        except Exception as e:
            return "", f"SSH connect failed: {e}", -1
        try:
            stdin, stdout, stderr = ssh.exec_command(command, timeout=timeout)
            exit_code = stdout.channel.recv_exit_status()
            stdout_str = stdout.read().decode("utf-8")
            stderr_str = stderr.read().decode("utf-8")
            return stdout_str, stderr_str, exit_code
        except Exception as e:
            return "", f"SSH exec failed: {e}", -1
        finally:
            try:
                ssh.close()
            except Exception:
                pass

    def _ssh_execute_background(self, command: str, job_dir: str) -> str:
        """
        Execute command in background on remote server.

        Returns:
            Job ID (UUID)
        """
        job_id = str(uuid.uuid4())[:8]

        # Create a script that runs the command and writes output to files.
        # The script first ensures Python and uv are available. Uses fast
        # Chinese mirror (Tsinghua) for uv download to avoid slow upstream.
        script_content = f"""#!/bin/bash
# Transformer Lab SSH Provider - Background Job
JOB_ID="{job_id}"
JOB_DIR="{job_dir}"

# Create job directory
mkdir -p "$JOB_DIR"

# Write PID file
echo $$ > "$JOB_DIR/pid"

# Setup PATH: include common Python/uv locations
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/root/miniconda/bin:/opt/conda/bin:/usr/local/bin:$PATH"

# Enable academic acceleration (if available on the remote host, e.g. lanyun.net).
# This accelerates access to GitHub, HuggingFace, etc. No-op if the script
# does not exist, so safe to leave in.
if [ -f /etc/network_turbo ]; then
  source /etc/network_turbo 2>/dev/null || true
  # The academic acceleration proxy only allows specific domains (github.com,
  # huggingface.co, etc.). Add PyPI and pip mirrors to no_proxy so pip/uv
  # can reach them directly without going through the restricted proxy.
  export no_proxy="$no_proxy,pypi.org,pypi.python.org,files.pythonhosted.org,pypi.tuna.tsinghua.edu.cn,mirrors.aliyun.com,mirrors.cloud.tencent.com,bin.equinox.io,bin.ngrok.com,download.ngrok.com,ngrok.com,cdn.ngrok.com"
fi
# Note: do NOT unset proxy here. pip / uv / apt-get downloads in the parent
# shell rely on the academic acceleration proxy. The interactive gallery
# wrapper (interactive_gallery_utils.build_ngrok_tunnel_command) unsets
# proxy inside the ngrok subshell only, where the corrupted CRL fetch
# from the proxy would otherwise kill the tunnel.

# Configure pip to use a fast Chinese mirror for downloading packages.
# Default pypi.org is very slow from Chinese cloud servers (often <100KB/s),
# but Tsinghua/Aliyun mirrors are 10-50x faster.
export PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
export UV_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"

# Pin uv/pip cache to the data disk. The system disk is often full on
# Chinese cloud GPUs (root overlay is 30 GB and tends to be 100% full),
# and uv's default cache at ~/.cache/uv lives there, which causes
# "No space left on device" when downloading torch / transformers.
export UV_CACHE_DIR="/root/lanyun-fs/uv-cache"
export PIP_CACHE_DIR="/root/lanyun-fs/pip-cache"
export HF_HOME="/root/lanyun-fs/hf-cache"
export TRANSFORMERS_CACHE="/root/lanyun-fs/hf-cache"
export TMPDIR="/root/lanyun-fs/transformerlab_home/tmp"
export XDG_CONFIG_HOME="/root/lanyun-fs/transformerlab_home"
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$HF_HOME" "$TMPDIR" "$XDG_CONFIG_HOME" 2>/dev/null || true
# Ensure the lab SDK home dir exists on the data disk. The lab SDK
# checks that TFL_HOME_DIR exists at import time and exits if it does not.
mkdir -p "/root/lanyun-fs/transformerlab_home" 2>/dev/null || true

# Set up a uv-managed virtual environment so `uv pip install` works.
# Tasks that use `uv pip install` in setup will fail without this because
# uv refuses to install into the system Python unless --system is passed.
if command -v uv >/dev/null 2>&1 && [ -z "$VIRTUAL_ENV" ]; then
  VENV_DIR="$JOB_DIR/.venv"
  if [ ! -d "$VENV_DIR" ]; then
    echo "[ssh-provider] Creating virtual env at $VENV_DIR..." >> "$JOB_DIR/stdout.log"
    uv venv "$VENV_DIR" --python 3.11 >> "$JOB_DIR/stdout.log" 2>&1 || true
  fi
  if [ -d "$VENV_DIR" ]; then
    export VIRTUAL_ENV="$VENV_DIR"
    export PATH="$VENV_DIR/bin:$PATH"
    # Install Transformer Lab SDK into the venv so training scripts
    # that do `from lab import lab` can find it. Many gallery tasks
    # (e.g. unsloth-llm-train) depend on this. uv venv doesn't include
    # pip, so we use uv pip install with --python pointing at the venv.
    if [ -d "$VENV_DIR" ]; then
      echo "[ssh-provider] Installing transformerlab SDK into venv..." >> "$JOB_DIR/stdout.log"
      VENV_PYTHON="$VENV_DIR/bin/python"
      if [ -x "$VENV_PYTHON" ]; then
        uv pip install --python "$VENV_PYTHON" transformerlab >> "$JOB_DIR/stdout.log" 2>&1 || true
      else
        uv pip install --python "$VENV_DIR/bin/python3" transformerlab >> "$JOB_DIR/stdout.log" 2>&1 || true
      fi
    fi
  fi
fi

# Redirect shell $HOME to the data disk so any `~/foo` path in the task
# setup/run commands resolves there. The system disk is 100% full on
# Chinese cloud GPUs (overlay 30 GB), so resolving ~ to /root would
# make uv venv / pip install fail with "No space left on device".
export HOME="/root/lanyun-fs/transformerlab_home"
cd "$HOME" || true

# Patch huggingface_hub to add a Volume stub if missing.
# trackio 0.33.0 (pinned by transformerlab SDK) imports `Volume` from
# huggingface_hub at module load time, but newer huggingface_hub (>=0.36)
# removed/never-added it. This breaks `import trackio` even though we only
# want local-trackio (no Spaces deploy). Injecting a minimal stub class lets
# trackio import successfully and write metrics to TRACKIO_DIR.
if [ -n "$VIRTUAL_ENV" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
  VENV_SITE=$("$VIRTUAL_ENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  cat > "$VENV_SITE/_tfl_trackio_compat.py" <<'EOF_TFL_STUB'
import huggingface_hub
if not hasattr(huggingface_hub, 'Volume'):
    class Volume:
        def __init__(self, *args, **kwargs):
            raise NotImplementedError('HF Spaces deploy via trackio is disabled')
    huggingface_hub.Volume = Volume
EOF_TFL_STUB
  echo 'import _tfl_trackio_compat' > "$VENV_SITE/_tfl_trackio_compat.pth"
  echo "[ssh-provider] Installed trackio Volume stub at $VENV_SITE/_tfl_trackio_compat.py"
fi

# Detect or install uv (needed for 'uv pip install' style setup commands).
# Use Tsinghua mirror for fast download in China.
if ! command -v uv >/dev/null 2>&1; then
  echo "[ssh-provider] Installing uv..." >> "$JOB_DIR/stdout.log"
  # Try Tsinghua mirror first (fast in China), fall back to upstream
  if curl -fsSL --max-time 10 https://pypi.tuna.tsinghua.edu.cn/uv/install.sh 2>/dev/null | sh >> "$JOB_DIR/stdout.log" 2>&1; then
    echo "[ssh-provider] Installed uv from Tsinghua mirror" >> "$JOB_DIR/stdout.log"
  else
    curl -LsSf --max-time 60 https://astral.sh/uv/install.sh | sh >> "$JOB_DIR/stdout.log" 2>&1 || echo "[ssh-provider] WARNING: uv install failed" >> "$JOB_DIR/stdout.log"
  fi
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

# Ensure a Python interpreter is available. Use existing conda/miniconda first
# (many remote GPU servers have it pre-installed), then uv as fallback.
if ! command -v python >/dev/null 2>&1 && ! command -v python3 >/dev/null 2>&1; then
  if command -v uv >/dev/null 2>&1; then
    echo "[ssh-provider] Installing Python via uv..." >> "$JOB_DIR/stdout.log"
    uv python install 3.11 >> "$JOB_DIR/stdout.log" 2>&1 || true
  fi
fi

# Run the command and capture output
cd "$JOB_DIR" || exit 1
({command}) >> stdout.log 2>> stderr.log
EXIT_CODE=$?

# Write exit code
echo $EXIT_CODE > exit_code
echo "completed" > status

# Cleanup
rm -f "$JOB_DIR/pid"
"""

        # Write script to remote and execute in background
        ssh = self._get_ssh_client()
        try:
            # Create job directory
            ssh.exec_command(f"mkdir -p {job_dir}")

            # Write the script
            script_path = f"{job_dir}/run.sh"
            sftp = ssh.open_sftp()
            with sftp.file(script_path, "w") as f:
                f.write(script_content)
            sftp.close()

            # Make executable and run in background.
            # Use setsid + explicit stdin/stdout/stderr redirection so the
            # child survives the SSH channel closing. Plain `nohup ... &`
            # is unreliable — the SSH server may send SIGHUP to the child
            # process group when the channel closes, killing run.sh before
            # the task's setup command can run.
            ssh.exec_command(
                f"chmod +x {script_path} && "
                f"setsid bash -c 'exec {script_path}' </dev/null >/dev/null 2>&1 &"
            )
            # Brief sleep so the detached process has time to fork off
            # before exec_command's channel closes.
            import time as _time

            _time.sleep(1)

            return job_id
        finally:
            ssh.close()

    def _sync_output_to_local(
        self,
        remote_job_dir: str,
        local_job_dir: str,
        job_id: str,
        stop_event: threading.Event,
    ) -> None:
        """
        Background thread that periodically copies output files from remote
        job_dir to local job_dir so the UI can display them.
        """
        os.makedirs(local_job_dir, exist_ok=True)
        while not stop_event.is_set():
            try:
                ssh = self._get_ssh_client()
                try:
                    # Try to read stdout.log from remote
                    local_stdout = os.path.join(local_job_dir, "stdout.log")
                    try:
                        with open(local_stdout, "wb") as f:
                            stdin, stdout, stderr = ssh.exec_command(
                                f"cat {remote_job_dir}/stdout.log 2>/dev/null"
                            )
                            f.write(stdout.read())
                    except Exception:
                        pass

                    # Try to read stderr.log from remote
                    local_stderr = os.path.join(local_job_dir, "stderr.log")
                    try:
                        with open(local_stderr, "wb") as f:
                            stdin, stdout, stderr = ssh.exec_command(
                                f"cat {remote_job_dir}/stderr.log 2>/dev/null"
                            )
                            f.write(stdout.read())
                    except Exception:
                        pass

                    # Check if job has completed (look for status file)
                    try:
                        stdin, stdout, stderr = ssh.exec_command(
                            f"cat {remote_job_dir}/status 2>/dev/null"
                        )
                        status = stdout.read().decode("utf-8").strip()

                        # Always update the lab-SDK-style output file so the
                        # UI shows progress in real-time (not just on completion).
                        local_output = os.path.join(
                            local_job_dir, f"output_{job_id}.txt"
                        )
                        try:
                            stdin, stdout, stderr = ssh.exec_command(
                                f"cat {remote_job_dir}/stdout.log 2>/dev/null"
                            )
                            with open(local_output, "wb") as f:
                                f.write(stdout.read())
                        except Exception:
                            pass

                        if status in ("completed", "stopped", "cancelled"):
                            # Read exit code
                            try:
                                stdin, stdout, stderr = ssh.exec_command(
                                    f"cat {remote_job_dir}/exit_code 2>/dev/null"
                                )
                                exit_code = stdout.read().decode("utf-8").strip()
                                with open(
                                    os.path.join(local_job_dir, "exit_code"), "w"
                                ) as f:
                                    f.write(exit_code or "0")
                            except Exception:
                                pass

                            # Sync index.json so progress / completion_status / end_time
                            # surface in the UI. Mtime-guarded to preserve the local
                            # launch_progress we wrote before launch.
                            try:
                                sftp = ssh.open_sftp()
                                try:
                                    remote_index = f"{remote_job_dir}/index.json"
                                    local_index = f"{local_job_dir}/index.json"
                                    remote_mtime = sftp.stat(remote_index).st_mtime
                                    local_mtime = (
                                        os.path.getmtime(local_index)
                                        if os.path.exists(local_index)
                                        else 0
                                    )
                                    if _should_sync_index(remote_mtime, local_mtime):
                                        tmp_index = f"{local_index}.tmp"
                                        sftp.get(remote_index, tmp_index)
                                        os.replace(tmp_index, local_index)
                                finally:
                                    sftp.close()
                            except Exception:
                                pass  # best-effort; loop retries next tick
                            break
                    except Exception:
                        pass
                finally:
                    ssh.close()
            except Exception as e:
                logger.debug(f"SSH output sync error (will retry): {e}")

            # Sleep before next sync
            stop_event.wait(timeout=3.0)

    def launch_cluster(
        self,
        cluster_name: str,
        config: ClusterConfig,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Launch a job on the remote server via SSH.

        Args:
            cluster_name: Name of the cluster/job
            config: Cluster configuration
            on_status: Optional status callback

        Returns:
            Dictionary with launch result
        """
        # Use the real job_id from provider_config so UI can find the job.
        # Fall back to cluster_name if not provided (backward compat).
        job_id = (config.provider_config or {}).get("job_id") or cluster_name
        local_job_dir = (config.provider_config or {}).get("workspace_dir")
        if not local_job_dir:
            raise ValueError(
                "SSH provider requires workspace_dir in provider_config "
                "(should be set by launch_template)"
            )

        # Remote directory: if the remote system disk is full (>90%),
        # redirect the job to a data disk (e.g. /root/lanyun-fs on lanyun)
        # instead of the system disk. The local sync still reads/writes
        # the local path so the UI keeps working.
        remote_job_dir = self._resolve_remote_job_dir(local_job_dir)

        # Force the lab SDK on the remote to use the data disk rather than
        # the remote machine's default ~/.transformerlab (which would land
        # on the system disk and hit "no space left on device"). The remote
        # sees its own filesystem; we never embed Mac paths into it.
        #
        # remote_env MUST come last in the merge so it overrides any
        # TFL_WORKSPACE_DIR / TFL_HOME_DIR that the launch_template
        # populated from the local Mac path.
        remote_env = self._remote_env_overrides(local_job_dir)
        config.env_vars = {**(config.env_vars or {}), **remote_env}

        def _status(msg: str) -> None:
            if on_status:
                try:
                    on_status(msg)
                except Exception:
                    pass

        _status("Connecting to remote server")

        # Build the command to run on remote
        commands = []

        # Add setup commands if provided
        if config.setup:
            commands.append(config.setup)

        # Add environment variables
        for key, value in config.env_vars.items():
            commands.append(f"export {key}={value}")

        # Add the main run command
        if config.run:
            commands.append(config.run)

        full_command = (
            " && ".join(commands) if commands else "echo 'No command specified'"
        )

        # Execute on remote server
        try:
            _status("Starting remote job")
            internal_job_id = self._ssh_execute_background(full_command, remote_job_dir)

            # Track the job (in memory + persistent registry)
            self._jobs[job_id] = {
                "internal_job_id": internal_job_id,
                "cluster_name": cluster_name,
                "job_dir": remote_job_dir,
                "status": "running",
                "started_at": time.time(),
            }
            self._save_registry()

            # Start background thread to sync output from remote to local
            stop_event = threading.Event()
            sync_thread = threading.Thread(
                target=self._sync_output_to_local,
                args=(remote_job_dir, local_job_dir, job_id, stop_event),
                daemon=True,
                name=f"ssh-output-sync-{job_id[:8]}",
            )
            sync_thread.start()
            self._sync_threads[job_id] = stop_event
            register_ssh_provider(self)

            _status("Job started")

            return {
                "cluster_name": cluster_name,
                "job_id": job_id,  # Return the REAL job_id so UI can find it
                "internal_job_id": internal_job_id,
                "job_dir": remote_job_dir,
                "status": "submitted",
                "message": f"Job started on {self.ssh_host}",
            }
        except Exception as e:
            _status(f"Failed to start job: {e}")
            raise

    def stop_cluster(self, cluster_name: str) -> Dict[str, Any]:
        """Stop a running job on the remote server.

        Always stops the sync thread immediately and updates job status,
        even if the SSH kill fails. Returns success quickly so the UI doesn't hang.
        """
        # Reload registry in case a different request started this job
        self._load_registry()

        # Find the job for this cluster
        job_info = self._find_job_by_cluster(cluster_name)
        if job_info is None:
            return {
                "cluster_name": cluster_name,
                "status": "unknown",
                "message": "Job not found",
            }

        job_id = job_info["job_id"]

        # Always stop the sync thread immediately (only if this instance owns it)
        if job_id in self._sync_threads:
            self._sync_threads[job_id].set()
            del self._sync_threads[job_id]

        self._jobs[job_id]["status"] = "stopped"
        self._save_registry()

        # Try to kill the process on remote (best effort, short timeout)
        try:
            job_dir = job_info["job_dir"]
            # Use short timeout so UI doesn't hang
            self._ssh_execute(
                f"kill -9 $(cat {job_dir}/pid 2>/dev/null) 2>/dev/null; "
                f"echo stopped > {job_dir}/status 2>/dev/null || true",
                timeout=5,
            )
        except Exception as e:
            logger.debug(f"SSH stop kill failed (job marked stopped anyway): {e}")
            # Continue - we've already marked the job as stopped locally
            pass

        # If no more jobs on this provider, unregister so the shutdown hook
        # doesn't try to stop an already-stopped provider.
        if not self._jobs:
            unregister_ssh_provider(self)

        return {"cluster_name": cluster_name, "status": "stopped"}

    def get_cluster_status(self, cluster_name: str) -> ClusterStatus:
        """Get the status of a job. Uses persistent registry so works across
        provider instances."""
        # Reload registry in case a different request started this job
        self._load_registry()

        # Find the job
        job_info = self._find_job_by_cluster(cluster_name)
        if job_info is None:
            return ClusterStatus(
                cluster_name=cluster_name,
                state=ClusterState.UNKNOWN,
                status_message="Job not found",
            )

        job_id = job_info["job_id"]
        # SSH unreachable — fall back to local registry status (e.g. "completed")
        # rather than throwing. This keeps the UI responsive when the remote
        # host is down.
        try:
            # Check if job is still running
            job_dir = job_info["job_dir"]
            stdout, stderr, exit_code = self._ssh_execute(
                f"cat {job_dir}/status 2>/dev/null || echo 'running'",
                timeout=2,
            )
            if exit_code == -1:
                raise RuntimeError(stderr)
            status = stdout.strip()

            if status == "completed":
                state = ClusterState.DOWN
                # Update local registry
                self._jobs[job_id]["status"] = "completed"
                self._save_registry()
            elif status == "stopped":
                state = ClusterState.STOPPED
                self._jobs[job_id]["status"] = "stopped"
                self._save_registry()
            else:
                # status == "running" or unknown - check if PID file exists
                try:
                    pid_stdout, _, _ = self._ssh_execute(
                        f"cat {job_dir}/pid 2>/dev/null", timeout=2
                    )
                    if pid_stdout.strip():
                        state = ClusterState.UP
                    else:
                        state = ClusterState.UNKNOWN
                except Exception:
                    state = ClusterState.UNKNOWN

            return ClusterStatus(
                cluster_name=cluster_name,
                state=state,
                status_message=f"Job {job_id[:8]} on {self.ssh_host}",
            )
        except Exception as e:
            return ClusterStatus(
                cluster_name=cluster_name,
                state=ClusterState.UNKNOWN,
                status_message=f"Error checking status: {e}",
            )

    def get_clusters_detailed(self) -> List[Dict[str, Any]]:
        """Get detailed cluster information.

        Queries each job's remote status in parallel via a thread pool, so
        N jobs cost one round-trip instead of N. With 13+ jobs the sequential
        version took 3+ seconds, freezing the UI on the compute-providers page.
        """
        from concurrent.futures import ThreadPoolExecutor

        job_items = list(self._jobs.items())
        if not job_items:
            return []

        def _fetch_status(item):
            job_id, job_info = item
            try:
                return job_id, self.get_cluster_status(job_info["cluster_name"])
            except Exception as exc:
                return job_id, ClusterStatus(
                    cluster_name=job_info.get("cluster_name", ""),
                    state=ClusterState.UNKNOWN,
                    status_message=f"Status check failed: {exc}",
                )

        # Run all status checks in parallel. max_workers caps at the job
        # count so we don't spawn more threads than needed.
        max_workers = min(16, len(job_items))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            statuses = dict(pool.map(_fetch_status, job_items))

        clusters = []
        for job_id, job_info in job_items:
            status = statuses.get(job_id) or ClusterStatus(
                cluster_name=job_info.get("cluster_name", ""),
                state=ClusterState.UNKNOWN,
                status_message="No status returned",
            )
            clusters.append(
                {
                    "cluster_id": job_id,
                    "cluster_name": job_info["cluster_name"],
                    "backend_type": "SSH",
                    "elastic_enabled": False,
                    "max_nodes": 1,
                    "nodes": [
                        {
                            "node_name": self.ssh_host,
                            "is_fixed": True,
                            "is_active": status.state == ClusterState.UP,
                            "state": status.state.value,
                            "reason": status.status_message,
                            "resources": {},
                        }
                    ],
                }
            )
        return clusters

    def get_cluster_resources(self, cluster_name: str) -> ResourceInfo:
        """Get resource information for a cluster."""
        # Try to get GPU info from remote
        try:
            stdout, _, exit_code = self._ssh_execute(
                "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo ''"
            )
            gpus = []
            if exit_code == 0 and stdout.strip():
                for line in stdout.strip().split("\n"):
                    if line.strip():
                        parts = line.split(",")
                        if len(parts) >= 1:
                            gpus.append({"type": parts[0].strip(), "count": 1})
        except Exception:
            gpus = []

        return ResourceInfo(
            cluster_name=cluster_name,
            gpus=gpus,
            cpus=None,
            memory_gb=None,
            num_nodes=1,
        )

    def submit_job(self, cluster_name: str, job_config: JobConfig) -> Dict[str, Any]:
        """Submit a job to an existing cluster."""
        # For SSH provider, submit_job runs a new command
        commands = []
        for key, value in job_config.env_vars.items():
            commands.append(f"export {key}={value}")
        commands.append(job_config.run)

        full_command = " && ".join(commands)
        job_dir = f"/tmp/tfl-job-{job_config.job_name or str(uuid.uuid4())[:8]}"

        job_id = self._ssh_execute_background(full_command, job_dir)
        self._jobs[job_id] = {
            "cluster_name": cluster_name,
            "job_dir": job_dir,
            "status": "running",
            "started_at": time.time(),
        }

        return {"job_id": job_id, "cluster_name": cluster_name}

    def get_job_logs(
        self,
        cluster_name: str,
        job_id: Union[str, int],
        tail_lines: Optional[int] = None,
        follow: bool = False,
    ) -> Union[str, Any]:
        """Get job logs. Tries the locally-synced stdout.log first (registry
        job_dir is the *remote* path, so we look it up by job_id instead),
        then falls back to direct SSH read of the remote file."""
        job_info = self._jobs.get(str(job_id))
        if not job_info:
            return f"Job {job_id} not found"

        # 1) Local synced copy (set by run.sh at job end). The registry
        #    job_dir is a remote path (/root/lanyun-fs/...) which does
        #    not exist locally, so we locate the local copy by job_id.
        local_job_dir = _find_local_job_dir(str(job_id))
        if local_job_dir:
            local_log = os.path.join(local_job_dir, "stdout.log")
            try:
                if tail_lines:
                    with open(local_log) as f:
                        lines = f.readlines()
                        return "".join(lines[-tail_lines:])
                with open(local_log) as f:
                    return f.read()
            except Exception:
                pass

        # 2) Fall back to direct SSH read of the remote file.
        job_dir = job_info["job_dir"]
        try:
            if tail_lines:
                stdout, _, _ = self._ssh_execute(
                    f"tail -n {tail_lines} {job_dir}/stdout.log 2>/dev/null"
                )
            else:
                stdout, _, _ = self._ssh_execute(
                    f"cat {job_dir}/stdout.log 2>/dev/null"
                )
            if stdout:
                return stdout
        except Exception:
            pass

        return "[远程连接中断] 远程 SSH 主机不可达，且本地无缓存的输出文件。"

    def cancel_job(self, cluster_name: str, job_id: Union[str, int]) -> Dict[str, Any]:
        """Cancel a running job."""
        self._load_registry()
        job_info = self._jobs.get(str(job_id))
        if not job_info:
            # Try to find by cluster name
            job_info = self._find_job_by_cluster(cluster_name)
            if job_info:
                job_id = job_info["job_id"]
            else:
                return {"job_id": job_id, "status": "not_found"}

        try:
            job_dir = job_info["job_dir"]
            self._ssh_execute(
                f"kill $(cat {job_dir}/pid 2>/dev/null) 2>/dev/null || true",
                timeout=5,
            )
            self._jobs[str(job_id)]["status"] = "cancelled"
            self._save_registry()
            return {"job_id": job_id, "status": "cancelled"}
        except Exception as e:
            return {"job_id": job_id, "status": "error", "message": str(e)}

    def list_jobs(self, cluster_name: str) -> List[JobInfo]:
        """List jobs for a cluster."""
        jobs = []
        for job_id, job_info in self._jobs.items():
            if job_info["cluster_name"] == cluster_name:
                status = self.get_cluster_status(cluster_name)
                state = (
                    JobState.RUNNING
                    if status.state == ClusterState.UP
                    else JobState.COMPLETED
                )
                jobs.append(
                    JobInfo(
                        job_id=job_id,
                        job_name=cluster_name,
                        state=state,
                        cluster_name=cluster_name,
                    )
                )
        return jobs

    def check(self) -> tuple[bool, str | None]:
        """Check if the SSH provider is accessible."""
        try:
            self._ssh_execute("echo 'SSH connection test'")
            return True, None
        except Exception as e:
            reason = f"SSH connection failed: {type(e).__name__}: {str(e)}"
            logger.warning(reason)
            return False, reason

    def show_gpus(self) -> List[GpuInfo]:
        """List GPUs available on the remote server."""
        try:
            stdout, _, exit_code = self._ssh_execute(
                "nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null"
            )
            if exit_code != 0 or not stdout.strip():
                return []

            # Count GPUs by name
            gpu_counts: Dict[str, int] = {}
            for line in stdout.strip().split("\n"):
                name = line.strip()
                if name:
                    gpu_counts[name] = gpu_counts.get(name, 0) + 1

            return [
                GpuInfo(gpu=name, count=count)
                for name, count in sorted(gpu_counts.items())
            ]
        except Exception as e:
            logger.warning(f"Failed to get GPU info: {e}")
            return []

    def setup(
        self,
        progress_callback: Optional[Callable[[str, int, str], None]] = None,
        force_refresh: bool = False,
    ) -> None:
        """Optional setup hook."""
        if progress_callback:
            progress_callback("ssh_setup", 50, "Testing SSH connection...")
        # Test connection
        self.check()
        if progress_callback:
            progress_callback("ssh_setup_complete", 100, "SSH connection verified")


# running SSH jobs on shutdown (graceful termination of remote tasks).
# ------------------------------------------------------------------

_active_ssh_providers: list = []


def _should_sync_index(remote_mtime: float, local_mtime: float) -> bool:
    """Return True iff the remote index.json is strictly newer than the local one.

    This protects the local `launch_progress` key (written before the SSH
    provider took over) from being clobbered by an older remote index that
    the remote just rewrote with progress data.
    """
    return remote_mtime > local_mtime


def register_ssh_provider(provider: "SSHProvider") -> None:
    """Register an SSH provider so its running jobs can be stopped on shutdown."""
    if provider not in _active_ssh_providers:
        _active_ssh_providers.append(provider)


def unregister_ssh_provider(provider: "SSHProvider") -> None:
    """Remove an SSH provider from the active registry."""
    if provider in _active_ssh_providers:
        _active_ssh_providers.remove(provider)


def stop_all_ssh_jobs() -> int:
    """Stop all running SSH jobs across all registered providers. Returns the
    number of jobs that were signaled to stop. Safe to call from shutdown hooks.
    """
    stopped = 0
    for provider in list(_active_ssh_providers):
        try:
            # Stop all sync threads (they're daemon=True so they'll die anyway)
            for stop_event in list(provider._sync_threads.values()):
                stop_event.set()
            provider._sync_threads.clear()
            # Kill each running job on the remote
            for job_id, job_info in list(provider._jobs.items()):
                if job_info.get("status") in ("running", "stopped", "cancelled"):
                    continue
                try:
                    job_dir = job_info.get("job_dir", "")
                    if job_dir:
                        provider._ssh_execute(
                            f"pkill -9 -f 'run.sh' 2>/dev/null; "
                            f"pkill -9 -f '{job_id}' 2>/dev/null; "
                            f"echo stopped > {job_dir}/status 2>/dev/null || true",
                            timeout=5,
                        )
                        stopped += 1
                except Exception:
                    # Continue even if one fails
                    pass
        except Exception:
            pass
    return stopped

    # ------------------------------------------------------------------
    # Persistent job registry
    #
    # The provider is instantiated per-request, so we need a place to persist
    # job metadata so get_cluster_status / cancel_job can find jobs started
    # by other requests. We use a JSON file keyed by cluster_name.
