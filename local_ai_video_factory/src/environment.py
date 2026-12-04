"""Kiem tra moi truong (GPU/RAM/VRAM/disk), cai FFmpeg + Ollama, khoi dong Ollama, tai model,
xac nhan Ollama dung GPU, va tinh profile giam tai khi VRAM thap."""
from __future__ import annotations

import base64
import io
import json
import os
import platform
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests

from .utils import LOG, run, which


@dataclass
class EnvReport:
    os: str
    python: str
    in_colab: bool
    gpu_name: str | None = None
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_free_gb: float = 0.0
    disk_free_gb: float = 0.0
    ffmpeg: str | None = None
    ffprobe: str | None = None
    ollama: str | None = None
    cuda_driver: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def has_gpu(self) -> bool:
        return bool(self.gpu_name)

    def summary(self) -> str:
        lines = [
            f"OS            : {self.os} | Python {self.python} | Colab: {self.in_colab}",
            f"GPU           : {self.gpu_name or 'KHONG CO (chay CPU)'}"
            + (f" | VRAM {self.vram_free_gb:.1f}/{self.vram_total_gb:.1f} GB trong" if self.gpu_name else ""),
            f"RAM           : {self.ram_free_gb:.1f}/{self.ram_total_gb:.1f} GB trong",
            f"Disk (temp)   : {self.disk_free_gb:.1f} GB trong",
            f"FFmpeg        : {self.ffmpeg or 'CHUA CAI'}",
            f"Ollama        : {self.ollama or 'CHUA CAI'}",
        ]
        lines += [f"[!] {w}" for w in self.warnings]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["has_gpu"] = self.has_gpu
        return d


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False


def check_environment(temp_folder: str | Path = ".") -> EnvReport:
    import psutil

    rep = EnvReport(os=f"{platform.system()} {platform.release()}", python=platform.python_version(),
                    in_colab=in_colab())
    vm = psutil.virtual_memory()
    rep.ram_total_gb, rep.ram_free_gb = vm.total / 2**30, vm.available / 2**30
    p = Path(temp_folder)
    while not p.exists() and p.parent != p:
        p = p.parent
    rep.disk_free_gb = shutil.disk_usage(p).free / 2**30

    if which("nvidia-smi"):
        r = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                 "--format=csv,noheader,nounits"], timeout=20)
        if r.ok and r.stdout.strip():
            name, tot, free, drv = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            rep.gpu_name, rep.vram_total_gb, rep.vram_free_gb = name, float(tot) / 1024, float(free) / 1024
            rep.cuda_driver = drv
    for tool in ("ffmpeg", "ffprobe"):
        if which(tool):
            r = run([tool, "-version"], timeout=20)
            setattr(rep, tool, r.stdout.splitlines()[0][:60] if r.ok and r.stdout else "?")
    if which("ollama"):
        r = run(["ollama", "--version"], timeout=20)
        rep.ollama = (r.stdout or r.stderr).strip().splitlines()[-1][:60] if (r.stdout or r.stderr) else "?"

    if not rep.has_gpu:
        rep.warnings.append("Khong co GPU: Qwen3-VL se chay CPU (rat cham). Colab: Runtime > Change runtime type > T4 GPU")
    if rep.ram_free_gb < 4:
        rep.warnings.append(f"RAM trong thap ({rep.ram_free_gb:.1f} GB)")
    if rep.disk_free_gb < 10:
        rep.warnings.append(f"O dia trong thap ({rep.disk_free_gb:.1f} GB) - model 3-4 GB + file tam")
    return rep


# ------------------------------------------------------------------ install
def install_ffmpeg() -> bool:
    if which("ffmpeg") and which("ffprobe"):
        return True
    if platform.system() == "Linux" and which("apt-get"):
        LOG.info("Cai FFmpeg bang apt-get...")
        run(["bash", "-lc", "apt-get -qq update && apt-get -qq install -y ffmpeg fonts-dejavu-core >/dev/null"],
            timeout=900)
    return bool(which("ffmpeg") and which("ffprobe"))


def install_ollama() -> bool:
    if which("ollama"):
        return True
    if platform.system() != "Linux":
        LOG.error("Tu cai Ollama chi ho tro Linux/Colab. May khac: tai tu https://ollama.com/download")
        return False
    LOG.info("Cai Ollama (script chinh thuc ollama.com/install.sh)...")
    if which("apt-get"):  # installer moi can zstd de giai nen
        run(["bash", "-lc", "command -v zstd >/dev/null || (apt-get -qq update && apt-get -qq install -y zstd pciutils lshw >/dev/null)"],
            timeout=600)
    r = run(["bash", "-lc", "curl -fsSL https://ollama.com/install.sh | sh"], timeout=1200)
    if not r.ok:
        LOG.error("Cai Ollama loi:\n%s", r.tail())
    return bool(which("ollama"))


# ------------------------------------------------------------------ ollama server
class OllamaServer:
    def __init__(self, host: str = "http://127.0.0.1:11434", models_dir: str | None = None,
                 log_file: str | Path | None = None):
        self.host = host.rstrip("/")
        self.models_dir = models_dir
        self.log_file = Path(log_file) if log_file else Path("/tmp/ollama_serve.log")
        self.proc: subprocess.Popen | None = None

    def alive(self, timeout: float = 3) -> bool:
        try:
            return requests.get(f"{self.host}/api/version", timeout=timeout).ok
        except requests.RequestException:
            return False

    def start(self, wait: float = 60) -> bool:
        if self.alive():
            return True
        exe = which("ollama")
        if not exe:
            LOG.error("Ollama chua cai")
            return False
        env = os.environ.copy()
        env.setdefault("OLLAMA_HOST", self.host.replace("http://", "").replace("https://", ""))
        env.setdefault("OLLAMA_KEEP_ALIVE", "30m")
        env.setdefault("OLLAMA_MAX_LOADED_MODELS", "1")   # khong chay nhieu model vision dong thoi
        env.setdefault("OLLAMA_NUM_PARALLEL", "1")
        if self.models_dir:
            Path(self.models_dir).mkdir(parents=True, exist_ok=True)
            env["OLLAMA_MODELS"] = str(self.models_dir)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        logf = open(self.log_file, "ab")
        self.proc = subprocess.Popen([exe, "serve"], stdout=logf, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < wait:
            if self.alive():
                LOG.info("Ollama san sang (%.0fs)", time.time() - t0)
                return True
            if self.proc.poll() is not None:
                break
            time.sleep(1)
        LOG.error("Ollama khong khoi dong duoc. Log: %s", self.log_file)
        return False

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def has_model(self, name: str) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=10)
            names = {m.get("name") for m in r.json().get("models", [])}
        except (requests.RequestException, ValueError):
            return False
        want = name if ":" in name else f"{name}:latest"
        return want in names or name in names

    def pull(self, name: str, timeout: float = 3600) -> bool:
        if self.has_model(name):
            LOG.info("Model %s da co san", name)
            return True
        LOG.info("Tai model %s (lan dau ~3-4 GB)...", name)
        t0, last = time.time(), -10.0
        try:
            with requests.post(f"{self.host}/api/pull", json={"model": name, "stream": True},
                               stream=True, timeout=timeout) as r:
                for line in r.iter_lines():
                    if not line:
                        continue
                    msg = json.loads(line)
                    if msg.get("error"):
                        LOG.error("Pull loi: %s", msg["error"])
                        return False
                    tot, done = msg.get("total"), msg.get("completed")
                    if tot and done and time.time() - last > 10:
                        LOG.info("  %s %.0f%% (%.1f/%.1f GB)", msg.get("status", ""), 100 * done / tot,
                                 done / 2**30, tot / 2**30)
                        last = time.time()
        except requests.RequestException as e:
            LOG.error("Pull loi mang: %s", e)
            return False
        ok = self.has_model(name)
        LOG.info("Pull %s: %s (%.0fs)", name, "OK" if ok else "THAT BAI", time.time() - t0)
        return ok

    def warmup_and_check_gpu(self, name: str, timeout: float = 600) -> dict:
        """Gui 1 request nho co anh de nap model, roi doc /api/ps: size_vram > 0 nghia la dang chay GPU."""
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (120, 160, 200)).save(buf, "JPEG")
        img = base64.b64encode(buf.getvalue()).decode()
        info = {"loaded": False, "gpu": False, "size_gb": 0.0, "vram_gb": 0.0, "seconds": 0.0, "error": None}
        t0 = time.time()
        try:
            r = requests.post(f"{self.host}/api/chat", timeout=timeout, json={
                "model": name, "stream": False, "think": False,
                "messages": [{"role": "user", "content": "Reply with the single word: ok", "images": [img]}],
                "options": {"num_predict": 8},
            })
            r.raise_for_status()
            info["loaded"] = True
        except requests.RequestException as e:
            info["error"] = str(e)
            return info
        info["seconds"] = round(time.time() - t0, 1)
        try:
            for m in requests.get(f"{self.host}/api/ps", timeout=10).json().get("models", []):
                if m.get("name", "").startswith(name.split(":")[0]):
                    info["size_gb"] = m.get("size", 0) / 2**30
                    info["vram_gb"] = m.get("size_vram", 0) / 2**30
                    info["gpu"] = info["vram_gb"] > 0.1
        except (requests.RequestException, ValueError) as e:
            info["error"] = f"/api/ps: {e}"
        return info


def performance_profile(rep: EnvReport, cfg) -> dict:
    """Tra cac thong so da giam tai theo VRAM. Khong sua cfg goc; pipeline ap dung dict nay."""
    low = float(cfg["performance"]["low_vram_gb"])
    prof = {
        "image_max_side": int(cfg["model"]["image_max_side"]),
        "num_ctx": int(cfg["model"]["num_ctx"]),
        "frames_per_scene": int(cfg["scene"]["frames_per_scene"]),
        "whisper_device": cfg["subtitle"]["device"],
        "whisper_model": cfg["subtitle"]["model"],
        "mode": "gpu",
    }
    if not rep.has_gpu:
        prof.update(image_max_side=min(prof["image_max_side"], 512), num_ctx=min(prof["num_ctx"], 4096),
                    frames_per_scene=1, whisper_device="cpu", mode="cpu")
        if prof["whisper_model"] in ("medium", "large-v3", "large"):
            prof["whisper_model"] = "small"
    elif rep.vram_total_gb < low or rep.vram_free_gb < low * 0.75:
        prof.update(image_max_side=min(prof["image_max_side"], 512), num_ctx=min(prof["num_ctx"], 4096),
                    frames_per_scene=min(prof["frames_per_scene"], 1), mode="low_vram")
    if prof["whisper_device"] == "auto":
        prof["whisper_device"] = "cuda" if rep.has_gpu else "cpu"
    return prof
