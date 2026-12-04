"""Chay pipeline tu dong lenh (Colab hoac may Linux co GPU).

  python scripts/run_pipeline.py                         # dung config/settings.yaml
  python scripts/run_pipeline.py --setup                 # + cai FFmpeg/Ollama, khoi dong Ollama, tai model
  python scripts/run_pipeline.py --input DIR --output DIR --state DIR --temp DIR
  python scripts/run_pipeline.py --watch                 # chay lien tuc, tu nhan video moi
  python scripts/run_pipeline.py --no-ai                 # bo qua Ollama, cham diem bang chi so hinh anh
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.environment import (OllamaServer, check_environment, install_ffmpeg, install_ollama,  # noqa: E402
                             performance_profile)
from src.pipeline import Pipeline  # noqa: E402
from src.utils import LOG, setup_logging  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Local AI Video Factory")
    ap.add_argument("--config", default=None, help="file settings.yaml (mac dinh config/settings.yaml)")
    ap.add_argument("--input"), ap.add_argument("--output"), ap.add_argument("--state"), ap.add_argument("--temp")
    ap.add_argument("--music")
    ap.add_argument("--setup", action="store_true", help="cai + khoi dong Ollama, tai model truoc khi chay")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--stable-seconds", type=float, default=None)
    args = ap.parse_args(argv)

    over: dict = {}
    for k, key in (("input", "input_folder"), ("output", "output_folder"), ("state", "state_folder"),
                   ("temp", "temp_folder"), ("music", "music_folder")):
        if getattr(args, k):
            over[key] = getattr(args, k)
    if args.watch:
        over.setdefault("automation", {})["watch"] = True
    if args.stable_seconds is not None:
        over.setdefault("scanner", {})["stable_seconds"] = args.stable_seconds
    cfg = load_config(args.config, over)
    setup_logging()

    rep = check_environment(cfg["temp_folder"])
    print(rep.summary())
    prof = performance_profile(rep, cfg)
    LOG.info("Profile: %s", prof)
    client = None
    if args.no_ai:
        cfg["model"]["provider"] = "none"
    elif args.setup:
        if not install_ffmpeg():
            LOG.error("Khong cai duoc FFmpeg")
            return 2
        if install_ollama():
            srv = OllamaServer(cfg["model"]["host"], cfg["model"].get("models_dir"),
                               Path(cfg["temp_folder"]) / "ollama_serve.log")
            if srv.start() and srv.pull(cfg["model"]["name"]):
                info = srv.warmup_and_check_gpu(cfg["model"]["name"])
                LOG.info("Ollama: %s", info)
    pipe = Pipeline(cfg, prof, client)
    if args.no_ai:
        pipe.client = None
    try:
        res = pipe.run()
    finally:
        pipe.close()
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
    failed = res.get("summary", {}).get("renders", {}).get("failed", 0)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
