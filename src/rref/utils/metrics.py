import json
import statistics
import subprocess
import threading
import time
from pathlib import Path


class GPUSampler:
    def __init__(self, interval: float = 2.0):
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.mem_mb, self.util = [], []

    def _query(self):
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True)
        rows = [l.split(",") for l in out.strip().splitlines()]
        mem = sum(float(r[0]) for r in rows)
        util = sum(float(r[1]) for r in rows) / len(rows)
        return mem, util

    def _loop(self):
        while not self._stop.is_set():
            try:
                m, u = self._query()
                self.mem_mb.append(m)
                self.util.append(u)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self):
        if not self.mem_mb:
            return {}
        return {
            "vram_mean_mb": round(statistics.mean(self.mem_mb), 1),
            "vram_peak_mb": max(self.mem_mb),
            "gpu_util_mean_pct": round(statistics.mean(self.util), 1),
            "gpu_samples": len(self.mem_mb),
        }


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def build_summary(requests: list, wall_seconds: float, gpu: dict, extra: dict) -> dict:
    n = len(requests)
    total_prompt = sum(r["prompt_tokens"] for r in requests)
    total_comp = sum(r["completion_tokens"] for r in requests)
    return {
        **extra,
        "num_requests": n,
        "wall_time_s": round(wall_seconds, 2),
        "latency_mean_s": _mean([r["latency_s"] for r in requests]),
        "prompt_tokens_total": total_prompt,
        "completion_tokens_total": total_comp,
        "prompt_tokens_mean": _mean([r["prompt_tokens"] for r in requests]),
        "completion_tokens_mean": _mean([r["completion_tokens"] for r in requests]),
        "per_request_tok_s_mean": _mean(
            [r["completion_tokens"] / r["latency_s"] for r in requests if r["latency_s"] > 0]),
        "overall_throughput_tok_s": round(total_comp / wall_seconds, 2) if wall_seconds else None,
        "server_prompt_eval_tok_s_mean": _mean([r.get("server_prompt_tok_s") for r in requests]),
        "server_generation_tok_s_mean": _mean([r.get("server_gen_tok_s") for r in requests]),
        **gpu,
    }


def write_summary(path, summary: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)