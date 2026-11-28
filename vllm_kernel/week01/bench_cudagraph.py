"""실습 ③: cudagraph_mode를 바꿔 가며 decode 속도를 비교한다.

vLLM은 한 프로세스에서 LLM을 두 번 만들면 GPU 메모리/분산 상태가 깔끔하게 정리되지 않으므로,
모드마다 자식 프로세스를 따로 띄운다.

    uv run python bench_cudagraph.py                                  # NONE vs 기본값(FULL_AND_PIECEWISE)
    uv run python bench_cudagraph.py --modes NONE PIECEWISE FULL_AND_PIECEWISE
    uv run python bench_cudagraph.py --batch-sizes 1 8 32 --decode-tokens 256

decode 1토큰 시간 측정 방법:
    T(1)   = prefill + 첫 토큰       (max_tokens=1)
    T(1+D) = prefill + 첫 토큰 + D개 decode
    → decode 1스텝 ≈ (T(1+D) - T(1)) / D
프롬프트는 짧게, ignore_eos=True로 정확히 D개를 생성하게 한다.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).parent
MODEL = "Qwen/Qwen3-0.6B"


# ---------------------------------------------------------------------------
# 자식 프로세스: 한 가지 모드로 LLM을 띄우고 측정
# ---------------------------------------------------------------------------
def worker(mode: str, batch_sizes: list[int], decode_tokens: int, repeats: int) -> dict:
    os.environ.setdefault("VLLM_CACHE_ROOT", str(HERE / "vllm_cache"))
    from vllm import LLM, SamplingParams

    kwargs = dict(model=MODEL, gpu_memory_utilization=0.5, max_model_len=2048)
    if mode == "EAGER":
        kwargs["enforce_eager"] = True  # torch.compile도 CUDA graph도 끔
    else:
        kwargs["compilation_config"] = {"cudagraph_mode": mode}

    t0 = time.perf_counter()
    llm = LLM(**kwargs)
    startup = time.perf_counter() - t0

    prompt = "Write a long story about a GPU that learns to fly."

    def timed(bs: int, max_tokens: int) -> float:
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
        best = float("inf")
        for _ in range(repeats):
            t = time.perf_counter()
            llm.generate([prompt] * bs, sp, use_tqdm=False)
            best = min(best, time.perf_counter() - t)
        return best

    timed(1, 8)  # 워밍업

    rows = []
    for bs in batch_sizes:
        t_first = timed(bs, 1)
        t_full = timed(bs, 1 + decode_tokens)
        step_ms = (t_full - t_first) / decode_tokens * 1e3
        rows.append({"bs": bs, "step_ms": step_ms, "tok_s": bs / step_ms * 1e3})

    # 정확도 확인용: greedy 출력 앞부분 (모드가 바뀌어도 같아야 함)
    sp = SamplingParams(temperature=0.0, max_tokens=32)
    text = llm.generate(["The capital of France is"], sp, use_tqdm=False)[0].outputs[0].text
    return {"mode": mode, "startup_s": startup, "rows": rows, "greedy": text}


# ---------------------------------------------------------------------------
# 부모 프로세스: 모드별로 자식을 띄우고 표로 정리
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["NONE", "FULL_AND_PIECEWISE"],
                   help="NONE, PIECEWISE, FULL, FULL_DECODE_ONLY, FULL_AND_PIECEWISE, EAGER")
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument("--decode-tokens", type=int, default=256)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--_worker", help=argparse.SUPPRESS)
    p.add_argument("--_out", help=argparse.SUPPRESS)
    a = p.parse_args()

    if a._worker:
        res = worker(a._worker, a.batch_sizes, a.decode_tokens, a.repeats)
        pathlib.Path(a._out).write_text(json.dumps(res))
        return

    results = []
    for mode in a.modes:
        out = HERE / f".bench_{mode}.json"
        print(f"=== {mode} 실행 중 ... (로그: .bench_{mode}.log)", flush=True)
        cmd = [sys.executable, __file__, "--_worker", mode, "--_out", str(out),
               "--batch-sizes", *map(str, a.batch_sizes),
               "--decode-tokens", str(a.decode_tokens), "--repeats", str(a.repeats)]
        with open(HERE / f".bench_{mode}.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            print(f"    실패 (exit {rc}). 로그를 확인하세요.")
            continue
        results.append(json.loads(out.read_text()))
        out.unlink()

    if not results:
        return
    base = results[0]
    print(f"\n모델 {MODEL}, decode {a.decode_tokens}토큰, {a.repeats}회 중 최솟값\n")
    head = "| 모드 | 시작 시간(s) | " + " | ".join(f"bs={bs} ms/step" for bs in a.batch_sizes) + " |"
    print(head)
    print("|" + "---|" * (2 + len(a.batch_sizes)))
    for r in results:
        cells = []
        for row, b in zip(r["rows"], base["rows"]):
            sp = b["step_ms"] / row["step_ms"]
            cells.append(f"{row['step_ms']:.2f} ({sp:.2f}x)")
        print(f"| {r['mode']} | {r['startup_s']:.1f} | " + " | ".join(cells) + " |")
    print(f"\n(괄호 = {base['mode']} 대비 속도. 1보다 크면 더 빠름)")

    print("\n[greedy 출력 비교]")
    for r in results:
        same = "같음" if r["greedy"] == base["greedy"] else "다름!"
        print(f"  {r['mode']:>20}: {same}  {r['greedy'][:60]!r}")


if __name__ == "__main__":
    main()
