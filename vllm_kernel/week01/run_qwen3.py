"""실습 ②: vLLM으로 Qwen3-0.6B를 돌리고, torch.compile 캐시에 남은 그래프 파일을 찾는다.

캐시를 이 폴더 안(./vllm_cache)에 남기도록 VLLM_CACHE_ROOT를 바꾼다.
기본값(~/.cache/vllm)에 두면 다른 실험과 섞여서 찾기 어렵다.

    uv run python run_qwen3.py                 # 기본 설정 (torch.compile + FULL_AND_PIECEWISE)
    uv run python run_qwen3.py --eager         # 컴파일·CUDA graph 모두 끄기 (비교용)
"""

import argparse
import os
import pathlib

HERE = pathlib.Path(__file__).parent
os.environ.setdefault("VLLM_CACHE_ROOT", str(HERE / "vllm_cache"))

from vllm import LLM, SamplingParams  # noqa: E402  (환경 변수 설정 뒤에 import 해야 함)

PROMPTS = [
    "The capital of France is",
    "Explain what a CUDA graph is in one sentence:",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eager", action="store_true", help="enforce_eager=True")
    args = p.parse_args()

    llm = LLM(
        model="Qwen/Qwen3-0.6B",
        gpu_memory_utilization=0.5,
        max_model_len=2048,
        enforce_eager=args.eager,
    )
    outs = llm.generate(PROMPTS, SamplingParams(temperature=0.0, max_tokens=32))
    for o in outs:
        print(f"\n>>> {o.prompt!r}\n{o.outputs[0].text!r}")

    cache = pathlib.Path(os.environ["VLLM_CACHE_ROOT"]) / "torch_compile_cache"
    graphs = sorted(cache.rglob("computation_graph.py")) if cache.exists() else []
    print("\n--- computation_graph.py 위치 ---")
    for g in graphs:
        print(g)
    if not graphs:
        print("(없음: --eager로 돌렸거나 컴파일이 꺼져 있음)")


if __name__ == "__main__":
    main()
