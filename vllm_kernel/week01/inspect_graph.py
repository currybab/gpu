"""실습 ② 보조: vLLM이 남긴 computation_graph.py를 요약한다.

이 파일은 Dynamo가 잡은 "모델 전체 그래프"를 splitting_ops(어텐션 등) 기준으로 자른 뒤의 모습이다.
  - 맨 위 GraphModule.forward : 조각(submod_0, submod_1, ...)을 차례로 부르는 뼈대
  - submod_짝수 : 어텐션 사이의 연산 (Linear, RMSNorm, RoPE, MLP ...) → Inductor가 컴파일 + piecewise CUDA graph
  - submod_홀수 : 어텐션 op만 들어 있는 조각 → 컴파일하지 않고 그대로 실행 (splitting op)

    uv run python inspect_graph.py                       # ./vllm_cache 에서 자동으로 찾음
    uv run python inspect_graph.py path/to/computation_graph.py
"""

import pathlib
import re
import sys
from collections import Counter

HERE = pathlib.Path(__file__).parent
OP_RE = re.compile(r"torch\.ops\.(\w+)\.(\w+)")


def find_graph() -> pathlib.Path:
    if len(sys.argv) > 1:
        return pathlib.Path(sys.argv[1])
    found = sorted((HERE / "vllm_cache").rglob("computation_graph.py"), key=lambda p: p.stat().st_mtime)
    if not found:
        sys.exit("computation_graph.py가 없습니다. 먼저 `uv run python run_qwen3.py`를 실행하세요.")
    return found[-1]


def main():
    path = find_graph()
    lines = path.read_text().splitlines()
    print(f"파일: {path}\n줄 수: {len(lines)}\n")

    # submod_N 클래스별로 코드 줄(주석 제외)을 모은다.
    submods: dict[str, list[str]] = {}
    cur = None
    for ln in lines:
        m = re.match(r"\s+class (submod_\d+)\(", ln)
        if m:
            cur = m.group(1)
            submods[cur] = []
            continue
        if cur and not ln.strip().startswith("#"):
            submods[cur].append(ln)

    # 1) 조각 개수와 종류
    attn_pieces, compute_pieces = [], []
    for name, body in submods.items():
        ops = Counter(".".join(m) for ln in body for m in OP_RE.findall(ln))
        is_attn = any("unified_attention" in op for op in ops)
        (attn_pieces if is_attn else compute_pieces).append((name, ops))
    print(f"조각 수: {len(submods)}  (어텐션 조각 {len(attn_pieces)}, 연산 조각 {len(compute_pieces)})")

    # 2) 첫 어텐션 조각의 내용
    if attn_pieces:
        name, ops = attn_pieces[0]
        print(f"\n[어텐션 조각 예시: {name}]")
        for op, n in ops.items():
            print(f"  {n} x torch.ops.{op}")

    # 3) 전체에서 torch.ops.* 노드 개수 (주석 줄 제외)
    total = Counter()
    for body in submods.values():
        for ln in body:
            for m in OP_RE.findall(ln):
                total[".".join(m)] += 1
    print("\n[전체 torch.ops.* 노드 수 (주석 제외)]")
    for op, n in total.most_common():
        print(f"  {n:4d}  torch.ops.{op}")

    # 4) 첫 어텐션 노드가 있는 줄 번호 (에디터에서 바로 열어 보기 용)
    for i, ln in enumerate(lines, 1):
        if "= torch.ops.vllm.unified_attention_with_output" in ln or (
            "torch.ops.vllm.unified_attention_with_output(" in ln and not ln.strip().startswith("#")
        ):
            print(f"\n첫 어텐션 노드: {path}:{i}")
            break


if __name__ == "__main__":
    main()
