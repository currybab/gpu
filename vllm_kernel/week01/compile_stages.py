"""torch.compile 단계별로 무엇이 만들어지는지 직접 본다.

    Python 함수 ──Dynamo──▶ FX 그래프(torch 수준) ──AOTAutograd──▶ FX 그래프(aten 수준, fw/bw)
                                                              ──Inductor──▶ IR ─▶ 스케줄/퓨전 ─▶ Triton 코드

예제는 jino-rohit 블로그 Part 4(Inductor)와 같은 함수:
    b = floor(x) + ceil(x);  c = b.sum(-1);  d = c + 1

    uv run python compile_stages.py            # 1~4단계 모두
    uv run python compile_stages.py --stage 3  # 한 단계만

Inductor IR(퓨전 전/후)까지 보려면 (캐시를 끄지 않으면 두 번째 실행부터 로그가 안 나옴):
    TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCH_LOGS="ir_pre_fusion,ir_post_fusion" \
        uv run python compile_stages.py --stage 3
생성된 Triton 파일 전체를 보려면 TORCH_LOGS="output_code".
"""

import argparse

import torch
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd
from torch._inductor.utils import run_and_get_code


def f(x):
    b = torch.floor(x) + torch.ceil(x)
    c = b.sum(dim=-1)
    d = c + 1
    return d


def banner(s):
    print(f"\n{'=' * 70}\n{s}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# 1단계: Dynamo가 잡은 그래프. 아직 torch.* 함수 수준이다.
# ---------------------------------------------------------------------------
def stage1(x):
    banner("1. Dynamo → FX 그래프 (torch 수준)")

    def backend(gm: torch.fx.GraphModule, example_inputs):
        print(gm.code)
        print(gm.graph)
        return gm.forward  # 컴파일하지 않고 그대로 실행

    torch._dynamo.reset()  # Dynamo가 기억해 둔 컴파일 결과를 지움.
    torch.compile(f, backend=backend)(x)


# ---------------------------------------------------------------------------
# 2단계: AOTAutograd. aten 수준으로 내려가고, 학습이면 fw/bw 두 그래프로 나뉜다.
# ---------------------------------------------------------------------------
def stage2(x):
    def printer(name):
        def compiler(gm, example_inputs):
            print(f"--- {name} ---")
            print(gm.code)
            # AOTAutograd는 인자를 리스트 하나로 넘기는 "boxed" 호출 규약을 쓴다 (../../torch_compile/aot_autograd.py와 같음)
            return make_boxed_func(gm.forward)

        return compiler

    banner("2-a. AOTAutograd, requires_grad=False (추론 = vLLM 상황)")
    torch._dynamo.reset()
    be = aot_autograd(fw_compiler=printer("inference graph"))
    torch.compile(f, backend=be)(x)

    banner("2-b. AOTAutograd, requires_grad=True (학습: fw + bw로 분할)")
    torch._dynamo.reset()
    be = aot_autograd(fw_compiler=printer("forward"), bw_compiler=printer("backward"))
    xg = x.detach().clone().requires_grad_(True)
    torch.compile(f, backend=be)(xg).sum().backward()


# ---------------------------------------------------------------------------
# 3단계: Inductor가 만든 Triton 코드.
# ---------------------------------------------------------------------------
def stage3(x):
    banner("3. Inductor → Triton 코드 (output_code)")
    torch._dynamo.reset()
    out, codes = run_and_get_code(torch.compile(f), x)
    torch.testing.assert_close(out, f(x))
    src = codes[0]
    # 생성 파일 전체는 길다. @triton.jit 커널 본문만 뽑아 보여 준다.
    lines = src.splitlines()
    keep, on = [], False
    for ln in lines:
        if ln.startswith("@triton.jit"):
            on = True
        elif on and ln and not ln[0].isspace() and not ln.startswith("def "):
            on = False
            keep.append("")
        if on:
            keep.append(ln)
    print("\n".join(keep))
    n_kernels = sum(1 for ln in lines if ln.startswith("@triton.jit"))
    print(
        f"\n→ Triton 커널 {n_kernels}개 (floor, ceil, add, sum, +1 = eager에서는 연산 5개)"
    )


# ---------------------------------------------------------------------------
# 4단계: eager vs compile 커널 수/시간 비교
# ---------------------------------------------------------------------------
def stage4(x):
    banner("4. eager vs torch.compile: 실행되는 CUDA 커널 수와 시간")
    from torch.profiler import ProfilerActivity, profile
    from triton.testing import do_bench

    torch._dynamo.reset()
    cf = torch.compile(f)
    cf(x)

    for name, fn in [("eager", f), ("compiled", cf)]:
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn(x)
            torch.cuda.synchronize()
        kernels = [e for e in prof.events() if e.device_type.name == "CUDA"]
        ms = do_bench(lambda: fn(x))
        print(f"{name:>9}: 커널 {len(kernels)}개, {ms * 1e3:8.1f} us")
        for e in kernels:
            print(f"           - {e.name[:80]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, choices=[1, 2, 3, 4])
    a = p.parse_args()
    x = torch.randn(32, 512, 1024, device="cuda")
    stages = {1: stage1, 2: stage2, 3: stage3, 4: stage4}
    for k, fn in stages.items():
        if a.stage in (None, k):
            fn(x)


if __name__ == "__main__":
    main()
