"""사전 과제 + 실습 ①: Triton RMSNorm을 torch custom op으로 등록한다.

W2에서 vLLM 플러그인이 `torch.ops.t2s.rms_norm`을 그대로 부르므로, 이 파일은 import만 하면
op이 등록되도록 만든다 (`import rmsnorm` → `torch.ops.t2s.rms_norm` 사용 가능).

RMSNorm:  y = x / sqrt(mean(x^2) + eps) * weight
  - LayerNorm과 달리 평균을 빼지 않고, bias도 없다.
  - Qwen3에서는 hidden(1024) 정규화와 q/k norm(head_dim 128) 두 곳에 쓰인다.
"""

import torch
import triton
import triton.language as tl
from functorch.compile import make_boxed_func
from torch._dynamo.backends.common import aot_autograd


# ---------------------------------------------------------------------------
# 1. Triton 커널: 프로그램(블록) 하나가 한 행(row)을 처리한다.
# ---------------------------------------------------------------------------
@triton.jit
def _rms_norm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    x_row_stride,
    y_row_stride,
    N,  # 행의 길이 (hidden size)
    eps,
    BLOCK_N: tl.constexpr,  # N 이상인 2의 거듭제곱. 한 행을 레지스터에 통째로 올린다.
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # bf16/fp16 입력이어도 제곱합은 fp32로 계산해야 정확도가 유지된다.
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(mean_sq + eps)

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = x * rstd * w
    tl.store(y_ptr + row * y_row_stride + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def rms_norm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """마지막 차원 기준 RMSNorm. 앞쪽 차원은 모두 행으로 펼친다."""
    assert x.shape[-1] == weight.shape[0]
    N = x.shape[-1]
    # reshape는 가능하면 view를 돌려주지만, 마지막 차원이 연속이 아니면 복사가 필요하다.
    x2d = x.reshape(-1, N)
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    y2d = torch.empty_like(x2d)
    M = x2d.shape[0]
    if M == 0:
        return y2d.view(x.shape)

    BLOCK_N = triton.next_power_of_2(N)
    num_warps = 4 if BLOCK_N <= 2048 else 8
    _rms_norm_kernel[(M,)](
        x2d,
        weight,
        y2d,
        x2d.stride(0),
        y2d.stride(0),
        N,
        eps,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
    )
    return y2d.view(x.shape)


def rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """PyTorch 기준 구현 (vLLM RMSNorm.forward_native와 같은 계산)."""
    x32 = x.float()
    var = x32.pow(2).mean(dim=-1, keepdim=True)
    return (x32 * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)


# ---------------------------------------------------------------------------
# 2. 실습 ①: torch.library.custom_op으로 등록
#
# 왜 필요한가?
#   - torch.compile(Dynamo)은 Triton 런처 같은 임의의 Python 코드를 그래프에 넣지 못한다.
#     그냥 부르면 graph break가 나거나, Dynamo가 안쪽까지 추적하려고 한다.
#   - custom op으로 감싸면 그래프에는 `torch.ops.t2s.rms_norm` 노드 "하나"만 남는다.
#     안은 불투명한 상자. vLLM이 어텐션을 `torch.ops.vllm.unified_attention_with_output`
#     으로 감싸는 것과 정확히 같은 기법이다.
# ---------------------------------------------------------------------------
@torch.library.custom_op("t2s::rms_norm", mutates_args=())
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm_triton(x, weight, eps)


# fake(=meta) 구현: 실제 계산 없이 "출력의 모양/dtype/device"만 알려준다.
# torch.compile은 그래프를 만들 때 진짜 데이터 대신 FakeTensor로 한 번 돌려 보는데,
# 이때 이 함수가 불린다. 없으면 컴파일 중에 에러가 난다.
@rms_norm.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.empty_like(x)


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda"
    eps = 1e-6

    # --- 정확도: Qwen3-0.6B에서 실제로 나오는 모양들 ---
    # 커널 정확도 검사하는 코드.
    cases = [
        ((1, 1024), torch.bfloat16),  # decode 1토큰, hidden norm
        ((37, 1024), torch.bfloat16),  # prefill, 행 수가 2의 거듭제곱이 아님
        ((8, 16, 128), torch.bfloat16),  # q_norm: (tokens, heads, head_dim)
        ((4, 1000), torch.float32),  # N이 2의 거듭제곱이 아님 → mask 확인
    ]
    for shape, dtype in cases:
        x = torch.randn(shape, device=dev, dtype=dtype)
        w = torch.randn(shape[-1], device=dev, dtype=dtype)
        out = torch.ops.t2s.rms_norm(x, w, eps)
        ref = rms_norm_ref(x, w, eps)
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(out, ref, atol=tol, rtol=tol)
        print(f"[OK] {str(shape):>14} {dtype}")

    # --- opcheck: custom op 등록이 올바른지 PyTorch가 직접 검사 ---
    # (fake 구현과 실제 구현의 출력 메타데이터 일치, 스키마, autograd 등록 여부 등)
    x = torch.randn(8, 1024, device=dev, dtype=torch.bfloat16)
    w = torch.randn(1024, device=dev, dtype=torch.bfloat16)
    torch.library.opcheck(
        torch.ops.t2s.rms_norm.default,
        (x, w, eps),
        test_utils=("test_schema", "test_faketensor", "test_aot_dispatch_static"),
    )
    print("[OK] opcheck")
    # test_autograd_registration 제외: backward를 등록했는지 검사합니다. 추론 전용이라 backward가 없어서 뺀 것으로 보입니다. 다만 입력이 requires_grad가 아니면 이 검사는 사실상 그냥 통과합니다.
    # test_aot_dispatch_dynamic 대신 static: dynamic은 모양을 심볼(s0)로 두고 추적합니다.
    # vLLM은 토큰 수를 동적 모양으로 컴파일하기 때문에, 오히려 dynamic 쪽이 실제 상황에 더 가깝습니다.

    # --- torch.compile 안에서 노드 하나로 보이는지 확인 ---
    # fullgraph=True: graph break가 하나라도 나면 에러. custom op이 잘 감싸졌다는 증거.
    def block(x, w):
        return torch.ops.t2s.rms_norm(x, w, eps) * 2 + 1

    def show_graph(gm, example_inputs):
        print("\n--- Dynamo Generated Code ---")
        print(gm.code)
        print("\n--- Dynamo가 잡은 FX 그래프 ---")
        gm.graph.print_tabular()
        return gm.forward

    compiled = torch.compile(block, backend=show_graph, fullgraph=True)
    torch.testing.assert_close(compiled(x, w), block(x, w))
    print("\n[OK] torch.compile(fullgraph=True) 통과: graph break 없음")
    print("=== === === === === === ===\n\n\n")

    torch._dynamo.reset()

    def printer():
        def compiler(gm, example_inputs):
            print("\n--- AOTAutograd Generated Code ---")
            print(gm.code)
            print("\n--- AOTAutograd가 잡은 FX 그래프 ---")
            gm.graph.print_tabular()
            return make_boxed_func(gm.forward)

        return compiler

    be = aot_autograd(fw_compiler=printer())
    compiled = torch.compile(block, backend=be, fullgraph=True)
    torch.testing.assert_close(compiled(x, w), block(x, w))
    print("\n[OK] torch.compile(fullgraph=True) 통과: graph break 없음")
