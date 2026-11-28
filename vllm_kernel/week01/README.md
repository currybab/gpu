# W1. 그래프와 CUDA graph, 그리고 왜 바뀌나

> 질문: vLLM은 지금 모델을 어떤 모양의 그래프로 잡고, 어디서 자르고, 어떻게 CUDA graph로 돌리는가?

## 한눈에 보기

| 실습 | 파일 | 실행 | 결과 |
|---|---|---|---|
| 0. torch.compile 단계별 보기 | `compile_stages.py` | `uv run python compile_stages.py` | eager 커널 5개 → 컴파일 1개, 297 → 48 us |
| 사전 과제: Triton RMSNorm | `rmsnorm.py` | `uv run python rmsnorm.py` | 4가지 모양에서 정확도 통과 |
| ① custom op 등록 + fake 구현 | `rmsnorm.py` | (위와 같음) | `opcheck` 통과, `fullgraph=True` 컴파일에서 노드 1개로 보임 |
| ② 그래프 파일에서 어텐션 노드 찾기 | `run_qwen3.py`, `inspect_graph.py` | `uv run python run_qwen3.py && uv run python inspect_graph.py` | 조각 57개 = 어텐션 28 + 연산 29 |
| ③ `cudagraph_mode` 비교 | `bench_cudagraph.py` | `uv run python bench_cudagraph.py` | 기본값이 NONE보다 decode 2.5~2.9배 빠름 |

모든 명령은 `vllm_kernel/week01/`에서 실행한다 (`uv sync`는 `vllm_kernel/`에서 한 번).

---

## 0. torch.compile 핵심만

```
Python 함수 ─Dynamo─▶ FX 그래프 ─AOTAutograd─▶ FX 그래프 ─Inductor─▶ Inductor IR ─스케줄러─▶ Triton 코드
            바이트코드    torch.* 수준          aten 수준       lowering    (loop body)   퓨전      codegen + CSE
            가로채기                           fw/bw 분할
```

정리 노트와 참고 블로그 (jino-rohit, Torch Internals 시리즈):

| 단계 | 내 노트 | 블로그 |
|---|---|---|
| FX 그래프 | `../../torch_compile/fx_graph.py` | [Part 1](https://jino-rohit.github.io/blogs/12_fx_graphs.html) |
| Dynamo | `../../torch_compile/torch_dynamo.py` | [Part 2](https://jino-rohit.github.io/blogs/13_dynamo.html) |
| AOTAutograd | `../../torch_compile/aot_autograd.py` | [Part 3](https://jino-rohit.github.io/blogs/14_aot_autograd.html) |
| Inductor | 이 절 | [Part 4](https://jino-rohit.github.io/blogs/15_inductor.html) |

`compile_stages.py`는 블로그 Part 4의 예제 함수를 단계별로 직접 통과시켜 본다.

```python
def f(x):                          # x: (32, 512, 1024) fp32
    b = torch.floor(x) + torch.ceil(x)
    c = b.sum(dim=-1)
    d = c + 1
    return d
```

### 0-1. Dynamo: 바이트코드 → FX 그래프 (`--stage 1`)

Dynamo는 함수 실행 프레임을 가로채고 바이트코드를 한 줄씩 흉내 내면서, 텐서 연산을 FX 노드로 기록한다.
FX의 `symbolic_trace`(Proxy 객체로 추적)와 달리 Python 해석기 수준에서 동작하므로, 못 다루는 코드(데이터에 따라 갈리는 `if`, `print` 등)를 만나면 그래프를 끊고(graph break) 그 부분은 원래 Python으로 실행한다.

```python
def forward(self, L_x_ : torch.Tensor):
    l_x_ = L_x_
    floor = torch.floor(l_x_)            # 아직 torch.* 함수 수준
    ceil = torch.ceil(l_x_);  l_x_ = None
    b = floor + ceil;  floor = ceil = None
    c = b.sum(dim = -1);  b = None
    d = c + 1;  c = None
    return (d,)
```

`torch.compile(f, backend=내_함수)`라고 쓰면, Dynamo는 이 그래프(`gm`)와 예제 입력을 **backend 함수에 넘긴다**. 이 backend 함수가 확장 지점이다.
**vLLM의 `VllmBackend`(`vllm/compilation/backends.py:832`)가 바로 이 backend다.** 받은 그래프를 `splitting_ops`에서 자르고(`split_graph`), 조각마다 Inductor를 부른다(`compiler_interface.py`의 `standalone_compile`).

### 0-2. AOTAutograd: aten 수준으로 내리고 fw/bw로 나누기 (`--stage 2`)

`aot_autograd.py` 노트 요약:
- 원래 PyTorch autograd는 순전파를 실행하면서 역전파 그래프를 **그때그때** 만든다. 그러면 컴파일러는 순전파만 보게 된다.
- AOTAutograd는 실행 **전에** 순전파와 역전파를 함께 추적해 조인트 그래프 하나를 만들고, 파티셔너가 fw/bw 두 그래프로 나눈다. (선택적으로 분해(decomposition) → 각각 컴파일 → `torch.autograd.Function` 하나로 묶음)
- 추적은 `make_fx` 방식. `__torch_dispatch__` 훅으로 디스패처의 맨 아래(ATen)에서 연산을 가로채므로, 그래프 노드가 `torch.ops.aten.*`이 된다.
- 이름 규칙: `primals_N` = 원래 입력, `tangents_N` = 역전파로 들어오는 출력의 기울기.

같은 `f`를 넣어 보면:

```python
# requires_grad=False (추론, vLLM이 이 경우): 그래프 하나, 노드가 aten으로 바뀜
def forward(self, arg0_1):
    floor = torch.ops.aten.floor.default(arg0_1)
    ceil = torch.ops.aten.ceil.default(arg0_1);  arg0_1 = None
    add = torch.ops.aten.add.Tensor(floor, ceil);  floor = ceil = None
    sum_1 = torch.ops.aten.sum.dim_IntList(add, [-1]);  add = None
    add_1 = torch.ops.aten.add.Tensor(sum_1, 1);  sum_1 = None
    return (add_1,)

# requires_grad=True (학습): fw / bw 두 그래프
def forward(self, primals_1):          # fw: 내용은 위와 같음, 출력은 (add_1,) 하나
    ...
def forward(self, tangents_1):         # bw
    unsqueeze = torch.ops.aten.unsqueeze.default(tangents_1, -1)
    expand = torch.ops.aten.expand.default(unsqueeze, [32, 512, 1024])
    zeros_like = torch.ops.aten.zeros_like.default(expand)      # d floor/dx = 0
    zeros_like_1 = torch.ops.aten.zeros_like.default(expand)    # d ceil/dx  = 0
    add_2 = torch.ops.aten.add.Tensor(zeros_like, zeros_like_1)
    return (add_2,)
```

- 노트의 `a * b` 예제는 fw가 `(mul, primals_1, primals_2)`를 돌려줬다. 역전파에 입력값이 필요해서 저장하는 것.
  여기서는 floor/ceil의 미분이 0이라 역전파가 입력을 볼 필요가 없고, 그래서 fw 출력이 `(add_1,)` 하나뿐이다. **무엇을 저장할지를 파티셔너가 그래프를 보고 정한다**는 것이 AOT의 이점.
- vLLM은 추론만 하므로 bw는 없다. 그래도 AOTAutograd는 거친다. aten으로 낮추기와 **functionalization**(입력을 바꾸는 op을 순수 함수 형태로 바꿔 컴파일러가 순서를 다룰 수 있게 함) 때문이다.
  어텐션 op처럼 `mutates_args`가 있는 커스텀 op은 이 단계에서 `auto_functionalized`로 감싸진다. vLLM 로그의 `inductor_compile_config: {'enable_auto_functionalized_v2': False}`가 이와 관련된 설정이다.

### 0-3. Inductor: lowering → IR (`--stage 3` + `TORCH_LOGS`)

Inductor는 aten 그래프를 자기 IR로 바꾼다(lowering). 블로그 Part 4의 핵심:

- **입력**: `TensorBox → StorageBox → InputBuffer`. 계산은 없고 device, dtype, size, stride(`FixedLayout`)만 갖는다.
- **Pointwise / Reduction 노드**: 텐서 값을 들고 있지 않고, **"인덱스가 주어지면 그 원소 하나를 어떻게 계산하나"라는 레시피(`inner_fn`)** 를 들고 있다.
  `floor(x) + ceil(x)`는 Pointwise 두 개가 아니라, 두 레시피를 합친 `inner_fn` 하나가 된다. 이게 Inductor 퓨전의 첫 단계.
- `inner_fn` 안의 `ops.load`, `ops.floor`, `ops.add` 등은 진짜 PyTorch 연산이 아니라 **추상 연산**이다. 코드 생성 때 어떤 핸들러를 끼우느냐에 따라 Triton 문자열(`TritonOverrides`), C++ 문자열 등으로 바뀐다.
- **ComputedBuffer**(`buf0`, `buf1`): 뒤 연산이 읽을 수 있는 논리적 텐서. 메모리를 정말 잡을지(레지스터에만 둘지)는 스케줄러가 나중에 정한다.

실제 IR 로그 (`TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCH_LOGS="ir_pre_fusion,ir_post_fusion" uv run python compile_stages.py --stage 3`, 발췌):

```python
# BEFORE FUSION
op0: SchedulerNode(ComputedBuffer)          # buf0 = sum(floor(x) + ceil(x)),  (32, 512)
    var_ranges = {p0: 32, p1: 512, p2: 1024}
    def body(self, ops):
        load = ops.load('arg0_1', index0)
        floor = ops.floor(load)
        load_1 = ops.load('arg0_1', index0)  # ← 같은 x를 두 번 load (아직 중복 제거 전)
        ceil = ops.ceil(load_1)
        add = ops.add(floor, ceil)
        reduction = ops.reduction(torch.float32, torch.float32, 'sum', add)
        store_reduction = ops.store_reduction('buf0', index1, reduction)

op1: SchedulerNode(ComputedBuffer)          # buf1 = buf0 + 1
    op1.unmet_dependencies = [MemoryDep('buf0', ...)]   # op0 결과가 필요
    def body(self, ops):
        load = ops.load('buf0', index0)      # x가 아니라 buf0를 읽음
        constant = ops.constant(1.0, torch.float32)
        add = ops.add(load, constant)
        store = ops.store('buf1', index0, add, None)

# AFTER FUSION
op0_op1: FusedSchedulerNode(SchedulerNode,SchedulerNode)   # 두 노드가 커널 하나로
```

- floor·ceil·add·sum은 lowering 단계에서 이미 `op0` 하나에 합쳐졌다 (eager에서는 커널 4개).
- `+1`(`op1`)은 스케줄러가 퓨전 단계에서 `op0`과 합쳤다. 반복 공간이 `(16384, 1024)`와 `(16384, 1)`로 바깥 차원이 같으니 같은 커널에서 처리할 수 있다.

### 0-4. Codegen: Triton 코드 + CSE (`--stage 3`)

```python
@triton.jit
def triton_per_fused_add_ceil_floor_sum_0(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 16384                 # 출력 원소 수 (32*512)
    r0_numel = 1024                # 원소마다 더하는 길이
    ...
    tmp0 = tl.load(in_ptr0 + (r0_1 + 1024*x0), None, eviction_policy='evict_first')
    tmp1 = libdevice.floor(tmp0)
    tmp2 = libdevice.ceil(tmp0)    # ← tmp0 재사용: load가 한 번뿐
    tmp3 = tmp1 + tmp2
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp7 = tl.full([1, 1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tl.store(in_out_ptr0 + (x0), tmp8, None)
```

- **CSE (공통 부분식 제거)**: IR에는 `load`가 두 번 있었지만 코드에는 `tmp0` 하나다. 코드 생성기는 이미 만든 식을 딕셔너리에 캐시해 두고, 같은 식이 다시 나오면 기존 변수(`tmp0`)를 돌려준다.
- 커널 이름 `triton_per_fused_add_ceil_floor_sum_0`: `per` = persistent reduction (한 행 1024개를 블록 하나가 통째로 처리), `fused_...` = 합쳐진 aten op들.
- `in_out_ptr0`: buf0과 buf1을 따로 잡지 않고 버퍼 하나를 제자리에서 다시 쓴다 (IR의 `buf0.users = [... can_inplace=True]`).

### 0-5. 결과 (`--stage 4`)

| | CUDA 커널 수 | 시간 (RTX 5090) |
|---|---|---|
| eager | 5 (floor, ceil, add, reduce, +1) | 297.2 us |
| torch.compile | 1 (`triton_per_fused_add_ceil_floor_sum_0`) | 47.7 us |

입력 64MB를 eager는 여러 번 읽고 쓰지만(중간 결과 b도 64MB), 컴파일 버전은 한 번만 읽는다. 메모리 대역폭이 병목인 연산이라 퓨전 효과가 크다.

### 0-6. 이것이 vLLM과 이어지는 곳

| torch.compile 개념 | vLLM에서 |
|---|---|
| Dynamo backend 함수 | `VllmBackend`: 모델 전체 그래프를 받아 `splitting_ops`에서 자름 → 실습 ② |
| Inductor 퓨전 | RMSNorm, SiLU·mul, residual add 등을 Inductor가 자동 퓨전. 그래서 기본값이 `custom_ops: ['none']` → W2 |
| Inductor 커스텀 pass | `vllm/compilation/passes/fusion/`의 post-grad pass(`rms_quant_fusion.py`, `qk_norm_rope_fusion.py` 등). RFC #42770이 걷어 내려는 "컴파일러 pass 퓨전" → W3~W4 |
| 커스텀 op = 불투명한 상자 | 어텐션은 `unified_attention_with_output` 하나로 보이고 안쪽은 백엔드 → W5 |
| launch 비용 | 퓨전만으로는 부족, CUDA graph가 필요 → 실습 ③ (NONE ≈ EAGER) |

### 0-7. 커스텀 op

Dynamo가 안을 들여다보지 말고 "상자 하나"로 다루게 하는 방법. 그래프에는 노드 하나만 남는다.
상자 안에서 무슨 일이 일어나는지 모르니, 컴파일러에게 **출력 모양만 알려주는 fake 구현**이 필요하다 (AOTAutograd와 Inductor는 진짜 데이터 대신 FakeTensor로 그래프를 추적하므로). → 실습 ①

## 1. 실습 ①: Triton RMSNorm을 custom op으로

`rmsnorm.py`

```python
@torch.library.custom_op("t2s::rms_norm", mutates_args=())
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return rms_norm_triton(x, weight, eps)          # 진짜 계산 (Triton 커널)

@rms_norm.register_fake
def _(x, weight, eps):
    return torch.empty_like(x)                      # 모양/dtype만 맞춘 빈 텐서
```

- `"t2s::rms_norm"` → 등록 후 `torch.ops.t2s.rms_norm`으로 부를 수 있다. W2에서 vLLM 플러그인이 이 이름을 그대로 쓴다.
- `mutates_args=()`: 입력을 바꾸지 않는다는 약속. 바꾸는 op이면 여기 이름을 적어야 컴파일러가 순서를 지킨다.
  vLLM의 어텐션 op은 출력 버퍼 `output`에 결과를 써 넣는 방식이라 `mutates_args=["output", "output_block_scale"]`로 등록돼 있다 (`attention.py:833`).
- fake 구현이 없으면 `torch.compile`이 그래프를 만들다가 에러를 낸다 (FakeTensor로 모양을 추적할 수 없으니까).

실행 결과:

```
[OK]      (1, 1024) torch.bfloat16      ← decode 1토큰, hidden norm
[OK]     (37, 1024) torch.bfloat16      ← prefill, 행 수가 2의 거듭제곱 아님
[OK]   (8, 16, 128) torch.bfloat16      ← q_norm / k_norm (tokens, heads, head_dim)
[OK]      (4, 1000) torch.float32       ← N이 2의 거듭제곱 아님 → mask 확인
[OK] opcheck

--- Dynamo가 잡은 FX 그래프 ---
opcode         name      target                   args
placeholder    l_x_      L_x_                     ()
placeholder    l_w_      L_w_                     ()
call_function  rms_norm  t2s.rms_norm             (l_x_, l_w_, 1e-06)   ← 커널 전체가 노드 하나
call_function  mul       <built-in function mul>  (rms_norm, 2)
call_function  add       <built-in function add>  (mul, 1)
output         output    output                   ((add,),)
```

`torch.library.opcheck`는 PyTorch가 제공하는 등록 검사기다. fake 구현의 출력 모양이 실제와 같은지, 스키마가 맞는지 등을 확인한다.

## 2. 실습 ②: vLLM이 만든 그래프에서 어텐션 노드 찾기

`run_qwen3.py`는 `VLLM_CACHE_ROOT=./vllm_cache`로 캐시를 이 폴더 안에 남긴다. 그래프 파일 위치:

```
vllm_cache/torch_compile_cache/<해시>/rank_0_0/backbone/computation_graph.py
```

캐시 폴더의 `<해시>`는 설정마다 다르다. 실습 ③을 돌리면 `cudagraph_mode`별로 폴더가 하나씩 더 생긴다. `inspect_graph.py`는 가장 최근 파일을 고르므로, 특정 파일을 보려면 경로를 인자로 준다.

`inspect_graph.py` 결과 (기본 설정):

```
조각 수: 57  (어텐션 조각 28, 연산 조각 29)

[어텐션 조각 예시: submod_1]
  1 x torch.ops.vllm.unified_kv_cache_update
  1 x torch.ops.vllm.unified_attention_with_output

[전체 torch.ops.* 노드 수 (주석 제외)]
   112  torch.ops.aten.sym_size
    57  torch.ops.vllm_ir.rms_norm
    56  torch.ops.vllm_ir.fused_add_rms_norm
    28  torch.ops.vllm.unified_kv_cache_update
    28  torch.ops.vllm.unified_attention_with_output
```

### 이 숫자들이 말해 주는 것

```
전체 그래프 (Dynamo가 모델 전체를 한 번에 잡음)
  │  splitting_ops 에서 자름
  ▼
submod_0  [embed, layer0 norm, qkv, q/k norm, RoPE]          ← Inductor 컴파일 + CUDA graph
submod_1  [kv_cache_update, unified_attention_with_output]   ← 어텐션: 컴파일 안 함
submod_2  [o_proj, residual+norm, MLP, layer1 norm, qkv …]   ← Inductor 컴파일 + CUDA graph
submod_3  [어텐션]
  …                                                       (28 레이어 → 어텐션 조각 28개)
submod_56 [마지막 MLP, 최종 norm]
```

- **어텐션은 커스텀 op 하나**: `attention.py:602`에서 `torch.ops.vllm.unified_attention_with_output(...)`을 부른다. 실습 ①과 같은 기법. 안쪽(FlashAttention/FlashInfer/Triton 백엔드)은 그래프에서 안 보인다 → W5에서 연다.
- **어디서 자르나**: 실행 로그의 `splitting_ops`에 `vllm::unified_attention_with_output`, `vllm::unified_kv_cache_update`가 들어 있다. 이 두 op을 경계로 그래프를 쪼갠다.
  왜? 어텐션은 배치마다 메타데이터(시퀀스 길이 등)가 바뀌어 CUDA graph로 잡기 어렵기 때문에, 나머지만 piecewise CUDA graph로 잡는다.
- **RMSNorm 개수 맞추기** (Qwen3-0.6B = 28 레이어):
  - `rms_norm` 57 = q_norm 28 + k_norm 28 + 레이어 0의 input_layernorm 1
  - `fused_add_rms_norm` 56 = 레이어 1~27 input_layernorm 27 + post_attention_layernorm 28 + 최종 norm 1
  - 레이어 0만 residual이 없어서 add가 없는 버전을 쓴다.
- **`torch.ops.vllm_ir.*`**: vLLM IR 노드. 시안에 적은 대로 deprecated된 "사라질 중간 단계"인데 **0.34.0에도 아직 남아 있다**. 로그의 `IrOpPriorityConfig(rms_norm=['native'], ...)`는 이 IR op을 native(PyTorch) 구현으로 낮춘 뒤 Inductor가 퓨전한다는 뜻.
- 로그의 `custom_ops: ['none']`: Inductor를 쓰면 vLLM의 CustomOp(RMSNorm 등)을 기본으로 끈다. W2에서 `["none", "+rms_norm"]`으로 켜는 이유.
- Linear는 `torch.ops.*`가 아니라 `torch._C._nn.linear`로 기록돼 위 표에 안 잡힌다. 세어 보면 112개 = 28 레이어 × (qkv, o, gate_up, down).

## 3. 실습 ③: `cudagraph_mode` 비교

```sh
uv run python bench_cudagraph.py --modes NONE PIECEWISE FULL_AND_PIECEWISE EAGER
```

decode 1스텝 시간 = (T(1+256토큰) − T(1토큰)) / 256, 3회 중 최솟값. RTX 5090 결과:

| 모드 | 시작 시간(s) | bs=1 ms/step | bs=8 ms/step | bs=32 ms/step |
|---|---|---|---|---|
| NONE (컴파일 O, CUDA graph X) | 21.4 | 4.66 (1.00x) | 5.00 (1.00x) | 5.22 (1.00x) |
| PIECEWISE | 22.6 | 2.50 (1.86x) | 2.68 (1.87x) | 2.83 (1.84x) |
| FULL_AND_PIECEWISE (기본값) | 14.1 | 1.59 (2.93x) | 1.87 (2.67x) | 2.10 (2.48x) |
| EAGER (컴파일 X, CUDA graph X) | 8.9 | 4.76 (0.98x) | 5.02 (1.00x) | 5.24 (0.99x) |

greedy 출력 앞 32토큰은 네 모드 모두 같았다.

### 해석

- **NONE ≈ EAGER**: 0.6B 모델의 decode는 GPU 계산보다 **커널 실행(launch) 비용**이 지배한다. Inductor가 연산을 퓨전해도 CUDA graph 없이는 거의 차이가 없다.
- **PIECEWISE → 1.86x**: 어텐션 사이 조각들을 CUDA graph로 묶어 launch 비용을 줄였다. 하지만 어텐션 조각 28개는 여전히 Python에서 하나씩 실행.
- **FULL_AND_PIECEWISE → 2.5~2.9x**: decode 배치는 어텐션까지 포함해 모델 전체를 CUDA graph 하나로 잡는다 (prefill 등 섞인 배치는 PIECEWISE로). 로그에 `Capturing CUDA graphs (PIECEWISE)` 51개, `(FULL)` 35개가 따로 찍힌다.
- 배치가 커질수록(1 → 32) 이득이 줄어든다: 계산량이 늘어 launch 비용 비중이 작아지기 때문.
- **시작 시간은 공정한 비교가 아니다**: 컴파일 캐시(`vllm_cache`)가 남아 있으면 다음 실행은 컴파일을 건너뛴다. 처음 실행한 NONE이 캐시를 만들었다. 깨끗하게 재려면 `rm -rf vllm_cache` 후 모드마다 측정.

## 4. "지금 방식 vs 바뀌는 방향" 한 장 (초안)

| | 지금 (v0.34, 이 폴더에서 확인한 것) | 바뀌는 방향 (RFC #42770) |
|---|---|---|
| 그래프 | 모델 전체를 Dynamo로 한 번에 잡음 (`backbone`) | 전체 그래프 컴파일을 걷어 냄. 국소 컴파일은 가능 |
| 퓨전 | Inductor가 자동으로 (vllm_ir → native → 퓨전) | 모델 코드 안의 "큰 퓨전 op", 장치별 커널로 디스패치 |
| 어텐션 | `unified_attention_with_output` 커스텀 op, `splitting_ops`로 잘라 컴파일 밖에 둠 | 그대로 백엔드가 채워야 하는 자리 (W5) |
| CUDA graph | 자른 조각을 piecewise로 + decode는 FULL | torch.compile 없이 자르는 breakable CUDA graph (로그의 `use_breakable_cudagraph: False`) |
| 새 칩이 건드릴 곳 | CustomOp `forward_oot`, 어텐션 백엔드, Inductor 백엔드 | 퓨전 op의 장치별 구현, `models/<모델>/<회사>/`, 어텐션 백엔드 |

> 오른쪽 열은 시안의 요약을 옮긴 것. RFC 원문을 읽고 읽기 담당 발표 때 보완할 것.

## 파일

| 파일 | 내용 |
|---|---|
| `compile_stages.py` | 블로그 예제 함수로 Dynamo → AOTAutograd → Inductor IR → Triton 코드 단계별 출력, eager 대비 커널 수/시간 |
| `rmsnorm.py` | Triton RMSNorm 커널 + `t2s::rms_norm` custom op + fake 구현 + 테스트. W2에서 import해서 씀 |
| `run_qwen3.py` | vLLM으로 Qwen3-0.6B greedy 생성, 그래프 파일 위치 출력 (`--eager` 옵션) |
| `inspect_graph.py` | `computation_graph.py` 요약: 조각 수, 어텐션 조각, op 개수, 첫 어텐션 노드 줄 번호 |
| `bench_cudagraph.py` | 모드별 자식 프로세스로 decode ms/step 측정 + greedy 출력 비교. 로그는 `.bench_<모드>.log` |
| `vllm_cache/` | vLLM 컴파일 캐시 (git 제외) |
