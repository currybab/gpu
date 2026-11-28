# T2S Lab vLLM 커널 연결 5주

교육자료 시안: https://claude.ai/artifact/6XSd2dRVgKw91hNNzfYqud

vLLM이 커널을 어디에, 어떻게 연결하는지(CustomOp, 손으로 짠 퓨전, 어텐션 백엔드)를 **vLLM 코드는 고치지 않고 플러그인만으로** 직접 끼워 보며 배운다.

> 질문: vLLM은 커널을 어디에 어떻게 연결하고, 왜 그 방식을 바꾸고 있는가? 새 칩이라면 어디를 바꿔야 하는가?

배경 (RFC #42770): vLLM은 모델 전체를 torch.compile로 잡아 컴파일러가 퓨전하던 방식에서, **퓨전을 모델 코드 안에 손으로 넣고 장치별로 다른 커널을 고르는 방식**으로 옮겨 가는 중이다.
그래서 W1에서 지금 방식을 보고, W2~W5에서 우리 Triton 커널을 세 자리(CustomOp, 퓨전 op/모델, 어텐션 백엔드)에 끼운다.

| 주 | 주제 | 폴더 | 상태 | 남길 것 |
|---|---|---|---|---|
| W1 | 그래프와 CUDA graph, 그리고 왜 바뀌나 | [week01](./week01/) | 완료 | "지금 방식 vs 바뀌는 방향" 한 장 |
| W2 | CustomOp | week02 | 예정 | vLLM 수정 없이 RMSNorm을 갈아 끼운 플러그인 |
| W3 | 손으로 짠 퓨전 (1) 읽기 + 퓨전 op | week03 | 예정 | 장치별로 디스패치되는 우리 퓨전 op |
| W4 | 손으로 짠 퓨전 (2) 우리 칩용 Qwen3 | week04 | 예정 | 우리 칩용 Qwen3 플러그인, "컴파일러 퓨전 vs 손 퓨전" 비교 |
| W5 | 어텐션 백엔드 | week05 | 예정 | "새 칩을 붙이려면 어디를 건드리나" 지도, 발표 |

---

## 환경

vLLM 0.34.0은 `torch==2.14.0`을 고정하므로, 저장소 루트(torch 2.13)와 venv를 나눈다. 이 폴더가 별도의 uv 프로젝트다.

```sh
cd vllm_kernel
uv sync                       # vllm==0.34.0, torch 2.14.0+cu130
cd week01 && uv run python rmsnorm.py
```

루트 venv가 활성화돼 있으면 `VIRTUAL_ENV ... will be ignored` 경고가 뜬다. 무시해도 되고, `unset VIRTUAL_ENV`로 끌 수 있다.

- 확인 환경: RTX 5090 (32GB), driver 580 / CUDA 13.0, vLLM 0.34.0, torch 2.14.0, triton 3.8.0
- 모델: `Qwen/Qwen3-0.6B`로 5주 동안 고정 (28 레이어, hidden 1024, q 16헤드 / kv 8헤드, head_dim 128)
- vLLM 소스 읽기: `.venv/lib/python3.13/site-packages/vllm/` (아래 경로는 모두 이 기준. `VLLM=` 로 줄여 씀)
- 플러그인 패키지는 각 주 폴더 안에 만들고 `uv pip install -e weekNN/<패키지>`로 이 venv에 설치한다 (플러그인 진입점은 설치된 패키지의 entry point로만 인식됨).

---

## 매주 커널을 끼울 때 확인할 것 (공통 체크리스트)

1. **불렸나**: 우리 커널이 실제로 실행됐는가 (print/로그 한 번, 또는 `torch.profiler`에서 커널 이름)
2. **어디서**: 그래프 노드(`computation_graph.py`), 모델 코드, 백엔드 호출 중 어디에서 불리나
3. **CUDA graph 안에서도**: `enforce_eager=True`에서 되고 → 기본 설정(FULL_AND_PIECEWISE)에서도 되는가
4. **정확도**: greedy 출력 앞 N(=32) 토큰이 기본 설정과 같은가
5. **속도**: Inductor 생성 커널 / vLLM 내장 커널 / 우리 Triton 커널 비교 (bs 1·8·32 decode ms/step)

> 속도는 우리 커널이 지는 경우가 많다. 목표는 이기는 게 아니라 "어디에 끼우면 어떻게 불리는지"를 확인하는 것.

W1에서 만든 도구를 매주 재사용한다:
- `week01/rmsnorm.py` → `torch.ops.t2s.rms_norm` (import만 하면 등록됨)
- `week01/bench_cudagraph.py` → 모드별 decode ms/step + greedy 비교. W2부터는 `--plugin`처럼 설정을 바꿔 끼울 수 있게 일반화해서 `common/`으로 옮길 것
- `week01/inspect_graph.py` → 그래프에 우리 op 노드가 보이는지 확인

## 주간 운영 (모임 120분)

| 시간 | 내용 |
|---|---|
| 0–20 | 각자 실습 결과 공유 (체크리스트 5항목 기준) |
| 20–60 | 읽기 담당 발표 + 같이 코드 열기 |
| 60–100 | 막힌 것 같이 디버깅 |
| 100–120 | 다음 주 실습 시작 (아래 "시작 단계" 1~2번까지) |

예상 시간(모임 포함): W1 6~7h · W2 6~7h · W3 7~8h · W4 8~10h · W5 8~10h. 읽기 담당은 매주 +2h.

---

## W1. 그래프와 CUDA graph, 그리고 왜 바뀌나 — 완료

자세한 내용과 결과: [week01/README.md](./week01/README.md)

- **읽을 곳**: torch.compile 핵심(Dynamo → FX → AOTAutograd → Inductor), 커스텀 op와 fake 구현, vLLM의 지금 방식(어텐션을 `torch.ops.vllm.unified_attention_with_output`으로 감싸 `splitting_ops`에서 자르고 `cudagraph_mode`로 캡처), RFC #42770, breakable CUDA graph 개념
- **실습**: ① Triton RMSNorm을 `torch.library.custom_op` + fake로 등록 ② `computation_graph.py`에서 어텐션 노드 찾기 ③ `cudagraph_mode` NONE vs 기본값 decode 비교
- **결과 요약**: 그래프 조각 57개(어텐션 28 + 연산 29). decode는 기본값이 NONE보다 2.5~2.9배 빠름, NONE ≈ EAGER (퓨전보다 launch 비용이 지배)
- **W2 이후에 쓰는 사실**:
  - 0.34.0 기본값은 `custom_ops: ['none']` → vLLM CustomOp은 꺼지고 Inductor가 생성
  - 그래프에 `torch.ops.vllm_ir.rms_norm` / `fused_add_rms_norm`이 아직 있음 (vLLM IR, deprecated지만 0.34에 남아 있음)
  - `use_breakable_cudagraph` 설정이 0.34에 있음 (기본 False) → W4에서 시도 후보

---

## W2. CustomOp — 플러그인으로 RMSNorm 갈아 끼우기

> 질문: vLLM 코드를 한 줄도 안 고치고, 모델 안의 RMSNorm이 우리 Triton 커널을 부르게 할 수 있는가?

### 읽을 곳 (0.34.0 기준 확인함)

| 파일 | 볼 것 |
|---|---|
| `VLLM/model_executor/custom_op.py` | `CustomOp.__new__`(107행): 클래스 이름으로 `op_registry_oot`를 찾아 **다른 클래스로 바꿔 생성** · `dispatch_forward`(172행): 플랫폼별 `forward_cuda`/`forward_hip`/`forward_oot`... 선택, 꺼져 있으면 `forward_native` · `enabled()`(269행): `custom_ops`의 `+이름`/`-이름` 확인 · `default_on()`(293행) · `register`(311행) / `register_oot`(335행) |
| `VLLM/model_executor/layers/layernorm.py` | `@CustomOp.register("rms_norm") class RMSNorm`(38행). `forward(x, residual=None)` → residual이 있으면 `(out, residual)` 튜플 반환. **0.34에서는 `forward_cuda`도 결국 `forward_native` → `ir.ops.rms_norm` / `ir.ops.fused_add_rms_norm.maybe_inplace`를 부른다** |
| `VLLM/plugins/__init__.py` | `DEFAULT_PLUGINS_GROUP = "vllm.general_plugins"`(18행), `load_general_plugins()`(77행): 모든 프로세스(엔진 코어 포함)에서 플러그인 함수 실행 |
| 문서 | [CustomOp](https://docs.vllm.ai/en/latest/design/custom_op.html), [플러그인 시스템](https://docs.vllm.ai/en/latest/design/plugin_system.html) |

### 시안과 다른 점 — 반드시 읽기 (2026-11-28 직접 확인)

`register_oot`는 등록한 클래스의 `name`을 **원래 클래스 이름(`"RMSNorm"`)으로 덮어쓴다**. 그래서 `enabled()`가 찾는 문자열이 달라진다.

```
MyRMSNorm.name = RMSNorm | RMSNorm.name = rms_norm
['none', '+rms_norm'] -> MyRMSNorm enabled: False | fwd: forward_native   ← 시안대로 하면 안 불림
['none', '+RMSNorm']  -> MyRMSNorm enabled: True  | fwd: forward_cuda     ← 이렇게 켜야 함
['none']              -> MyRMSNorm enabled: False | fwd: forward_native
['all']               -> MyRMSNorm enabled: True  | fwd: forward_cuda
```

즉 **`custom_ops=["none", "+RMSNorm"]`** 이어야 우리 `forward_cuda`가 불린다. (교체 자체는 `+rms_norm`이어도 일어난다: 생성된 객체 타입은 `MyRMSNorm`. 하지만 꺼진 상태라 `forward_native`로 간다.)
이 차이가 W2의 좋은 디버깅 포인트이므로 일부러 `+rms_norm`으로 먼저 해 보고 "왜 안 불리지?"를 찾는 것도 좋다.

### 실습 (1) 단계

```
week02/
├── README.md
├── t2s_plugin/                 # 일반 플러그인 패키지
│   ├── pyproject.toml          # [project.entry-points."vllm.general_plugins"] t2s = "t2s_plugin:register"
│   └── t2s_plugin/
│       ├── __init__.py         # def register(): import .rms_norm  (등록만, 무거운 import 금지)
│       └── rms_norm.py         # @CustomOp.register_oot(name="RMSNorm") class T2SRMSNorm(RMSNorm)
├── test_unit.py                # vLLM 없이: T2SRMSNorm vs RMSNorm.forward_native 정확도
└── run_check.py                # Qwen3-0.6B로 체크리스트 1~5
```

1. 플러그인 틀 만들기: entry point 하나, `register()` 안에서 우리 모듈 import. `uv pip install -e week02/t2s_plugin`
2. `week01/rmsnorm.py`의 커널/op을 플러그인 안으로 옮김 (또는 복사). `torch.ops.t2s.rms_norm` 등록이 플러그인 로드 시 일어나게
3. `T2SRMSNorm.forward_cuda(x, residual=None)` 구현
   - `residual is None` → `torch.ops.t2s.rms_norm(x, self.weight, self.variance_epsilon)`
   - `residual`이 있으면 → 이번 주는 `x = x + residual; residual = x; return rms_norm(x), residual` (두 커널). W3에서 하나로 퓨전
   - 처리 안 하는 경우는 `super().forward_cuda(...)`로 넘김: `has_weight=False`(weight 없음), `variance_size_override`가 있는 경우
4. **최소 목표**: `LLM(..., enforce_eager=True, compilation_config={"custom_ops": ["none", "+RMSNorm"]})`에서 우리 `forward_cuda`가 한 번이라도 불림 (첫 호출에만 print 하는 플래그)
5. 컴파일 켜고(기본) 같은 설정으로 실행 → `inspect_graph.py`로 그래프에 `torch.ops.t2s.rms_norm` 노드가 보이는지, `vllm_ir.rms_norm` 노드가 사라졌는지 확인
   - 예상: q_norm/k_norm/layer0 input = `rms_norm` 57개 자리에 `t2s.rms_norm`
6. 정확도: greedy 32토큰이 기본 설정과 같은지. (bf16이라 몇 토큰 뒤 갈라질 수 있음 → 갈라지면 처음 갈라지는 위치를 기록)
7. 속도: 세 가지 비교 — 기본(Inductor 생성), `+RMSNorm`(우리 커널), eager. bs 1·8·32

### 생각할 거리 (발표 소재)
- Inductor는 RMSNorm을 앞뒤 연산과 퓨전할 수 있는데, 우리 커스텀 op은 불투명한 상자라 퓨전이 끊긴다. 그래서 `custom_ops` 기본값이 `none`이다.
- 플랫폼이 OOT(새 칩)이면 `forward_cuda`가 아니라 `forward_oot`가 불린다(`custom_op.py:202`). 우리는 CUDA에서 시험하므로 `forward_cuda`를 채운다.

### 운영진 사전 확인
- [x] `register_oot`로 등록한 RMSNorm이 CUDA에서 생성되고 `forward_cuda`가 불리는지 → 된다, 단 `+RMSNorm`으로 켜야 함
- [ ] 엔진 코어 프로세스(별도 프로세스)에서도 플러그인이 로드되는지 (`load_general_plugins`가 워커에서도 불림 — 실제 실행으로 확인)
- [ ] 컴파일 모드에서 우리 op이 그래프에 노드로 남는지

---

## W3. 손으로 짠 퓨전 (1) — 읽기 + 우리 퓨전 op

> 질문: 컴파일러 pass 없이, 퓨전을 "op 하나"로 만들고 장치별 커널을 고르게 하려면 어떻게 생겼나?

### 읽을 곳 (0.34.0 기준 확인함)

| 파일 | 볼 것 |
|---|---|
| `VLLM/models/deepseek_v4/__init__.py` | 진입 모듈이 `current_platform.is_rocm()` 등으로 `amd/` · `xpu/` · `cpu/` · `nvidia/`의 `DeepseekV4ForCausalLM`을 골라 import (17~48행). 모델 코드가 **하드웨어 회사별로 나뉜** 실제 예 |
| `VLLM/models/deepseek_v4/{nvidia,amd}/model.py` | 두 구현이 어디서 갈리나 (diff로 비교. 공통 부분은 `common/`) |
| `VLLM/model_executor/layers/mhc.py` | `HCHeadOp`(648행, `@CustomOp.register("hc_head")`): **`enabled()`를 항상 `True`로 덮어씀** → `custom_ops`와 무관하게 늘 켜진 "큰 퓨전 op". `forward_cuda`는 tilelang 커널, `forward_hip`은 tilelang이 있으면 tilelang, 없으면 `torch.ops.vllm.hc_head_triton`, 그 외 `forward_native`/`forward_xpu`/`forward_cpu`. 같은 파일의 `MHCPreOp`, `MHCPostOp`, `MHCFusedPostPreOp`도 같은 패턴 |
| `VLLM/compilation/passes/fusion/add_rms_fusion.py` | 비교 대상: 같은 퓨전(residual add + RMSNorm)을 **컴파일러 pass**로 하던 방식. RFC가 걷어 내려는 쪽 |

> 시안은 HCHeadOp 디스패치를 "aiter / tilelang / triton / torch"로 적었는데, 0.34.0 코드에서는 tilelang / triton / native(+xpu, cpu)다. aiter는 이 op에서 안 보임.
> DeepSeek V4는 1.6T 모델이라 **읽기만** 한다.

### 실습 (2) 단계

```
week03/
├── README.md
├── fused_add_rms_norm.py      # Triton 커널: (x, residual, w) → (norm(x+residual), x+residual)
├── t2s_plugin/... (W2 패키지에 추가)
│   └── fused_ops.py           # @CustomOp.register("t2s_fused_add_rms_norm") class T2SFusedAddRMSNorm(CustomOp)
├── test_fused.py              # 정확도 + 단독 속도
```

1. Triton 커널: 한 프로그램이 한 행. `s = x + residual` → `residual_out = s` 저장, `y = s * rstd * w` 저장. 메모리 읽기 3개(x, residual, w) / 쓰기 2개
   - 제자리(in-place) 버전도 생각해 보기: vLLM의 `fused_add_rms_norm.maybe_inplace`처럼 x, residual 버퍼에 바로 씀 → custom op 등록 시 `mutates_args=["x", "residual"]`
2. `torch.library.custom_op("t2s::fused_add_rms_norm")` + fake 구현 (출력 두 개)
3. `CustomOp`을 상속한 새 클래스 `T2SFusedAddRMSNorm`
   - `forward_native`: PyTorch (`x + residual` → RMSNorm 수식)
   - `forward_cuda`: `torch.ops.t2s.fused_add_rms_norm`
   - `enabled()`를 HCHeadOp처럼 항상 True로 할지, `custom_ops`로 켤지 결정하고 이유를 README에 적기
4. 단독 테스트 (vLLM 모델 없이): `(N, 1024)` bf16, N = 1, 8, 32, 512, 2048
   - 정확도: `forward_native` 기준
   - 속도: ① 따로 부른 두 연산(`x + residual` → `t2s.rms_norm`) ② 우리 퓨전 op ③ `torch.compile(forward_native)` (Inductor 퓨전) ④ vLLM 내장 `RMSNorm(residual=...)`. `triton.testing.do_bench`
5. **최소 목표**: 퓨전 op가 단독 테스트에서 정확도 통과

### 운영진 사전 확인
- [ ] 플러그인에서 새로 만든 CustomOp 클래스(`register`로 새 이름)를 `custom_ops`로 켜는 방법 — `register`는 `name`을 덮어쓰지 않으므로 `+t2s_fused_add_rms_norm`일 것으로 예상, 실제 확인 필요
- [ ] `vllm_ir.fused_add_rms_norm`이 이미 Inductor에서 퓨전되는지 (그렇다면 W4의 "컴파일러 퓨전"이 이것)

---

## W4. 손으로 짠 퓨전 (2) — "우리 칩용 Qwen3" 플러그인

> 질문: RFC가 말하는 `models/<모델>/<회사>/` 방식을 작게 흉내 내면, 컴파일러 퓨전 없이도 빠를 수 있나?

### 읽을 곳 (0.34.0 기준 확인함)

| 파일 | 볼 것 |
|---|---|
| `VLLM/model_executor/models/qwen3.py` | `Qwen3Attention`(65행), `Qwen3DecoderLayer`(176행) `forward`(231행): `residual is None`이면 `residual = hidden_states` 후 `input_layernorm(hidden_states)`, 아니면 `input_layernorm(hidden_states, residual)`(242행) → attention → `post_attention_layernorm(hidden_states, residual)`(249행) → mlp. `Qwen3Model(Qwen2Model)`(269행), `Qwen3ForCausalLM`(280행) |
| `VLLM/model_executor/models/qwen2.py` | `Qwen2Model.__init__(..., decoder_layer_type=Qwen2DecoderLayer)`(351행)이 이 타입으로 레이어를 만든다(379행). `Qwen3Model`은 클래스 속성 `decoder_layer_type = Qwen3DecoderLayer`(qwen3.py:270)로 넘김 → **이 속성 하나만 바꾼 하위 클래스가 레이어 교체 자리** |
| `VLLM/model_executor/models/registry.py` | `"Qwen3ForCausalLM": ("qwen3", "Qwen3ForCausalLM")`(205행), `ModelRegistry.register_model(model_arch, model_cls)`(1255행): `model_cls`에 클래스나 `"패키지.모듈:클래스"` 문자열 |
| `VLLM/models/deepseek_v4/__init__.py` | W3에서 본 진입 모듈 패턴. 우리 모델도 같은 모양으로 |

### 실습 (3) 단계

```
week04/
├── README.md
├── t2s_plugin/... (W2~W3 패키지에 추가)
│   └── models/qwen3/
│       ├── __init__.py        # 플랫폼 보고 nvidia/ 구현 고르기 (deepseek_v4 흉내)
│       └── nvidia.py          # class T2SQwen3DecoderLayer, class T2SQwen3ForCausalLM(Qwen3ForCausalLM)
├── bench_fusion.py            # 두 설정 비교
```

1. `T2SQwen3DecoderLayer`: `Qwen3DecoderLayer`를 상속해 `forward`에서 `input_layernorm`/`post_attention_layernorm`(residual 있는 경우) 대신 W3의 `T2SFusedAddRMSNorm`을 **직접** 부름
2. `T2SQwen3Model(Qwen3Model)`에서 `decoder_layer_type = T2SQwen3DecoderLayer`, `T2SQwen3ForCausalLM`이 이 모델을 쓰도록 연결
3. 플러그인 `register()`에서 `ModelRegistry.register_model(...)`
   - 방법 A: 같은 이름 `"Qwen3ForCausalLM"`을 덮어씀 → HF config 그대로 사용
   - 방법 B: 새 이름 `"T2SQwen3ForCausalLM"` 등록 후 `hf_overrides={"architectures": ["T2SQwen3ForCausalLM"]}`로 선택
   - 어느 쪽이 되는지 확인 후 README에 기록
4. 비교 두 가지 (+ 기준선)
   - ① 기본 Qwen3 + torch.compile (컴파일러가 퓨전) — 기본 설정
   - ② 우리 모델 + 전체 그래프 컴파일 없이 CUDA graph만: 후보 설정 `compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}` (`CompilationMode.NONE = 0`) 또는 `use_breakable_cudagraph=True` — 되는 조합을 찾는 것부터가 과제
   - (기준선) 기본 Qwen3 + 같은 ② 설정 → 퓨전 효과만 분리
5. 정확도(greedy 32토큰) + decode bs 1·8·32 → "컴파일러 퓨전 vs 손 퓨전" 한 장
6. **최소 목표**: 우리 모델이 등록되고 정확도 통과. 속도 비교는 도전

### 운영진 사전 확인
- [ ] 플러그인 모델을 아키텍처 이름으로 고르는 방법 (방법 A/B)
- [ ] 전체 그래프 컴파일 없이 CUDA graph만 쓰는 설정이 FLASH_ATTN / TRITON_ATTN 백엔드에서 되는지 (`TritonAttentionMetadataBuilder._cudagraph_support = AttentionCGSupport.ALWAYS`, `triton_attn.py:97`)
- [ ] `use_breakable_cudagraph=True`가 0.34.0에서 실제로 무엇을 하는지 (`VLLM/compilation/breakable_cudagraph.py`)

---

## W5. 어텐션 백엔드 — 방식이 바뀌어도 새 칩이 반드시 채워야 하는 자리

> 질문: W1에서 불투명한 상자로 남겨 둔 `unified_attention_with_output`의 안쪽은 어떻게 생겼고, 우리 구현을 어떻게 끼우나?

### 읽을 곳 (0.34.0 기준 확인함)

| 파일 | 볼 것 |
|---|---|
| `VLLM/v1/attention/selector.py` | `get_attn_backend`(109행) → `_cached_get_attn_backend`(207행) → `current_platform.get_attn_backend_cls(...)`(218행) |
| `VLLM/platforms/cuda.py` | `get_attn_backend_cls`(461행): CUDA에서 기본 백엔드를 고르는 규칙. 새 칩이면 자기 Platform에서 이 함수를 구현 (`platforms/interface.py:399`) |
| `VLLM/v1/attention/backend.py` | `AttentionBackend`(57행), `AttentionMetadata`(385행), `CommonAttentionMetadata`(393행), `AttentionCGSupport`(550행, CUDA graph 지원 수준), `AttentionMetadataBuilder`(586행), `AttentionImpl`(868행) |
| `VLLM/v1/attention/backends/triton_attn.py` | 예제로 읽을 백엔드: `TritonAttentionMetadata`(63행), `TritonAttentionMetadataBuilder`(96행), `TritonAttentionBackend`(306행: `get_name` 355, `get_impl_cls` 371, `get_builder_cls` 375, KV 캐시 모양), `TritonAttentionImpl`(409행, `forward` 582행) |
| `VLLM/v1/attention/backends/registry.py` | `AttentionBackendEnum.CUSTOM = None`(173행), `register_backend(backend, class_path=None, is_mamba=False)`(355행), 사용 예 `@register_backend(AttentionBackendEnum.CUSTOM)`(384행) |
| 문서/예 | [어텐션 백엔드 문서](https://docs.vllm.ai/en/latest/design/attention_backends/), [vLLM-ATOM 플러그인 가이드 (AMD)](https://rocm.docs.amd.com/projects/atom/en/latest/vllm_plugin_backend_guide.html), [Inside the vLLM TT Plugin](https://vllm.ai/blog/2026-09-07-vllm-tt-plugin) |

### 실습 (4) 단계

```
week05/
├── README.md
├── compare_backends.py        # --attention-backend 바꿔 가며 출력/속도 비교
├── t2s_plugin/... (추가)
│   └── attention/
│       ├── backend.py         # @register_backend(AttentionBackendEnum.CUSTOM) class T2SAttentionBackend(TritonAttentionBackend)
│       └── decode_kernel.py   # decode 경로 한 곳을 우리 Triton 커널로
└── map.md                     # "새 칩을 붙이려면 어디를 건드리나" 지도
```

1. 기존 백엔드 비교: `attention_backend="FLASH_ATTN" | "TRITON_ATTN" | "FLASHINFER"` (LLM 인자 또는 `--attention-backend`). greedy 32토큰 같은지 + decode 속도. 로그에서 어떤 백엔드가 선택됐는지 확인
2. 구조 읽기: 한 decode 스텝에서 `MetadataBuilder.build()` → `Impl.forward()`가 어떤 순서로 불리고 KV 캐시(`[num_blocks, 2, block_size, kv_heads, head_dim]` 류)가 어떻게 생겼는지 그림으로
3. `T2SAttentionBackend(TritonAttentionBackend)`를 `@register_backend(AttentionBackendEnum.CUSTOM)`으로 등록, `get_impl_cls`가 우리 `T2SAttentionImpl(TritonAttentionImpl)`을 돌려주게
4. `attention_backend="CUSTOM"`으로 선택되는지 확인 (먼저 그대로 상속만 해서 정확도 같음 확인)
5. decode 경로 한 곳을 우리 구현으로 교체 (예: decode-only 배치일 때 paged attention을 우리 Triton 커널로. 시즌 1의 FA 커널 `../trition_tutorial/fused_attention` 참고) → 정확도 맞추기
6. 지도 정리: W2(CustomOp `forward_oot`) · W3~W4(퓨전 op, `models/<모델>/<회사>/`) · W5(Platform `get_attn_backend_cls`, 백엔드 등록) · CUDA graph 지원 수준(`AttentionCGSupport`)
7. **최소 목표**: 기존 백엔드 바꿔 가며 비교 + 구조 읽기까지. 우리 백엔드 등록은 도전

### 운영진 사전 확인
- [ ] `register_backend(AttentionBackendEnum.CUSTOM)`으로 등록한 백엔드를 `attention_backend="CUSTOM"`으로 고를 수 있는지
- [ ] 우리 백엔드가 FULL CUDA graph에서도 도는지 (`_cudagraph_support`를 상속받으므로 ALWAYS — 우리 커널이 CUDA graph 캡처 가능한지가 관건)

---

## 참고 자료

- [vLLM RFC #42770: Changes in vLLM Model Development](https://github.com/vllm-project/vllm/issues/42770)
- [vLLM torch.compile 통합 문서](https://docs.vllm.ai/en/latest/design/torch_compile.html) · [CUDA Graphs 문서](https://docs.vllm.ai/en/latest/design/cuda_graphs/)
- [SGLang Piecewise CUDA Graph](https://docs.sglang.io/advanced_features/piecewise_cuda_graph.html) · [Advanced CUDA Graph Techniques (LMSYS)](https://www.lmsys.org/blog/2026-08-17-advanced-cuda-graph)
- [vLLM CustomOp 문서](https://docs.vllm.ai/en/latest/design/custom_op.html) · [플러그인 시스템 문서](https://docs.vllm.ai/en/latest/design/plugin_system.html)
- [vllm.models.deepseek_v4 (nvidia / amd 분리)](https://docs.vllm.ai/en/latest/api/vllm/models/deepseek_v4/)
- [vLLM 어텐션 백엔드 문서](https://docs.vllm.ai/en/latest/design/attention_backends/) · [registry.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/registry.py)
- [vLLM-ATOM 플러그인 가이드 (AMD)](https://rocm.docs.amd.com/projects/atom/en/latest/vllm_plugin_backend_guide.html) · [Inside the vLLM TT Plugin](https://vllm.ai/blog/2026-09-07-vllm-tt-plugin)
- [PyTorch Custom Python Operators](https://docs.pytorch.org/tutorials/advanced/python_custom_ops.html) · [torch.library 문서](https://docs.pytorch.org/docs/stable/library.html)
- torch.compile 내부: jino-rohit Torch Internals [Part 1 FX](https://jino-rohit.github.io/blogs/12_fx_graphs.html) · [Part 2 Dynamo](https://jino-rohit.github.io/blogs/13_dynamo.html) · [Part 3 AOTAutograd](https://jino-rohit.github.io/blogs/14_aot_autograd.html) · [Part 4 Inductor](https://jino-rohit.github.io/blogs/15_inductor.html)

> 파일 경로와 행 번호는 2026-11-28에 설치된 vLLM 0.34.0 소스로 확인했다. 버전을 바꾸면 행 번호가 달라진다.
