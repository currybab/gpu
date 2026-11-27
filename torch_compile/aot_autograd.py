# source: https://jino-rohit.github.io/blogs/14_aot_autograd.html

"""
torch.compile 생태계가 등장하기 전에는 사용자가 torch.fx 트레이싱으로 정방향 그래프를 캡처할 수 있었지만, 역방향은 여전히 autograd 엔진이 동적으로 생성했음.
따라서 컴파일러는 정방향 그래프만 볼 수 있었음. 이 때문에 정방향과 역방향 연산 그래프를 하나의 그래프로 병합해 경계 너머까지 최적화할 수 없었음.

AOTAutograd는 실행 전에 순전파와 역전파를 모두 추적하므로, 이제 컴파일러는 전체 그래프를 하나로 보고 최적화를 적용할 수 있음.
"""

import torch
from functorch.compile import aot_function, make_boxed_func


def fn(a, b):
    return a * b


def compiler_fn(fx_module, _):
    print(fx_module.code)
    return make_boxed_func(fx_module.forward)


a, b = [torch.randn(2, 4, requires_grad=True, device="cuda") for _ in range(2)]

aot_fn = aot_function(fn, fw_compiler=compiler_fn, bw_compiler=compiler_fn)
res = aot_fn(a, b)
loss = res.sum()
loss.backward()

"""
def forward(self, primals_1, primals_2):
    mul = torch.ops.aten.mul.Tensor(primals_1, primals_2)
    return (mul, primals_1, primals_2)

def forward(self, primals_1, primals_2, tangents_1):
    mul_1 = torch.ops.aten.mul.Tensor(tangents_1, primals_1);  primals_1 = None
    mul_2 = torch.ops.aten.mul.Tensor(tangents_1, primals_2);  tangents_1 = primals_2 = None
    return (mul_2, mul_1)

### primal ?

원래 함수의 입력, autograd 용어로는 연산을 적용하는 텐서.

### 순전파는 왜 출력이 3개?

나머지 두 텐서는 역전파를 위해 저장됨.

### 역전파 분석

`primals_1`, `primals_2`는 원래 함수의 입력값이며, `tangents_1`은 역전파 과정에서 계산하는 입력 그래디언트임.
순전파의 원래 입력 (a, b) 과 같은 순서로 (mul_2, mul_1) 개의 그래디언트를 반환함. 이 순서 규약을 통해 autograd는 각 그래디언트가 어떤 파라미터에 해당하는지 알 수 있음.

## Why AOT?

일반적인 pytorch의 autograd는 순전파 중에 역전파 그래프를 동적으로 구성함. 역전파 그래프는 순전파가 끝나야 비로소 완성. 이는 유연하지만, 실행 전에 전체 그래프를 확인할 수는 없음.

AOTAutograd는 실행 전에 순전파와 역전파를 모두 추적하여 전체 그래프를 정적(static)으로 생성함. 이렇게 하면 컴파일 타임에 최적화 기회를 얻을 수 있어, 실행 속도를 크게 향상시킬 수 있음.

### AOTAutograd workflow

1. AOT Dispatch는 순전파와 역전파를 추적하고, 순전파와 역전파의 Aten/Prim 연산자를 포함하는 FX 그래프 형태의 조인트 그래프를 생성합니다.
2. Partition은 `partition_fn`을 사용해 조인트 그래프를 별도의 순전파 그래프와 역전파 그래프로 나눔.
3. 상위 수준 연산자를 더 작고 세분화된 연산자로 분해하는 선택적 분해(Optional decomposition).
4. 별도의 그래프를 컴파일한 뒤 하나의 torch.autograd.Function 로 통합함.

## torch dispatcher

PyTorch의 디스패처(Dispatcher) 는 입력 텐서의 속성(CUDA, Autograd 등)에 따라 적절한 커널을 선택하는 라우터라고 생각할 수 있음. 연산은 여러 디스패치 계층을 거쳐 최종 커널에서 실행됨.

`__torch_dispatch__`는 최종 커널 실행 전에 ATen 연산과 입력을 가로채 연산을 검사하거나 동작을 수정할 수 있는 훅.

### `make_fx`

torch.fx에는 `make_fx`라는 기능이 있음. 일반적인 `symbolic_trace`와 달리 `__torch_dispatch__`를 통해 구현됨. 덕분에 저수준 ATen 연산자에 접근할 수 있음.








"""

import torch
from torch.fx.experimental.proxy_tensor import make_fx


def f(x, y):
    return x + y


x = torch.randn(8)
y = torch.randn(8)

g = make_fx(f)(x, y)
print(g.code)

"""
def forward(self, x_1, y_1):
    add = torch.ops.aten.add.Tensor(x_1, y_1);  x_1 = y_1 = None
    return add
"""

from torch.fx import symbolic_trace

h = symbolic_trace(f)
print(h.code)

"""
def forward(self, x, y):
    add = x + y;  x = y = None
    return add
"""

"""

### 순전파와 역전파를 모두 포함하는 단일 FX 그래프를 만들기

```python
def joint_forward_backward(*inputs):
    outputs = forward_fn(*inputs)
    grads = torch.autograd.grad(
        outputs, inputs, grad_outputs=...
    )
    return outputs, grads
```
"""