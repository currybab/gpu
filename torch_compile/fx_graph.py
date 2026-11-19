import torch
import torch.fx


class MyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 8)

    def forward(self, x, y):
        return torch.relu(self.linear(x)) + y


gm = torch.fx.symbolic_trace(MyModel())
gm.graph.print_tabular()


print(gm.graph)
"""
```
graph():
    %x : [num_users=1] = placeholder[target=x]
    %linear : [num_users=1] = call_module[target=linear](args = (%x,), kwargs = {})
    %relu : [num_users=1] = call_function[target=torch.relu](args = (%linear,), kwargs = {})
    return relu
```

### opcode

- placeholder: 그래프 입력
- call_module: 모듈 호출 (하위 모듈을 호출하는 경우(예: `self.linear`))
- call_function: 함수 호출 (torch 연산 또는 Python 함수를 호출하는 경우)
- call_method: 텐서의 메서드를 호출하는 경우(예: `.view()`)
- get_attr: 인스턴스 매개변수 읽기
- output: 그래프 출력

### name

그래프를 출력할 때 % 접두사와 함께 표시되는 임시 변수 이름 (%x, %linear, %relu)

### args

현재 노드가 의존하는 노드들의 튜플, 이를 통해 데이터 흐름을 추적할 수 있음.

### kwargs

키워드 인수들로, 함수 호출 시 명시적으로 지정한 인수들을 포함함.

### num_users

각 노드가 몇 번 사용되는지를 나타내는 지표. 이 값은 최적화 단계에서 불필요한 계산을 제거하거나 중간 결과를 재사용할 수 있도록 도움을 줌.

### target

노드가 호출하는 대상 함수나 모듈의 이름. placeholder 노드의 경우 변수명, call_module 노드의 경우 모듈 키, call_function 노드의 경우 함수명, call_method 노드의 경우 메서드명 등을 포함함.

### meta

노드에 대한 메타데이터를 포함하는 딕셔너리. 주로 입력 및 출력 텐서의 shape, dtype, device 등과 같은 추가 정보를 저장하며, 컴파일러나 최적화 단계에서 활용됨.

### Symbolic tracing

Symbolic tracing은 실제 텐서 대신 Proxy 객체를 넣어 코드를 실행하며 계산 그래프를 만드는 방식이다.
`x + 1`이나 `torch.relu(x)` 같은 연산이 호출되면, Proxy의 특수 메서드(dunder methods: `__add__`, `__torch_function__` 등)가 이를 가로채 연산과 입력 관계를 Node로 기록한다.
함수 실행이 끝나면 이 Node들이 연결된 그래프가 완성된다. Proxy 자체가 Node로 변환되는 건 아니고, Proxy가 Node를 가리키면서 연산 기록을 이어가는 역할을 한다.

### Limitations of Symbolic Tracing

- 동적 제어 흐름 - 변숫값, 데이터 또는 사용자 입력에 따라 런타임에 실행 경로가 바뀌어 조건이 달라지는 경우, 프록시에는 조건을 평가할 실제 값이 없으므로 추적할 수 없다.
    - 정적 제어 흐름은 문제없음 - 초기화 시점에 조건을 알 수 있다면 추적이 완벽하게 작동한다.
- torch가 아닌 Python 함수 - 일반 Python 함수는 가로채지지 않는다.


main source: https://jino-rohit.github.io/blogs/12_fx_graphs.html
"""
