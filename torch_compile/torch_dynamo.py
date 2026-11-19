"""
## Dynamo vs FX Graph

Dynamo는 함수와 입력을 받아 함수를 실행하고, 제어 흐름이 없는 명령어의 선형 시퀀스를 그래프에 기록하는 트레이서임.
프록시 객체를 사용하는 FX의 심볼릭 트레이싱과 달리, Dynamo는 바이트코드 수준에서 Python 가상 머신을 시뮬레이션하는 방식으로 작동함.

## Python bytecode

Python은 함수를 바이트코드로 컴파일하는데, 바이트코드는 Python 가상 머신(PVM)이 실행하는 저수준 명령어의 연속임.

함수가 호출되면 Python은 다음 항목을 저장하는 프레임을 만듬.
- the bytecode instructions 바이트코드 명령어
- local variables  지역 변수
- global variables  전역 변수
- the evaluation stack  평가 스택
- the block stack  블록 스택

PVM은 함수 호출, 중간 계산값, 제어 흐름을 관리하기 위해 세 가지 스택을 사용함.
- call stack  호출 스택: 현재 활성화된 함수 호출을 추적함. `foo()`가 `bar()`를 호출하면 `bar`의 새 프레임이 스택 맨 위에 추가됨.
- evaluation stack  평가 스택: 바이트코드 명령을 실행하는 동안 임시 값을 저장함. `a + b`는 다음과 같이 처리됨. `a`를 푸시하고 `b`를 푸시한 다음, 두 값을 모두 팝하고 결과를 계산한 뒤 스택에 다시 푸시함.
- block stack  블록 스택: 루프, try / except , finally , with 문과 같은 활성 제어 흐름 블록을 추적함. 제어 흐름이 바뀔 때(예: break , continue , 예외 발생 또는 with 블록 종료) VM이 이동할 위치를 알려줌.

## Dynamo의 Graph 캡쳐 방식

1. Dynamo가 호출되는 함수의 프레임을 가로챔.
2. 바이트코드를 명령어 단위로 살펴보며 텐서 연산을 FX 노드로 기록함.
3. 캡처할 수 없는 연산을 만나면 graph break가 발생함. 해당 연산은 PVM이 실행하고, 이후 추적을 재개함.
4. graph break 발생 여부에 따라 FX 그래프가 하나 또는 여러 개 생성됨.

Dynamo는 지원할 수 없는 연산자를 만나면 그래프 분리를 수행해 계산 그래프를 지원 가능한 여러 하위 그래프로 나누고, 지원되지 않는 연산자를 실행하도록 제어를 Python 인터프리터에 넘김.

### 그래프가 끊기는 일반적인 원인

- 텐서 데이터에 따라 달라지는 제어 흐름(예: `if x.sum() > 0`)
- FX Graph로 표현할 수 없는 Python 연산(예: `print()`, 파일 I/O, 소켓 등)

graph break가 발생하면 인터프리터로 제어권을 넘겼다가 돌아오는 비용이 발생함. 발생 위치에 따라 성능 영향은 다르지만, 일반적으로 최소화하는 것이 좋음.

source: https://jino-rohit.github.io/blogs/13_dynamo.html
"""
