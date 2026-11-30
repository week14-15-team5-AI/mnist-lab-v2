# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-11-28 · Forward, logits, loss

### 오늘 직접 구현한 것

- `Affine.forward` (`src/layers.py`): backward에서 쓰려고 입력을 `self.x`에 저장하고 `np.dot(x, W) + b`를 반환
- `ReLU.forward` (`src/activations.py`): `self.mask = (x <= 0)`로 0 이하 위치를 저장하고, `x.copy()`를 만든 뒤 mask 위치를 0으로 바꿔 반환 (입력 배열은 수정하지 않음)
- `SoftmaxWithLoss.forward` (`src/losses.py`)
  1. 각 행의 최댓값 `c = max(logits, axis=1, keepdims=True)`를 빼서 overflow 방지
  2. `exp`를 취하고 행 방향 합으로 나눠 확률 `y_prob` 계산 (각 행의 합 = 1)
  3. `self.y_prob`, `self.y_true` 저장 (backward에서 사용)
  4. `y_prob[np.arange(B), y_true]`로 정답 클래스 확률만 뽑고 `np.clip(·, 1e-7, 1.0)` 후 `-mean(log(·))`

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - Affine: `x (B, 784) @ W (784, H) -> (B, H)`, `b (H,)`는 broadcasting으로 모든 행에 더해짐
  - ReLU: 입력과 출력 shape 동일 `(B, H)`
  - SoftmaxWithLoss: `logits (B, 10)`, `y_true (B,)` -> 스칼라 loss
- 손으로 확인한 계산: 모든 logits가 0이면 각 확률이 1/10이므로 loss = `-ln(0.1) = ln(10) ≈ 2.3026`
- 반드시 성립해야 하는 조건:
  - softmax 각 행의 합 = 1
  - 행마다 같은 상수를 빼도 softmax 결과는 같음 (분자와 분모에 똑같이 `exp(-c)`가 곱해져서 약분됨)
  - log(0)을 피하려면 `+1e-7`이 아니라 `clip`으로 하한을 둠 (더하는 방식은 backward 식과 미세하게 어긋남)

### 막힌 지점과 해결 과정

**① softmax에서 행 방향 합이 잘못됨**

- 증상: softmax 확률의 각 행 합이 1이 되지 않음
- 내가 세운 가설: `sum_exp_logi = np.sum(exp_logi)`이 문제라고 추측함. 배열 **전체**를 더해 버려서 행마다 나눠지지 않는 것 같았음
- 시도 1: `np.sum(exp_logi, axis=1)`로 수정 -> shape가 `(B,)`라서 `(B, 10)`을 나눌 때 broadcasting 방향이 맞지 않음
- 시도 2: 바로 위의 `c = np.max(logits, axis=1, keepdims=True)`와 비교해 보고 `keepdims=True`를 추가함 -> `(B, 1)`이 되어 행마다 바르게 나눠짐
- 해결: `max`와 `sum` 모두 `axis=1, keepdims=True`. "행마다 값 하나를 구해서 원래 행렬과 계산"하는 구조라면 두 옵션이 같이 필요함

**② cross entropy 식을 교재 그대로 옮겨서 틀림**

- 증상: `return -np.sum(answer * np.log(y_prob + 1e-7)) / batch_size`로 작성
- 내가 세운 가설: 교재의 `E = -Σ t·log(y)`를 그대로 쓰면 될 거라고 생각함
- 시도 1: 교재 식의 `t`(one-hot)는 정답 칸만 남기는 역할인데, 그 일은 `answer = y_prob[np.arange(batch_size), y_true]`에서 **이미 했음**을 확인함. for문 없이 `np.arange`로 각 행의 정답 칸을 한 번에 꺼낼 수 있음
- 시도 2: `np.clip(answer, 1e-7, 1.0)` 결과를 `clipped`에 담았지만 log에는 여전히 `answer`를 넣고 있었음 -> `np.log(clipped)`로 고침
- 해결: `-np.mean(np.log(clipped))`. 그리고 `self.y_true`에 `batch_size`(숫자 하나)를 넣고 있던 버그도 고침. backward에 필요한 건 정답 **배열**임

**③ 손실 함수: 오차제곱합(SSE)은 왜 제곱이고 1/2이 붙나**

- 증상: 교재 4.2.1의 `E = ½ Σ (y_k − t_k)²`에서 왜 절댓값이 아니라 제곱인지, ½은 왜 붙는지 이해가 안 됨
- 내가 세운 가설: 차이의 크기만 재려면 `|y − t|`로도 충분할 것 같았음
- 시도 1 (왜 절댓값이 아니라 제곱인가):
  - `|y − t|`는 `y = t`인 지점에서 뾰족하게 꺾여서 **미분이 안 됨** (왼쪽 기울기 −1, 오른쪽 기울기 +1)
  - `(y − t)²`는 어디서나 매끄러워서 **미분할 수 있음**. 학습은 미분값(기울기)을 따라 내려가는 방식이라 미분할 수 있어야 함
  - 제곱의 기울기 `2(y − t)`는 정답에서 멀수록 크고 가까울수록 0에 가까워짐. 그래서 많이 틀리면 크게, 거의 맞으면 조금씩 고쳐짐. 절댓값의 기울기는 항상 ±1이라 이런 차이가 없음
- 시도 2 (½은 왜 붙나):
  - `d/dy [½ (y − t)²] = (y − t)`. 제곱을 미분하면 내려오는 2를 ½이 지워서 식을 깔끔하게 만들려는 것
  - ½은 손실 전체에 같은 상수를 곱할 뿐이라 **최솟값의 위치는 바뀌지 않음**. 따라서 ½은 계산을 편하게 하려는 관례이고, **수학적으로 꼭 필요하지는 않음**. 빠져도 기울기가 2배가 될 뿐이고, 학습률로 그 차이를 흡수할 수 있음
- 해결: 이번 과제는 분류 문제라 SSE 대신 softmax + 교차 엔트로피를 씀. 그래도 "손실 함수는 **미분할 수 있어야** 기울기로 학습할 수 있다"는 점은 둘 다 똑같음

- 다음 확인 항목: 주석에 적은 max-shift 이유("값이 같아지면 문제")는 다시 확인해 볼 것. 상수를 빼도 확률값 자체는 **그대로**이고, 단지 `exp`가 너무 커져서 생기는 overflow(inf/nan)만 막아 줌. 예: `a = [1000, 1001, 1002]` -> `exp(1000)`은 inf, `a − 1002 = [−2, −1, 0]`이면 정상 계산됨 (exp 한계는 약 `exp(709)`)

### 참고 기록

| 출처(교재·동료·AI)         | 무엇을 참고했는가                                                                 | 내 코드에서 검증한 방법                                                                                                  |
| -------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
| 밑바닥부터 시작하는 딥러닝 | 3.5 소프트맥스 함수(오버플로 대책), 4.2 손실 함수(오차제곱합, 교차 엔트로피 오차) | `tests/test_softmax_with_loss.py`, 모든 logits가 0일 때 loss = `ln(10)` 확인, 손으로 `½(y − t)²`의 미분 = `(y − t)` 계산 |

### 코드 없이 답할 질문 3개

1. `x (B, 784) @ W (784, 128) + b (128,)`에서 b는 어떻게 모든 행에 더해지나?
2. softmax를 계산하기 전에 행의 최댓값을 빼도 결과가 바뀌지 않는 이유는?
3. logits가 모두 같을 때 초기 loss가 `ln(10)`이 되는 이유는?

## Day 2 - 2026-11-28 · Backward와 chain rule

> Day 2 구현은 Day 1 커밋(`094b087 day1 구현완료`)에 함께 포함되어 있습니다.

### 오늘 직접 구현한 것

- `SoftmaxWithLoss.backward`: `y_prob`를 복사한 뒤 정답 위치에서 1을 빼고(`y_prob - one_hot`) batch_size로 나눔
- `ReLU.backward`: forward에서 저장한 `self.mask` 위치의 `dout`을 0으로 만들어 반환
- `Affine.backward`
  - `dW = x.T @ dout`
  - `db = sum(dout, axis=0)` (bias는 batch의 모든 샘플에 더해졌으므로 batch 방향으로 합산)
  - `dx = dout @ W.T`

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - `dlogits (B, 10)`
  - Affine: `dW = x.T (in, B) @ dout (B, out) -> (in, out)`, `db (out,)`, `dx = dout (B, out) @ W.T (out, in) -> (B, in)`
  - ReLU: `dout`과 `dx` 모두 `(B, H)`
- 손으로 확인한 계산: softmax+CE의 gradient = `(확률 - 정답 one-hot) / B`
- 반드시 성립해야 하는 조건:
  - `dW.shape == W.shape`, `db.shape == b.shape`, `dx.shape == x.shape`
  - softmax backward 결과 `dx`의 전체 합 ≈ 0 (각 행에서 확률 합 1 − one-hot 합 1 = 0)
  - forward에서 0 이하였던 위치는 gradient도 0 (기울기 0이라 mask 재사용 가능)

### 막힌 지점과 해결 과정

**SoftmaxWithLoss.backward: `(확률 − one-hot) / B` 구현**

- 증상: backward 테스트 5개 실패
- 내가 세운 가설: 공식에는 one-hot이 있는데, 들어오는 `y_true`는 정수 레이블(`[2, 0, 7, 4]`)이라 one-hot을 따로 만들어야 하나 헷갈림
- 시도 1: `dx = np.clip(self.y_prob - 1.0) / batch_size` -> `- 1.0`은 **모든 칸**에서 1을 빼 버림. 1을 빼야 하는 곳은 샘플마다 정답 칸 하나뿐임. clip은 forward에서만 씀
- 시도 2: `t_a -= self.y_prob` -> `t_a`를 만들기 전에 `-=`를 써서 `UnboundLocalError` 발생
- 시도 3: `t_a = self.y_prob` -> `=`는 복사가 아니라 같은 배열에 이름만 하나 더 붙이는 것이라, 수정하면 `self.y_prob`도 같이 바뀜. `self`는 "이 객체 자신"이라는 뜻일 뿐 복사와는 관계없음
- 시도 4: `answer = [np.arange(batch_size), self.y_true] - 1` -> 대괄호 앞에 배열 이름이 없어서 아무 칸도 가리키지 않음
- 해결: `t_a = self.y_prob.copy()` -> `t_a[np.arange(B), self.y_true] -= 1` -> `t_a / B`. one-hot을 만들지 않고도 정답 칸에서만 1을 빼면 같은 결과가 나옴. backward에는 인자가 없으므로 forward에서 저장해 둔 `self.y_true`를 씀

**Affine.backward: "gradient는 batch 방향으로 합쳐야 한다"의 의미**

- 증상: `db`를 왜 `sum(axis=0)`으로 구하는지 이해 안 됨
- 해결: `b (H,)` 하나가 broadcasting으로 batch의 **모든 샘플에** 더해졌기 때문에, 각 샘플에서 돌아온 기울기를 모두 합해야 `b`의 기울기가 됨. 결과 shape도 `b`와 같은 `(H,)`

- 다음 확인 항목: `ReLU.backward`가 넘어온 `dout`을 **제자리에서** 수정함. 지금 테스트는 통과하지만, `dout`을 다른 곳에서 다시 쓰면 값이 바뀌므로 `dx = dout.copy()` 후 수정하는 편이 안전한지 확인해 볼 것 (위 시도 3과 같은 원리)

### 참고 기록

| 출처(교재·동료·AI)                                                                            | 무엇을 참고했는가                                                                                                          | 내 코드에서 검증한 방법                                                                                              |
| --------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| 밑바닥부터 시작하는 딥러닝                                                                    | 4.3~4.4 수치 미분·편미분·기울기, 5장 오차역전파법 (ReLU 계층, Affine/Softmax 계층)                                         | `tests/test_gradient_check.py` (수치 미분과 비교) 통과                                                               |
| 블로그 [수치해석] 7. 수치미분 3 - 중앙차분법 (https://blog.naver.com/mykepzzang/220072089756) | 중앙차분 공식 `f'(x) ≈ (f(x + Δx) − f(x − Δx)) / 2Δx`, 전진차분과의 차이를 그래프로 이해, 예제 `f(x) = 2e^{1.5x}`, `f'(3)` | `gradient_check`의 `(loss(+eps) − loss(−eps)) / (2 * eps)`가 같은 공식임을 확인, `tests/test_gradient_check.py` 통과 |

### 코드 없이 답할 질문 3개

1. `dW = x.T @ dout`이 되는 이유를 shape만으로 설명할 수 있나?
2. `db`는 왜 batch 방향(`axis=0`)으로 합하나?
3. softmax+CE의 gradient가 `(확률 - one-hot) / B`라는 것은 무엇을 의미하나?

## Day 3 - 2026-11-30 · SGD와 end-to-end 학습

### 오늘 직접 구현한 것

- `SGD.update` (`src/optimizers.py`): 모든 key에 대해 `params[key] -= lr * grads[key]` (제자리 갱신)
- `train()` (`src/training.py`): 한 미니배치마다 네 단계를 연결
  1. Forward: `logits = model.forward(x_batch, train=True)`
  2. Loss: `loss = criterion.forward(logits, y_batch)`
  3. Backward: `gradient = criterion.backward()` -> `model.backward(gradient)` (이 호출로 `model.grads`가 채워짐)
  4. Update: `optimizer.update(model.params, model.grads)`

### 오늘 확인한 shape와 수식

- 입력/출력 shape: `x_batch (B, 784)` -> `logits (B, 10)` -> scalar loss -> `dlogits (B, 10)` -> 각 param과 같은 shape의 grads
- 손으로 확인한 계산: `W ← W − lr · dW` (gradient 반대 방향으로 이동해야 loss가 줄어듦)
- 반드시 성립해야 하는 조건:
  - `-=`로 제자리 갱신해야 함. `params[key] = params[key] - ...`처럼 새 배열을 만들면 Affine 레이어가 들고 있는 `W`, `b`와 연결이 끊겨서 학습이 반영되지 않음
  - 순서는 반드시 Forward -> Loss -> Backward -> Update (backward는 forward에서 저장한 값이 필요하고, update는 backward가 만든 grads가 필요함)

### 막힌 지점과 해결 과정

**① train() TODO 1~3에서 무엇을 넘겨야 하는지 헷갈림**

- 증상: `model.forward(..., train=True)`에서 `...`에 무엇을 넣는지, `criterion`이 무엇인지, forward 함수를 따로 불러와야 하는지 헷갈림
- 시도 1: `...`에는 `x_batch`가 들어감. `criterion`은 `SoftmaxWithLoss` 객체, `model`은 `TwoLayerNet` 객체임. `training.py`에 import가 없어도 되는 이유는 노트북에서 객체를 만들어 `train()`에 넘겨주기 때문
- 시도 2: TODO 3에서 기울기를 `loss - logits / batch_size`로 직접 계산하려 함 -> `loss`는 숫자 하나이고, 빼야 하는 것은 logits가 아니라 정답 one-hot. 게다가 이 계산은 이미 `criterion.backward()` 안에 들어 있으므로 호출해서 받기만 하면 됨
- 시도 3: `model.backward(logits)`로 작성 -> 넘겨야 하는 건 `gradient`. 둘 다 shape `(B, 10)`이라 **에러가 안 나서** 찾기 어려운 실수였음
- 해결: `gradient = criterion.backward()` -> `model.backward(gradient)` -> `optimizer.update(model.params, model.grads)`

- 다음 확인 항목: 전체 테스트 36개 통과 (`pytest tests/`). 다음은 `python tools/selfcheck.py --all`, MNIST baseline 1회 실행과 loss 변화 기록, `REPORT.md` 작성

### 참고 기록

| 출처(교재·동료·AI)         | 무엇을 참고했는가                                                               | 내 코드에서 검증한 방법                                                                                        |
| -------------------------- | ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| 밑바닥부터 시작하는 딥러닝 | 4.5 학습 알고리즘 구현하기 (4.5.2 미니배치 학습), 6.1.2 확률적 경사 하강법(SGD) | `tests/test_sgd.py`, `tests/test_training_smoke.py` (Synthetic Smoke에서 loss 감소와 parameter 변화 확인) 통과 |

### 코드 없이 답할 질문 3개

1. gradient의 반대 방향으로 파라미터를 움직이는 이유는?
2. SGD에서 파라미터를 제자리(in-place)로 갱신해야 하는 이유는?
3. Forward -> Loss -> Backward -> Update 순서를 바꾸면 어떤 문제가 생기나?
