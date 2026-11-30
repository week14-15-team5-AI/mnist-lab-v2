# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 5 | YYJ, YSB, JHJ | 구현: 각자 「밑바닥부터 시작하는 딥러닝」을 공부하며 직접 구현 / 리뷰: 팀원 코드를 서로 비교해 가장 잘 정리된 코드를 머지 |

## 1. 전체 학습 흐름

MNIST baseline 실행 기준 (B = 128, H = 128)

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update
```

`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유를 설명하세요.

- **Forward → Loss**: loss는 forward가 만든 logits와 정답을 비교해서 계산합니다.
- **Loss → Backward**: backward는 forward에서 저장해 둔 값(Affine의 `x`, ReLU의 `mask`, Softmax의 `y_prob`·`y_true`)을 사용하므로 forward가 먼저 실행되어야 합니다.
- **Backward → Update**: update는 backward가 채워 넣은 `model.grads`로 파라미터를 바꾸므로, backward보다 먼저 실행하면 갱신할 기울기가 없습니다.

## 2. 핵심 구현

### 2.1 Affine

- `x @ W + b`에서 각 배열의 shape: `x (B, 784) @ W (784, H) -> (B, H)`, `b (H,)`는 broadcasting으로 모든 행(샘플)에 똑같이 더해짐
- `dW = x.T @ dout`이 되는 이유: `dW`는 `W`와 shape가 같아야 함. `x.T (in, B) @ dout (B, out) -> (in, out)`이 `W`의 shape와 맞고, 각 가중치 `W[i, j]`의 기울기는 batch 안 모든 샘플의 `x[:, i] × dout[:, j]`를 더한 값이 됨
- `db`를 batch 방향으로 합산하는 이유: `b` 하나가 broadcasting으로 batch의 모든 샘플에 더해졌으므로, 각 샘플에서 돌아온 기울기를 모두 합해야 `b`의 기울기가 됨. `sum(dout, axis=0)`의 결과 shape도 `b`와 같은 `(H,)`
- forward 입력을 저장해야 하는 이유: `dW = x.T @ dout`을 계산하려면 forward 때 들어온 `x`가 필요함. backward에는 `dout`만 들어오므로 forward에서 `self.x`에 저장해 둠

### 2.2 ReLU

- forward에서 저장한 mask: `self.mask = (x <= 0)`, 입력이 0 이하였던 위치를 True로 표시한 bool 배열. 출력은 `x.copy()`에서 mask 위치를 0으로 바꿔 입력 배열을 수정하지 않음
- backward에서 gradient가 0이 되는 위치와 이유: forward에서 0 이하였던 위치. 그 구간에서 ReLU 출력은 항상 0이라 기울기가 0이므로, forward의 mask를 그대로 재사용해 `dout`을 0으로 만듦

### 2.3 SoftmaxWithLoss

- logits와 확률의 차이: logits는 마지막 Affine의 출력으로 범위 제한이 없는 점수이고, softmax를 거치면 0~1 사이 값이 되며 각 행의 합이 1인 확률이 됨
- max-shift를 적용한 이유: `exp`는 값이 크면 overflow(inf/nan)가 남 (약 `exp(709)`가 한계). 각 행의 최댓값 `c`를 빼도 분자와 분모에 똑같이 `exp(-c)`가 곱해져 약분되므로 확률은 그대로이고, overflow만 막을 수 있음. 예: `[1000, 1001, 1002]` → `[-2, -1, 0]`
- 모든 logits가 같을 때 loss가 `ln(10)`인 이유: 10개 클래스의 확률이 모두 1/10이 되므로, 정답 확률도 0.1이고 loss = `-ln(0.1) = ln(10) ≈ 2.3026`
- gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미: 정답 클래스는 확률을 1에 가깝게 올리고, 나머지 클래스는 확률을 낮추는 방향으로 기울기가 생김. 예측이 정답과 가까울수록 기울기가 0에 가까워짐. loss가 batch 평균이므로 batch_size로 나눔. 구현에서는 one-hot을 만들지 않고 `y_prob.copy()`의 `[np.arange(B), y_true]` 위치에서 1을 빼서 같은 결과를 얻음

### 2.4 SGD와 학습 루프

- gradient 반대 방향으로 이동하는 이유: gradient는 loss가 가장 빠르게 **증가**하는 방향이므로, 그 반대로 움직여야 loss가 줄어듦. `W ← W − lr · dW`
- 파라미터를 제자리에서 갱신해야 하는 이유: `params[key] -= lr * grads[key]`처럼 제자리에서 바꿔야 Affine 레이어가 들고 있는 `W`, `b`도 같이 바뀜. `params[key] = params[key] - ...`처럼 새 배열을 만들면 레이어와 연결이 끊겨 학습이 반영되지 않음
- 한 미니배치에서 실행한 네 단계:
  1. Forward: `logits = model.forward(x_batch, train=True)`
  2. Loss: `loss = criterion.forward(logits, y_batch)`
  3. Backward: `gradient = criterion.backward()` → `model.backward(gradient)` (이 호출로 `model.grads`가 채워짐)
  4. Update: `optimizer.update(model.params, model.grads)`

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | Day1 13 passed / Day2 26 passed / Day3 10 passed | 값과 shape |
| 초기 loss | `ln(10)`과 비교 | 2.4359 (ln(10) = 2.3026), 첫 sample 확률 합 1.0 | 출력층 forward |
| gradient check | 최대 상대 오차 | 0.0 (허용 1e-6), 통과 — 검사한 모든 위치에서 차이 ≤ atol 1e-8 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 | 1.650 -> 0.007, all parameters changed: True | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36 passed | 전체 불변조건 |

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 (= 784×128 + 128 + 128×10 + 10) |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 정확도 | 97.05% |
| 실행 시간 | 약 8.9초 (10 epoch) |

![MNIST baseline 학습 loss 곡선](images/loss_curve.png)

처음 1~2 epoch에서 loss가 크게 떨어지고(0.4561 → 0.2478), 그 뒤로는 완만하게 줄어들어 10 epoch에서 0.0903이 되었습니다.

```text
target        : [7 2 1 0 4 1 4 9 5 9]
before train  : [3 2 2 3 2 2 2 2 1 0]
after train   : [7 2 1 0 4 1 4 9 6 9]
```

테스트 데이터 앞 10개 기준으로, 학습 전에는 대부분을 2로 예측해 1개만 맞혔지만 학습 후에는 9개를 맞혔습니다. 남은 1개는 정답 5를 6으로 예측했습니다. 이 오답은 모델 구현의 문제라기보다 사람도 판독하기 어려운 모호한 샘플이라고 판단했습니다. 이런 샘플을 학습셋에서 빼고 깔끔한 글씨만 남기면 학습 점수는 부풀려질 수 있지만, 손대지 않은 테스트셋으로 잰 점수는 실력을 그대로 보여주므로 데이터는 수정하지 않았습니다.

![오답 샘플(#8, 정답 5 / 예측 6)과 전형적인 5·6 비교](images/wrong_5_as_6.png)

## 5. 오류와 해결 과정

팀원 세 명이 각자 구현하면서 만난 오류를 모았습니다.

| 팀원 | 증상 | 처음 세운 가설·시도 | 확인한 최소 입력 또는 상황 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- | --- |
| YSB | softmax 확률의 각 행 합이 1이 되지 않음 | `np.sum(exp)`이 배열 **전체**를 더해서 행마다 나눠지지 않음 | `(B, 10)` logits, `axis=1`만 준 합의 shape가 `(B,)` | `axis=1`만 주면 `(B,)`가 되어 `(B, 10)`과 broadcasting 방향이 맞지 않음 | `max`·`sum` 모두 `axis=1, keepdims=True` → `(B, 1)`, `TestSoftmaxWithLossForward` 통과 |
| YSB | `SoftmaxWithLoss.backward` 테스트 5개 실패 | 정수 레이블을 one-hot으로 따로 만들어야 함 | 레이블 `[2, 0, 7, 4]` | `- 1.0`이 정답 칸이 아닌 모든 칸에서 1을 뺌. `t_a = self.y_prob`는 복사가 아니라 같은 배열을 가리켜 `self.y_prob`까지 바뀜 | `t_a = self.y_prob.copy()` → `t_a[np.arange(B), y_true] -= 1` → `/ B`, backward 테스트와 gradient check 통과 |
| YYJ | Affine 계산에서 곱셈 연산 구분이 필요함 | `x * W` 사용 | 입력과 가중치 shape | `*`는 원소별 곱이고 Affine은 행렬 곱이 필요함 | `@` 사용 후 forward 테스트 4개 통과 |
| YYJ | SGD에서 두 대입 방식의 차이가 불분명함 | `params[key] = params[key] - ...`와 `-=`가 같아 보임 | params와 Affine이 배열을 공유하는 상황 | 새 배열을 대입하면 계층은 기존 배열을 계속 참조함 | `-=`로 제자리 갱신, Day 3 테스트 10개 통과 |
| JHJ | `dot() missing argument 'b'` | `np.dot(x @ W + b)`로 행렬곱을 감쌈 | Affine forward 호출 | `@`가 이미 행렬곱을 수행하므로 `np.dot`에 인자가 하나만 들어감. 메시지의 `b`는 편향이 아니라 함수 인자 이름. `db`도 `np.dot`이 아니라 합계가 필요 | `x @ W + b`, `db = dout.sum(axis=0)`으로 수정 후 Affine 테스트 통과 |
| JHJ | `dx` 값이 틀림 (shape는 맞음) | `dx = dout @ dW.T` | Affine backward | 입력 gradient에 `dW`를 사용함 | `dx = dout @ W.T`로 수정. shape가 맞아도 값이 틀릴 수 있음을 확인 |
| JHJ | `arange: ... tuple` 에러 | `np.arange(y_prob.shape)` | SoftmaxWithLoss backward | shape 튜플 전체를 길이로 넘김 | 샘플 수인 `y_prob.shape[0]` 사용 |
| JHJ | 학습 루프 연결 오류 | — | `train()` 한 미니배치 | `x_train`과 `x_batch`, `model.backward`와 `criterion.backward`를 혼동하고 `optimizer.update`를 호출하지 않고 대입함 | 함수 호출 `f(...)`와 변수 대입 `f = ...`을 구분해 수정, Smoke 테스트 통과 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| 교재: 밑바닥부터 시작하는 딥러닝 1 | 3.5 소프트맥스, 4장 손실 함수·수치 미분, 5장 오차역전파법(ReLU, Affine/Softmax 계층), 6.1.2 SGD | 교재를 공부하며 forward·backward·SGD·`train()`을 직접 구현 | 각 Day 테스트와 gradient check 통과, 전체 36 passed |
| 블로그: [수치해석] 7. 수치미분 3 - 중앙차분법 | 중앙차분 공식, 전진차분과의 차이 | 교재로 수치 미분 학습 | `gradient_check`의 `(loss(+eps) − loss(−eps)) / (2 * eps)`가 같은 공식임을 확인 |
| AI (Claude) | 구현에 필요한 내용이 교재 어디에 있는지 위치 찾기, `network.py`에서 레이어들이 어떻게 연결되는지 이해, 부족한 수학 지식(미분 등) 참고 | 교재와 과제 코드를 먼저 읽고 직접 구현 시도 | 이해한 내용을 직접 구현한 뒤 테스트 통과로 확인 |
| AI (Codex) | shape, 행렬 곱, mask, softmax, 역전파, SGD와 학습 루프 | Day 1~3 구현과 계산을 직접 시도한 뒤 리팩토링 | Day 2 selfcheck, Day 3 및 전체 테스트, gradient check |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념
  - Affine의 `dW = x.T @ dout`, `dx = dout @ W.T`, `db = sum(axis=0)`을 shape만으로 유도하는 방법
  - loss에서 시작해 Affine2 → ReLU → Affine1 순서로 gradient가 전달되는 과정과 ReLU mask의 역할
  - softmax의 max-shift가 확률은 그대로 두고 overflow만 막는 이유, softmax+CE의 기울기 `(확률 − one-hot) / B`
  - SGD에서 제자리 갱신이 필요한 이유와 Forward → Loss → Backward → Update 순서
- 아직 설명하기 어려운 개념
  - `ReLU.backward`가 넘어온 `dout`을 제자리에서 수정하는데, `dout`을 다른 곳에서 다시 쓰면 값이 바뀔 수 있어 `copy()`가 필요한지
  - loss가 줄어도 일반화 성능까지 보장되지 않는 이유
- 다시 구현한다면 먼저 확인할 것
  - 작은 배열로 값과 shape를 먼저 계산하고, 단위 테스트와 gradient check로 기울기를 확인
  - 행 단위 계산에서 `axis`와 `keepdims`로 shape가 `(B, 1)`인지, `.shape`와 `.shape[0]`의 차이
  - shape가 같아 에러가 나지 않는 인자(`logits` vs `gradient`, `W` vs `dW`)를 제대로 넘겼는지
