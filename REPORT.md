# REPORT - NumPy 신경망으로 손글씨 숫자 인식

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 5 | YYJ, YSB, JHJ | N (상세 방식 확인 필요) |

## 1. 전체 학습 흐름

고정 baseline에서 은닉층 크기 H는 128이고, 보통 미니배치 크기 B는 128이다. 마지막 미니배치의 크기는 더 작을 수 있다.

```text
x_batch                       (B, 784)
-> Affine 1                   (B, 128)
-> ReLU                       (B, 128)
-> Affine 2 / logits          (B, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (B, 10)
-> Affine 2 backward          dW2 (128, 10), db2 (10,), dx (B, 128)
-> ReLU backward              (B, 128)
-> Affine 1 backward          dW1 (784, 128), db1 (128,), dx (B, 784)
-> optimizer update
```

**`Forward -> Loss -> Backward -> Update`가 이 순서여야 하는 이유는?**

Forward에서 현재 파라미터로 logits를 계산하고, Loss에서 정답과 비교해 손실을 구한다. Backward는 그 손실의 기울기를 계산하며, Update는 기울기를 이용해 파라미터를 갱신한다. 각 단계가 앞 단계의 결과를 사용하며, 갱신된 파라미터로 다음 미니배치에서 반복한다.

## 2. 핵심 구현

### 2.1 Affine

- **`x @ W + b`에서 각 배열의 shape:** 
첫 층에서 `x (B, 784) @ W (784, 128) + b (128,)`의 결과는 `(B, 128)`이다. 두 번째 층은 `(B, 128) @ (128, 10) + (10,)`으로 `(B, 10)`을 만든다. bias는 각 행에 broadcasting된다.
- **`dW = x.T @ dout`이 되는 이유:** 
각 입력 특성과 출력 기울기의 곱을 배치의 모든 샘플에 대해 더한다. `(input_dim, B) @ (B, output_dim)`이므로 결과는 W와 같은 shape다.
- **`db`를 batch 방향으로 합산하는 이유:** 
같은 bias가 배치의 모든 샘플에 더해졌으므로 각 샘플의 기여를 배치 방향으로 합친다: `db = dout.sum(axis=0)`.
- **forward 입력을 저장해야 하는 이유:** 
`dW` 계산에 순전파 입력이 필요하다. 입력 기울기는 `dx = dout @ W.T`로 구한다.

### 2.2 ReLU

- **forward에서 저장한 mask:** 
입력이 0 이하인 위치를 저장하고, 입력 배열을 복사해 해당 위치를 0으로 만든다.
- **backward에서 gradient가 0이 되는 위치와 이유:** 
mask가 참인 위치는 입력이 0 이하이므로 기울기를 0으로, 양수였던 위치는 받은 기울기를 그대로 전달한다. 입력이 정확히 0인 경우 이 구현은 기울기를 0으로 정한다.

### 2.3 SoftmaxWithLoss

- **logits와 확률의 차이:** 
logits는 모델이 클래스별로 출력한 점수이고, softmax 확률은 이미지별로 합이 1인 클래스별 값이다.
- **max-shift를 적용한 이유:** 
각 행의 최댓값을 빼고 지수 함수를 적용해 큰 값에서 overflow가 발생할 위험을 줄인다. 같은 상수를 한 행의 모든 logits에서 빼도 softmax 확률은 변하지 않는다.
- **모든 logits가 같을 때 loss가 `ln(10)`인 이유:** 
정답 클래스의 확률은 `1/10`이므로 손실은 `-ln(1/10) = ln(10)`이다.
- **gradient가 `(확률 - 정답 one-hot) / batch_size`가 되는 의미:** 
정답 클래스에는 1을 빼고, forward에서 배치 평균을 냈기 때문에 배치 크기로 나눈다.

### 2.4 SGD와 학습 루프

- **gradient 반대 방향으로 이동하는 이유:** 
기울기는 손실이 가장 빠르게 증가하는 방향이므로, 작은 학습률에서는 그 반대 방향으로 이동해 손실을 줄이고자 한다: `param -= learning_rate * gradient`.
- **파라미터를 제자리에서 갱신해야 하는 이유:** 
파라미터 딕셔너리와 Affine 계층은 배열 객체를 공유한다. 새 배열을 대입하면 계층이 이전 배열을 계속 볼 수 있으므로 기존 배열을 갱신한다.
- **한 미니배치에서 실행한 네 단계:** 
Forward → Loss → Backward → Update 순서로 실행한다.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | Day 1 forward 테스트 | 13개 통과 | 값, shape, 입력 보존 및 확률 조건 |
| 균일 logits의 loss | 10개 logits가 모두 같은 경우 | `ln(10)` 테스트 통과 | 균일 확률에서 출력층 손실 |
| gradient check | 두 테스트, 허용 상대 오차 `1e-6` | 2개 통과; 출력된 최대 상대 오차 각각 `0.00e+00` | 역전파 기울기와 수치 미분 비교 |
| 학습 Smoke | 노트북의 인공 데이터, Adam | loss `1.650 → 0.007`; 모든 파라미터 변화 | 학습 단계 연결과 parameter 변화 |
| 전체 테스트 | `python tools/selfcheck.py --all` | 36개 통과 | 전체 테스트와 forward shape trace |

gradient check의 `0.00e+00`은 제공 도구가 절대 차이 허용 범위 이내인 경우 상대 오차를 0으로 처리해 출력한 값이다. 인공 데이터 smoke는 MNIST 성능 목표가 아니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 |
| 관찰한 테스트 정확도 | 97.05% |
| 실행 시간 | 학습 출력 기준 약 12.0초 |

**학습 전후 예측이 어떻게 달라졌는가?** 
노트북에 저장된 baseline 결과에서 학습 loss가 감소했고 테스트 데이터의 정확도를 관찰했다. 개별 이미지의 학습 전후 예측 비교는 기록에서 확인되지 않아 추가 확인이 필요하다.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설·시도 | 확인한 최소 입력 또는 상황 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| Affine 계산에서 곱셈 연산 구분이 필요했다. | `x * W` 사용을 시도했다. | 입력과 가중치 shape | `*`는 원소별 곱이고 Affine은 행렬 곱이 필요하다. | `@` 사용 후 forward 테스트 4개 통과 |
| ReLU에서 복사한 출력만 바꾸려 했다. | `out = x`를 사용했다. | mask 위치를 0으로 변경하는 상황 | 두 변수가 같은 배열을 가리킨다. | `x.copy()` 사용 후 입력 보존을 포함한 forward 테스트 3개 통과 |
| SGD에서 두 대입 방식의 차이가 불분명했다. | `params[key] = params[key] - ...`와 `-=`가 같아 보였다. | params와 Affine이 배열을 공유하는 상황 | 새 배열을 대입하면 계층은 기존 배열을 계속 참조한다. | `-=`를 이용한 제자리 갱신; Day 3 테스트 10개 통과 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 먼저 시도한 것 | 검증한 방법 |
| --- | --- | --- | --- |
| 밑바닥부터 시작하는 딥러닝 1 | 학습 로그에 기록한 1~6장 | Day 1의 forward 구현과 작은 배열 계산 | forward 테스트 및 selfcheck |
| CODEX | shape, 행렬 곱, mask, softmax, 역전파, SGD와 학습 루프 | Day 1~3 구현 및 계산을 직접 시도 후, 리팩토링 | Day 2 selfcheck, Day 3 및 전체 테스트, gradient check |

## 7. 회고

- **이제 코드와 shape으로 설명할 수 있는 개념:** 
학습 로그에서 확인한 Affine과 softmax의 shape, ReLU mask, SGD의 제자리 갱신, Forward → Loss → Backward → Update 흐름.
- **아직 설명하기 어려운 개념:** 
역전파와 chain rule의 수식 유도, 출력층 기울기가 `(확률 - 정답 one-hot) / batch_size`가 되는 이유는 더 깊이 공부한다.
- **다시 구현한다면 먼저 확인할 것:** 
작은 배열로 값과 shape를 계산하고, 입력 배열 공유 여부와 기울기를 단위 테스트 및 gradient check로 확인한다.
