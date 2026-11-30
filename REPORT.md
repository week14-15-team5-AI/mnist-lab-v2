## REPORT - # NumPy 신경망으로 손글씨 숫자 인식

| 반 | 팀 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| 302 | 5팀 | 윤영준 · 양수빈 · 장현주 | 개별구현 / 코드 리뷰 방식 입력|

> **한 줄 요약** 784개의 픽셀값을 입력받아 은닉층 128개를 거친 뒤, 숫자 0~9 중 하나를 예측하는 신경망을 NumPy로 구현했습니다. MNIST 실험에서 10 epoch 후 **97.05% 정확도**를 기록했습니다.

## 1. 학습은 네 단계로 반복됩니다

```mermaid
flowchart LR
    A[① Forward<br/>예측값 계산] --> B[② Loss<br/>예측과 정답 비교]
    B --> C[③ Backward<br/>기울기 계산]
    C --> D[④ Update<br/>가중치 갱신]
    D --> A
```

배치 크기 `B=128`, 은닉층 크기 `H=128`입니다. 한 미니배치에서 계산을 마치면 갱신된 가중치로 다음 미니배치를 처리합니다.

| 순서 | 층 | Forward 계산 | Backward에 필요한 값 | 전달되는 gradient |
| :-: | --- | --- | --- | --- |
| 1 | 입력 | `x_batch`: `(128, 784)` | — | `dx`: `(128, 784)`에서 종료 |
| 2 | Affine1 | `x @ W1 + b1` → `(128, 128)` | 입력 `x` | `dW1`: `(784, 128)`, `db1`: `(128,)` |
| 3 | ReLU | 0 이하를 0으로 → `(128, 128)` | 통과 위치 `mask` | mask가 참인 위치만 통과 |
| 4 | Affine2 | logits → `(128, 10)` | 입력 `x` | `dW2`: `(128, 10)`, `db2`: `(10,)`, `dx`: `(128, 128)` |
| 5 | SoftmaxWithLoss | 확률을 구하고 평균 loss 계산 | `y_prob`, `y_true` | `dlogits`: `(128, 10)`에서 시작 |
| 6 | Optimizer | — | `model.params`, `model.grads` | 학습률에 따라 가중치와 편향 갱신 |

**왜 이 순서일까요?** Forward에서 각 층은 backward 계산에 쓸 값을 저장합니다. Backward는 loss에서 시작해 층을 거꾸로 지나며 `model.grads`를 채웁니다. Optimizer는 이 gradient를 이용하므로 backward 뒤에 실행합니다.

## 2. Gradient는 loss에서 시작해 거꾸로 전달됩니다

### SoftmaxWithLoss

`dlogits = (y_prob - y_true) / B`

정답 one-hot 벡터의 정답 칸은 1, 나머지 칸은 0입니다. 따라서 정답 칸에서는 확률에서 1을 빼고, 오답 칸에서는 확률을 그대로 둡니다. Forward에서 배치 평균 loss를 계산했으므로 gradient도 `B`로 나눕니다. 각 샘플에서 `dlogits`의 합은 0이어야 합니다.

### Affine: `y = x @ W + b`

| gradient | 계산식 | 의미 |
| --- | --- | --- |
| `dW` | `x.T @ dout` | 입력과 출력 쪽 gradient를 곱해 가중치별 영향을 계산합니다. |
| `db` | `dout.sum(axis=0)` | 배치의 모든 샘플에 더해진 편향의 영향을 합칩니다. |
| `dx` | `dout @ W.T` | 앞 층으로 gradient를 전달합니다. `dx`에는 `dW`가 아니라 현재 층의 `W`를 씁니다. |

### ReLU

Forward에서 값이 0보다 컸던 위치의 gradient만 통과시킵니다. 0 이하였던 위치는 출력이 고정적으로 0이므로 gradient도 0입니다.

## 3. Optimizer가 파라미터를 갱신합니다

`W -= lr * dW`

Gradient는 loss가 커지는 방향을 가리키므로, 학습률 `lr`만큼 반대 방향으로 이동합니다. 파라미터 배열은 레이어와 `model.params`가 함께 참조하므로 **같은 배열의 값을 직접 바꿔야** 갱신 내용이 레이어에 반영됩니다.

- `params[k] = params[k] - lr * grads[k]`는 새 배열을 만들어 레이어가 이전 배열을 계속 참조할 수 있습니다.
- `params[k] -= lr * grads[k]`는 기존 배열을 제자리에서 바꿉니다.

## 4. 검증 결과

아래 표는 구현의 각 부분을 어떤 근거로 확인했는지 보여줍니다. 실행 로그가 제공되지 않은 항목은 숫자를 지어내지 않고 입력 칸으로 남겼습니다.

| 검증 항목 | 결과 | 확인한 내용 |
| --- | --- | --- |
| 층별 단위 테스트 | 36/36 | 각 층의 출력값, 출력 shape, gradient shape |
| 초기 loss | 2.3026 (기준 약 `2.30`) | 초기 출력이 거의 균등 확률일 때 loss가 `ln(10) ≈ 2.30`에 가까운지 |
| Gradient check | 통과 최대 상대 오차 0.0 | Backward의 gradient와 수치미분 결과가 일치하는지 |
| Smoke 테스트 | 최종 결과:True 1.650 -> 0.007 | Forward → Loss → Backward → Update 전체 연결 |
| 전체 `pytest` | 테스트 실패 0건 | 전체 테스트에서 남은 실패가 있는지 |

**디버깅 과정에서 확인한 점:** 초기에는 Smoke 테스트에서 6개 실패했고, 수정 후 3/3까지 통과했으나 그 시점에는 SGD 테스트만 실패했습니다. Adam 테스트는 통과하고 SGD 테스트만 실패해 Optimizer의 `update`를 우선 점검했습니다. 

## 5. MNIST 실행 결과

| 은닉층 크기 | Optimizer / 학습률 | Epoch / batch | Loss (첫 epoch → 마지막 epoch) | 정확도 |
| ---: | --- | --- | ---: | ---: |
| 128 | SGD / 0.1 | 10 / 128 | 1.650 → 0.007 | **97.05%** |

## 6. 구현 중 만난 오류와 배운 점

| 증상 | 원인 | 배운 점 |
| --- | --- | --- |
| `dot() missing argument 'b'` | `np.dot(x @ W + b)`에서 `@`가 이미 행렬곱을 수행했습니다. `db` 계산에도 `np.dot` 대신 합계가 필요했습니다. | 에러 메시지의 `b`는 편향 이름이 아니라 함수 인자 이름이었습니다. |
| `dx = dout @ dW.T` | 입력 gradient 계산에 `dW`를 사용했습니다. | `dx`는 `dout @ W.T`로 계산합니다. shape가 맞더라도 값이 틀릴 수 있습니다. |
| `arange: ... tuple` | `y_prob.shape` 전체를 길이로 사용했습니다. | 샘플 수가 필요하면 `y_prob.shape[0]`을 사용합니다. |
| `'dict' has no attribute 'key'` | 딕셔너리 메서드 이름을 `key`로 잘못 썼습니다. | SGD와 Adam 테스트 결과를 비교해 실패 범위를 좁혔습니다. |
| 학습 루프 연결 오류 | `x_train`과 `x_batch`, `model.backward`와 `criterion.backward`를 혼동하거나 `optimizer.update`를 호출하지 않고 대입했습니다. | 함수 호출 `f(...)`와 변수 대입 `f = ...`을 구분합니다. |

## 7. 회고

- **설명할 수 있게 된 것:** loss에서 시작해 Affine2 → ReLU → Affine1 순서로 gradient가 전달되는 과정, shape로 `dW`·`db`·`dx` 식을 확인하는 방법, 배열을 제자리에서 갱신해야 하는 이유
- **아직 어려운 것:** [발표자가 직접 작성]
- **다시 구현한다면 먼저 확인할 것:** 트레이스백에 나온 파일과 줄, `.shape`와 `.shape[0]`의 차이, `_train`과 `_batch`의 역할, 함수 호출과 대입의 차이
