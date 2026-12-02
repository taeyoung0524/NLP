# 10주차 강의 13쪽 보충: LoRA 행렬 연산 예제

참고 논문: Edward J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," *ICLR*, 2022. arXiv:2106.09685 (2021년 공개).

이 문서는 다음 순서로 진행합니다.

1. 13쪽 그림의 기호와 식을 정리합니다.
2. Gemma-2B에서 동결되는 부분과 LoRA가 붙는 레이어를 구분합니다.
3. 작은 행렬로 순전파, 역전파, 갱신, 병합을 직접 계산합니다.

---

## 1. 13쪽 그림의 기호

### 1.1 학습 중 (During training)

입력 $x$는 두 경로를 지나고, 두 경로의 출력을 더합니다.

$$
h = Wx + BAx
$$

| 기호 | 크기 | 역할 | 학습 여부 | 초기값 |
|---|---|---|---|---|
| $W$ | $d_{\text{out}} \times d_{\text{in}}$ | 사전학습된 가중치 | **동결** | 사전학습 값 |
| $A$ | $r \times d_{\text{in}}$ | 입력을 $r$차원으로 줄임 | 학습 | $\mathcal{N}(0, \sigma^2)$ 무작위 |
| $B$ | $d_{\text{out}} \times r$ | $r$차원을 출력 차원으로 늘림 | 학습 | $0$ |
| $r$ | 스칼라 | 랭크, $r \ll \min(d_{\text{in}}, d_{\text{out}})$ | 하이퍼파라미터 | 예: 8 |

그림은 정사각 행렬 $W \in \mathbb{R}^{d \times d}$로 그렸지만, 실제 레이어는 $d_{\text{in}} \ne d_{\text{out}}$인 경우가 많습니다. 그림의 사다리꼴 모양은 $A$가 $d$차원을 $r$차원으로 줄이고, $B$가 다시 $d$차원으로 늘린다는 뜻입니다.

### 1.2 왜 $B=0$, $A$는 무작위로 초기화하나

- $B = 0$이면 학습 시작 시점에 $BAx = 0$이므로 $h = Wx$입니다. 즉 LoRA를 붙인 직후의 모델은 사전학습 모델과 출력이 똑같습니다.
- $A$까지 0이면 두 행렬의 그래디언트가 모두 0이 되어 학습이 시작되지 않습니다. 3.3절의 계산에서 이 점을 확인합니다.

### 1.3 학습 후 (After training)

$$
h = Wx + BAx = (W + BA)\,x = W_{\text{merged}}\,x
$$

$BA$는 $W$와 크기가 같은 $d_{\text{out}} \times d_{\text{in}}$ 행렬입니다. 그래서 $W_{\text{merged}} = W + BA$를 한 번 계산해 두면, 추론 때는 행렬 곱셈 한 번으로 같은 결과를 얻습니다. `merge_and_unload()`가 이 계산을 합니다.

### 1.4 스케일링 계수 (PEFT 구현)

13쪽 그림에는 없지만, 논문과 PEFT 라이브러리는 어댑터 출력에 $\alpha / r$을 곱합니다.

$$
h = Wx + \frac{\alpha}{r} BAx, \qquad W_{\text{merged}} = W + \frac{\alpha}{r} BA
$$

14쪽 설정($r=8$, `lora_alpha=16`)에서는 $\alpha/r = 2$입니다. 아래 3절의 예제는 계산을 단순하게 하려고 $\alpha = r$, 즉 $\alpha/r = 1$로 둡니다.

---

## 2. Gemma-2B에서 동결되는 부분과 LoRA가 붙는 부분

### 2.1 모듈별 구분 (14–15쪽 설정)

| 모듈 | 개수 | 동결 | LoRA 적용 |
|---|---|---|---|
| `embed_tokens` (256,000 × 2048) | 1 | 동결 | 없음 |
| `q_proj`, `k_proj`, `v_proj`, `o_proj` | 레이어당 4 | $W$ 동결 | $A$, $B$ 추가 |
| `gate_proj`, `up_proj`, `down_proj` | 레이어당 3 | $W$ 동결 | $A$, $B$ 추가 |
| `input_layernorm`, `post_attention_layernorm` (RMSNorm) | 레이어당 2 | 동결 | 없음 |
| 마지막 `norm` (RMSNorm) | 1 | 동결 | 없음 |
| `lm_head` | 1 | 동결 (`embed_tokens`와 가중치 공유) | 없음 |

즉 **모든 사전학습 파라미터가 동결**됩니다. 학습되는 것은 `target_modules`에 지정한 7종류의 선형 레이어에 새로 추가된 $A$, $B$뿐입니다.

### 2.2 레이어별 $A$, $B$의 크기와 파라미터 수 ($r=8$)

PyTorch의 `nn.Linear(in, out)`은 가중치를 $(\text{out}, \text{in})$ 모양으로 저장합니다. 따라서 15쪽 출력의 `lora_A: Linear(in=2048, out=8)`은 $A \in \mathbb{R}^{8 \times 2048}$이고, `lora_B: Linear(in=8, out=2048)`은 $B \in \mathbb{R}^{2048 \times 8}$입니다. 이는 13쪽의 표기와 일치합니다. (16쪽은 $A$를 2048×8로 적었는데, 전치해서 쓴 것이며 원소 수는 같습니다.)

LoRA 파라미터 수는 $r \cdot d_{\text{in}} + d_{\text{out}} \cdot r = r(d_{\text{in}} + d_{\text{out}})$입니다.

| 모듈 | $d_{\text{in}}$ | $d_{\text{out}}$ | 동결된 $W$ 원소 수 | $A$ ($r \times d_{\text{in}}$) | $B$ ($d_{\text{out}} \times r$) | LoRA 합계 | 비율 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `q_proj` | 2048 | 2048 | 4,194,304 | 16,384 | 16,384 | 32,768 | 0.78% |
| `k_proj` | 2048 | 256 | 524,288 | 16,384 | 2,048 | 18,432 | 3.52% |
| `v_proj` | 2048 | 256 | 524,288 | 16,384 | 2,048 | 18,432 | 3.52% |
| `o_proj` | 2048 | 2048 | 4,194,304 | 16,384 | 16,384 | 32,768 | 0.78% |
| `gate_proj` | 2048 | 16384 | 33,554,432 | 16,384 | 131,072 | 147,456 | 0.44% |
| `up_proj` | 2048 | 16384 | 33,554,432 | 16,384 | 131,072 | 147,456 | 0.44% |
| `down_proj` | 16384 | 2048 | 33,554,432 | 131,072 | 16,384 | 147,456 | 0.44% |
| **레이어 1개** | | | 110,100,480 | | | **544,768** | 0.49% |
| **× 18 레이어** | | | 1,981,808,640 | | | **9,805,824** | |

$k\_proj$와 $v\_proj$의 비율이 높은 것은 $W$가 작기 때문입니다($d_{\text{out}} = 256$, 멀티쿼리 어텐션). LoRA 파라미터 수는 $d_{\text{in}} + d_{\text{out}}$에 비례하고, $W$의 원소 수는 $d_{\text{in}} \times d_{\text{out}}$에 비례하므로, 행렬이 클수록 LoRA의 비율은 작아집니다.

### 2.3 전체 파라미터 수 검산

동결된 파라미터를 모두 더하면 다음과 같습니다.

| 구성 | 원소 수 |
|---|---:|
| 18개 레이어의 선형 레이어 $W$ | 1,981,808,640 |
| `embed_tokens` (256,000 × 2048) | 524,288,000 |
| RMSNorm (18 × 2 × 2048 + 2048) | 75,776 |
| **동결 합계** | **2,506,172,416** |
| LoRA ($A$, $B$) | 9,805,824 |
| **전체** | **2,515,978,240** |

이는 15쪽 출력 `trainable params: 9,805,824 || all params: 2,515,978,240 || trainable%: 0.3897`과 일치합니다.

---

## 3. 직접 계산하는 예제

$d_{\text{in}} = d_{\text{out}} = 4$, $r = 1$, $\alpha/r = 1$인 작은 레이어 하나로 계산합니다. 실제 모델과의 차이는 크기뿐이며, 연산 과정은 같습니다.

### 3.1 설정

동결된 사전학습 가중치와 입력은 다음과 같습니다.

$$
W = \begin{bmatrix} 1 & 0 & 2 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix}, \qquad
x = \begin{bmatrix} 1 \\ 2 \\ 0 \\ 1 \end{bmatrix}
$$

LoRA 행렬의 초기값은 다음과 같습니다. $A$는 정규분포에서 뽑았다고 가정한 값입니다.

$$
A = \begin{bmatrix} 0.5 & -0.5 & 1 & 0 \end{bmatrix} \;(1 \times 4), \qquad
B = \begin{bmatrix} 0 \\ 0 \\ 0 \\ 0 \end{bmatrix} \;(4 \times 1)
$$

파라미터 수를 비교하면, $W$는 16개이고 LoRA는 $A$ 4개 + $B$ 4개 = 8개입니다. 이 예제는 행렬이 작아서 비율이 50%이지만, 2.2절의 `q_proj`에서는 0.78%입니다.

학습 목표는 출력이 $y$가 되도록 하는 것이고, 손실은 제곱 오차입니다.

$$
y = \begin{bmatrix} 2 \\ 3 \\ 2 \\ 1 \end{bmatrix}, \qquad
L = \frac{1}{2}\lVert h - y \rVert^2
$$

### 3.2 스텝 1: 순전파

**동결 경로:**

$$
Wx = \begin{bmatrix} 1\cdot1 + 0\cdot2 + 2\cdot0 + 0\cdot1 \\ 0\cdot1 + 1\cdot2 + 0\cdot0 + 1\cdot1 \\ 1\cdot1 + 1\cdot2 + 0\cdot0 + 0\cdot1 \\ 0\cdot1 + 0\cdot2 + 1\cdot0 + 1\cdot1 \end{bmatrix}
= \begin{bmatrix} 1 \\ 3 \\ 3 \\ 1 \end{bmatrix}
$$

**LoRA 경로:** 먼저 $A$가 4차원 입력을 1차원($r=1$)으로 줄입니다.

$$
z = Ax = 0.5\cdot1 + (-0.5)\cdot2 + 1\cdot0 + 0\cdot1 = -0.5
$$

다음으로 $B$가 1차원을 다시 4차원으로 늘립니다.

$$
Bz = \begin{bmatrix} 0 \\ 0 \\ 0 \\ 0 \end{bmatrix} \cdot (-0.5) = \begin{bmatrix} 0 \\ 0 \\ 0 \\ 0 \end{bmatrix}
$$

**출력과 손실:**

$$
h = Wx + BAx = \begin{bmatrix} 1 \\ 3 \\ 3 \\ 1 \end{bmatrix}, \qquad
\delta = h - y = \begin{bmatrix} -1 \\ 0 \\ 1 \\ 0 \end{bmatrix}, \qquad
L = \frac{1}{2}(1 + 0 + 1 + 0) = 1
$$

$B = 0$이므로 출력은 사전학습 모델의 출력 $Wx$와 같습니다(1.2절).

### 3.3 스텝 1: 역전파

$h = Wx + B(Ax)$이고 $\partial L/\partial h = \delta$이므로, 연쇄 법칙에서 다음 식을 얻습니다.

$$
\frac{\partial L}{\partial B} = \delta\, z^\top = \delta\,(Ax)^\top, \qquad
\frac{\partial L}{\partial A} = (B^\top \delta)\, x^\top
$$

$W$는 동결되어 있으므로 $\partial L / \partial W$는 계산하지 않고 저장하지도 않습니다.

**$B$의 그래디언트:**

$$
\frac{\partial L}{\partial B} = \begin{bmatrix} -1 \\ 0 \\ 1 \\ 0 \end{bmatrix} \cdot (-0.5) = \begin{bmatrix} 0.5 \\ 0 \\ -0.5 \\ 0 \end{bmatrix}
$$

**$A$의 그래디언트:**

$$
B^\top \delta = 0 \quad\Rightarrow\quad \frac{\partial L}{\partial A} = \begin{bmatrix} 0 & 0 & 0 & 0 \end{bmatrix}
$$

첫 스텝에서는 $B = 0$이므로 $A$의 그래디언트가 0이고, $B$만 학습됩니다. 만약 $A$도 0으로 초기화했다면 $z = Ax = 0$이 되어 $B$의 그래디언트도 0이 됩니다. 그러면 두 행렬 모두 영원히 갱신되지 않습니다. 그래서 둘 중 하나($A$)는 반드시 무작위로 초기화해야 합니다.

### 3.4 스텝 1: 갱신

계산을 단순하게 하려고 학습률을 $\eta = 1$로 두고 경사하강법을 적용합니다. (실제 학습은 AdamW와 작은 학습률을 씁니다.)

$$
B \leftarrow B - \eta \frac{\partial L}{\partial B} = \begin{bmatrix} 0 \\ 0 \\ 0 \\ 0 \end{bmatrix} - \begin{bmatrix} 0.5 \\ 0 \\ -0.5 \\ 0 \end{bmatrix} = \begin{bmatrix} -0.5 \\ 0 \\ 0.5 \\ 0 \end{bmatrix}, \qquad
A \leftarrow A - 0 = \begin{bmatrix} 0.5 & -0.5 & 1 & 0 \end{bmatrix}
$$

$W$는 바뀌지 않습니다.

### 3.5 스텝 2: 순전파와 역전파

$Wx = [1, 3, 3, 1]^\top$과 $z = Ax = -0.5$는 그대로입니다.

$$
Bz = \begin{bmatrix} -0.5 \\ 0 \\ 0.5 \\ 0 \end{bmatrix} \cdot (-0.5) = \begin{bmatrix} 0.25 \\ 0 \\ -0.25 \\ 0 \end{bmatrix}, \qquad
h = \begin{bmatrix} 1.25 \\ 3 \\ 2.75 \\ 1 \end{bmatrix}
$$

$$
\delta = h - y = \begin{bmatrix} -0.75 \\ 0 \\ 0.75 \\ 0 \end{bmatrix}, \qquad
L = \frac{1}{2}(0.5625 + 0.5625) = 0.5625
$$

$W$를 전혀 바꾸지 않았는데도 손실이 1에서 0.5625로 줄었습니다. 출력의 1번째와 3번째 성분이 목표 쪽으로 움직였습니다.

이번 스텝의 그래디언트는 다음과 같습니다.

$$
\frac{\partial L}{\partial B} = \delta \cdot (-0.5) = \begin{bmatrix} 0.375 \\ 0 \\ -0.375 \\ 0 \end{bmatrix}
$$

$$
B^\top \delta = (-0.5)(-0.75) + 0 + (0.5)(0.75) + 0 = 0.75, \qquad
\frac{\partial L}{\partial A} = 0.75 \cdot \begin{bmatrix} 1 & 2 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 0.75 & 1.5 & 0 & 0.75 \end{bmatrix}
$$

$B$가 0이 아니게 되었으므로, 이제 $A$도 그래디언트를 받습니다. 이후로는 $A$와 $B$가 함께 학습됩니다.

### 3.6 학습 후 병합

스텝 1 갱신 직후의 $A$, $B$로 병합해 보겠습니다. 먼저 $\Delta W = BA$를 계산합니다. $B$는 $4 \times 1$, $A$는 $1 \times 4$이므로 결과는 $4 \times 4$입니다.

$$
\Delta W = BA = \begin{bmatrix} -0.5 \\ 0 \\ 0.5 \\ 0 \end{bmatrix} \begin{bmatrix} 0.5 & -0.5 & 1 & 0 \end{bmatrix}
= \begin{bmatrix} -0.25 & 0.25 & -0.5 & 0 \\ 0 & 0 & 0 & 0 \\ 0.25 & -0.25 & 0.5 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix}
$$

$\Delta W$의 모든 행은 $A = [0.5, -0.5, 1, 0]$의 배수입니다. 따라서 $\text{rank}(\Delta W) = 1 = r$입니다. 일반적으로 $\text{rank}(BA) \le r$이며, 이것이 "저랭크(low-rank)" 적응이라는 이름의 뜻입니다. LoRA는 가중치의 **변화량** $\Delta W$를 랭크 $r$ 이하의 행렬로 제한합니다.

$$
W_{\text{merged}} = W + \Delta W = \begin{bmatrix} 0.75 & 0.25 & 1.5 & 0 \\ 0 & 1 & 0 & 1 \\ 1.25 & 0.75 & 0.5 & 0 \\ 0 & 0 & 1 & 1 \end{bmatrix}
$$

검산하면 다음과 같습니다.

$$
W_{\text{merged}}\, x = \begin{bmatrix} 0.75 + 0.5 + 0 + 0 \\ 0 + 2 + 0 + 1 \\ 1.25 + 1.5 + 0 + 0 \\ 0 + 0 + 0 + 1 \end{bmatrix} = \begin{bmatrix} 1.25 \\ 3 \\ 2.75 \\ 1 \end{bmatrix}
$$

스텝 2의 $h = Wx + BAx$와 같은 값입니다. 병합 전에는 행렬 곱셈이 세 번($Wx$, $Ax$, $Bz$) 필요했지만, 병합 후에는 한 번($W_{\text{merged}}x$)이면 됩니다. 21쪽에서 설명한 추론 효율의 근거가 이것입니다.

### 3.7 계산 결과 요약

| 단계 | $A$ | $B^\top$ | $h^\top$ | $L$ | $\partial L/\partial A$ | $\partial L/\partial B^\top$ |
|---|---|---|---|---:|---|---|
| 스텝 1 | $[0.5, -0.5, 1, 0]$ | $[0, 0, 0, 0]$ | $[1, 3, 3, 1]$ | 1 | $[0, 0, 0, 0]$ | $[0.5, 0, -0.5, 0]$ |
| 스텝 2 | $[0.5, -0.5, 1, 0]$ | $[-0.5, 0, 0.5, 0]$ | $[1.25, 3, 2.75, 1]$ | 0.5625 | $[0.75, 1.5, 0, 0.75]$ | $[0.375, 0, -0.375, 0]$ |

$W$는 모든 단계에서 그대로입니다.

---

## 4. PyTorch로 검산하기

아래 코드는 3절의 숫자를 autograd로 다시 계산합니다.

```python
import torch

W = torch.tensor([[1., 0, 2, 0],
                  [0, 1, 0, 1],
                  [1, 1, 0, 0],
                  [0, 0, 1, 1]])                  # 동결: requires_grad=False
x = torch.tensor([1., 2, 0, 1])
y = torch.tensor([2., 3, 2, 1])

A = torch.tensor([[0.5, -0.5, 1, 0]], requires_grad=True)  # r x d_in
B = torch.zeros(4, 1, requires_grad=True)                  # d_out x r
lr = 1.0

for step in range(2):
    h = W @ x + B @ (A @ x)
    L = 0.5 * ((h - y) ** 2).sum()
    L.backward()
    print(f"step {step+1}: h={h.tolist()}, L={L.item()}")
    print(f"  dL/dA={A.grad.tolist()}, dL/dB={B.grad.flatten().tolist()}")
    if step == 0:
        with torch.no_grad():
            A -= lr * A.grad
            B -= lr * B.grad
        A.grad, B.grad = None, None

W_merged = W + (B @ A).detach()
print(W_merged @ x)                       # tensor([1.2500, 3.0000, 2.7500, 1.0000])
print(torch.linalg.matrix_rank(B @ A))    # tensor(1)
```

출력:

```
step 1: h=[1.0, 3.0, 3.0, 1.0], L=1.0
  dL/dA=[[0.0, 0.0, 0.0, 0.0]], dL/dB=[0.5, 0.0, -0.5, 0.0]
step 2: h=[1.25, 3.0, 2.75, 1.0], L=0.5625
  dL/dA=[[0.75, 1.5, 0.0, 0.75]], dL/dB=[0.375, 0.0, -0.375, 0.0]
tensor([1.2500, 3.0000, 2.7500, 1.0000])
tensor(1)
```

PEFT 라이브러리의 `lora.Linear` 순전파도 같은 구조입니다. 차이는 입력에 `lora_dropout`을 적용한 뒤 $A$에 넣는다는 점과, 결과에 $\alpha/r$을 곱한다는 점입니다.

$$
h = Wx + \frac{\alpha}{r}\, B\, A\, \text{dropout}(x)
$$

---

## 5. 정리

1. **동결:** 사전학습 모델의 모든 파라미터(임베딩, 선형 레이어의 $W$, RMSNorm, LM head)는 동결합니다. 이 파라미터에는 그래디언트와 옵티마이저 상태를 저장하지 않습니다.
2. **LoRA 적용:** `target_modules`의 선형 레이어마다 $A \in \mathbb{R}^{r \times d_{\text{in}}}$, $B \in \mathbb{R}^{d_{\text{out}} \times r}$을 추가하고, 이 둘만 학습합니다. Gemma-2B에서 $r=8$이면 9,805,824개, 전체의 0.39%입니다.
3. **초기화:** $B = 0$이므로 학습 시작 시 모델 출력은 사전학습 모델과 같습니다. $A$는 무작위로 초기화해야 학습이 시작됩니다.
4. **학습:** 첫 스텝에서는 $B$만 그래디언트를 받고, $B \ne 0$이 된 뒤부터는 $A$와 $B$가 함께 학습됩니다.
5. **병합:** $W_{\text{merged}} = W + \frac{\alpha}{r}BA$입니다. $BA$의 랭크는 $r$ 이하이며, 병합 후에는 원래 모델과 같은 구조와 계산량으로 추론합니다.
