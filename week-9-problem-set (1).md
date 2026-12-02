# Problem Set: BLEU, ROUGE and Direct Preference Optimization

**Instructions:** Show your calculations. Round numerical results to three decimal places, but keep full precision in intermediate steps. Use a calculator for exponentials and logarithms; $\log$ denotes the natural logarithm.

## Sentence setup

We use two translation examples throughout this problem set. In each example, a reference translation is compared with a generated translation.

| Example | Reference | Generated |
|:---:|:---|:---|
| 1 | I like dogs and I like cats | I like dogs and I like dogs |
| 2 | She loves cats and dogs | She loves cats |

For hand calculation, assume the following preprocessing:

- All words are lowercased, so `I` and `i` are the same token.
- The sentences contain no punctuation.
- Each sentence is split on whitespace, with no subword splitting.

Example 1 therefore has 7 reference tokens and 7 generated tokens; Example 2 has 5 reference tokens and 3 generated tokens.

---

# Part A. Evaluating Generated Text with BLEU and ROUGE

## Problem 1. Modified n-gram Precision (Example 1)

For an n-gram order $n$, the modified (clipped) precision is

$$
p_n=\frac{\sum_{g\in\text{n-grams}(\hat{y})}\min\!\bigl(\operatorname{Count}_{\hat{y}}(g),\,\operatorname{Count}_{y}(g)\bigr)}{\sum_{g\in\text{n-grams}(\hat{y})}\operatorname{Count}_{\hat{y}}(g)},
$$

where $\hat{y}$ is the generated text and $y$ is the reference.

**(a)** List every unigram in the generated sentence of Example 1, with its count in the generated sentence and its count in the reference. Calculate $p_1$.

**(b)** Without clipping, what would the unigram precision be? Which word is responsible for the difference?

**(c)** List the bigrams and trigrams of the generated sentence and calculate $p_2$ and $p_3$. For each order, state the total number of generated n-grams and the number of clipped matches.

## Problem 2. BLEU Score

BLEU-$N$ with uniform weights is

$$
\mathrm{BLEU}=\mathrm{BP}\cdot\exp\!\left(\frac{1}{N}\sum_{n=1}^{N}\log p_n\right),
\qquad
\mathrm{BP}=
\begin{cases}
1, & c\ge r,\\
\exp(1-r/c), & c<r,
\end{cases}
$$

where $c$ is the generated length and $r$ is the reference length.

Throughout this problem set, use **BLEU-3**: $N=3$ with uniform weights $1/3$ on $p_1$, $p_2$ and $p_3$.

**(a)** Calculate the brevity penalty and the sentence-level BLEU-3 score for Example 1.

**(b)** For Example 2, calculate $p_1$, $p_2$ and $p_3$.

**(c)** For Example 2, calculate the brevity penalty and the sentence-level BLEU-3 score.

**(d)** Now treat the two examples as a small test corpus. For each $n=1,2,3$, add the clipped match counts across both examples and divide by the total number of generated n-grams across both examples. Use the total generated length $c$ and the total reference length $r$ for the brevity penalty. Calculate the corpus-level BLEU-3 score.

**(e)** Calculate the simple average of the two sentence-level BLEU-3 scores from (a) and (c), and compare it with (d). Why is corpus BLEU calculated from summed counts rather than by averaging sentence-level scores?

## Problem 3. ROUGE-N

For ROUGE-N, the number of matching n-grams (clipped as in BLEU) is divided by the number of reference n-grams for recall, and by the number of generated n-grams for precision:

$$
R_N=\frac{\text{matching n-grams}}{\text{reference n-grams}},\qquad
P_N=\frac{\text{matching n-grams}}{\text{generated n-grams}},\qquad
F_1=\frac{2P_NR_N}{P_N+R_N}.
$$

**(a)** Calculate ROUGE-1 precision, recall and $F_1$ for Example 1 and for Example 2.

**(b)** Calculate ROUGE-2 precision, recall and $F_1$ for Example 1 and for Example 2.

**(c)** In Example 2, precision is perfect but recall is not. In one or two sentences, explain what this tells us about the generated summary or translation.

## Problem 4. ROUGE-L

ROUGE-L uses the longest common subsequence (LCS) between the reference $y$ (length $m$) and the generated text $\hat{y}$ (length $n$):

$$
R_{\mathrm{LCS}}=\frac{\mathrm{LCS}(y,\hat{y})}{m},\qquad
P_{\mathrm{LCS}}=\frac{\mathrm{LCS}(y,\hat{y})}{n},\qquad
F_{\mathrm{LCS}}=\frac{(1+\beta^2)\,R_{\mathrm{LCS}}P_{\mathrm{LCS}}}{R_{\mathrm{LCS}}+\beta^2P_{\mathrm{LCS}}}.
$$

Use $\beta=1$.

**(a)** Write the longest common subsequence for Example 1 and for Example 2, and give its length.

**(b)** Calculate $R_{\mathrm{LCS}}$, $P_{\mathrm{LCS}}$ and $F_{\mathrm{LCS}}$ for both examples.

**(c)** A subsequence may contain gaps, whereas an n-gram must be contiguous. Give a generated sentence for the reference *She loves cats and dogs* whose LCS with the reference has length 3 but which shares **no** matching bigram with it.

## Problem 5. Interpreting the Scores

**(a)** Example 1 obtains high BLEU and ROUGE scores. Does the generated sentence mean the same as the reference? Explain which kind of error these overlap metrics fail to penalise strongly.

**(b)** In Example 2, which component of BLEU and which statistic of ROUGE reflect the missing words *and dogs*?

**(c)** Based on Problems 1–4, give one reason why we should still read actual outputs alongside the metric values.

---

# Part B. Direct Preference Optimization (DPO)

## Preference data setup

We now reuse the same sentences as **preference pairs**. Each pair has a prompt $x$ (the translation request), a preferred response $y_w$ and a rejected response $y_l$. Assume that an annotator prefers the complete and faithful translation in both cases.

| Pair | Prompt $x$ | Preferred $y_w$ | Rejected $y_l$ |
|:---:|:---|:---|:---|
| A | Translation request for Example 1 | I like dogs and I like cats | I like dogs and I like dogs |
| B | Translation request for Example 2 | She loves cats and dogs | She loves cats |

The **sequence log-probabilities** (the sum of token log-probabilities of the whole response) under the trainable policy $\pi_\theta$ and the fixed reference policy $\pi_{\mathrm{ref}}$ are:

| Pair | $\log\pi_\theta(y_w\mid x)$ | $\log\pi_\theta(y_l\mid x)$ | $\log\pi_{\mathrm{ref}}(y_w\mid x)$ | $\log\pi_{\mathrm{ref}}(y_l\mid x)$ |
|:---:|:---:|:---:|:---:|:---:|
| A | $-12.0$ | $-11.0$ | $-12.5$ | $-10.5$ |
| B | $-9.0$ | $-5.0$ | $-8.0$ | $-5.5$ |

Use $\beta=0.1$. **These log-probabilities are artificial values chosen for hand calculation; they are not extracted from a trained language model.**

## Problem 6. Bradley–Terry Model and Reward-Model Loss

The Bradley–Terry model gives the probability that $y_w$ is preferred to $y_l$:

$$
p(y_w\succ y_l\mid x)=\sigma\bigl(r(x,y_w)-r(x,y_l)\bigr),\qquad \sigma(z)=\frac{1}{1+e^{-z}}.
$$

Suppose that, for Pair A, an explicit reward model in the standard RLHF pipeline assigns $r_\phi(x,y_w)=1.2$ and $r_\phi(x,y_l)=0.4$.

**(a)** Calculate $p(y_w\succ y_l\mid x)$.

**(b)** Calculate the reward-model loss for this pair, $-\log\sigma\bigl(r_\phi(x,y_w)-r_\phi(x,y_l)\bigr)$.

**(c)** If the reward model adds $5$ to both rewards, what happens to the preference probability and the loss? Explain why.

**(d)** What preference probability does the model predict if $r_\phi(x,y_w)=r_\phi(x,y_l)$?

## Problem 7. DPO Loss for the Two Pairs

The DPO loss for one preference pair is

$$
\ell_{\mathrm{DPO}}=-\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right).
$$

The two terms inside the sigmoid are the **implicit rewards**:

$$
\hat{r}_w=\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)},\qquad
\hat{r}_l=\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}.
$$

**(a)** For Pair A and Pair B, calculate $\hat{r}_w$, $\hat{r}_l$ and the reward margin $\hat{r}_w-\hat{r}_l$.

**(b)** Calculate the DPO loss for each pair and the average loss over the two pairs.

**(c)** In Pair A, the policy still assigns a *higher* probability to the rejected response than to the preferred one. Why is the loss for Pair A nevertheless below $\log 2$? What does the DPO loss compare, if not the raw probabilities?

**(d)** In Pair B, the rejected response *She loves cats* has a much higher probability than the preferred one under both models. Suggest a reason based on response length, and state which pair currently has the larger loss.

**(e)** At the start of DPO training, $\pi_\theta$ is usually initialised as a copy of $\pi_{\mathrm{ref}}$. What is the loss for any pair at that point? Give the exact value and the value to three decimal places.

**(f)** Let $u=\hat{r}_w-\hat{r}_l$. Show that $\dfrac{\partial\ell_{\mathrm{DPO}}}{\partial u}=-\sigma(-u)$. Calculate $\sigma(-u)$ for both pairs. Which pair produces the larger update, and why does that make sense?

## Problem 8. Connecting the Equation to the Code

The TRL implementation of the basic sigmoid DPO loss can be summarised as:

```python
logratios     = chosen_logps - rejected_logps          # policy
ref_logratios = ref_chosen_logps - ref_rejected_logps  # reference
logits        = logratios - ref_logratios
losses        = -F.logsigmoid(beta * logits)
chosen_rewards   = beta * (chosen_logps - ref_chosen_logps)
rejected_rewards = beta * (rejected_logps - ref_rejected_logps)
```

**(a)** For Pair A and Pair B, calculate `logratios`, `ref_logratios`, `logits` and `losses`. Check that `losses` matches your answer to Problem 7(b).

**(b)** Show algebraically that `beta * logits` equals $\hat{r}_w-\hat{r}_l$.

**(c)** Are `chosen_rewards` and `rejected_rewards` produced by a separately trained reward network? Explain.

## Problem 9. Deriving the DPO Loss

Start from the KL-regularised RLHF objective

$$
\max_{\pi}\;\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi(\cdot\mid x)}\bigl[r(x,y)\bigr]-\beta\,\mathbb{D}_{\mathrm{KL}}\bigl(\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\bigr),
$$

whose optimal policy is

$$
\pi^*(y\mid x)=\frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right),
\qquad
Z(x)=\sum_{y}\pi_{\mathrm{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right).
$$

**(a)** Explain why $Z(x)$ cannot be calculated directly for a language model. Does $Z(x)$ depend on the response $y$?

**(b)** Rearrange the expression for $\pi^*$ to show that

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
$$

**(c)** Substitute this expression for $r(x,y_w)$ and $r(x,y_l)$ into the Bradley–Terry model. Show that the $\beta\log Z(x)$ terms cancel, and explain why the cancellation requires $y_w$ and $y_l$ to be responses to the **same** prompt $x$.

**(d)** Replace $\pi^*$ with the trainable policy $\pi_\theta$, and write the negative log-likelihood over the preference dataset $\mathcal{D}$. Show that the result is the DPO loss

$$
\mathcal{L}_{\mathrm{DPO}}(\pi_\theta;\pi_{\mathrm{ref}})=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right].
$$

**(e)** Compared with the standard RLHF pipeline, which two training components does DPO remove? Which ingredient does it still require?

**(f) (Optional challenge)** Show that, for a fixed prompt $x$, the RLHF objective can be written as

$$
\mathbb{E}_{y\sim\pi}\bigl[r(x,y)\bigr]-\beta\,\mathbb{D}_{\mathrm{KL}}(\pi\,\|\,\pi_{\mathrm{ref}})
=\beta\log Z(x)-\beta\,\mathbb{D}_{\mathrm{KL}}(\pi\,\|\,\pi^*),
$$

and use this identity to explain why $\pi^*$ is the optimal policy.

---

**Scope note:** Part A and Part B answer different questions. BLEU and ROUGE compare a generated text with a reference; DPO trains a policy from preference pairs. The DPO loss does not use BLEU or ROUGE, and the preference labels in Part B are given by the annotator assumption above. The log-probabilities in Part B are artificial and are not evidence of how any trained model behaves on these sentences.
