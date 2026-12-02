# Solutions: BLEU, ROUGE and Direct Preference Optimization

Keep full precision in intermediate calculations; final numerical values are rounded to three decimal places. All tokens are lowercased.

---

# Part A. Evaluating Generated Text with BLEU and ROUGE

## Solution 1. Modified n-gram Precision (Example 1)

Reference: `i like dogs and i like cats` (7 tokens). Generated: `i like dogs and i like dogs` (7 tokens).

In each table, the clipped count is $\min(\text{generated count},\ \text{reference count})$. Rows with a generated count of 0 appear only in the reference; they do not enter the BLEU denominator, but they are needed for ROUGE recall later.

**(a)** Unigrams:

| Unigram | Reference count | Generated count | Clipped count |
|:---|:---:|:---:|:---:|
| i | 2 | 2 | 2 |
| like | 2 | 2 | 2 |
| dogs | 1 | 2 | 1 |
| and | 1 | 1 | 1 |
| cats | 1 | 0 | 0 |
| **Total** | **7** | **7** | **6** |

$$
p_1=\frac{6}{7}\approx0.857.
$$

**(b)** Without clipping, all seven generated words occur somewhere in the reference, so the precision would be $7/7=1$. The difference comes from `dogs`: it appears twice in the generated sentence but only once in the reference, so only one occurrence is credited.

**(c)** Bigrams:

| Bigram | Reference count | Generated count | Clipped count |
|:---|:---:|:---:|:---:|
| i like | 2 | 2 | 2 |
| like dogs | 1 | 2 | 1 |
| dogs and | 1 | 1 | 1 |
| and i | 1 | 1 | 1 |
| like cats | 1 | 0 | 0 |
| **Total** | **6** | **6** | **5** |

$$
p_2=\frac{5}{6}\approx0.833.
$$

Trigrams:

| Trigram | Reference count | Generated count | Clipped count |
|:---|:---:|:---:|:---:|
| i like dogs | 1 | 2 | 1 |
| like dogs and | 1 | 1 | 1 |
| dogs and i | 1 | 1 | 1 |
| and i like | 1 | 1 | 1 |
| i like cats | 1 | 0 | 0 |
| **Total** | **5** | **5** | **4** |

$$
p_3=\frac{4}{5}=0.800.
$$

## Solution 2. BLEU Score

**(a)** For Example 1, $c=7$ and $r=7$. Since $c\ge r$, $\mathrm{BP}=1$.

$$
\mathrm{BLEU\text{-}3}=1\cdot\left(\frac{6}{7}\cdot\frac{5}{6}\cdot\frac{4}{5}\right)^{1/3}
=\left(\frac{4}{7}\right)^{1/3}\approx0.830.
$$

**(b)** Reference: `she loves cats and dogs` (5 tokens). Generated: `she loves cats` (3 tokens).

Unigrams:

| Unigram | Reference count | Generated count | Clipped count |
|:---|:---:|:---:|:---:|
| she | 1 | 1 | 1 |
| loves | 1 | 1 | 1 |
| cats | 1 | 1 | 1 |
| and | 1 | 0 | 0 |
| dogs | 1 | 0 | 0 |
| **Total** | **5** | **3** | **3** |

Bigrams:

| Bigram | Reference count | Generated count | Clipped count |
|:---|:---:|:---:|:---:|
| she loves | 1 | 1 | 1 |
| loves cats | 1 | 1 | 1 |
| cats and | 1 | 0 | 0 |
| and dogs | 1 | 0 | 0 |
| **Total** | **4** | **2** | **2** |

Trigrams:

| Trigram | Reference count | Generated count | Clipped count |
|:---|:---:|:---:|:---:|
| she loves cats | 1 | 1 | 1 |
| loves cats and | 1 | 0 | 0 |
| cats and dogs | 1 | 0 | 0 |
| **Total** | **3** | **1** | **1** |

$$
p_1=\frac{3}{3}=1,\qquad p_2=\frac{2}{2}=1,\qquad p_3=\frac{1}{1}=1.
$$

**(c)** Here $c=3<r=5$, so

$$
\mathrm{BP}=\exp\!\left(1-\frac{5}{3}\right)=\exp\!\left(-\frac{2}{3}\right)\approx0.513.
$$

Because every precision is 1, the geometric mean is 1, and

$$
\mathrm{BLEU\text{-}3}=0.513417\times1\approx0.513.
$$

The whole penalty comes from the output being too short.

**(d)** Summing the totals from the tables above:

| Order | Clipped matches (Ex. 1 + Ex. 2) | Generated n-grams (Ex. 1 + Ex. 2) | $p_n$ |
|:---:|:---:|:---:|:---:|
| 1 | $6+3=9$ | $7+3=10$ | $0.900$ |
| 2 | $5+2=7$ | $6+2=8$ | $0.875$ |
| 3 | $4+1=5$ | $5+1=6$ | $0.833$ |

The corpus lengths are $c=7+3=10$ and $r=7+5=12$, so

$$
\mathrm{BP}=\exp\!\left(1-\frac{12}{10}\right)=\exp(-0.2)\approx0.819.
$$

$$
\left(0.9\cdot0.875\cdot\tfrac{5}{6}\right)^{1/3}=(0.65625)^{1/3}\approx0.869007,
$$

$$
\mathrm{BLEU\text{-}3}_{\mathrm{corpus}}=0.818731\times0.869007\approx0.711.
$$

**(e)** The simple average of the sentence-level scores is

$$
\frac{0.829827+0.513417}{2}\approx0.672,
$$

which differs from the corpus score of $0.711$. Corpus BLEU pools the n-gram counts and lengths first, so every n-gram and every token carries the same weight, regardless of which sentence it came from. Averaging sentence scores instead gives each sentence equal weight and applies the non-linear geometric mean and brevity penalty separately to each sentence. A single short sentence can then be penalised very harshly: here, the 3-word output of Example 2 receives a brevity penalty of $0.513$ on its own, whereas the corpus-level penalty is $0.819$. Sentence-level scores on short sentences are also unstable, because one missing n-gram changes the precision sharply, or makes it zero.

## Solution 3. ROUGE-N

The matching counts are the clipped totals from Solutions 1 and 2; the recall denominator is the reference total.

**(a)** ROUGE-1:

| Example | Matches | Generated | Reference | $P_1$ | $R_1$ | $F_1$ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 6 | 7 | 7 | $0.857$ | $0.857$ | $0.857$ |
| 2 | 3 | 3 | 5 | $1.000$ | $0.600$ | $0.750$ |

For Example 2,

$$
F_1=\frac{2\cdot1\cdot0.6}{1+0.6}=\frac{1.2}{1.6}=0.750.
$$

**(b)** ROUGE-2:

| Example | Matches | Generated | Reference | $P_2$ | $R_2$ | $F_1$ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 5 | 6 | 6 | $0.833$ | $0.833$ | $0.833$ |
| 2 | 2 | 2 | 4 | $1.000$ | $0.500$ | $0.667$ |

For Example 2,

$$
F_1=\frac{2\cdot1\cdot0.5}{1+0.5}=\frac{1}{1.5}\approx0.667.
$$

**(c)** Everything the model generated appears in the reference, so it added nothing incorrect. However, it recovered only part of the reference: *and dogs* is missing. High precision with low recall indicates an accurate but incomplete output.

## Solution 4. ROUGE-L

**(a)**

- Example 1: the LCS is `i like dogs and i like`, of length 6.
- Example 2: the LCS is `she loves cats`, of length 3.

**(b)** With $\beta=1$, $F_{\mathrm{LCS}}=2RP/(R+P)$.

| Example | LCS | $m$ (reference) | $n$ (generated) | $R_{\mathrm{LCS}}$ | $P_{\mathrm{LCS}}$ | $F_{\mathrm{LCS}}$ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 6 | 7 | 7 | $0.857$ | $0.857$ | $0.857$ |
| 2 | 3 | 5 | 3 | $0.600$ | $1.000$ | $0.750$ |

**(c)** One answer is `she cats dogs`. Its LCS with the reference is `she cats dogs` (length 3, with gaps), but its bigrams `she cats` and `cats dogs` do not occur in the reference, so ROUGE-2 has no matches.

## Solution 5. Interpreting the Scores

**(a)** No. The generated sentence says *I like dogs and I like dogs*, so the reference's information about cats is lost and replaced by a repetition. Only one word differs, so the overlap metrics remain high (BLEU-3 $\approx0.830$, ROUGE-1 $F_1\approx0.857$). Overlap metrics do not penalise strongly a small word substitution that changes the meaning.

**(b)** In BLEU, the **brevity penalty** ($\approx0.513$) reflects the missing words; the clipped precisions are all 1. In ROUGE, **recall** reflects them ($R_1=0.6$, $R_2=0.5$, $R_{\mathrm{LCS}}=0.6$).

**(c)** The scores measure surface overlap with one reference. They cannot tell us whether a changed word alters the meaning, as in Example 1, or whether a different wording is an acceptable paraphrase. Reading the outputs shows what kind of error lies behind a number.

---

# Part B. Direct Preference Optimization (DPO)

## Solution 6. Bradley–Terry Model and Reward-Model Loss

**(a)**

$$
p(y_w\succ y_l\mid x)=\sigma(1.2-0.4)=\sigma(0.8)=\frac{1}{1+e^{-0.8}}\approx0.690.
$$

**(b)**

$$
-\log\sigma(0.8)=-\log(0.689974)\approx0.371.
$$

**(c)** Nothing changes. The model depends only on the difference $(1.2+5)-(0.4+5)=0.8$, so the preference probability stays $0.690$ and the loss stays $0.371$.

**(d)** The difference is 0, so $p=\sigma(0)=0.5$.

## Solution 7. DPO Loss for the Two Pairs

**(a)**

| Pair | $\log\frac{\pi_\theta(y_w)}{\pi_{\mathrm{ref}}(y_w)}$ | $\log\frac{\pi_\theta(y_l)}{\pi_{\mathrm{ref}}(y_l)}$ | $\hat{r}_w$ | $\hat{r}_l$ | Margin $u=\hat{r}_w-\hat{r}_l$ |
|:---:|:---:|:---:|:---:|:---:|:---:|
| A | $-12.0-(-12.5)=0.5$ | $-11.0-(-10.5)=-0.5$ | $0.050$ | $-0.050$ | $0.100$ |
| B | $-9.0-(-8.0)=-1.0$ | $-5.0-(-5.5)=0.5$ | $-0.100$ | $0.050$ | $-0.150$ |

**(b)**

$$
\ell_A=-\log\sigma(0.1)=\log\bigl(1+e^{-0.1}\bigr)\approx0.644,
$$

$$
\ell_B=-\log\sigma(-0.15)=\log\bigl(1+e^{0.15}\bigr)\approx0.771,
$$

$$
\bar{\ell}=\frac{0.644397+0.770957}{2}\approx0.708.
$$

**(c)** DPO does not compare $\pi_\theta(y_w\mid x)$ with $\pi_\theta(y_l\mid x)$ directly. It compares how much the policy has moved **relative to the reference** for each response. In Pair A, the policy has raised the log-probability of $y_w$ by $0.5$ and lowered that of $y_l$ by $0.5$ relative to $\pi_{\mathrm{ref}}$. The margin is therefore positive ($u=0.1$), $\sigma(u)>0.5$, and the loss is below $\log2$, even though $\pi_\theta(y_l\mid x)>\pi_\theta(y_w\mid x)$ in absolute terms.

**(d)** A sequence log-probability is a sum of negative token log-probabilities, so a shorter response usually has a higher sequence probability: *She loves cats* has fewer tokens than *She loves cats and dogs*. Pair B has the larger loss ($0.771>0.644$), because its margin is negative: relative to the reference, the policy has moved towards the rejected response.

**(e)** If $\pi_\theta=\pi_{\mathrm{ref}}$, both log-ratios are 0, so $u=0$ and

$$
\ell=-\log\sigma(0)=-\log\tfrac{1}{2}=\log2\approx0.693.
$$

**(f)** Using $\sigma'(u)=\sigma(u)\bigl(1-\sigma(u)\bigr)$ and $1-\sigma(u)=\sigma(-u)$,

$$
\frac{\partial\ell}{\partial u}=-\frac{\sigma'(u)}{\sigma(u)}=-\bigl(1-\sigma(u)\bigr)=-\sigma(-u).
$$

$$
\text{Pair A: }\sigma(-0.1)\approx0.475,\qquad \text{Pair B: }\sigma(0.15)\approx0.537.
$$

Pair B produces the larger update. Its margin is negative, so the current policy ranks the pair in the wrong direction relative to the reference, and the gradient pushes harder to correct it. A pair that is already ranked correctly with a large margin receives a weight close to 0.

## Solution 8. Connecting the Equation to the Code

**(a)**

| Variable | Pair A | Pair B |
|:---|:---:|:---:|
| `logratios` | $-12.0-(-11.0)=-1.0$ | $-9.0-(-5.0)=-4.0$ |
| `ref_logratios` | $-12.5-(-10.5)=-2.0$ | $-8.0-(-5.5)=-2.5$ |
| `logits` | $-1.0-(-2.0)=1.0$ | $-4.0-(-2.5)=-1.5$ |
| `beta * logits` | $0.1$ | $-0.15$ |
| `losses` | $0.644$ | $0.771$ |
| `chosen_rewards` | $0.050$ | $-0.100$ |
| `rejected_rewards` | $-0.050$ | $0.050$ |

The losses match Solution 7(b).

**(b)**

$$
\beta\cdot\texttt{logits}
=\beta\bigl[(\log\pi_\theta(y_w)-\log\pi_\theta(y_l))-(\log\pi_{\mathrm{ref}}(y_w)-\log\pi_{\mathrm{ref}}(y_l))\bigr]
$$

$$
=\beta\bigl[\log\pi_\theta(y_w)-\log\pi_{\mathrm{ref}}(y_w)\bigr]-\beta\bigl[\log\pi_\theta(y_l)-\log\pi_{\mathrm{ref}}(y_l)\bigr]
=\hat{r}_w-\hat{r}_l.
$$

**(c)** No. They are computed from the log-probabilities of the policy and the reference model that are already needed for the loss. They are the implicit rewards, used to monitor the reward margin during training; no separate reward network is involved.

## Solution 9. Deriving the DPO Loss

**(a)** $Z(x)$ sums over **every possible response** $y$ to the prompt. For a language model, the number of possible token sequences is astronomically large, so the sum cannot be enumerated. $Z(x)$ depends only on $x$: the sum runs over all $y$, so it does not depend on the particular response being scored.

**(b)** Multiply both sides by $Z(x)$ and divide by $\pi_{\mathrm{ref}}(y\mid x)$:

$$
\exp\!\left(\frac{r(x,y)}{\beta}\right)=Z(x)\,\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
$$

Take the logarithm and multiply by $\beta$:

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
$$

**(c)**

$$
r(x,y_w)-r(x,y_l)
=\left[\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}+\beta\log Z(x)\right]
-\left[\beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}+\beta\log Z(x)\right]
$$

$$
=\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}.
$$

Hence

$$
p(y_w\succ y_l\mid x)=\sigma\!\left(\beta\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right).
$$

The two $\beta\log Z(x)$ terms cancel only because they are the same quantity, which requires the same prompt $x$. For responses to different prompts $x_1$ and $x_2$, we would be left with $\beta\log Z(x_1)-\beta\log Z(x_2)$, which is still intractable.

**(d)** Replace $\pi^*$ with $\pi_\theta$ and take the negative log-likelihood of the observed preferences, averaged over $\mathcal{D}$:

$$
\mathcal{L}_{\mathrm{DPO}}(\pi_\theta;\pi_{\mathrm{ref}})=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right].
$$

This has the same form as the reward-model loss, with the reward difference replaced by the difference of policy-versus-reference log-ratios.

**(e)** DPO removes (1) training a **separate reward model** and (2) the **reinforcement learning stage** (e.g. PPO with online sampling). It still requires **preference data**: prompts with preferred and rejected responses. It also needs the frozen reference model $\pi_{\mathrm{ref}}$ to calculate the log-ratios.

**(f) (Optional challenge)** For a fixed $x$, write $\pi=\pi(\cdot\mid x)$:

$$
\mathbb{E}_{y\sim\pi}[r(x,y)]-\beta\,\mathbb{D}_{\mathrm{KL}}(\pi\,\|\,\pi_{\mathrm{ref}})
=-\beta\sum_y\pi(y)\left[\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}-\frac{r(x,y)}{\beta}\right]
=-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)\exp(r(x,y)/\beta)}.
$$

Since $\pi_{\mathrm{ref}}(y)\exp(r(x,y)/\beta)=Z(x)\,\pi^*(y)$,

$$
=-\beta\sum_y\pi(y)\left[\log\frac{\pi(y)}{\pi^*(y)}-\log Z(x)\right]
=\beta\log Z(x)-\beta\,\mathbb{D}_{\mathrm{KL}}(\pi\,\|\,\pi^*).
$$

$\beta\log Z(x)$ does not depend on $\pi$, and $\mathbb{D}_{\mathrm{KL}}(\pi\,\|\,\pi^*)\ge0$, with equality only when $\pi=\pi^*$. The objective is therefore maximised exactly at $\pi=\pi^*$.
