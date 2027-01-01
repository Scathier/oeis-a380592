# Exact Algorithm Design for OEIS A380592 ($n = 1 \dots 12$)

## 1. Executive Summary & Winning Algorithm

To compute OEIS A380592:
$$a(n) = \sum_{s = 2(n-1)}^{3(n-1)} [x_1^s \cdots x_n^s] \prod_{1 \le i < j \le n} (x_i^3 + x_i x_j + x_j^3)^2,$$
the fastest exact algorithm on the target hardware (Ryzen 5 2600, 6C/12T, 16 MB L3, ~850 MB free RAM, OpenJDK 17 with 62-bit `Mod64` Montgomery arithmetic at 3.85 Gops/s) is:

> **Direct All-$s$ $(n-1)$-Variable Symmetric Finite-Field DFT ($L = 4n - 1$ or $4n - 2$) with Incremental $H$-Stack, Precomputed 3-Variable Table $T_3$, Exact Depth-$(n-4)$ Sum-Feasibility Pruning, Fused Multinomial-Product Scalar $FW$, and 62-bit Montgomery CRT.**

### Headline Performance & Resource Estimates (on this Ryzen 5 2600 @ 3.85 Gops/s)

| $n$ | Torus Order $L$ | Rigorous Upper Bound | 62-bit Primes (CRT + Verify) | Valid $n$-tuples | Mod64 Muls / Prime (Fused $FW$) | Est. Time / Prime | Est. Total Wall Time | Peak RAM |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **9** | $35$ ($4n-1$) | $3^{68} < 2^{107.8}$ | $2 + 1 = 3$ | $16{,}112{,}057$ | $66.9 \times 10^6$ | $0.02\text{ s}$ | **$0.06\text{ s}$** | $< 0.5\text{ MB}$ |
| **10** | $39$ ($4n-1$) | $3^{85} < 2^{134.8}$ | $3 + 1 = 4$ | $167{,}710{,}664$ | $704.0 \times 10^6$ | $0.18\text{ s}$ | **$0.73\text{ s}$** | $< 0.6\text{ MB}$ |
| **11** | $43$ ($4n-1$) | $3^{105} < 2^{166.5}$ | $3 + 1 = 4$ | $1{,}772{,}645{,}420$ | $7.50 \times 10^9$ | $1.95\text{ s}$ | **$7.8\text{ s}$** | $< 0.8\text{ MB}$ |
| **11** | $42$ ($4n-2$, $-n$) | $3^{105} < 2^{166.5}$ | $3 + 1 = 4$ | $1{,}438{,}184{,}020$ | $6.16 \times 10^9$ | $1.60\text{ s}$ | **$6.4\text{ s}$** | $< 0.8\text{ MB}$ |
| **12** | $47$ ($4n-1$) | $3^{126} < 2^{199.8}$ | $4 + 1 = 5$ | $18{,}974{,}357{,}220$ | $80.8 \times 10^9$ | $21.0\text{ s}$ | **$105\text{ s}$ (~1.8 min)** | **$< 1.0\text{ MB}$** |
| **12** | $46$ ($4n-2$, $-n$) | $3^{126} < 2^{199.8}$ | $4 + 1 = 5$ | $15{,}375{,}780{,}420$ | $66.3 \times 10^9$ | $17.2\text{ s}$ | **$86\text{ s}$ (~1.4 min)** | **$< 1.0\text{ MB}$** |

Both $n = 11$ (~8 seconds) and $n = 12$ (~1.5–1.8 minutes) are **completely feasible** with massive headroom in both time and RAM (peak RAM $< 1\text{ MB}$, fitting entirely inside the 16 MB L3 cache).

---

## 2. Comparative Analysis of Mathematical Approaches

We quantitatively analyzed and prototyped all major candidate approaches:

### 2.1 Why Direct All-$s$ $(n-1)$-Variable DFT Beats Meet-in-the-Middle $n = a + b$ by $>10\times$

In the meet-in-the-middle split $n = a + b$:
$$a_s(n) = [y_1^s \cdots y_b^s]\Big(G_B(y_1,\dots,y_b)\, Q_{A,s}(y_1,\dots,y_b)\Big), \qquad Q_{A,s}(y) = \sum_{\lambda} \tilde{C}_A(\lambda) \prod_{i=1}^a P_{s-\lambda_i}(y),$$
we computed the exact number of sorted double round-robin score partitions $\lambda$ of $G_A(x)$ and their trie evaluation sizes (`proto/count_ga.py`):
- $a = 2$: $4$ partitions ($6$ mul-adds)
- $a = 3$: $40$ partitions ($71$ mul-adds)
- $a = 4$: $748$ partitions ($1{,}042$ mul-adds)
- $a = 5$: $13{,}744$ partitions ($17{,}176$ mul-adds)
- $a = 6$: $\sim 250{,}000$ partitions ($\sim 310{,}000$ mul-adds)

Each additional team in $A$ multiplies $|\text{partitions}(A)|$ by $\approx 18.4\times$, whereas each additional team in $B$ multiplies the $S_b$-symmetric grid size by only $\frac{L+b}{b+1} \approx 5\text{–}7\times$.

Even after optimizing meet-in-the-middle with:
1. **Optimal $S_b$-invariant dual lattice $\Lambda'(L_1, L_2) = \{ L_1 \mathbf{c} : \sum c_j \equiv 0 \pmod{L_2} \}$**, which shrinks per-$s$ cubic grids by $3\times\text{–}5\times$ (e.g., for $n=12, b=6, s=23$: cubic $L=44$ takes $13.98\text{M}$ points vs lattice $(L_1=24, L_2=6)$ taking $2.85\text{M}$ points),
2. **Optimal 2-group $s$-sharing**, and
3. **Incremental trinomial updates for $P_u(y)$**,

the meet-in-the-middle approach suffers two structural penalties compared to Direct All-$s$ $(n-1)$-variable DFT:
1. **Extra dimension ($b$ vs $b-1$)**: Because $Q_{A,s}(y)$ fixes the $A$-scores to $s$ while leaving $B$-scores unconstrained, the $B$-torus still requires all $b$ independent dimensions (no $k_1+\dots+k_b \equiv 0$ reduction), and must be summed over all $n-1$ nontrivial values of $s \in [2(n-1)+1, 3(n-1)]$.
2. **High per-point cost**: Computing $P_u(y)$ and evaluating the trie $Q_{A,s}(y)$ costs $100\text{–}1{,}500+$ modular multiplications per grid point, whereas the Direct All-$s$ $H$-stack + $T_3$ algorithm costs **only $4.26$ modular multiplications per valid $n$-tuple** (and eliminates an entire dimension via $k_1+\dots+k_n \equiv 0 \pmod L$, dividing the grid by $L = 47$!).

#### Quantitative Comparison of Modular Multiplications per Prime ($n = 11$ and $n = 12$)

| Method | $n = 11$ (Muls / Prime) | $n = 12$ (Muls / Prime) | Peak RAM | Notes |
|---|---:|---:|---:|---|
| **Direct All-$s$ DFT + $H$-stack + $T_3$ ($L=4n-1$)** | **$7.50 \times 10^9$** | **$80.8 \times 10^9$** | **$< 1$ MB** | **Winner** (zero aliasing) |
| **Direct All-$s$ DFT + $H$-stack + $T_3$ ($L=4n-2$, $-n$)** | **$6.16 \times 10^9$** | **$66.3 \times 10^9$** | **$< 1$ MB** | **19% faster** & ideal verification check |
| Meet-in-the-middle $(a=3, b=n-3)$ 2-grp lattice + incr. $P_u$ | $\sim 70 \times 10^9$ | $\sim 850 \times 10^9$ | $\sim 5$ MB | $\sim 11\times$ slower |
| Meet-in-the-middle $(a=4, b=n-4)$ per-$s$ lattice + incr. $P_u$ | $\sim 98 \times 10^9$ | $\sim 900 \times 10^9$ | $\sim 5$ MB | $\sim 11\times$ slower |
| Meet-in-the-middle $(a=5, b=n-5)$ per-$s$ lattice | $311 \times 10^9$ | $3{,}095 \times 10^9$ | $\sim 10$ MB | $\sim 38\times$ slower |
| Meet-in-the-middle $(a=6, b=n-6)$ per-$s$ lattice | $1{,}051 \times 10^9$ | $10{,}891 \times 10^9$ | $\sim 50$ MB | $\sim 135\times$ slower |
| Single-round squaring $G_1(x)^2$ (Polat-style DP) | Infeasible (RAM & time) | Infeasible | $> 10$ GB | $n=10$ took $54.49$ min |
| Symmetric-function / Schur basis expansion | Infeasible | Infeasible | Huge | Not homogeneous ($x_i^3$ vs $x_i x_j$) |

### 2.2 Notes on Symmetries & Non-Homogeneity
- **Full $S_n$ permutation symmetry**: Exploited completely by iterating over sorted multisets $0 \le k_0 \le k_1 \le \dots \le k_{n-1} < L$ with multinomial weight $\frac{n!}{\prod_v m_v!}$. Gives a $\sim n!$ speedup ($12! = 479{,}001{,}600$).
- **Shift symmetry $k_i \mapsto k_i + c$**: Does *not* exist because $x_i^3 + x_i x_j + x_j^3$ mixes degree $3$ and degree $2$ (and $\gcd(n, 4n-1) = 1$ breaks $\sum k_i \equiv 0 \pmod L$).
- **Galois / negation symmetry $k_i \mapsto -k_i \pmod L$**: Over $\mathbb{F}_p$ with $L \mid (p-1)$, $\omega^{-k}$ is an independent element of $\mathbb{F}_p$, not conjugate to $\omega^k$. Working in $\mathbb{F}_{p^2}$ with $p \equiv -1 \pmod L$ gives a $2\times$ grid cut at a $3\times$ multiplication penalty (net loss). Over $\mathbb{C}$, floating-point lacks the required 200-bit precision.

---

## 3. Complete Mathematical Proofs

Let
$$F(x_1, \dots, x_n) = \prod_{1 \le i < j \le n} (x_i^3 + x_i x_j + x_j^3)^2 = \sum_{\mathbf{e} \in \mathbb{Z}_{\ge 0}^n} c(\mathbf{e})\, x_1^{e_1} \cdots x_n^{e_n}.$$
Every $\mathbf{e}$ with $c(\mathbf{e}) > 0$ is the score vector of at least one valid double round-robin soccer tournament on $n$ teams (each pair plays 2 matches; each match gives $(3,0)$, $(1,1)$, or $(0,3)$).

### Theorem 1 (All-$s$ $(n-1)$-Variable DFT Identity)
Let $L \ge 1$, let $p$ be a prime with $L \mid (p-1)$, and let $\omega \in \mathbb{F}_p^\times$ have exact multiplicative order $L$. Define:
$$S_L(n) \equiv \frac{1}{L^{n-1}} \sum_{\substack{(k_1, \dots, k_n) \in \mathbb{Z}_L^n \\ k_1 + \dots + k_n \equiv 0 \pmod L}} F(\omega^{k_1}, \dots, \omega^{k_n}) \pmod p.$$
Then:
$$S_L(n) \equiv \sum_{\substack{\mathbf{e} \in \mathbb{Z}_{\ge 0}^n \\ e_1 \equiv e_2 \equiv \dots \equiv e_n \pmod L}} c(\mathbf{e}) \pmod p.$$

**Proof.** Substitute $k_n \equiv -(k_1 + \dots + k_{n-1}) \pmod L$ as $(k_1, \dots, k_{n-1})$ ranges freely over $\mathbb{Z}_L^{n-1}$. For each monomial $x_1^{e_1}\cdots x_n^{e_n}$:
$$\frac{1}{L^{n-1}} \sum_{k_1, \dots, k_{n-1} \in \mathbb{Z}_L} \omega^{\sum_{i=1}^{n-1} (e_i - e_n) k_i} = \prod_{i=1}^{n-1} \left(\frac{1}{L} \sum_{k_i \in \mathbb{Z}_L} \omega^{(e_i - e_n) k_i}\right) = \begin{cases} 1 & \text{if } e_i \equiv e_n \pmod L \ \forall i, \\ 0 & \text{otherwise.} \end{cases}$$
Summing over all $\mathbf{e}$ yields the result. (Note $L \mid (p-1) \implies \gcd(L, p) = 1$, so $L^{n-1}$ is invertible mod $p$.) $\blacksquare$

### Theorem 2 (Zero-Aliasing Threshold $L \ge 4n - 1$)
For every $n \ge 2$ and every $L \ge 4n - 1$, if $c(\mathbf{e}) > 0$ and $e_1 \equiv e_2 \equiv \dots \equiv e_n \pmod L$, then $e_1 = e_2 = \dots = e_n$. Consequently,
$$S_L(n) \equiv a(n) \pmod p \qquad \text{for all } L \ge 4n - 1.$$

**Proof.** Suppose for contradiction that $c(\mathbf{e}) > 0$ and $e_1 \equiv \dots \equiv e_n \pmod L$, but not all $e_i$ are equal. Let $m = \min_{1 \le i \le n} e_i$, $S_+ = \{i : e_i > m\}$ with $k = |S_+| \in \{1, \dots, n-1\}$, and $S_0 = \{j : e_j = m\}$ with $|S_0| = n - k \ge 1$.
Since every $i \in S_+$ satisfies $e_i > m$ and $e_i \equiv m \pmod L$, we have $e_i \ge m + L$, hence:
$$\Delta := \frac{1}{k}\sum_{i \in S_+} e_i - \frac{1}{n-k}\sum_{j \in S_0} e_j \ge (m + L) - m = L.$$
On the other hand, consider the three disjoint sets of matches in any tournament realizing $\mathbf{e}$:
1. **Inside $S_+$** ($k(k-1)$ matches): each match contributes at most $3$ total points to $S_+$, so $\frac{1}{k}\text{pts}_{\text{in}}(S_+) \le 3(k-1)$.
2. **Between $S_+$ and $S_0$** ($2k(n-k)$ matches): a win for $S_+$, draw, or win for $S_0$ contributes $\frac{3}{k}$, $\frac{1}{k} - \frac{1}{n-k}$, or $-\frac{3}{n-k}$ to $\Delta$, respectively. Since $\frac{1}{k} - \frac{1}{n-k} < \frac{3}{k}$ and $-\frac{3}{n-k} < \frac{3}{k}$, the contribution is at most $2k(n-k) \cdot \frac{3}{k} = 6(n-k)$.
3. **Inside $S_0$** ($(n-k)(n-k-1)$ matches): each match contributes at least $2$ total points to $S_0$, so $-\frac{1}{n-k}\text{pts}_{\text{in}}(S_0) \le -2(n-k-1)$.

Summing all three bounds:
$$L \le \Delta \le 3(k-1) + 6(n-k) - 2(n-k-1) = 4n - k - 1 \le 4n - 2,$$
contradicting $L \ge 4n - 1$. Thus all $e_i$ are equal (to some $s \in [2(n-1), 3(n-1)]$ automatically since $2n(n-1) \le \sum e_i = n s \le 3n(n-1)$). $\blacksquare$

### Theorem 3 (Exact Aliasing Formula at $L = 4n - 2$)
For every $n \ge 2$ and $L = 4n - 2$:
$$S_{4n-2}(n) \equiv a(n) + n \pmod p.$$

**Proof.** In the proof of Theorem 2, substituting $L = 4n - 2$ gives $4n - 2 \le 4n - k - 1$, forcing $k = 1$ and **equality in every single inequality**:
1. $S_+ = \{i_0\}$ for one of $n$ choices of $i_0 \in \{1, \dots, n\}$.
2. All $2(n-1)$ matches between $i_0$ and $S_0$ must be wins for $i_0$ (so $e_{i_0} = 6(n-1)$).
3. All $(n-1)(n-2)$ matches inside $S_0$ must be draws (so $e_j = 2(n-2)$ for every $j \ne i_0$).
Indeed, $e_{i_0} - e_j = 6(n-1) - 2(n-2) = 4n - 2 = L$, and $e_{i_0} - e_j < 2L$. Every match outcome is uniquely forced once $i_0$ is chosen, giving **exactly $n$** aliasing tournaments. $\blacksquare$

> **Verification bonus:** Running the primary CRT moduli at $L = 4n - 1$ (zero aliasing) and an independent verification prime at $L = 4n - 2$ (subtracting $n \bmod p$) simultaneously tests a different prime, a different primitive root, a different torus size, and the exactness of the aliasing threshold!

### Theorem 4 (Rigorous CRT Upper Bound on $a(n)$)
For every $n \ge 2$:
$$a(n) \le 3^{n(n-1) - \lfloor n/2 \rfloor}.$$

**Proof.** Partition $\{1, \dots, n\}$ into $r = \lfloor n/2 \rfloor$ disjoint pairs $(1,2), (3,4), \dots, (2r-1, 2r)$ (plus one leftover team if $n$ is odd). Fix the outcomes of all matches *except* the $2$ matches within each of these $r$ disjoint pairs. For each pair $(2t-1, 2t)$ independently, let $d_t$ be the score difference $e_{2t-1} - e_{2t}$ from all other matches. The $3^2 = 9$ outcomes of their two internal matches add $\Delta_t \in \{-6, -3, 0, +3, +6\}$ with respective multiplicities $(1, 2, 3, 2, 1)$. Thus for *any* fixed $d_t$, at most $3$ of the $9$ outcomes satisfy $d_t + \Delta_t = 0$. Since the $r$ pairs' internal matches are disjoint, at most $(3/9)^r = 3^{-r}$ of all $3^{n(n-1)}$ tournaments satisfy $e_1 = e_2, \dots, e_{2r-1} = e_{2r}$ (a necessary condition for all $n$ scores to be equal). Hence $a(n) \le 3^{n(n-1) - \lfloor n/2 \rfloor}$. $\blacksquare$

Consequence for 62-bit primes ($p \in [4.61 \times 10^{18}, 2^{62}-1]$, each $\approx 61.9999$ bits):
- $n = 9$: $3^{68} \approx 2^{107.78} < (2^{61.99})^2 = 2^{123.98} \implies$ **2 CRT primes** (+ 1 verify prime = 3).
- $n = 10$: $3^{85} \approx 2^{134.72} < (2^{61.99})^3 = 2^{185.97} \implies$ **3 CRT primes** (+ 1 verify prime = 4).
- $n = 11$: $3^{105} \approx 2^{166.42} < (2^{61.99})^3 = 2^{185.97} \implies$ **3 CRT primes** (+ 1 verify prime = 4).
- $n = 12$: $3^{126} \approx 2^{199.71} < (2^{61.99})^4 = 2^{247.96} \implies$ **4 CRT primes** (+ 1 verify prime = 5).

---

## 4. Implementation-Ready Algorithm Specification

### 4.1 Overview of the $H$-Stack + $T_3$ + Fused-$FW$ Architecture ($n \ge 4$)

We compute the symmetric sum over all sorted $n$-tuples $0 \le k_0 \le k_1 \le \dots \le k_{n-1} < L$ with $\sum_{i=0}^{n-1} k_i \equiv 0 \pmod L$:
$$S_L(n) = L^{-(n-1)} \sum_{\substack{0 \le k_0 \le \dots \le k_{n-1} < L \\ k_0 + \dots + k_{n-1} \equiv 0 \pmod L}} \frac{n!}{\prod_v m_v!} \prod_{0 \le i < j < n} \mathrm{table}[k_i][k_j] \pmod p,$$
where:
$$\mathrm{table}[i][j] = (\omega^{3i} + \omega^{i+j} + \omega^{3j})^2 \pmod p.$$

**Critical structural insight (why depth $n-3$ + $T_3$ is optimal):**
For $n = 12, L = 47$, the number of length-$d$ prefixes $\binom{L+d-1}{d}$ grows rapidly:
- $d = 8$: $1.04\text{B}$ prefixes ($0.055\times$ valid 12-tuples)
- $d = 9$ ($n - 3$): $6.36\text{B}$ prefixes ($0.335\times$ valid 12-tuples), of which **69.3% are pruned** before updating $H_{n-3}$, leaving only $1.95\text{B}$ kept prefixes!
- $d = 10$ ($n - 2$): $35.6\text{B}$ prefixes ($1.88\times$ valid 12-tuples — wasteful to maintain $H$ at $d = n-2$!).

Therefore, we:
1. Recurse on the first $n - 3$ elements $(k_0, \dots, k_{n-4})$, maintaining:
   - `H[d][x]` $= \prod_{i=0}^{d-1} \mathrm{table}[k_i][x]$ (in Montgomery form) for $d = 0, 1, \dots, n - 3$.
   - **Fused scalar** `FW_cur` $= \left(\frac{n!}{\prod_{v} m_v!}\right) \cdot \prod_{0 \le i < j < d} \mathrm{table}[k_i][k_j]$ (in Montgomery form), eliminating separate tracking of $F$ and $W$ and eliminating one multiply per `a`-iteration!
   - `run_len`: multiplicity of `last_k` in the current prefix.
   - `sum_k` $= (k_0 + \dots + k_{d-1}) \bmod L$.
2. At **depth $d = n - 4$** (just before choosing $k = k_{n-4}$ and updating $H_{n-3}$), apply **Exact Sum-Feasibility Pruning**:
   Let $r = (- \text{new\_sum}) \bmod L \in [0, L-1]$. The remaining 3 variables $(a, b, c) = (k_{n-3}, k_{n-2}, k_{n-1})$ satisfy $k \le a \le b \le c < L$ and $a + b + c \equiv r \pmod L$. Thus $S = a + b + c \in [3k, 3(L-1)]$.
   - Smallest feasible sum: $s_{\min} = 3k + ((r - 3k) \bmod L)$.
   - **If $s_{\min} > 3(L - 1)$: PRUNE IMMEDIATELY** (0 valid completions; skips $66.3\%$ of branches at $n=11$ and $69.3\%$ at $n=12$!).
   - Largest feasible sum: $s_{\max} = 3(L - 1) - ((3(L - 1) - r) \bmod L)$.
   - Exact active index range for $H_{n-3}$:
     $$x_{\text{lo}} = \max\big(k,\; s_{\min} - 2(L - 1)\big), \qquad x_{\text{hi}} = \min\big(L - 1,\; s_{\max} - 2k\big), \qquad a_{\max} = \lfloor s_{\max} / 3 \rfloor.$$
   - Update $H_{n-3}[x] = H_{n-4}[x] \cdot \mathrm{table}[k][x]$ **only** for $x \in [x_{\text{lo}}, x_{\text{hi}}]$.
   *(Proof of validity: $a \ge s_{\min} - (b+c) \ge s_{\min} - 2(L-1)$, $c \le s_{\max} - (a+b) \le s_{\max} - 2k$, and $3a \le a+b+c \le s_{\max} \implies a \le \lfloor s_{\max}/3 \rfloor$.)*
3. At **depth $d = n - 3$**, evaluate all valid triples $(a, b, c)$ with $k_{n-4} \le a \le b \le c < L$ and $a + b + c \equiv r \pmod L$ using the **precomputed 3D table $T_3$**:
   $$T_3[r_2][a][b] = \begin{cases} \mathrm{table}[a][b]\cdot\mathrm{table}[a][c]\cdot\mathrm{table}[b][c]\cdot 2^{-1} \pmod p & \text{if } b = c \text{ and } b \ne a, \\ \mathrm{table}[a][b]\cdot\mathrm{table}[a][c]\cdot\mathrm{table}[b][c] \pmod p & \text{otherwise,} \end{cases}$$
   where $c = (r_2 - b) \bmod L$.
   For each $a \in [x_{\text{lo}}, a_{\max}]$, set $r_2 = (r - a) \bmod L$. All valid pairs $(b, c)$ with $a \le b \le c < L$ and $b + c \equiv r_2 \pmod L$ partition into **three disjoint sets**:
   - **Boundary case $b = a$**: $c_{\text{eq}} = (r_2 - a) \bmod L$, valid iff $c_{\text{eq}} \ge a$.
     - If $c_{\text{eq}} = a$ ($a = b = c$): extra multinomial factor is $\mathrm{invPair}[\text{run}_a] = ((\text{run}_a+1)(\text{run}_a+2))^{-1}$.
     - If $c_{\text{eq}} > a$ ($a = b < c$): extra multinomial factor is $\mathrm{inv}[\text{run}_a + 1]$.
     - Adds $H[a]\cdot H[c_{\text{eq}}] \cdot T_3[r_2][a][a] \cdot \text{invFactor}$ to `acc`.
   - **Range A ($a < b \le c < L$ with $b + c = r_2$)**:
     $b \in [a + 1, \lfloor r_2 / 2 \rfloor]$, $c = r_2 - b$ (starts at $r_2 - a - 1$, decrements by 1).
   - **Range B ($a < b \le c < L$ with $b + c = r_2 + L$)**:
     $b \in [\max(a + 1, r_2 + 1), \lfloor (r_2 + L) / 2 \rfloor]$, $c = r_2 + L - b$ (starts at $r_2 + L - \text{lo}_2$, decrements by 1).

   Because $b > a \ge m$ in Ranges A and B, both $b$ and $c$ are strictly new values (never in the prefix); when $b < c$ the relative weight is $1$, and when $b = c$ the relative weight $2^{-1}$ is **already baked into $T_3[r_2][a][b]$**! Thus both loops are **100% branchless**:
   ```java
   for (int b = lo, c = startC; b <= hi; b++, c--) {
       long hb_hc = mod.mul(H[b], H[c]);
       acc = mod.add(acc, mod.mul(hb_hc, T_row[b]));
   }
   ```
   Finally, multiply `acc` by `FW_a` **once** per $a$-iteration and add to `threadTotal`!

### 4.2 Exact Data Structures & Memory Footprint (Montgomery Form Throughout)

Keep **every** value (`table`, `T3`, `H_stack`, `inv`, `invPair`, `FW`, `acc`, `threadTotal`) in Montgomery form (`x * R mod p`) throughout the entire DFS. Convert `fromMont` **once** at the very end!

- `long[][] table = new long[L][L]` (or flattened `long[L * L]`): $47^2 \times 8 = 17.7\text{ KB}$.
- `long[] T3 = new long[L * L * L]` (flattened as `((r2 * L) + a) * L + b` for cache locality, or `long[L][L][L]` where `T_row = T3[r2][a]` is a direct `long[]` reference!): $47^3 \times 8 = 830.6\text{ KB}$ (read-only, shared across all 12 threads, fits 100% in 16 MB L3 cache).
- `long[] inv = new long[n + 2]`: `inv[i] = toMont(i^{-1} mod p)` for $1 \le i \le n + 1$.
- `long[] invPair = new long[n + 1]`: `invPair[r] = toMont(((r+1)(r+2))^{-1} mod p)` for $0 \le r \le n - 1$.
- Per-thread scratch: `long[][] H = new long[n - 2][L]`: $10 \times 47 \times 8 = 3.76\text{ KB}$ per thread ($45\text{ KB}$ across 12 threads, fits 100% in L1 cache!).
- **Total RAM:** $< 1.0\text{ MB}$ across all 12 threads!

### 4.3 Exact Pseudocode (Java 17 / `Mod64`)

#### Precomputation (per prime $p$ with $L \mid (p - 1)$)
```java
// 1. Find primitive L-th root of unity w mod p (order exactly L)
// 2. wp[0..L-1] = w^i mod p (standard form)
// 3. table[i][j] = toMont(((wp[(3*i)%L] + wp[(i+j)%L] + wp[(3*j)%L])^2) % p)
// 4. inv[i] = toMont(modPow(i, p - 2, p)) for i = 1..n+1
//    invPair[r] = mod.mul(inv[r + 1], inv[r + 2]) for r = 0..n-1
// 5. Build T3[r2][a][b] (in Montgomery form):
for (int r2 = 0; r2 < L; r2++) {
    for (int a = 0; a < L; a++) {
        long[] ta = table[a];
        long[] row = T3[r2][a];
        for (int b = 0; b < L; b++) {
            int c = r2 - b; if (c < 0) c += L;
            long v = mod.mul(mod.mul(ta[b], ta[c]), table[b][c]);
            if (b == c && b != a) v = mod.mul(v, inv[2]);
            row[b] = v;
        }
    }
}
```

#### Base Cases ($n = 1, 2, 3$)
- $n = 1$: return `1 % p`.
- $n = 2$: sum over $0 \le k_1 \le k_2 < L$ with $k_1 + k_2 \equiv 0 \pmod L$, mult $= (k_1 == k_2 ? 1 : 2)$, multiply by $L^{-1} \bmod p$.
- $n = 3$: sum over $0 \le a \le b \le c < L$ with $a + b + c \equiv 0 \pmod L$, mult $= (a==c ? 1 : (a==b || b==c ? 3 : 6))$, multiply by $L^{-2} \bmod p$.

#### General Case ($n \ge 4$) — Parallel Work Decomposition at Depth 3 (or Depth 2 for $n=4, 5$)
For $n \ge 6$:
1. Pre-enumerate all depth-3 prefixes `(k0, k1, k2)` with $0 \le k_0 \le k_1 \le k_2 < L$:
   - $n = 9$ ($L=35$): $7{,}770$ tasks
   - $n = 10$ ($L=39$): $10{,}660$ tasks
   - $n = 11$ ($L=43$): $14{,}190$ tasks
   - $n = 12$ ($L=47$): $18{,}424$ tasks (largest task `(0,0,0)` is only $0.75\%$ of total work!)
2. Order tasks by ascending `k2` (largest subtrees first!) and dispatch dynamically using `AtomicInteger nextTask`.
3. Each worker thread initializes its own private `H[3][L]` from `(k0, k1, k2)`:
   - `H[3][x] = table[k0][x] * table[k1][x] * table[k2][x]` for $x \in [k_2, L-1]$.
   - `FW_3 = toMont(n!) * table[k0][k1] * table[k0][k2] * table[k1][k2] * invMult(k0, k1, k2)`
     (where `invMult` is `inv[6]` if $k_0=k_1=k_2$, `inv[2]` if $k_0=k_1$ or $k_1=k_2$, else `1`).
   - `run_3` $= (k_0 == k_2 ? 3 : (k_1 == k_2 ? 2 : 1))$.
   - `sum_3` $= (k_0 + k_1 + k_2) \bmod L$.
   - Calls `dfs(3, k2, run_3, sum_3, FW_3)`!
   *(Note: for $n = 6$, depth 3 IS `n - 3`, so initialize `x_lo, a_max` or split at depth 2 for $n \le 6$.)*
4. Inside `dfs(depth, lastK, runLen, sumK, FW_cur, xLo, aMax)`:
   - **If `depth == n - 3`** (leaf handler):
     ```java
     final long[] H = H_stack[depth];
     final int r = (sumK == 0) ? 0 : (L - sumK);
     final int m = lastK;
     for (int a = xLo; a <= aMax; a++) {
         int r2 = r - a; if (r2 < 0) r2 += L;
         int cEq = r2 - a; if (cEq < 0) cEq += L;
         boolean hasEq = (cEq >= a);
         int hi1 = r2 >>> 1;
         boolean hasA = (a + 1 <= hi1);
         int lo2 = (a >= r2) ? (a + 1) : (r2 + 1);
         int hi2 = (r2 + L) >>> 1;
         boolean hasB = (lo2 <= hi2);
         if (!hasEq && !hasA && !hasB) continue;

         int runA;
         long FW_a;
         if (a == m) {
             runA = runLen + 1;
             FW_a = mod.mul(mod.mul(FW_cur, H[a]), inv[runA]);
         } else {
             runA = 1;
             FW_a = mod.mul(FW_cur, H[a]);
         }
         final long[] T_row = T3[r2][a];
         long acc = 0L; // 0 is identical in Montgomery and standard form

         if (hasEq) {
             long invF = (cEq == a) ? invPair[runA] : inv[runA + 1];
             long term = mod.mul(mod.mul(H[a], H[cEq]), mod.mul(T_row[a], invF));
             acc = term;
         }
         if (hasA) {
             for (int b = a + 1, c = r2 - (a + 1); b <= hi1; b++, c--) {
                 acc = mod.add(acc, mod.mul(mod.mul(H[b], H[c]), T_row[b]));
             }
         }
         if (hasB) {
             for (int b = lo2, c = r2 + L - lo2; b <= hi2; b++, c--) {
                 acc = mod.add(acc, mod.mul(mod.mul(H[b], H[c]), T_row[b]));
             }
         }
         localTotal = mod.add(localTotal, mod.mul(FW_a, acc));
     }
     return;
     ```
   - **If `depth < n - 3`** (internal node):
     ```java
     final long[] H_prev = H_stack[depth];
     final long[] H_next = H_stack[depth + 1];
     final boolean isLastBeforeLeaf = (depth == n - 4);
     for (int k = lastK; k < L; k++) {
         int newSum = sumK + k; if (newSum >= L) newSum -= L;
         int cXlo = k, cXhi = L - 1, cAmax = 0;
         if (isLastBeforeLeaf) {
             int r = (newSum == 0) ? 0 : (L - newSum);
             int rem = (3 * k) % L;
             int diff = r - rem; if (diff < 0) diff += L;
             int sMin = 3 * k + diff;
             if (sMin > 3 * (L - 1)) continue; // PRUNE!
             int remMax = (3 * (L - 1)) % L;
             int dMax = remMax - r; if (dMax < 0) dMax += L;
             int sMax = 3 * (L - 1) - dMax;
             int tmpLo = sMin - 2 * (L - 1);
             cXlo = (tmpLo > k) ? tmpLo : k;
             int tmpHi = sMax - 2 * k;
             cXhi = (tmpHi < L - 1) ? tmpHi : (L - 1);
             cAmax = sMax / 3;
         }
         int newRun;
         long newFW;
         if (k == lastK) { // Note: depth >= 1 always here when splitting at depth >= 1
             newRun = runLen + 1;
             newFW = mod.mul(mod.mul(FW_cur, H_prev[k]), inv[newRun]);
         } else {
             newRun = 1;
             newFW = mod.mul(FW_cur, H_prev[k]);
         }
         final long[] tk = table[k];
         for (int x = cXlo; x <= cXhi; x++) {
             H_next[x] = mod.mul(H_prev[x], tk[x]);
         }
         dfs(depth + 1, k, newRun, newSum, newFW, cXlo, cAmax);
     }
     ```
5. **Final reduction:**
   Sum all threads' `localTotal` modulo $p$, multiply by `toMont(modPow(modPow(L, n - 1, p), p - 2, p))`, and call `fromMont`.
   - If $L = 4n - 1$: result is $a(n) \bmod p$.
   - If $L = 4n - 2$: subtract $n \bmod p$ to obtain $a(n) \bmod p$.

### 4.4 Micro-Optimization Note (`Mod64` vs `Mod32`)
- **Primary recommendation: `Mod64` (62-bit signed Montgomery via `Math.multiplyHigh`).**
  Needs only $3+1$ primes for $n=11$ and $4+1$ primes for $n=12$, has zero accumulator overflow risk, and already achieves **3.85 Gops/s** on this machine (giving ~8s for $n=11$ and ~105s for $n=12$).
- **Optional micro-optimization for `@solver`:** In the `hasA` / `hasB` inner loops, consider 2-way unrolling or precomputing `int rem3k = (3*k) % L` as a small `L`-element lookup table `int[] mod3 = new int[L]` to eliminate `% L` at `depth == n - 4`. Also check whether `Mod32` with 28-bit primes ($p < 4.4 \times 10^8$, lazy `long` accumulation over $\le 23$ terms without reduction) beats `Mod64` on $n=10$; however `Mod32` needs $1.75\times$ more primes (7 for $n=11$, 8 for $n=12$), so `Mod64` is likely faster and much simpler.

---

## 5. Exact 62-bit Prime Sets & Checkpointing Plan

All primes below are deterministic Miller-Rabin verified $< 2^{62}$ with $L \mid (p - 1)$:

### $n = 9$ (2 CRT primes + 1 verify prime; $3^{68} < 2^{107.8}$)
- **$L = 35$ ($4n-1$, zero alias):**
  - `p1 = 4611686018427387761`
  - `p2 = 4611686018427387271`
  - `p_verify_L35 = 4611686018427387131`
- **$L = 34$ ($4n-2$, subtract $9$):**
  - `p_verify_L34 = 4611686018427387127`

### $n = 10$ (3 CRT primes + 1 verify prime; $3^{85} < 2^{134.8}$)
- **$L = 39$ ($4n-1$, zero alias):**
  - `p1 = 4611686018427386887`
  - `p2 = 4611686018427385717`
  - `p3 = 4611686018427385483`
  - `p_verify_L39 = 4611686018427382987`
- **$L = 38$ ($4n-2$, subtract $10$):**
  - `p_verify_L38 = 4611686018427387421`

### $n = 11$ (3 CRT primes + 1 verify prime; $3^{105} < 2^{166.5}$)
- **$L = 43$ ($4n-1$, zero alias):**
  - `p1 = 4611686018427386981`
  - `p2 = 4611686018427386551`
  - `p3 = 4611686018427386207`
  - `p_verify_L43 = 4611686018427383971`
- **$L = 42$ ($4n-2$, subtract $11$):**
  - `p_verify_L42 = 4611686018427387817`

### $n = 12$ (4 CRT primes + 1 verify prime; $3^{126} < 2^{199.8}$)
- **$L = 47$ ($4n-1$, zero alias):**
  - `p1 = 4611686018427387323`
  - `p2 = 4611686018427385537`
  - `p3 = 4611686018427383657`
  - `p4 = 4611686018427381307`
  - `p_verify_L47 = 4611686018427375479`
- **$L = 46$ ($4n-2$, subtract $12$):**
  - `p_verify_L46 = 4611686018427387409`

> **Note:** `@solver` may optionally compute the primary CRT primes at $L = 4n - 2$ (19% faster, subtracting $n \bmod p$) and verify at $L = 4n - 1$ (or vice versa). Using **both** $L = 4n - 1$ and $L = 4n - 2$ across the CRT + verification primes gives maximum mathematical confidence!

---

## 6. Prototype Verification Results

All prototypes live in `proto/`:
- `proto/reference_t3.py`: Clean reference implementation of the exact fused-$FW$ $T_3$ algorithm specified above.
- `proto/final_verify_and_stats.py`: Exact analytic op-count DP and verification across $n = 2 \dots 8$.
- `proto/test_direct_dft.py`: Full CRT reconstruction for $n = 2 \dots 7$, exact verification on $n = 8$, and empirical verification of the aliasing threshold ($L = 4n-2$ gives exact error $+n$; $L = 4n-1$ and $L = 4n$ give exact error $0$).
- `proto/compare_splits.py`, `proto/lattice_analysis.py`, `proto/count_ga.py`: Complete quantitative comparison against meet-in-the-middle splits and $\Lambda'(L_1, L_2)$ lattices.

Verified exact agreement with OEIS A380592 for **all $n = 1 \dots 8$** on both $L = 4n - 1$ and $L = 4n - 2$ (subtracting $n$).
