# Theory notes — forgetting in fast-weight memories

Memory update (gated delta rule; DeltaNet: α=1; linear attention: replace by S ← S + v kᵀ):

    S_t = α_t S_{t-1} (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ ,   ‖k_t‖ = 1,   readout ŷ = S q.

Write A_t := α_t (I − β_t k_t k_tᵀ) (symmetric) and Φ_{t→T} := A_{t+1} ⋯ A_T. Then
S_T = Σ_{t≤T} β_t v_t k_tᵀ Φ_{t→T} and the readout of a stored key k_τ is

    S_T k_τ = Σ_t β_t v_t c_t ,   c_t := k_tᵀ Φ_{t→T} k_τ .

## Assumptions (A)
Keys i.i.d. uniform on S^{d−1} (d = key dimension); values i.i.d., zero mean, E v vᵀ = (V/d_v) I,
independent of keys. Constant gates α, β unless stated. Normalise errors by V.

## Lemma 1 (isotropic moments)
For k uniform on the unit sphere of an r-dim subspace with projector P:
E[kkᵀ] = P/r;  E[kkᵀ X kkᵀ] = (P X P + P Xᵀ P + tr(P X) P) / (r(r+2)).
Hence E[(I−βkkᵀ)(I−βkkᵀ)] = I − (β(2−β)/r) P  and  E[I − βkkᵀ] = I − (β/r)P.

## Theorem 1 (single-stream forgetting law)
Under (A) with stationary past, the signal coefficient and crosstalk of an item read m steps
after writing are (mean exact; second moment to leading order in 1/d):

    a(m) = β p^m,            p := α(1 − β/d)
    n(m) = β² / (d(1−q)) · [ 1 − q^m + α² ((1−β)² p^{2m} + q^m − p^{2m}) ],   q := α²(1 − β(2−β)/d)
    SNR(m) = a(m)² / n(m).

Corollaries.
(a) DeltaNet (α=1): SNR(m) ≈ β(2−β) / (e^{2βm/d} − β(2−β)); for β=1, SNR(m) = 1/(e^{2m/d} − 1).
    Memory span m*(SNR=1) = (d/(2β)) ln(1 + β(2−β)) → 0.35 d at β=1. Forgetting is a function of
    the lag m only (recency), measured in units of d/β.
(b) Linear attention: a=1, n=(N−1)/d ⇒ SNR = d/(N−1): independent of lag, dependent on total load N.
(c) SNR depends on the key dimension d only, not on d_v ⇒ at a fixed state budget d·d_v, wider keys
    give proportionally longer spans ("wide keys, narrow values").
(d) Stability–plasticity in β: SNR(0) = β(2−β)/(1−β)² increases with β while the decay rate 2β/d of
    the signal increases with β ⇒ the optimal β*(m) decreases with the lag at which recall is needed.
(e) Decay: 1−q ≈ 2(1−α) + β(2−β)/d, so decay lowers the stationary crosstalk (helps recent recall)
    but adds a factor α^{2m} to the signal (hurts old recall). Decay is *unselective*: unlike the delta
    term it erases directions no new key touches.

Proof sketch. Signal: E c_τ = k_τᵀ E[Φ] k_τ = p^m by independence and Lemma 1. Future crosstalk
(t>τ): E c_t² = E k_τᵀ Φᵀ k_t k_tᵀ Φ k_τ = (1/d) E‖Φ_{t→T} k_τ‖² = q^{T−t}/d (Lemma 1, X ∝ I is
invariant). Sum the geometric series. Past crosstalk (t<τ): the factor A_τ maps the surviving vector
w = Φ_{τ→T}k_τ ≈ s k_τ + w_⊥ to α((1−β)s k_τ + w_⊥); thereafter isotropic contraction by q.
Validated by Monte-Carlo (d=64, 4000 trials) within 1–2% for all (α,β) tested (results/theory_sim.json).

## Proposition 2 (forgetting clock, data-dependent gates)
With time-varying gates, replace p^m → Π_{t∈(τ,T]} α_t(1−β_t/d) and q^m → Π α_t²(1−β_t(2−β_t)/d).
To first order, the log-signal decays at rate Σ_t [−log α_t + β_t/d]: forgetting is driven by the
cumulative *write mass* Σβ_t(2−β_t)/d and *decay mass* Σ −2 log α_t of intervening tokens, not by token
count. Tokens with β_t ≈ 0 and α_t ≈ 1 are free.

## Theorem 3 (two segments; subspace overlap and target conflict)
Segment i: keys uniform on r-dim U_i, targets v = W_i k with W_i Gaussian, Corr(W_1,W_2)=ρ; U_1, U_2
with principal-angle cosines c_1..c_r. After learning segment 1 then segment 2 to convergence with the
delta rule (α=1, any β∈(0,2)), the forgetting of segment 1 (normalised) is

    F_∞ = (1/r) Σ_i [ c_i² + c_i⁴ (1 − 2ρ) ].

Proof: the delta rule leaves S(I−P_2) unchanged and drives S P_2 → W_2 P_2, so S_∞ = W_2P_2 + W_1P_1(I−P_2);
compute E‖(S_∞−W_1)P_1‖²_F/r with tr(P_1P_2P_1)=Σc_i², tr((P_1P_2)²P_1… )=Σc_i⁴.
Corollary (intermediate similarity is worst): if one similarity λ controls both overlap and agreement
(c²=λ, ρ=λ), F_∞ = λ + λ² − 2λ³, maximised at λ* = (1+√7)/6 ≈ 0.61, zero at λ=0 and λ=1.
Finite segment lengths and decay: exact second-moment recursion on the 2×2 principal-angle blocks
(code/segment_theory.py::moment_theory), matching Monte-Carlo to <0.003.

Decay phase map (from the recursion): decay improves plasticity only when the new segment is short
(L_2 β/r ≲ 1) and conflicting, always at the cost of extra forgetting of segment 1; for long segments
decay hurts both old and new segments (it shrinks the fixed point on U_2 by κ = (β/r)/(1−α+αβ/r)).
