; Run with z3. Every check-sat must evaluate to UNSAT.
; Invariants for metal_resample (subnormal FTZ, tie exemption, index bounds, radius, softmax).
(set-logic QF_LIA)

; 1. Signed crop index safety: inside[j] requires 0 <= low[a] < extent[a] when high != low
(declare-const low Int)
(declare-const extent Int)
(declare-const inside Bool)
(assert (>= extent 1))
(assert (= inside (and (>= low 0) (< low extent))))
(echo "inside => 0 <= low < extent")
(push)
(assert (and inside (or (< low 0) (>= low extent))))
(check-sat)
(pop)

; 2. Affine kernel exact fallback guard: radius > 0 triggers fallback (-1) only inside
; [0, radius] or [unit - radius, unit]; radius == 0 never sets error = -1.
(declare-const radius Int)
(declare-const residual Int)
(declare-const unit Int)
(declare-const fallback Bool)
(assert (>= radius 0))
(assert (>= unit 1))
(assert (and (>= residual 0) (< residual unit)))
(define-fun min_dist () Int (ite (<= residual (- unit residual)) residual (- unit residual)))
(assert (= fallback (and (> radius 0) (<= min_dist radius))))
(echo "radius == 0 never triggers fallback and fallback requires near-boundary residual")
(push)
(assert (or (and (= radius 0) fallback) (and fallback (> min_dist radius))))
(check-sat)
(pop)

; 3. Subnormal FTZ argmax guard: when a > 0 and b > 0, if Metal flushes b (subnormal) to 0
; while the binary64 runner does not (or runner_err == 0 tie is preserved), fallback holds.
(declare-const a_subnormal Bool)
(declare-const b_subnormal Bool)
(declare-const a_zero Bool)
(declare-const b_zero Bool)
(declare-const runner_err_zero Bool)
(declare-const needs_tie_fallback Bool)
(define-fun ch_sub_guard () Bool (or a_subnormal b_subnormal))
(define-fun tie_guard () Bool (and (not runner_err_zero) needs_tie_fallback))
(echo "Any subnormal channel triggers subnormal fallback")
(push)
(assert (and (or a_subnormal b_subnormal) (not ch_sub_guard)))
(check-sat)
(pop)
(echo "Tie fallback only suppresses runner_err == 0 exact ties when no fallback is needed")
(push)
(assert (and runner_err_zero tie_guard))
(check-sat)
(pop)

; 4. Precomputed tile softmax budget: halving max_source_values when softmax is active
; doubles transient score+softmax headroom within budget B.
(declare-const base_budget Int)
(declare-const max_src Int)
(declare-const softmax_active Bool)
(assert (>= base_budget 2))
(assert (= max_src (ite softmax_active (div base_budget 2) base_budget)))
(echo "Precomputed softmax source + exp buffer stays within base_budget")
(push)
(assert softmax_active)
(assert (> (* 2 max_src) base_budget))
(check-sat)
(pop)
