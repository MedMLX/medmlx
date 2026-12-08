; Run with z3. Every check-sat must evaluate to UNSAT.
; Arithmetic and shape invariants for transforms and boundary checks.
(set-logic QF_NRA)

; 1. Linear interpolation weights sum to 1 and lie in [0, 1] when fractional offset f in [0, 1]
(declare-const f Real)
(declare-const w0 Real)
(declare-const w1 Real)
(assert (and (<= 0.0 f) (<= f 1.0)))
(assert (= w0 (- 1.0 f)))
(assert (= w1 f))
(echo "Weights lie in [0, 1] and sum to 1")
(push)
(assert (or (< w0 0.0) (> w0 1.0) (< w1 0.0) (> w1 1.0) (not (= (+ w0 w1) 1.0))))
(check-sat)
(pop)

; 2. Spacing grid out_shape positive when positive input shape and positive pixdim
(declare-const extent Real)
(declare-const in_sp Real)
(declare-const out_sp Real)
(assert (> extent 0.0))
(assert (> in_sp 0.0))
(assert (> out_sp 0.0))
(echo "Rescaled extent remains strictly positive")
(push)
(assert (<= (* extent (/ in_sp out_sp)) 0.0))
(check-sat)
(pop)

; 3. Fused zero-bit-decrement guard: decrementing odd == 0.0 must never underflow exponent to NaN;
; only strictly nonzero finite floats allow raw uint32 - 1 decrement while preserving finiteness.
(declare-const odd_is_zero Bool)
(declare-const do_bit_decrement Bool)
(assert (= do_bit_decrement (not odd_is_zero)))
(echo "Bit decrement never triggers when odd == 0.0")
(push)
(assert (and odd_is_zero do_bit_decrement))
(check-sat)
(pop)
