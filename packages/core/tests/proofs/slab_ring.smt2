; Run with z3. Every check-sat must evaluate to UNSAT.
; Invariants for slab tiling partition across depth D > 0.
(set-logic QF_NIA)

(declare-const D Int)
(declare-const slab Int)
(declare-const start Int)
(declare-const depth Int)
(assert (>= D 1))
(assert (>= slab 1))
(assert (and (>= start 0) (< start D) (= (mod start slab) 0)))
(assert (= depth (ite (< slab (- D start)) slab (- D start))))

(echo "Slab depth is strictly positive and at most slab")
(push)
(assert (or (<= depth 0) (> depth slab)))
(check-sat)
(pop)

(echo "Slab interval [start, start + depth) stays inside [0, D]")
(push)
(assert (> (+ start depth) D))
(check-sat)
(pop)

(echo "Adjacent slabs meet without gap or overlap")
(declare-const next_start Int)
(assert (= next_start (+ start depth)))
(push)
(assert (and (< (+ start slab) D) (not (= next_start (+ start slab)))))
(check-sat)
(pop)
