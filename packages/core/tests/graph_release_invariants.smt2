; Run with z3. Project the release plan's sets onto one arbitrary tensor ID.
; Graph validation ensures an operand's producer precedes its consumers.
; At each reverse step, needed-later means this ID is an output or was
; mentioned (produced or consumed) in the already visited suffix.
(set-logic QF_LIA)

(declare-const output Bool)
(declare-const mentioned-later Bool)
(declare-const mentioned-here Bool)
(declare-const releases-later Int)
(define-fun needed-later () Bool (or output mentioned-later))
(define-fun release-here () Bool (and mentioned-here (not needed-later)))
(define-fun releases () Int (+ releases-later (ite release-here 1 0)))
(define-fun expected-releases ((seen Bool)) Int (ite (and seen (not output)) 1 0))

(echo "An output or a value mentioned later cannot be released here")
(push)
(assert (and needed-later release-here))
(check-sat)
(pop)

; The empty suffix has no mentions or releases. The induction step shows
; that expanding the suffix preserves exactly one release per mentioned
; non-output ID, at its last mention in forward execution.
(echo "The reverse step preserves exactly one release for each non-output ID")
(push)
(assert (= releases-later (expected-releases mentioned-later)))
(assert (not (= releases (expected-releases (or mentioned-here mentioned-later)))))
(check-sat)
(pop)
