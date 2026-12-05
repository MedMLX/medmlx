; Run with z3. Each UNSAT result rules out a violation of the stated property.
; Ranges are half-open. Inference pads each image axis to at least the ROI and
; uses a positive step no larger than that ROI.
(set-logic ALL)
(set-option :produce-models true)

(declare-const size Int)
(declare-const roi Int)
(declare-const step Int)
(define-fun edge () Int (- size roi))
(assert (and (<= 1 roi size) (<= 1 step roi)))

; For edge = q*step + r, 0 <= r < step, the last grid index is
; q when r = 0 and q + 1 otherwise. Write its position using r so
; the proof stays in linear integer arithmetic.
(declare-const r Int)
(assert (and (<= 0 r edge) (< r step)))
(define-fun last-grid () Int (ite (= r 0) edge (+ (- edge r) step)))
(echo "Ceiling reaches the edge and is the first grid position to do so")
(push)
(assert (not (and (>= last-grid edge) (< (- last-grid step) edge) (< last-grid size))))
(check-sat)
(pop)

(define-fun clamp ((grid Int)) Int (ite (< grid edge) grid edge))
(declare-const grid Int)
(echo "Windows start at zero, end at the image boundary, and stay inside")
(push)
(assert (>= grid 0))
(assert (not (and (= (clamp 0) 0) (= (+ (clamp last-grid) roi) size)
                  (<= 0 (clamp grid)) (<= (+ (clamp grid) roi) size))))
(check-sat)
(pop)

(echo "Consecutive windows strictly advance with no uncovered gap")
(push)
(assert (and (<= 0 grid) (< grid edge)))
(assert (not (< grid (clamp (+ grid step)) (+ grid roi 1))))
(check-sat)
(pop)

; Unique starts and stops let each axis accumulate +1 at the start and -1 at
; the stop. Summing this identity telescopes to exact per-axis coverage. The
; full grid is a Cartesian product, and a voxel belongs to a window exactly
; when it belongs to its interval along every axis. Its count is the product
; of those axis counts. Coverage and equality of the sum of window volumes
; with the image volume imply every voxel has count one.
(declare-const start Int)
(declare-const x Int)
(define-fun stop () Int (+ start roi))
(define-fun member ((v Int)) Int (ite (and (<= start v) (< v stop)) 1 0))
(echo "Coverage changes only at a window's start and stop")
(push)
(assert (not (= (- (member x) (member (- x 1)))
                (- (ite (= x start) 1 0) (ite (= x stop) 1 0)))))
(check-sat)
(pop)

; Before the limit every integer is representable. At the limit, +1 is a
; midpoint that rounds back to the even significand. Induction gives
; min(number of additions, 2**precision) under round-to-nearest-even.
(define-fun half ((n (_ BitVec 12))) (_ FloatingPoint 5 11)
  ((_ to_fp_unsigned 5 11) RNE n))
(declare-const n (_ BitVec 12))
(echo "Float16 unit-weight accumulation is exact up to 2048 and stalls there")
(push)
(assert (or (and (bvult n #x800)
                 (not (fp.eq (fp.add RNE (half n) (half #x001))
                             (half (bvadd n #x001)))))
            (not (fp.eq (fp.add RNE (half #x800) (half #x001)) (half #x800)))))
(check-sat)
(pop)

; The public grid helper also accepts a step larger than the ROI. For
; size 6, ROI 2, step 3, it emits [0,2), [3,5), [4,6). The combined
; window length is 6, yet the helper leaves a gap at voxel 2.
(echo "Counterexample to inferring coverage from equal volumes alone")
(declare-const voxel Int)
(assert (and (<= 0 voxel) (< voxel 6)
             (not (< voxel 2)) (not (and (<= 3 voxel) (< voxel 5)))
             (not (and (<= 4 voxel) (< voxel 6)))))
(check-sat)
(get-value (voxel))
