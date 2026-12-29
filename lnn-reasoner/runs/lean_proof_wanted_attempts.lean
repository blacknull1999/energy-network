import Mathlib
set_option maxHeartbeats 400000
open Matrix CartanMatrix

-- Matrix.det_map' with the reasoner's top-8 premises (simple tactic script)
example {K m F : Type*} [Field K] [Fintype m] [DecidableEq m] [FunLike F (Matrix m m K) (Matrix m m K)] [AlgHomClass F K _ _] (f : F) (x : Matrix m m K) : (f x).det = x.det := by
  first
    | (simp [Matrix.det_map, Matrix.map_mul, Matrix.kroneckerMap_diagonal_right, Matrix.submatrix_mul_equiv, Matrix.det_reindex_self, Matrix.det_unique, Matrix.trace_map, Matrix.one_mul]; done)
    | exact Matrix.det_map f x
    | (apply Matrix.det_map; done)

-- Matrix.trace_map'
example {K m F : Type*} [Field K] [Fintype m] [DecidableEq m] [FunLike F (Matrix m m K) (Matrix m m K)] [AlgHomClass F K _ _] (f : F) (x : Matrix m m K) : (f x).trace = x.trace := by
  first
    | (simp [Matrix.map_mul, Matrix.trace_map, Matrix.det_map]; done)
    | exact Matrix.trace_map f x

-- CartanMatrix.E₆_det
example : E₆.det = 3 := by
  first
    | (simp [Matrix.det_mul, Matrix.det_transpose]; done)
    | decide
