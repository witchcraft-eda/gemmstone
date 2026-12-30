//! Decoupled `(P, I)` Compressed Sparse Row (`CSR`) storage enabling 64-bit major row pointers
//! (`P = u64` or `usize`, supporting `> 4B` nonzeros) paired with compact 32-bit minor column
//! indices (`I = u32`) at half index memory bandwidth.
#![forbid(unsafe_code)]

use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::spmv::{spmm_csr_decoupled_with_executor, spmv_csr_decoupled_with_executor};
use gemmstone_core::{
    Accum, ConjTrans, Executor, KernelScalar, LinOp, MatrixView, MatrixViewMut, MemStack,
    SolveError, StructureError, VectorView, VectorViewMut,
};
use std::sync::Arc;

/// Validated CSR sparsity pattern with independently chosen major pointer type `P` (e.g. `u64` or
/// `usize`) and minor column index type `I` (e.g. `u32`).
///
/// Enforces strictly sorted, duplicate-free column indices within each row and monotone row
/// pointers starting at `0` and ending at `indices.len()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsrPattern<P: SparseIndex = usize, I: SparseIndex = usize> {
    nrows: usize,
    ncols: usize,
    ptrs: Arc<[P]>,
    indices: Arc<[I]>,
}

impl<P: SparseIndex, I: SparseIndex> CsrPattern<P, I> {
    /// Validate and construct a decoupled `(P, I)` CSR pattern.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError`] if pointer lengths, monotonicity, column bounds, or duplicate /
    /// unsorted column ordering constraints are violated.
    pub fn new(
        nrows: usize,
        ncols: usize,
        ptrs: Vec<P>,
        indices: Vec<I>,
    ) -> Result<Self, StructureError> {
        if ptrs.len() != nrows.saturating_add(1) {
            return Err(StructureError::InvalidPointerLength {
                expected: nrows.saturating_add(1),
                actual: ptrs.len(),
            });
        }

        let nnz = indices.len();

        if nrows > P::MAX_USIZE || nnz > P::MAX_USIZE || ncols > I::MAX_USIZE {
            return Err(StructureError::IndexOverflow);
        }

        let first = ptrs[0]
            .try_to_usize()
            .ok_or(StructureError::IndexOverflow)?;

        if first != 0 {
            return Err(StructureError::FirstPointerNotZero { actual: first });
        }

        let mut prev_ptr = 0usize;

        for (r, &p) in ptrs.iter().enumerate().skip(1) {
            let cur = p.try_to_usize().ok_or(StructureError::IndexOverflow)?;

            if cur < prev_ptr {
                return Err(StructureError::NonMonotonicPointers {
                    lane: r - 1,
                    prev: prev_ptr,
                    next: cur,
                });
            }

            if cur > nnz {
                return Err(StructureError::PointerIndexMismatch {
                    ptr_nnz: cur,
                    indices_len: nnz,
                });
            }

            let mut prev_col: Option<usize> = None;

            for &col_raw in &indices[prev_ptr..cur] {
                let col = col_raw
                    .try_to_usize()
                    .ok_or(StructureError::IndexOverflow)?;

                if col >= ncols {
                    return Err(StructureError::IndexOutOfBounds {
                        index: col,
                        bound: ncols,
                    });
                }

                if let Some(pcol) = prev_col {
                    if col == pcol {
                        return Err(StructureError::DuplicateIndex {
                            lane: r - 1,
                            index: col,
                        });
                    }

                    if col < pcol {
                        return Err(StructureError::UnsortedIndices { lane: r - 1 });
                    }
                }

                prev_col = Some(col);
            }

            prev_ptr = cur;
        }

        if prev_ptr != nnz {
            return Err(StructureError::PointerIndexMismatch {
                ptr_nnz: prev_ptr,
                indices_len: nnz,
            });
        }

        Ok(Self {
            nrows,
            ncols,
            ptrs: Arc::from(ptrs),
            indices: Arc::from(indices),
        })
    }

    /// Convert a standard CSC or CSR [`CompressedPattern<Isrc>`] into a decoupled `(P, I)`
    /// [`CsrPattern<P, I>`].
    ///
    /// # Errors
    ///
    /// Returns [`StructureError`] if any pointer or index overflows `P` or `I`.
    pub fn from_compressed_pattern<Isrc: SparseIndex>(
        pattern: &CompressedPattern<Isrc>,
    ) -> Result<Self, StructureError> {
        let nrows = pattern.nrows();
        let ncols = pattern.ncols();
        let nnz = pattern.nnz();

        if pattern.major() == Major::Col {
            let mut counts = vec![0usize; nrows];

            for &r in pattern.indices() {
                counts[r.to_usize()] += 1;
            }

            let mut ptrs_u = vec![0usize; nrows + 1];

            for r in 0..nrows {
                ptrs_u[r + 1] = ptrs_u[r] + counts[r];
            }

            let mut cursor = ptrs_u[..nrows].to_vec();
            let mut indices = vec![I::zero(); nnz];

            for c in 0..ncols {
                let ci = I::try_from_usize(c).ok_or(StructureError::IndexOverflow)?;
                let start = pattern.ptrs()[c].to_usize();
                let end = pattern.ptrs()[c + 1].to_usize();

                for &r_raw in &pattern.indices()[start..end] {
                    let r = r_raw.to_usize();
                    indices[cursor[r]] = ci;
                    cursor[r] += 1;
                }
            }

            let mut ptrs = Vec::with_capacity(nrows + 1);

            for p in ptrs_u {
                ptrs.push(P::try_from_usize(p).ok_or(StructureError::IndexOverflow)?);
            }

            return Self::new(nrows, ncols, ptrs, indices);
        }

        let mut ptrs = Vec::with_capacity(nrows + 1);

        for &p in pattern.ptrs() {
            let pu = p.to_usize();
            ptrs.push(P::try_from_usize(pu).ok_or(StructureError::IndexOverflow)?);
        }

        let mut indices = Vec::with_capacity(pattern.nnz());

        for &c in pattern.indices() {
            let cu = c.to_usize();
            indices.push(I::try_from_usize(cu).ok_or(StructureError::IndexOverflow)?);
        }

        Self::new(nrows, ncols, ptrs, indices)
    }

    /// Convert this decoupled pattern into a standard [`CompressedPattern<Iout>`].
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if `nrows`, `ncols`, or `nnz` exceeds
    /// `Iout::MAX_USIZE`.
    pub fn to_compressed_pattern<Iout: SparseIndex>(
        &self,
    ) -> Result<CompressedPattern<Iout>, StructureError> {
        let mut ptrs = Vec::with_capacity(self.nrows + 1);

        for &p in self.ptrs.iter() {
            let pu = p.to_usize();
            ptrs.push(Iout::try_from_usize(pu).ok_or(StructureError::IndexOverflow)?);
        }

        let mut indices = Vec::with_capacity(self.indices.len());

        for &c in self.indices.iter() {
            let cu = c.to_usize();
            indices.push(Iout::try_from_usize(cu).ok_or(StructureError::IndexOverflow)?);
        }

        CompressedPattern::new(Major::Row, self.nrows, self.ncols, ptrs, indices)
    }

    /// Number of matrix rows.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of matrix columns.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Matrix dimensions `(nrows, ncols)`.
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Number of stored structural nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Row pointer slice (`len == nrows + 1`).
    #[inline]
    pub fn ptrs(&self) -> &[P] {
        &self.ptrs
    }

    /// Minor column index slice (`len == nnz`).
    #[inline]
    pub fn indices(&self) -> &[I] {
        &self.indices
    }

    /// Column indices for row `row`.
    #[inline]
    pub fn row_indices(&self, row: usize) -> &[I] {
        let start = self.ptrs[row].to_usize();
        let end = self.ptrs[row + 1].to_usize();
        &self.indices[start..end]
    }
}

/// Borrowed zero-copy view of a decoupled `(P, I)` CSR matrix (`P` major row pointers, `I` minor
/// column indices).
#[derive(Debug)]
pub struct CsrView<'a, T, P: SparseIndex = usize, I: SparseIndex = usize> {
    nrows: usize,
    ncols: usize,
    ptrs: &'a [P],
    indices: &'a [I],
    values: &'a [T],
}

impl<T, P: SparseIndex, I: SparseIndex> Copy for CsrView<'_, T, P, I> {}

impl<T, P: SparseIndex, I: SparseIndex> Clone for CsrView<'_, T, P, I> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, T, P: SparseIndex, I: SparseIndex> CsrView<'a, T, P, I> {
    /// Number of matrix rows.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of matrix columns.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.ncols
    }

    /// Matrix dimensions `(nrows, ncols)`.
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// Number of stored nonzeros.
    #[inline]
    pub const fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Row pointer slice (`len == nrows + 1`).
    #[inline]
    pub const fn ptrs(&self) -> &'a [P] {
        self.ptrs
    }

    /// Minor column index slice (`len == nnz`).
    #[inline]
    pub const fn indices(&self) -> &'a [I] {
        self.indices
    }

    /// Stored nonzero value slice (`len == nnz`).
    #[inline]
    pub const fn values(&self) -> &'a [T] {
        self.values
    }

    /// Return `(col_indices, values)` for row `row`.
    #[inline]
    pub fn row(&self, row: usize) -> (&'a [I], &'a [T]) {
        let start = self.ptrs[row].to_usize();
        let end = self.ptrs[row + 1].to_usize();
        (&self.indices[start..end], &self.values[start..end])
    }
}

/// Owned CSR matrix with decoupled major pointer type `P` (default `usize`; e.g. `u64` for
/// `> 4B` nonzeros) and minor column index type `I` (default `usize`; e.g. `u32` for half index
/// bandwidth).
#[derive(Clone, Debug, PartialEq)]
pub struct CsrMat<T, P: SparseIndex = usize, I: SparseIndex = usize> {
    pattern: CsrPattern<P, I>,
    values: Vec<T>,
}

impl<T, P: SparseIndex, I: SparseIndex> CsrMat<T, P, I> {
    /// Construct a [`CsrMat`] from a validated [`CsrPattern<P, I>`] and matching values slice.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::PointerValueMismatch`] if `values.len() != pattern.nnz()`.
    pub fn from_pattern_and_values(
        pattern: CsrPattern<P, I>,
        values: Vec<T>,
    ) -> Result<Self, StructureError> {
        if values.len() != pattern.nnz() {
            return Err(StructureError::PointerValueMismatch {
                ptr_nnz: pattern.nnz(),
                values_len: values.len(),
            });
        }

        Ok(Self { pattern, values })
    }

    /// Validate and construct a [`CsrMat`] directly from raw `(ptrs, indices, values)`.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError`] if pattern validation or value length check fails.
    pub fn from_parts(
        nrows: usize,
        ncols: usize,
        ptrs: Vec<P>,
        indices: Vec<I>,
        values: Vec<T>,
    ) -> Result<Self, StructureError> {
        let pattern = CsrPattern::new(nrows, ncols, ptrs, indices)?;
        Self::from_pattern_and_values(pattern, values)
    }

    /// Borrow the underlying [`CsrPattern<P, I>`].
    #[inline]
    pub const fn pattern(&self) -> &CsrPattern<P, I> {
        &self.pattern
    }

    /// Number of rows.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.pattern.nrows
    }

    /// Number of columns.
    #[inline]
    pub const fn ncols(&self) -> usize {
        self.pattern.ncols
    }

    /// Matrix dimensions `(nrows, ncols)`.
    #[inline]
    pub const fn shape(&self) -> (usize, usize) {
        self.pattern.shape()
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Borrow row pointers (`len == nrows + 1`).
    #[inline]
    pub fn ptrs(&self) -> &[P] {
        self.pattern.ptrs()
    }

    /// Borrow minor column indices (`len == nnz`).
    #[inline]
    pub fn indices(&self) -> &[I] {
        self.pattern.indices()
    }

    /// Borrow stored nonzero values (`len == nnz`).
    #[inline]
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Mutably borrow stored nonzero values (`len == nnz`).
    #[inline]
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// Borrow a zero-copy [`CsrView<'_, T, P, I>`].
    #[inline]
    pub fn as_view(&self) -> CsrView<'_, T, P, I> {
        CsrView {
            nrows: self.pattern.nrows,
            ncols: self.pattern.ncols,
            ptrs: self.pattern.ptrs(),
            indices: self.pattern.indices(),
            values: &self.values,
        }
    }
}

impl<T: KernelScalar, P: SparseIndex, I: SparseIndex> CsrMat<T, P, I> {
    /// Convert any [`CompressedView<'_, T, Isrc>`] (CSR or CSC) into a decoupled [`CsrMat<T, P, I>`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if CSC→CSR conversion fails or any pointer/index overflows `P` or `I`.
    pub fn from_compressed<Isrc: SparseIndex>(
        view: CompressedView<'_, T, Isrc>,
    ) -> Result<Self, SolveError> {
        let owned_csr;
        let csr = if view.major() == Major::Row {
            view
        } else {
            owned_csr = view.to_csr()?;
            owned_csr.as_view()
        };

        let nrows = csr.nrows();
        let ncols = csr.ncols();
        let mut ptrs = Vec::with_capacity(nrows + 1);

        for &p in csr.ptrs() {
            let pu = p.to_usize();
            ptrs.push(P::try_from_usize(pu).ok_or(StructureError::IndexOverflow)?);
        }

        let mut indices = Vec::with_capacity(csr.nnz());

        for &c in csr.indices() {
            let cu = c.to_usize();
            indices.push(I::try_from_usize(cu).ok_or(StructureError::IndexOverflow)?);
        }

        let pattern = CsrPattern::new(nrows, ncols, ptrs, indices)?;
        Ok(Self::from_pattern_and_values(
            pattern,
            csr.values().to_vec(),
        )?)
    }

    /// Convert this decoupled matrix into a standard row-major [`CompressedMat<T, Iout>`].
    ///
    /// # Errors
    ///
    /// Returns [`StructureError`] if `nrows`, `ncols`, or `nnz` overflows `Iout`.
    pub fn to_compressed<Iout: SparseIndex>(
        &self,
    ) -> Result<CompressedMat<T, Iout>, StructureError> {
        let pattern = self.pattern.to_compressed_pattern::<Iout>()?;
        CompressedMat::from_pattern_and_values(pattern, self.values.clone())
    }
}

impl<T: KernelScalar, P: SparseIndex, I: SparseIndex> LinOp<T> for CsrView<'_, T, P, I> {
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmv_csr_decoupled_with_executor(*self, ConjTrans::NoTrans, x, y, accum, alpha, exec)
    }

    #[inline]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmv_csr_decoupled_with_executor(*self, trans, x, y, accum, alpha, exec)
    }

    #[inline]
    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmm_csr_decoupled_with_executor(*self, trans, x, y, accum, alpha, exec)
    }
}

impl<T: KernelScalar, P: SparseIndex, I: SparseIndex> LinOp<T> for CsrMat<T, P, I> {
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols()
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.as_view().apply(x, y, accum, alpha, exec, stack)
    }

    #[inline]
    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.as_view()
            .apply_trans(trans, x, y, accum, alpha, exec, stack)
    }

    #[inline]
    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.as_view()
            .apply_block(trans, x, y, accum, alpha, exec, stack)
    }
}
