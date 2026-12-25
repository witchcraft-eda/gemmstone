//! Schur (Kron) condensation onto an ordered subset of port variables.
//!
//! The eliminated block remains sparse. Only the port matrix is dense.
//! Reuse a completed condensation while the interior and coupling blocks
//! remain constant, even when nonlinear stamps on the ports change.
use crate::{
    CompressedPattern, CompressedView, Executor, KernelScalar, Major, MemBuffer, SolveError,
    SparseIndex, SparseLuRef, SparseLuWorkspace,
};
use gemmstone_core::{MatrixView, ProductAccumulator, StructureError, checked_count};
use gemmstone_matrix::Mat;

// Local interior index and offset into the original CSC values.
type Entry = (usize, usize);

struct Partition {
    ports: Vec<usize>,
    interior: Vec<usize>,
    // Couplings A_pi by port row and A_ip by port column.
    pi: Vec<Vec<Entry>>,
    ip: Vec<Vec<Entry>>,
    // The same A_ip entries sorted by interior row for recovery.
    recovery: Vec<(usize, usize, usize)>,
    pp: Vec<(usize, usize, usize)>,
    ii: Vec<usize>,
}

/// Reusable storage for one partition and one CSC pattern.
pub struct KronWorkspace<T: KernelScalar, I: SparseIndex = usize> {
    pattern: CompressedPattern<I>,
    interior: CompressedPattern<I>,
    scratch: MemBuffer,
    part: Partition,
    lu: SparseLuWorkspace<T, I>,
    interior_values: Vec<T>,
    work: Vec<T>,
    schur: Mat<T>,
}

/// Completed Schur complement with a borrowed factorization of the interior.
pub struct KronRef<'a, T: KernelScalar, I: SparseIndex = usize> {
    scratch: &'a mut MemBuffer,
    part: &'a Partition,
    values: &'a [T],
    factor: SparseLuRef<'a, T, I>,
    work: &'a mut [T],
    schur: MatrixView<'a, T>,
}

impl<T: KernelScalar, I: SparseIndex> KronWorkspace<T, I> {
    /// Analyze a square CSC pattern. Port order determines the order of the
    /// reduced system. Ports must be distinct and in bounds.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Structure`] wrapping [`StructureError::WrongMajor`] if `pattern` is
    /// not CSC (`Major::Col`), [`SolveError::NonSquare`] if `pattern` is not square,
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOutOfBounds`] or
    /// [`StructureError::DuplicateIndex`] if any port index is out of bounds or repeated,
    /// [`SolveError::Shape`] if `ports.len() * ports.len()` overflows layout bounds,
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if interior indices
    /// overflow `I`, or propagates [`SolveError`] from [`SparseLuWorkspace::analyze`].
    pub fn analyze(pattern: &CompressedPattern<I>, ports: &[usize]) -> Result<Self, SolveError> {
        if pattern.major() != Major::Col {
            return Err(StructureError::WrongMajor {
                expected: Major::Col,
                actual: pattern.major(),
            }
            .into());
        }
        let n = pattern.nrows();
        if n != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }
        let p = ports.len();
        let mut port = vec![None; n];
        for (i, &node) in ports.iter().enumerate() {
            let slot = port.get_mut(node).ok_or(StructureError::IndexOutOfBounds {
                index: node,
                bound: n,
            })?;
            if slot.replace(i).is_some() {
                return Err(StructureError::DuplicateIndex {
                    lane: i,
                    index: node,
                }
                .into());
            }
        }
        checked_count(p, p)?;
        let interior: Vec<_> = (0..n).filter(|&i| port[i].is_none()).collect();
        let m = interior.len();
        let mut local = vec![0; n];
        for (i, &node) in interior.iter().enumerate() {
            local[node] = i;
        }
        let mut part = Partition {
            ports: ports.to_vec(),
            interior,
            pi: vec![vec![]; p],
            ip: vec![vec![]; p],
            pp: vec![],
            ii: vec![],
            recovery: vec![],
        };
        let mut ptrs = Vec::with_capacity(m + 1);
        let mut rows = Vec::new();
        ptrs.push(I::zero());
        for col in 0..n {
            for k in pattern.lane_range(col) {
                let row = pattern.indices()[k].to_usize();
                match (port[row], port[col]) {
                    (None, None) => {
                        rows.push(
                            I::try_from_usize(local[row]).ok_or(StructureError::IndexOverflow)?,
                        );
                        part.ii.push(k);
                    }
                    (Some(i), Some(j)) => part.pp.push((i, j, k)),
                    (Some(i), None) => part.pi[i].push((local[col], k)),
                    (None, Some(j)) => {
                        part.ip[j].push((local[row], k));
                        part.recovery.push((local[row], j, k));
                    }
                }
            }
            if port[col].is_none() {
                ptrs.push(I::try_from_usize(rows.len()).ok_or(StructureError::IndexOverflow)?);
            }
        }
        part.recovery.sort_by_key(|e| e.0);
        let interior = CompressedPattern::new(Major::Col, m, m, ptrs, rows)?;
        let lu = SparseLuWorkspace::analyze(&interior)?;
        Ok(Self {
            pattern: pattern.clone(),
            interior,
            scratch: MemBuffer::new(lu.factor_scratch_req(Executor::Seq)),
            interior_values: vec![T::ZERO; part.ii.len()],
            part,
            lu,
            work: vec![T::ZERO; m],
            schur: Mat::zeros(p, p),
        })
    }

    /// Factor the interior and form `A_pp - A_pi A_ii⁻¹ A_ip` one column
    /// at a time. The view must match the analyzed CSC pattern. A singular
    /// interior is an error even if the full system is nonsingular.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::Structure`] if `view` does not
    /// match the analyzed CSC pattern, [`SolveError::NonFinite`] if `view` contains a non-finite
    /// entry, [`SolveError::OutOfRange`] if accumulating a Schur complement entry overflows, or
    /// propagates [`SolveError`] from factoring or solving the interior block (such as
    /// [`SolveError::singular`]).
    pub fn condense<'a>(
        &'a mut self,
        view: CompressedView<'a, T, I>,
    ) -> Result<KronRef<'a, T, I>, SolveError> {
        let Self {
            pattern,
            interior,
            scratch,
            part,
            lu,
            interior_values,
            work,
            schur,
        } = self;
        view.check_pattern(pattern)?;
        let values = view.values();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite);
        }
        for (v, &k) in interior_values.iter_mut().zip(&part.ii) {
            *v = values[k];
        }
        let factor = lu.factor(
            CompressedView::from_parts(interior, interior_values)?,
            &mut *scratch,
        )?;
        schur.as_buffer_mut().fill(T::ZERO);
        for &(i, j, k) in &part.pp {
            schur[(i, j)] = values[k];
        }
        for (j, entries) in part.ip.iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            work.fill(T::ZERO);
            for &(row, k) in entries {
                work[row] = values[k];
            }
            factor.solve_slice_in_place(work, Executor::Seq, &mut *scratch)?;
            for (i, row) in part.pi.iter().enumerate() {
                schur[(i, j)] = subtract_row(schur[(i, j)], row, values, work)?;
            }
        }
        Ok(KronRef {
            scratch,
            part,
            values,
            factor,
            work,
            schur: schur.view(),
        })
    }
}

fn subtract_row<T: KernelScalar>(
    initial: T,
    row: &[Entry],
    values: &[T],
    x: &[T],
) -> Result<T, SolveError> {
    let mut sum = ProductAccumulator::<T>::new();
    sum.add_term(initial);
    for &(i, k) in row {
        sum.add_product(-values[k], x[i]);
    }
    let v = sum.rounded();
    if v.is_finite() {
        Ok(v)
    } else {
        Err(SolveError::OutOfRange)
    }
}

fn length(expected: usize, actual: usize) -> Result<(), SolveError> {
    if actual == expected {
        Ok(())
    } else {
        Err(SolveError::DimensionMismatch {
            expected: (expected, 1),
            actual: (actual, 1),
        })
    }
}

impl<T: KernelScalar, I: SparseIndex> KronRef<'_, T, I> {
    /// The dense port system in caller-specified order.
    pub fn schur(&self) -> MatrixView<'_, T> {
        self.schur
    }

    /// Reduce a full load to `b_p - A_pi A_ii⁻¹ b_i`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` does not match the full dimension or
    /// `out` does not match the number of ports, [`SolveError::NonFinite`] if `rhs` contains a
    /// non-finite entry, [`SolveError::OutOfRange`] if accumulation overflows, or propagates
    /// [`SolveError`] from solving with the interior factor.
    pub fn reduce_rhs(&mut self, rhs: &[T], out: &mut [T]) -> Result<(), SolveError> {
        let p = self.part;
        length(p.ports.len() + p.interior.len(), rhs.len())?;
        length(p.ports.len(), out.len())?;
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite);
        }
        for (dst, &node) in self.work.iter_mut().zip(&p.interior) {
            *dst = rhs[node];
        }
        self.factor
            .solve_slice_in_place(self.work, Executor::Seq, &mut *self.scratch)?;
        for (i, &node) in p.ports.iter().enumerate() {
            out[i] = subtract_row(rhs[node], &p.pi[i], self.values, self.work)?;
        }
        Ok(())
    }

    /// Reconstruct the full solution in original node order using the full
    /// load and the solved port voltages. Reuses the same interior factors.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs` or `out` does not match the full
    /// dimension or `ports` does not match the number of ports, [`SolveError::NonFinite`] if `rhs`
    /// or `ports` contains a non-finite entry, [`SolveError::OutOfRange`] if subtracting port
    /// couplings overflows, or propagates [`SolveError`] from solving with the interior factor.
    pub fn recover(&mut self, rhs: &[T], ports: &[T], out: &mut [T]) -> Result<(), SolveError> {
        let p = self.part;
        length(p.ports.len() + p.interior.len(), rhs.len())?;
        length(p.ports.len(), ports.len())?;
        length(rhs.len(), out.len())?;
        if rhs.iter().chain(ports).any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite);
        }
        for (dst, &node) in self.work.iter_mut().zip(&p.interior) {
            *dst = rhs[node];
        }
        for row in p.recovery.chunk_by(|a, b| a.0 == b.0) {
            let i = row[0].0;
            let mut sum = ProductAccumulator::<T>::new();
            sum.add_term(self.work[i]);
            for &(_, port, k) in row {
                sum.add_product(-self.values[k], ports[port]);
            }
            self.work[i] = sum.rounded();
            if !self.work[i].is_finite() {
                return Err(SolveError::OutOfRange);
            }
        }
        self.factor
            .solve_slice_in_place(self.work, Executor::Seq, &mut *self.scratch)?;
        for (&node, &v) in p.ports.iter().zip(ports) {
            out[node] = v;
        }
        for (&node, &v) in p.interior.iter().zip(self.work.iter()) {
            out[node] = v;
        }
        Ok(())
    }
}
