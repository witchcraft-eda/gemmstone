use crate::{Executor, SolveError, SolveWorkspace};
use dyn_stack::{MemBuffer, MemStack, StackReq};

/// Cache-line alignment (128 bytes for Apple Silicon M-series and x86 spatial prefetchers)
/// enforced between fissured sub-stacks to prevent false sharing.
pub const LANE_ALIGN: usize = 128;

/// Compute the [`StackReq`] needed to slice `lanes` disjoint [`LANE_ALIGN`]-byte-aligned
/// sub-stacks where each lane can hold `per_lane`.
///
/// For one lane the stack is passed through unchanged. For multiple lanes
/// the requirement includes padding for any stricter alignment requested by
/// `per_lane`. Use [`MemStack::can_hold`] to check an existing buffer.
#[inline]
pub fn fission_scratch_req_for_lanes(lanes: usize, per_lane: StackReq) -> StackReq {
    if lanes <= 1 {
        return per_lane;
    }

    if per_lane.layout().is_err() {
        return StackReq::OVERFLOW;
    }

    let align = per_lane.align_bytes().max(LANE_ALIGN);
    let extra = align.saturating_sub(LANE_ALIGN);
    let padded = per_lane.size_bytes().saturating_add(extra);
    let lane_bytes = padded
        .checked_next_multiple_of(LANE_ALIGN)
        .unwrap_or(isize::MAX as usize);
    StackReq::new_aligned::<u8>(lane_bytes, LANE_ALIGN).array(lanes)
}

/// Scratch workspace passed separately alongside [`crate::Executor`].
///
/// - [`Scratch::Growable`] wraps `&mut MemBuffer`: top-level entry points automatically grow the
///   buffer if undersized (including from `MemBuffer::new(StackReq::EMPTY)`), and perform **zero
///   heap allocations** on all subsequent warm calls whose [`StackReq`] fits.
/// - [`Scratch::Fixed`] wraps `&mut MemStack`: never allocates on the heap and returns
///   [`SolveError::InsufficientScratch`] instead of panicking inside `dyn-stack` if undersized.
pub enum Scratch<'a> {
    /// Dynamically growable backing buffer (`0` allocations once warm).
    Growable(&'a mut MemBuffer),
    /// Strict zero-allocation pre-sized stack.
    Fixed(&'a mut MemStack),
}

impl std::fmt::Debug for Scratch<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Growable(_) => f.debug_struct("Scratch::Growable").finish_non_exhaustive(),
            Self::Fixed(stack) => f
                .debug_struct("Scratch::Fixed")
                .field("available_bytes", &stack.len_bytes())
                .finish(),
        }
    }
}

impl<'a> From<&'a mut MemBuffer> for Scratch<'a> {
    #[inline]
    fn from(buf: &'a mut MemBuffer) -> Self {
        Self::Growable(buf)
    }
}

impl<'a> From<&'a mut MemStack> for Scratch<'a> {
    #[inline]
    fn from(stack: &'a mut MemStack) -> Self {
        Self::Fixed(stack)
    }
}

impl Scratch<'_> {
    /// Reborrow `self` with a shorter lifetime for sequential sub-calls.
    #[inline]
    pub fn reborrow(&mut self) -> Scratch<'_> {
        match self {
            Self::Growable(buf) => Scratch::Growable(buf),
            Self::Fixed(stack) => Scratch::Fixed(stack),
        }
    }

    /// Return a stack that can hold `req`, growing the buffer if needed.
    ///
    /// Reports [`SolveError::InsufficientScratch`] if the layout overflows, the
    /// fixed stack is too small after alignment, or allocation fails. A failed
    /// growth leaves the original buffer available for smaller requests.
    #[inline]
    pub fn try_as_stack(&mut self, req: StackReq) -> Result<&mut MemStack, SolveError> {
        if req.layout().is_err() {
            let available_bytes = match self {
                Self::Growable(buf) => buf.len(),
                Self::Fixed(stack) => stack.len_bytes(),
            };
            return Err(SolveError::InsufficientScratch {
                required_bytes: usize::MAX,
                available_bytes,
            });
        }

        match self {
            Self::Growable(buf) => {
                if !MemStack::new(buf).can_hold(req) {
                    let prev_len = buf.len();
                    let prev_align = if prev_len == 0 {
                        1
                    } else {
                        (1usize << buf.as_ptr().addr().trailing_zeros()).min(4096)
                    };
                    let grown_req = req.or(StackReq::new_aligned::<u8>(prev_len, prev_align));
                    if grown_req.layout().is_err() {
                        return Err(SolveError::InsufficientScratch {
                            required_bytes: usize::MAX,
                            available_bytes: prev_len,
                        });
                    }
                    **buf = MemBuffer::try_new(grown_req).map_err(|_| {
                        SolveError::InsufficientScratch {
                            required_bytes: grown_req.size_bytes(),
                            available_bytes: prev_len,
                        }
                    })?;
                }

                Ok(MemStack::new(buf))
            }
            Self::Fixed(stack) => {
                if !stack.can_hold(req) {
                    let padding = stack.as_ptr().align_offset(req.align_bytes());

                    return Err(SolveError::InsufficientScratch {
                        required_bytes: req.size_bytes().saturating_add(padding),
                        available_bytes: stack.len_bytes(),
                    });
                }

                Ok(stack)
            }
        }
    }
}

/// Borrowed execution policy paired with temporary scratch storage.
///
/// Top-level workspace and solver methods accept `impl Into<ExecContext<'_>>`, allowing
/// callers to pass:
/// - `&mut SolveWorkspace<'_>` (carrying both executor and growable/fixed policy),
/// - `&mut MemBuffer` (sequential execution with growable scratch),
/// - `&mut MemStack` (sequential execution with strict fixed scratch),
/// - `Scratch<'_>` (sequential execution with an explicit scratch policy), or
/// - `(Executor<'_>, S)` where `S: Into<Scratch<'_>>`.
#[derive(Debug)]
pub struct ExecContext<'a> {
    /// Execution policy, lane budget, and cancellation source.
    pub exec: Executor<'a>,
    /// Temporary scratch storage policy.
    pub scratch: Scratch<'a>,
}

impl<'a> ExecContext<'a> {
    /// Pair an execution policy with a scratch storage policy.
    #[inline]
    pub fn new(exec: Executor<'a>, scratch: impl Into<Scratch<'a>>) -> Self {
        Self {
            exec,
            scratch: scratch.into(),
        }
    }

    /// Reborrow this context with a shorter lifetime for sequential sub-calls.
    #[inline]
    pub fn reborrow(&mut self) -> ExecContext<'_> {
        ExecContext {
            exec: self.exec,
            scratch: self.scratch.reborrow(),
        }
    }

    /// Borrow a stack holding `req`, returning the paired executor alongside it.
    #[inline]
    pub fn try_as_stack(
        &mut self,
        req: StackReq,
    ) -> Result<(Executor<'a>, &mut MemStack), SolveError> {
        let exec = self.exec;
        let stack = self.scratch.try_as_stack(req)?;
        Ok((exec, stack))
    }
}

impl<'a> From<&'a mut MemBuffer> for ExecContext<'a> {
    #[inline]
    fn from(buf: &'a mut MemBuffer) -> Self {
        Self::new(Executor::Seq, Scratch::Growable(buf))
    }
}

impl<'a> From<&'a mut MemStack> for ExecContext<'a> {
    #[inline]
    fn from(stack: &'a mut MemStack) -> Self {
        Self::new(Executor::Seq, Scratch::Fixed(stack))
    }
}

impl<'a> From<Scratch<'a>> for ExecContext<'a> {
    #[inline]
    fn from(scratch: Scratch<'a>) -> Self {
        Self::new(Executor::Seq, scratch)
    }
}

impl<'a> From<&'a mut SolveWorkspace<'_>> for ExecContext<'a> {
    #[inline]
    fn from(ws: &'a mut SolveWorkspace<'_>) -> Self {
        ws.context()
    }
}

impl<'a, S: Into<Scratch<'a>>> From<(Executor<'a>, S)> for ExecContext<'a> {
    #[inline]
    fn from((exec, scratch): (Executor<'a>, S)) -> Self {
        Self::new(exec, scratch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fission_preserves_failed_scratch_layouts() {
        let req = fission_scratch_req_for_lanes(4, StackReq::OVERFLOW);
        assert!(req.layout().is_err());
    }

    #[test]
    fn growable_and_fixed_scratch_enforce_contracts() {
        let req_small = StackReq::new_aligned::<f64>(16, LANE_ALIGN);
        let req_large = StackReq::new_aligned::<f64>(256, LANE_ALIGN);

        let mut buf = MemBuffer::new(StackReq::EMPTY);
        let mut scratch = Scratch::from(&mut buf);
        {
            let stack = scratch.try_as_stack(req_small).unwrap();
            assert!(stack.can_hold(req_small));
        }
        {
            let stack = scratch.try_as_stack(req_large).unwrap();
            assert!(stack.can_hold(req_large));
        }

        let mut fixed_buf = MemBuffer::new(req_small);
        let fixed_stack = MemStack::new(&mut fixed_buf);
        let mut fixed = Scratch::from(fixed_stack);
        assert!(fixed.try_as_stack(req_small).is_ok());
        assert!(matches!(
            fixed.try_as_stack(req_large),
            Err(SolveError::InsufficientScratch { .. })
        ));
    }

    #[test]
    fn short_fixed_stack_reports_alignment_padding() {
        let mut buf = MemBuffer::new(StackReq::new_aligned::<u8>(9, 8));
        let mut scratch = Scratch::Fixed(MemStack::new(&mut buf[1..]));

        assert!(matches!(
            scratch.try_as_stack(StackReq::new_aligned::<u8>(8, 8)),
            Err(SolveError::InsufficientScratch {
                required_bytes: 15,
                available_bytes: 8,
            })
        ));
    }

    #[test]
    fn overflow_preserves_the_growable_buffer() {
        let req = StackReq::new::<u8>(32);
        let mut buf = MemBuffer::new(req);
        let original = buf.as_ptr();
        let mut scratch = Scratch::Growable(&mut buf);

        assert!(matches!(
            scratch.try_as_stack(StackReq::OVERFLOW),
            Err(SolveError::InsufficientScratch {
                required_bytes: usize::MAX,
                available_bytes: 32,
            })
        ));
        assert_eq!(scratch.try_as_stack(req).unwrap().as_ptr(), original.cast());
    }

    #[test]
    fn growable_scratch_never_shrinks_or_ping_pongs_across_alignment_and_size() {
        let large_low_align = StackReq::new_aligned::<u8>(2048, 8);
        let small_high_align = StackReq::new_aligned::<u8>(64, 512);

        let mut buf = MemBuffer::new(StackReq::EMPTY);
        let mut scratch = Scratch::from(&mut buf);

        // Warm both requirements in either order.
        let _ = scratch.try_as_stack(large_low_align).unwrap();
        let _ = scratch.try_as_stack(small_high_align).unwrap();
        let stable_ptr = scratch.try_as_stack(large_low_align).unwrap().as_ptr();

        // Subsequent alternating calls must reuse the exact same allocation.
        for _ in 0..32 {
            assert_eq!(
                scratch.try_as_stack(small_high_align).unwrap().as_ptr(),
                stable_ptr
            );
            assert_eq!(
                scratch.try_as_stack(large_low_align).unwrap().as_ptr(),
                stable_ptr
            );
        }
    }
}
