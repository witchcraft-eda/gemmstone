//! Deterministic `SplitMix64` PRNG and reusable indexed max-heap for FM refinement.

pub(crate) const NONE: usize = usize::MAX;

/// Deterministic 64-bit `SplitMix64` generator with zero external dependencies.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initialize from a 64-bit seed.
    #[inline]
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Bijective 64-bit avalanche mixer.
    #[inline]
    pub(crate) fn mix64(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Derive an independent deterministic sub-seed from `(seed, salt)`.
    #[inline]
    pub(crate) fn derive(seed: u64, salt: u64) -> u64 {
        Self::mix64(seed ^ Self::mix64(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15)))
    }

    /// Advance the state and return the next pseudo-random `u64`.
    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Return a uniform index in `0..bound`.
    #[inline]
    pub(crate) fn next_usize(&mut self, bound: usize) -> usize {
        debug_assert!(bound > 0);
        (self.next_u64() % (bound as u64)) as usize
    }

    /// Deterministic Fisher–Yates shuffle.
    pub(crate) fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Indexed binary max-heap storing `(gain, tie_key, vertex)` with O(log B) `push`, `pop`,
/// `remove`, and `update_gain` plus O(B) clear without zeroing `0..n`.
pub(crate) struct GainHeap {
    pos: Vec<usize>,
    heap: Vec<HeapEntry>,
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    gain: i64,
    tie: u64,
    vertex: usize,
}

impl HeapEntry {
    #[inline]
    fn gt(self, other: Self) -> bool {
        (self.gain, self.tie) > (other.gain, other.tie)
    }
}

impl GainHeap {
    /// Allocate an empty indexed heap supporting vertex ids in `0..n`.
    pub(crate) fn new(n: usize) -> Self {
        Self {
            pos: vec![NONE; n],
            heap: Vec::new(),
        }
    }

    /// Whether the heap has no entries.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Remove all entries in O(len) time without scanning `0..n`.
    pub(crate) fn clear(&mut self) {
        for entry in &self.heap {
            self.pos[entry.vertex] = NONE;
        }

        self.heap.clear();
    }

    /// Return `(vertex, gain)` for the maximum-gain entry without removing it.
    #[inline]
    pub(crate) fn peek(&self) -> Option<(usize, i64)> {
        self.heap.first().map(|e| (e.vertex, e.gain))
    }

    /// Insert `vertex` with `(gain, tie)` or update its gain if already present.
    pub(crate) fn push_or_update(&mut self, vertex: usize, gain: i64, tie: u64) {
        let idx = self.pos[vertex];

        if idx == NONE {
            let new_idx = self.heap.len();
            self.heap.push(HeapEntry { gain, tie, vertex });
            self.pos[vertex] = new_idx;
            self.sift_up(new_idx);
        } else {
            let old_gain = self.heap[idx].gain;
            self.heap[idx].gain = gain;

            if gain > old_gain {
                self.sift_up(idx);
            } else if gain < old_gain {
                self.sift_down(idx);
            }
        }
    }

    /// Update the gain of `vertex` if it is currently present in the heap.
    #[inline]
    pub(crate) fn update_if_present(&mut self, vertex: usize, new_gain: i64) {
        let idx = self.pos[vertex];

        if idx == NONE {
            return;
        }

        let old_gain = self.heap[idx].gain;
        self.heap[idx].gain = new_gain;

        if new_gain > old_gain {
            self.sift_up(idx);
        } else if new_gain < old_gain {
            self.sift_down(idx);
        }
    }

    /// Remove and return the maximum-gain `(vertex, gain)` entry.
    pub(crate) fn pop(&mut self) -> Option<(usize, i64)> {
        if self.heap.is_empty() {
            return None;
        }

        let top = self.heap[0];
        self.pos[top.vertex] = NONE;

        let last = self.heap.pop().expect("non-empty heap");

        if !self.heap.is_empty() {
            self.heap[0] = last;
            self.pos[last.vertex] = 0;
            self.sift_down(0);
        }

        Some((top.vertex, top.gain))
    }

    /// Remove `vertex` from the heap if present.
    pub(crate) fn remove(&mut self, vertex: usize) {
        let idx = self.pos[vertex];

        if idx == NONE {
            return;
        }

        self.pos[vertex] = NONE;
        let last = self.heap.pop().expect("vertex present in heap");

        if idx < self.heap.len() {
            let old = self.heap[idx];
            self.heap[idx] = last;
            self.pos[last.vertex] = idx;

            if last.gt(old) {
                self.sift_up(idx);
            } else {
                self.sift_down(idx);
            }
        }
    }

    fn sift_up(&mut self, mut idx: usize) {
        let entry = self.heap[idx];

        while idx > 0 {
            let parent = (idx - 1) >> 1;

            if entry.gt(self.heap[parent]) {
                self.heap[idx] = self.heap[parent];
                self.pos[self.heap[idx].vertex] = idx;
                idx = parent;
            } else {
                break;
            }
        }

        self.heap[idx] = entry;
        self.pos[entry.vertex] = idx;
    }

    fn sift_down(&mut self, mut idx: usize) {
        let len = self.heap.len();
        let entry = self.heap[idx];

        loop {
            let left = (idx << 1) + 1;

            if left >= len {
                break;
            }

            let right = left + 1;
            let best = if right < len && self.heap[right].gt(self.heap[left]) {
                right
            } else {
                left
            };

            if self.heap[best].gt(entry) {
                self.heap[idx] = self.heap[best];
                self.pos[self.heap[idx].vertex] = idx;
                idx = best;
            } else {
                break;
            }
        }

        self.heap[idx] = entry;
        self.pos[entry.vertex] = idx;
    }
}
