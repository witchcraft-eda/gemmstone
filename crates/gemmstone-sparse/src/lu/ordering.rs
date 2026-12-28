//! Fill-reducing matrix orderings:
//! - [`amd_order`]: Approximate Minimum Degree (Amestoy–Davis–Duff) on the symmetrized graph
//!   `A + A^T` with flat contiguous quotient-graph arenas, supervariable amalgamation, and mass
//!   elimination.
//! - [`colamd_order`]: Column Approximate Minimum Degree on the unsymmetric bipartite incidence
//!   graph with flat contiguous arenas and supercolumn amalgamation.
//! - [`markowitz_order`]: Unsymmetric Markowitz minimum-degree (`(r - 1)(c - 1)`) ordering on
//!   square graphs with dense-hub deferral (well-suited for analog/mixed-signal MNA matrices).
use crate::{CompressedPattern, SolveError, SparseIndex};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const NONE: usize = usize::MAX;

fn dense_threshold(dim: usize) -> usize {
    if dim < 16 {
        dim.max(1)
    } else {
        (6 * dim.isqrt()).max(16).min(dim / 2)
    }
}

/// Degree-bucket doubly-linked list for O(1) minimum-degree selection and degree updates.
struct DegreeBuckets {
    head: Vec<usize>,
    next: Vec<usize>,
    prev: Vec<usize>,
    deg: Vec<usize>,
    min_deg: usize,
}

impl DegreeBuckets {
    fn new(n: usize) -> Self {
        Self {
            head: vec![NONE; n + 1],
            next: vec![NONE; n],
            prev: vec![NONE; n],
            deg: vec![NONE; n],
            min_deg: n,
        }
    }

    #[inline]
    fn insert(&mut self, node: usize, degree: usize) {
        let d = degree.min(self.head.len() - 1);
        let old_head = self.head[d];
        self.prev[node] = NONE;
        self.next[node] = old_head;
        if old_head != NONE {
            self.prev[old_head] = node;
        }
        self.head[d] = node;
        self.deg[node] = d;
        if d < self.min_deg {
            self.min_deg = d;
        }
    }

    #[inline]
    fn remove(&mut self, node: usize) {
        let d = self.deg[node];
        if d == NONE {
            return;
        }
        let p = self.prev[node];
        let nx = self.next[node];
        if p != NONE {
            self.next[p] = nx;
        } else {
            self.head[d] = nx;
        }
        if nx != NONE {
            self.prev[nx] = p;
        }
        self.prev[node] = NONE;
        self.next[node] = NONE;
        self.deg[node] = NONE;
    }

    #[inline]
    fn update(&mut self, node: usize, new_degree: usize) {
        let clamped = new_degree.min(self.head.len() - 1);
        if self.deg[node] == clamped {
            return;
        }
        self.remove(node);
        self.insert(node, clamped);
    }

    #[inline]
    fn pop_min(&mut self) -> Option<usize> {
        while self.min_deg < self.head.len() && self.head[self.min_deg] == NONE {
            self.min_deg += 1;
        }
        if self.min_deg >= self.head.len() {
            return None;
        }
        let node = self.head[self.min_deg];
        self.remove(node);
        Some(node)
    }
}

/// Contiguous flat-buffer list arena with 2-word block headers `[owner_id, block_cap]`
/// supporting O(1) slice access, amortized O(1) append, and zero-allocation linear compaction
/// (Amestoy–Davis–Duff `iw` workspace).
struct FlatArena {
    start: Vec<usize>,
    len: Vec<usize>,
    cap: Vec<usize>,
    data: Vec<usize>,
    pfree: usize,
}

impl FlatArena {
    fn with_capacities(caps: &[usize], extra_words: usize) -> Self {
        let num_lists = caps.len();
        let mut init_words = 0usize;
        for &c in caps {
            if c > 0 {
                init_words += 2 + c;
            }
        }
        let mut start = vec![0usize; num_lists];
        let len = vec![0usize; num_lists];
        let mut cap = vec![0usize; num_lists];
        let mut data = vec![0usize; init_words.saturating_add(extra_words)];
        let mut pos = 0usize;
        for (id, &c) in caps.iter().enumerate() {
            if c > 0 {
                data[pos] = id;
                data[pos + 1] = c;
                start[id] = pos + 2;
                cap[id] = c;
                pos += 2 + c;
            }
        }
        Self {
            start,
            len,
            cap,
            data,
            pfree: pos,
        }
    }

    #[inline]
    fn slice(&self, id: usize) -> &[usize] {
        let s = self.start[id];
        &self.data[s..s + self.len[id]]
    }

    #[inline]
    fn clear_list(&mut self, id: usize) {
        if self.cap[id] > 0 {
            let hdr = self.start[id] - 2;
            self.data[hdr] = NONE;
        }
        self.start[id] = 0;
        self.len[id] = 0;
        self.cap[id] = 0;
    }

    fn compact(&mut self) {
        let mut read_hdr = 0usize;
        let mut write_hdr = 0usize;
        while read_hdr < self.pfree {
            let id = self.data[read_hdr];
            let blk_cap = self.data[read_hdr + 1];
            let next_hdr = read_hdr + 2 + blk_cap;
            if id != NONE {
                let live_len = self.len[id];
                if live_len == 0 {
                    self.start[id] = 0;
                    self.cap[id] = 0;
                } else {
                    if write_hdr < read_hdr {
                        self.data
                            .copy_within(read_hdr + 2..read_hdr + 2 + live_len, write_hdr + 2);
                    }
                    self.data[write_hdr] = id;
                    self.data[write_hdr + 1] = live_len;
                    self.start[id] = write_hdr + 2;
                    self.cap[id] = live_len;
                    write_hdr += 2 + live_len;
                }
            }
            read_hdr = next_hdr;
        }
        self.pfree = write_hdr;
    }

    fn alloc_block(&mut self, owner: usize, new_cap: usize) -> usize {
        debug_assert!(new_cap > 0);
        let need = 2 + new_cap;
        if self.pfree + need > self.data.len() {
            self.compact();
            if self.pfree + need > self.data.len() {
                let target = (self.pfree + need).max(self.data.len().saturating_mul(2).max(32));
                self.data.resize(target, 0);
            }
        }
        let hdr = self.pfree;
        self.data[hdr] = owner;
        self.data[hdr + 1] = new_cap;
        self.pfree += need;
        hdr + 2
    }

    #[inline]
    fn push(&mut self, id: usize, val: usize) {
        let l = self.len[id];
        let c = self.cap[id];
        if l < c {
            self.data[self.start[id] + l] = val;
            self.len[id] = l + 1;
            return;
        }
        if c > 0 && self.start[id] + c == self.pfree && self.pfree < self.data.len() {
            let hdr = self.start[id] - 2;
            self.data[hdr + 1] = c + 1;
            self.cap[id] = c + 1;
            self.data[self.pfree] = val;
            self.len[id] = l + 1;
            self.pfree += 1;
            return;
        }
        let new_cap = (c.saturating_mul(2)).max(l + 2);
        // Pass `NONE` during allocation so `id` never owns two headers simultaneously if `compact()` runs.
        let new_start = self.alloc_block(NONE, new_cap);
        let old_start = self.start[id];
        if l > 0 {
            self.data.copy_within(old_start..old_start + l, new_start);
            self.data[old_start - 2] = NONE;
        } else if self.cap[id] > 0 {
            self.data[old_start - 2] = NONE;
        }
        self.data[new_start - 2] = id;
        self.start[id] = new_start;
        self.cap[id] = new_cap;
        self.data[new_start + l] = val;
        self.len[id] = l + 1;
    }

    fn set_from_slice(&mut self, id: usize, items: &[usize]) {
        self.clear_list(id);
        if items.is_empty() {
            return;
        }
        let k = items.len();
        let new_start = self.alloc_block(id, k);
        self.data[new_start..new_start + k].copy_from_slice(items);
        self.start[id] = new_start;
        self.len[id] = k;
        self.cap[id] = k;
    }
}

/// Approximate Minimum Degree (AMD) ordering on the symmetrized adjacency graph `A + A^T`.
///
/// Uses a flat contiguous quotient-graph arena (`O(1)` heap buffers), supervariable detection
/// (indistinguishable node amalgamation), weighted external degree bounds, and mass elimination.
///
/// Returns a permutation `perm` of `0..n` such that `perm[k]` is the original node placed at
/// elimination step `k`. Accepts square CSR and CSC patterns.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn amd_order<I: SparseIndex>(pattern: &CompressedPattern<I>) -> Result<Vec<usize>, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    Ok(amd_order_raw(
        pattern.nrows(),
        pattern.ptrs(),
        pattern.indices(),
    ))
}

/// Compact `u32` degree-bucket doubly-linked list for cache-resident `O(1)` minimum-degree
/// selection and updates in `amd_order_raw` (`n < u32::MAX`).
struct DegreeBucketsU32 {
    head: Vec<u32>,
    next: Vec<u32>,
    prev: Vec<u32>,
    deg: Vec<u32>,
    min_deg: usize,
}

const NONE_U32: u32 = u32::MAX;

impl DegreeBucketsU32 {
    fn new(n: usize) -> Self {
        Self {
            head: vec![NONE_U32; n + 1],
            next: vec![NONE_U32; n],
            prev: vec![NONE_U32; n],
            deg: vec![NONE_U32; n],
            min_deg: n,
        }
    }

    #[inline]
    fn insert(&mut self, node: usize, degree: usize) {
        let d = degree.min(self.head.len() - 1);
        let old_head = self.head[d];
        self.prev[node] = NONE_U32;
        self.next[node] = old_head;

        if old_head != NONE_U32 {
            self.prev[old_head as usize] = node as u32;
        }

        self.head[d] = node as u32;
        self.deg[node] = d as u32;

        if d < self.min_deg {
            self.min_deg = d;
        }
    }

    #[inline]
    fn remove(&mut self, node: usize) {
        let d = self.deg[node];

        if d == NONE_U32 {
            return;
        }

        let p = self.prev[node];
        let nx = self.next[node];

        if p != NONE_U32 {
            self.next[p as usize] = nx;
        } else {
            self.head[d as usize] = nx;
        }

        if nx != NONE_U32 {
            self.prev[nx as usize] = p;
        }

        self.prev[node] = NONE_U32;
        self.next[node] = NONE_U32;
        self.deg[node] = NONE_U32;
    }

    #[inline]
    fn update(&mut self, node: usize, new_degree: usize) {
        let clamped = new_degree.min(self.head.len() - 1);

        if self.deg[node] as usize == clamped {
            return;
        }

        self.remove(node);
        self.insert(node, clamped);
    }

    #[inline]
    fn pop_min(&mut self) -> Option<usize> {
        while self.min_deg < self.head.len() && self.head[self.min_deg] == NONE_U32 {
            self.min_deg += 1;
        }

        if self.min_deg >= self.head.len() {
            return None;
        }

        let node = self.head[self.min_deg] as usize;
        self.remove(node);
        Some(node)
    }
}

/// Compact `u32` contiguous flat-buffer list arena for `amd_order_raw` (halves working-set size
/// and doubles L1/L2 cache density vs `usize`).
struct FlatArenaU32 {
    start: Vec<u32>,
    len: Vec<u32>,
    cap: Vec<u32>,
    data: Vec<u32>,
    pfree: usize,
}

impl FlatArenaU32 {
    fn with_capacities(caps: &[u32], extra_words: usize) -> Self {
        let num_lists = caps.len();
        let mut init_words = 0usize;

        for &c in caps {
            if c > 0 {
                init_words += 2 + c as usize;
            }
        }

        let mut start = vec![0u32; num_lists];
        let len = vec![0u32; num_lists];
        let mut cap = vec![0u32; num_lists];
        let mut data = vec![0u32; init_words.saturating_add(extra_words)];
        let mut pos = 0usize;

        for (id, &c) in caps.iter().enumerate() {
            if c > 0 {
                data[pos] = id as u32;
                data[pos + 1] = c;
                start[id] = (pos + 2) as u32;
                cap[id] = c;
                pos += 2 + c as usize;
            }
        }

        Self {
            start,
            len,
            cap,
            data,
            pfree: pos,
        }
    }

    #[inline]
    fn slice(&self, id: usize) -> &[u32] {
        let s = self.start[id] as usize;
        &self.data[s..s + self.len[id] as usize]
    }

    #[inline]
    fn clear_list(&mut self, id: usize) {
        if self.cap[id] > 0 {
            let hdr = self.start[id] as usize - 2;
            self.data[hdr] = NONE_U32;
        }

        self.start[id] = 0;
        self.len[id] = 0;
        self.cap[id] = 0;
    }

    fn compact(&mut self) {
        let mut read_hdr = 0usize;
        let mut write_hdr = 0usize;

        while read_hdr < self.pfree {
            let id = self.data[read_hdr];
            let blk_cap = self.data[read_hdr + 1] as usize;
            let next_hdr = read_hdr + 2 + blk_cap;

            if id != NONE_U32 {
                let id_u = id as usize;
                let live_len = self.len[id_u] as usize;

                if live_len == 0 {
                    self.start[id_u] = 0;
                    self.cap[id_u] = 0;
                } else {
                    if write_hdr < read_hdr {
                        self.data
                            .copy_within(read_hdr + 2..read_hdr + 2 + live_len, write_hdr + 2);
                    }

                    self.data[write_hdr] = id;
                    self.data[write_hdr + 1] = live_len as u32;
                    self.start[id_u] = (write_hdr + 2) as u32;
                    self.cap[id_u] = live_len as u32;
                    write_hdr += 2 + live_len;
                }
            }

            read_hdr = next_hdr;
        }

        self.pfree = write_hdr;
    }

    fn alloc_block(&mut self, owner: u32, new_cap: usize) -> usize {
        debug_assert!(new_cap > 0);
        let need = 2 + new_cap;

        if self.pfree + need > self.data.len() {
            self.compact();

            if self.pfree + need > self.data.len() {
                let target = (self.pfree + need).max(self.data.len().saturating_mul(2).max(32));
                self.data.resize(target, 0);
            }
        }

        let hdr = self.pfree;
        self.data[hdr] = owner;
        self.data[hdr + 1] = new_cap as u32;
        self.pfree += need;
        hdr + 2
    }

    #[inline]
    fn push(&mut self, id: usize, val: u32) {
        let l = self.len[id] as usize;
        let c = self.cap[id] as usize;
        let s = self.start[id] as usize;

        if l < c {
            self.data[s + l] = val;
            self.len[id] = (l + 1) as u32;
            return;
        }

        if c > 0 && s + c == self.pfree && self.pfree < self.data.len() {
            let hdr = s - 2;
            self.data[hdr + 1] = (c + 1) as u32;
            self.cap[id] = (c + 1) as u32;
            self.data[self.pfree] = val;
            self.len[id] = (l + 1) as u32;
            self.pfree += 1;
            return;
        }

        let new_cap = (c.saturating_mul(2)).max(l + 4);
        let new_start = self.alloc_block(NONE_U32, new_cap);
        let old_start = self.start[id] as usize;

        if l > 0 {
            self.data.copy_within(old_start..old_start + l, new_start);
            self.data[old_start - 2] = NONE_U32;
        } else if self.cap[id] > 0 {
            self.data[old_start - 2] = NONE_U32;
        }

        self.data[new_start - 2] = id as u32;
        self.start[id] = new_start as u32;
        self.cap[id] = new_cap as u32;
        self.data[new_start + l] = val;
        self.len[id] = (l + 1) as u32;
    }

    fn set_from_slice(&mut self, id: usize, items: &[u32]) {
        self.clear_list(id);

        if items.is_empty() {
            return;
        }

        let k = items.len();
        let new_start = self.alloc_block(id as u32, k);
        self.data[new_start..new_start + k].copy_from_slice(items);
        self.start[id] = new_start as u32;
        self.len[id] = k as u32;
        self.cap[id] = k as u32;
    }
}

pub(crate) fn amd_order_raw<I: SparseIndex>(n: usize, ptrs: &[I], indices: &[I]) -> Vec<usize> {
    if n <= 2 {
        return (0..n).collect();
    }

    if n < (u32::MAX as usize) / 2 && indices.len() <= (u32::MAX as usize) / 8 {
        return amd_order_raw_u32(n, ptrs, indices);
    }

    amd_order_raw_usize(n, ptrs, indices)
}

fn amd_order_raw_u32<I: SparseIndex>(n: usize, ptrs: &[I], indices: &[I]) -> Vec<usize> {
    // 1. Build symmetrized adjacency lists `A + A^T` without self-loops or duplicates
    //    in a single flat contiguous `u32` buffer (`adj_data`).
    let mut raw_deg = vec![0u32; n];

    for c in 0..n {
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();

        for &r_i in &indices[start..end] {
            let r = r_i.to_usize();

            if r != c {
                raw_deg[c] += 1;
                raw_deg[r] += 1;
            }
        }
    }

    let mut adj_start = vec![0u32; n];
    let mut total_raw = 0usize;

    for v in 0..n {
        adj_start[v] = total_raw as u32;
        total_raw += raw_deg[v] as usize;
    }

    let mut adj_data = vec![0u32; total_raw];
    let mut adj_len = raw_deg;
    adj_len.copy_from_slice(&adj_start);

    for c in 0..n {
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();
        let c_u32 = c as u32;

        for &r_i in &indices[start..end] {
            let r = r_i.to_usize();

            if r != c {
                let pc = adj_len[c] as usize;
                adj_data[pc] = r as u32;
                adj_len[c] = (pc + 1) as u32;

                let pr = adj_len[r] as usize;
                adj_data[pr] = c_u32;
                adj_len[r] = (pr + 1) as u32;
            }
        }
    }

    // 2. Sort/deduplicate each vertex's adjacency slice in place and defer dense nodes
    //    (e.g., global power/clock rails in circuits) to the end.
    //    `var_mark[v] == NONE_U32` permanently marks dead/dense/merged vertices so
    //    `var_mark[v] < cur_stamp` tests both liveness and unmarkedness in a single read.
    let dense_thresh = dense_threshold(n);
    let mut var_mark = vec![0u32; n];
    let mut dense_nodes = Vec::new();

    for v in 0..n {
        let s = adj_start[v] as usize;
        let e = adj_len[v] as usize;

        if e <= s {
            adj_len[v] = 0;
            continue;
        }

        let slice = &mut adj_data[s..e];
        slice.sort_unstable();
        let mut write = 1usize;

        for read in 1..slice.len() {
            if slice[read] != slice[write - 1] {
                slice[write] = slice[read];
                write += 1;
            }
        }

        adj_len[v] = write as u32;

        if write > dense_thresh {
            var_mark[v] = NONE_U32;
            dense_nodes.push(v);
        }
    }

    // Strip dense nodes out of sparse adjacency slices so quotient-graph work stays O(nnz).
    let mut sparse_edges = 0usize;

    if !dense_nodes.is_empty() {
        for v in 0..n {
            if var_mark[v] != NONE_U32 {
                let s = adj_start[v] as usize;
                let l = adj_len[v] as usize;
                let mut write = 0usize;

                for idx in 0..l {
                    let u = adj_data[s + idx];

                    if var_mark[u as usize] != NONE_U32 {
                        adj_data[s + write] = u;
                        write += 1;
                    }
                }

                adj_len[v] = write as u32;
                sparse_edges += write;
            } else {
                adj_len[v] = 0;
            }
        }
    } else {
        for &l in &adj_len {
            sparse_edges += l as usize;
        }
    }

    let mut buckets = DegreeBucketsU32::new(n);
    let mut nv = vec![0u32; n];
    let mut member_next = vec![NONE_U32; n];
    let mut member_tail: Vec<u32> = (0..n as u32).collect();

    // Slots `0..n` hold `elems_of[v]`; slots `n..2*n` hold `elem_vars[e]`.
    let mut init_caps = vec![0u32; 2 * n];
    let mut sparse_remaining = 0usize;

    for v in 0..n {
        if var_mark[v] != NONE_U32 {
            nv[v] = 1;
            let d = adj_len[v] as usize;
            buckets.insert(v, d);
            sparse_remaining += 1;

            if d > 0 {
                init_caps[v] = 4;
            }
        }
    }

    let extra_arena_words = sparse_edges.saturating_add(4 * n).max(64);
    let mut arena = FlatArenaU32::with_capacities(&init_caps, extra_arena_words);

    // `elem_mark[e] == NONE_U32` means element `e` is dead/inactive, fusing `elem_alive`
    // and weight-stamp tracking into a single `u32` read.
    let mut elem_mark = vec![NONE_U32; n];
    let mut elem_total_weight = vec![0u32; n];
    let mut elem_weight = vec![0u32; n];
    let mut ext_deg_base = vec![0u32; n];

    let hash_cap = n.next_power_of_two();
    let hash_mask = (hash_cap - 1) as u32;
    let mut var_hash = vec![0u32; n];
    let mut hash_head = vec![NONE_U32; hash_cap];
    let mut hash_next = vec![NONE_U32; n];

    let mut var_stamp = 0u32;
    let mut elem_stamp = 0u32;

    let mut le: Vec<u32> = Vec::with_capacity(n);
    let mut perm = Vec::with_capacity(n);

    while perm.len() < sparse_remaining {
        let Some(p) = buckets.pop_min() else {
            break;
        };

        var_mark[p] = NONE_U32;
        nv[p] = 0;

        // Mass-emit all original vertices amalgamated into supervariable `p`.
        let mut member = p as u32;

        while member != NONE_U32 {
            let m = member as usize;
            perm.push(m);
            member = member_next[m];
        }

        // Form new element `e = p` from alive direct neighbors and absorbed elements.
        var_stamp += 1;
        let cur_stamp = var_stamp;
        le.clear();

        let ps = adj_start[p] as usize;
        let pl = adj_len[p] as usize;

        for idx in 0..pl {
            let u = adj_data[ps + idx];

            if var_mark[u as usize] < cur_stamp {
                var_mark[u as usize] = cur_stamp;
                le.push(u);
            }
        }

        adj_len[p] = 0;

        let ep_start = arena.start[p] as usize;
        let ep_len = arena.len[p] as usize;

        for idx in 0..ep_len {
            let e_old = arena.data[ep_start + idx] as usize;

            if elem_mark[e_old] == NONE_U32 {
                continue;
            }

            elem_mark[e_old] = NONE_U32;
            let ev_slot = n + e_old;
            let ev_start = arena.start[ev_slot] as usize;
            let ev_len = arena.len[ev_slot] as usize;

            for j in 0..ev_len {
                let u = arena.data[ev_start + j];

                if var_mark[u as usize] < cur_stamp {
                    var_mark[u as usize] = cur_stamp;
                    le.push(u);
                }
            }

            arena.clear_list(ev_slot);
        }

        arena.clear_list(p);

        if le.is_empty() {
            continue;
        }

        let mut le_weight = 0u32;

        for &u in &le {
            le_weight += nv[u as usize];
        }

        // Compute external-element intersection weights `|L_{e'} \ L_p|` weighted by `nv`.
        elem_stamp += 1;
        let w_stamp = elem_stamp;

        for &u_u32 in &le {
            let u = u_u32 as usize;
            let u_nv = nv[u];
            let es = arena.start[u] as usize;
            let el = arena.len[u] as usize;
            let mut write = 0usize;

            for idx in 0..el {
                let e_u32 = arena.data[es + idx];
                let e = e_u32 as usize;
                let em = elem_mark[e];

                if em != NONE_U32 {
                    arena.data[es + write] = e_u32;
                    write += 1;

                    if em != w_stamp {
                        elem_mark[e] = w_stamp;
                        elem_weight[e] = elem_total_weight[e];
                    }

                    elem_weight[e] = elem_weight[e].saturating_sub(u_nv);
                }
            }

            arena.len[u] = write as u32;
        }

        // Skip supervariable hashing and detection when `le` has at most 1 vertex,
        // since no two distinct vertices can merge.
        let mut any_merged = false;

        if le.len() == 1 {
            let u = le[0] as usize;
            let es = arena.start[u] as usize;
            let el = arena.len[u] as usize;
            let mut e_write = 0usize;
            let mut elem_w = 0u32;

            for idx in 0..el {
                let e_u32 = arena.data[es + idx];
                let e = e_u32 as usize;

                if elem_mark[e] == NONE_U32 {
                    continue;
                }

                let ew = elem_weight[e];

                if ew == 0 {
                    elem_mark[e] = NONE_U32;
                    arena.clear_list(n + e);
                    continue;
                }

                arena.data[es + e_write] = e_u32;
                e_write += 1;
                elem_w = elem_w.saturating_add(ew);
            }

            arena.len[u] = e_write as u32;

            let as_ = adj_start[u] as usize;
            let al = adj_len[u] as usize;
            let mut a_write = 0usize;
            let mut adj_w = 0u32;

            for idx in 0..al {
                let v_u32 = adj_data[as_ + idx];
                let v = v_u32 as usize;

                if var_mark[v] < cur_stamp {
                    adj_data[as_ + a_write] = v_u32;
                    a_write += 1;
                    adj_w += nv[v];
                }
            }

            adj_len[u] = a_write as u32;
            let rem_weight = (sparse_remaining - perm.len()) as u32;
            let new_deg = adj_w
                .saturating_add(elem_w)
                .min(rem_weight.saturating_sub(nv[u])) as usize;
            buckets.update(u, new_deg);
            continue;
        }

        // Prune subsumed elements and covered direct edges, compute weighted external degree
        // bases, and hash `(adj[u], elems_of[u])` into power-of-two buckets.
        for &u_u32 in &le {
            let u = u_u32 as usize;
            let es = arena.start[u] as usize;
            let el = arena.len[u] as usize;
            let mut e_write = 0usize;
            let mut elem_w = 0u32;
            let mut h = 0u32;

            for idx in 0..el {
                let e_u32 = arena.data[es + idx];
                let e = e_u32 as usize;

                if elem_mark[e] == NONE_U32 {
                    continue;
                }

                let ew = elem_weight[e];

                if ew == 0 {
                    elem_mark[e] = NONE_U32;
                    arena.clear_list(n + e);
                    continue;
                }

                arena.data[es + e_write] = e_u32;
                e_write += 1;
                elem_w = elem_w.saturating_add(ew);
                h = h.wrapping_add(e_u32.wrapping_mul(0x9e37_79b9));
            }

            arena.len[u] = e_write as u32;

            let as_ = adj_start[u] as usize;
            let al = adj_len[u] as usize;
            let mut a_write = 0usize;
            let mut adj_w = 0u32;

            for idx in 0..al {
                let v_u32 = adj_data[as_ + idx];
                let v = v_u32 as usize;

                if var_mark[v] < cur_stamp {
                    adj_data[as_ + a_write] = v_u32;
                    a_write += 1;
                    adj_w += nv[v];
                    h = h.wrapping_add(v_u32.wrapping_mul(0x85eb_ca6b));
                }
            }

            adj_len[u] = a_write as u32;
            ext_deg_base[u] = adj_w.saturating_add(elem_w);

            let bh = (h ^ (h >> 16)) & hash_mask;
            var_hash[u] = bh;
            hash_next[u] = hash_head[bh as usize];
            hash_head[bh as usize] = u_u32;
        }

        // Supervariable detection: merge indistinguishable `v in le` into `u in le`.
        for &seed_u32 in &le {
            let bh = var_hash[seed_u32 as usize] as usize;
            let first = hash_head[bh];

            if first == NONE_U32 {
                continue;
            }

            hash_head[bh] = NONE_U32;
            let mut u_u32 = first;

            while u_u32 != NONE_U32 {
                let u = u_u32 as usize;
                let mut prev = u;
                let mut v_u32 = hash_next[u];

                while v_u32 != NONE_U32 {
                    let v = v_u32 as usize;
                    let next_v = hash_next[v];
                    let same_adj = adj_len[u] == adj_len[v]
                        && adj_data
                            [adj_start[u] as usize..adj_start[u] as usize + adj_len[u] as usize]
                            == adj_data[adj_start[v] as usize
                                ..adj_start[v] as usize + adj_len[v] as usize];
                    let same_elems = same_adj
                        && arena.len[u] == arena.len[v]
                        && arena.slice(u) == arena.slice(v);

                    if same_elems {
                        any_merged = true;
                        nv[u] += nv[v];
                        nv[v] = 0;
                        var_mark[v] = NONE_U32;
                        let tail_u = member_tail[u] as usize;
                        member_next[tail_u] = v_u32;
                        member_tail[u] = member_tail[v];
                        buckets.remove(v);
                        adj_len[v] = 0;
                        arena.clear_list(v);
                        hash_next[prev] = next_v;
                    } else {
                        prev = v;
                    }

                    v_u32 = next_v;
                }

                u_u32 = hash_next[u];
            }
        }

        if any_merged {
            le.retain(|&u| var_mark[u as usize] != NONE_U32);
        }

        let rem_weight = (sparse_remaining - perm.len()) as u32;

        if le.len() == 1 {
            let u = le[0] as usize;
            let new_deg = ext_deg_base[u].min(rem_weight.saturating_sub(nv[u])) as usize;
            buckets.update(u, new_deg);
        } else {
            elem_mark[p] = 0;
            elem_total_weight[p] = le_weight;
            arena.set_from_slice(n + p, &le);
            let p_u32 = p as u32;

            for &u_u32 in &le {
                let u = u_u32 as usize;
                let ext_deg = ext_deg_base[u].saturating_add(le_weight - nv[u]);
                arena.push(u, p_u32);
                let new_deg = ext_deg.min(rem_weight.saturating_sub(nv[u])) as usize;
                buckets.update(u, new_deg);
            }
        }
    }

    // Append any remaining sparse supervariables (safety net) and deferred dense nodes.
    for (v, &vm) in var_mark.iter().enumerate() {
        if vm != NONE_U32 {
            let mut member = v as u32;

            while member != NONE_U32 {
                let m = member as usize;
                perm.push(m);
                member = member_next[m];
            }
        }
    }

    perm.extend(dense_nodes);
    debug_assert_eq!(perm.len(), n);
    perm
}

fn amd_order_raw_usize<I: SparseIndex>(n: usize, ptrs: &[I], indices: &[I]) -> Vec<usize> {
    // 1. Build symmetrized adjacency lists `A + A^T` without self-loops or duplicates
    //    in a single flat contiguous buffer (`adj_data`).
    let mut raw_deg = vec![0usize; n];
    for c in 0..n {
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();
        for &r_i in &indices[start..end] {
            let r = r_i.to_usize();
            if r != c {
                raw_deg[c] += 1;
                raw_deg[r] += 1;
            }
        }
    }

    let mut adj_start = vec![0usize; n];
    let mut total_raw = 0usize;
    for v in 0..n {
        adj_start[v] = total_raw;
        total_raw += raw_deg[v];
    }

    let mut adj_data = vec![0usize; total_raw];
    // Reuse `raw_deg` as write cursor during scatter, then overwrite with deduplicated `adj_len`.
    let mut adj_len = raw_deg;
    adj_len.copy_from_slice(&adj_start);
    for c in 0..n {
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();
        for &r_i in &indices[start..end] {
            let r = r_i.to_usize();
            if r != c {
                let pc = adj_len[c];
                adj_data[pc] = r;
                adj_len[c] = pc + 1;
                let pr = adj_len[r];
                adj_data[pr] = c;
                adj_len[r] = pr + 1;
            }
        }
    }

    // 2. Sort/deduplicate each vertex's adjacency slice in place and defer dense nodes
    //    (e.g., global power/clock rails in circuits) to the end.
    let dense_thresh = dense_threshold(n);
    let mut alive = vec![true; n];
    let mut dense_nodes = Vec::new();
    for v in 0..n {
        let s = adj_start[v];
        let e = adj_len[v];
        if e <= s {
            adj_len[v] = 0;
            continue;
        }
        let slice = &mut adj_data[s..e];
        slice.sort_unstable();
        let mut write = 1usize;
        for read in 1..slice.len() {
            if slice[read] != slice[write - 1] {
                slice[write] = slice[read];
                write += 1;
            }
        }
        adj_len[v] = write;
        if write > dense_thresh {
            alive[v] = false;
            dense_nodes.push(v);
        }
    }

    // Strip dense nodes out of sparse adjacency slices so quotient-graph work stays O(nnz).
    let mut sparse_edges = 0usize;
    if !dense_nodes.is_empty() {
        for v in 0..n {
            if alive[v] {
                let s = adj_start[v];
                let l = adj_len[v];
                let mut write = 0usize;
                for idx in 0..l {
                    let u = adj_data[s + idx];
                    if alive[u] {
                        adj_data[s + write] = u;
                        write += 1;
                    }
                }
                adj_len[v] = write;
                sparse_edges += write;
            } else {
                adj_len[v] = 0;
            }
        }
    } else {
        for &l in &adj_len {
            sparse_edges += l;
        }
    }

    let mut buckets = DegreeBuckets::new(n);
    let mut nv = vec![0usize; n];
    let mut member_next = vec![NONE; n];
    let mut member_tail: Vec<usize> = (0..n).collect();

    // Slots `0..n` hold `elems_of[v]`; slots `n..2*n` hold `elem_vars[e]`.
    let mut init_caps = vec![0usize; 2 * n];
    let mut sparse_remaining = 0usize;
    for v in 0..n {
        if alive[v] {
            nv[v] = 1;
            let d = adj_len[v];
            buckets.insert(v, d);
            sparse_remaining += 1;
            if d > 0 {
                init_caps[v] = 2;
            }
        }
    }

    let extra_arena_words = sparse_edges.saturating_add(4 * n).max(64);
    let mut arena = FlatArena::with_capacities(&init_caps, extra_arena_words);

    let mut elem_alive = vec![false; n];
    let mut elem_total_weight = vec![0usize; n];
    let mut elem_weight = vec![0usize; n];
    let mut ext_deg_base = vec![0usize; n];
    let mut var_hash = vec![0usize; n];
    let mut hash_head = vec![NONE; n];
    let mut hash_next = vec![NONE; n];
    let mut mark = vec![0usize; n];
    let mut stamp = 0usize;

    let mut le = Vec::with_capacity(n);
    let mut perm = Vec::with_capacity(n);

    while perm.len() < sparse_remaining {
        let Some(p) = buckets.pop_min() else {
            break;
        };
        alive[p] = false;
        nv[p] = 0;

        // Mass-emit all original vertices amalgamated into supervariable `p`.
        let mut member = p;
        while member != NONE {
            perm.push(member);
            member = member_next[member];
        }

        // Form new element `e = p` by taking the union of:
        // - alive direct supervariable neighbors of `p`
        // - alive supervariables in every active element `e_old` adjacent to `p` (absorbing `e_old`).
        stamp += 1;
        let cur_stamp = stamp;
        mark[p] = cur_stamp;
        le.clear();

        let ps = adj_start[p];
        let pl = adj_len[p];
        for idx in 0..pl {
            let u = adj_data[ps + idx];
            if alive[u] && mark[u] != cur_stamp {
                mark[u] = cur_stamp;
                le.push(u);
            }
        }
        adj_len[p] = 0;

        let ep_start = arena.start[p];
        let ep_len = arena.len[p];
        for idx in 0..ep_len {
            let e_old = arena.data[ep_start + idx];
            if !elem_alive[e_old] {
                continue;
            }
            elem_alive[e_old] = false;
            let ev_slot = n + e_old;
            let ev_start = arena.start[ev_slot];
            let ev_len = arena.len[ev_slot];
            for j in 0..ev_len {
                let u = arena.data[ev_start + j];
                if alive[u] && mark[u] != cur_stamp {
                    mark[u] = cur_stamp;
                    le.push(u);
                }
            }
            arena.clear_list(ev_slot);
        }
        arena.clear_list(p);

        if le.is_empty() {
            continue;
        }

        let mut le_weight = 0usize;
        for &u in &le {
            le_weight += nv[u];
        }

        // Compute external-element intersection weights `|L_{e'} \ L_p|` weighted by `nv`:
        // Initialize `elem_weight[e'] = elem_total_weight[e']` on first touch, then subtract
        // `nv[u]` for each `u in le` adjacent to `e'`.
        stamp += 1;
        let w_stamp = stamp;
        for &u in &le {
            let u_nv = nv[u];
            let es = arena.start[u];
            let el = arena.len[u];
            let mut write = 0usize;
            for idx in 0..el {
                let e = arena.data[es + idx];
                if elem_alive[e] {
                    arena.data[es + write] = e;
                    write += 1;
                    if mark[e] != w_stamp {
                        mark[e] = w_stamp;
                        elem_weight[e] = elem_total_weight[e];
                    }
                    elem_weight[e] = elem_weight[e].saturating_sub(u_nv);
                }
            }
            arena.len[u] = write;
        }

        // Prune subsumed elements (`elem_weight[e] == 0`) and covered direct edges (`mark[v] == cur_stamp`),
        // accumulate weighted base external degrees, and hash `(adj[u], elems_of[u])` for supervariable detection.
        for &u in &le {
            let es = arena.start[u];
            let el = arena.len[u];
            let mut e_write = 0usize;
            let mut elem_w = 0usize;
            let mut h = 0usize;
            for idx in 0..el {
                let e = arena.data[es + idx];
                if !elem_alive[e] {
                    continue;
                }
                if elem_weight[e] == 0 {
                    elem_alive[e] = false;
                    arena.clear_list(n + e);
                    continue;
                }
                arena.data[es + e_write] = e;
                e_write += 1;
                elem_w = elem_w.saturating_add(elem_weight[e]);
                h = h.wrapping_add(e.wrapping_mul(0x9e37_79b9));
            }
            arena.len[u] = e_write;

            let as_ = adj_start[u];
            let al = adj_len[u];
            let mut a_write = 0usize;
            let mut adj_w = 0usize;
            for idx in 0..al {
                let v = adj_data[as_ + idx];
                if alive[v] && mark[v] != cur_stamp {
                    adj_data[as_ + a_write] = v;
                    a_write += 1;
                    adj_w += nv[v];
                    h = h.wrapping_add(v.wrapping_mul(0x85eb_ca6b));
                }
            }
            adj_len[u] = a_write;

            ext_deg_base[u] = adj_w.saturating_add(elem_w);
            let bh = h % n;
            var_hash[u] = bh;
            hash_next[u] = hash_head[bh];
            hash_head[bh] = u;
        }

        // Supervariable detection: merge any indistinguishable `v in le` whose canonical
        // `(adj[v], elems_of[v])` matches `u in le` into supervariable `u`.
        for &seed in &le {
            let bh = var_hash[seed];
            let first = hash_head[bh];
            if first == NONE {
                continue;
            }
            hash_head[bh] = NONE;

            let mut u = first;
            while u != NONE {
                let mut prev = u;
                let mut v = hash_next[u];
                while v != NONE {
                    let next_v = hash_next[v];
                    let same_adj = adj_len[u] == adj_len[v]
                        && adj_data[adj_start[u]..adj_start[u] + adj_len[u]]
                            == adj_data[adj_start[v]..adj_start[v] + adj_len[v]];
                    let same_elems = same_adj
                        && arena.len[u] == arena.len[v]
                        && arena.slice(u) == arena.slice(v);
                    if same_elems {
                        nv[u] += nv[v];
                        nv[v] = 0;
                        alive[v] = false;
                        let tail_u = member_tail[u];
                        member_next[tail_u] = v;
                        member_tail[u] = member_tail[v];
                        buckets.remove(v);
                        adj_len[v] = 0;
                        arena.clear_list(v);
                        hash_next[prev] = next_v;
                    } else {
                        prev = v;
                    }
                    v = next_v;
                }
                u = hash_next[u];
            }
        }
        le.retain(|&u| alive[u]);

        let rem_weight = sparse_remaining - perm.len();
        if le.len() == 1 {
            // Singleton-element mass elimination: `L_p` collapsed to a single supervariable `u`,
            // so `p` induces zero external coupling beyond `u` itself.
            let u = le[0];
            let new_deg = ext_deg_base[u].min(rem_weight.saturating_sub(nv[u]));
            buckets.update(u, new_deg);
        } else {
            elem_alive[p] = true;
            elem_total_weight[p] = le_weight;
            arena.set_from_slice(n + p, &le);
            for &u in &le {
                let ext_deg = ext_deg_base[u].saturating_add(le_weight - nv[u]);
                arena.push(u, p);
                let new_deg = ext_deg.min(rem_weight.saturating_sub(nv[u]));
                buckets.update(u, new_deg);
            }
        }
    }

    // Append any remaining sparse supervariables (safety net) and deferred dense nodes.
    for (v, &is_alive) in alive.iter().enumerate() {
        if is_alive {
            let mut member = v;
            while member != NONE {
                perm.push(member);
                member = member_next[member];
            }
        }
    }
    perm.extend(dense_nodes);
    debug_assert_eq!(perm.len(), n);
    perm
}

/// Column Approximate Minimum Degree (COLAMD) ordering for an `nrows × ncols` CSC pattern.
///
/// Minimizes fill-in for unsymmetric LU directly on the bipartite column-row incidence graph
/// without ever forming `A^T * A`, using a flat contiguous incidence arena (`O(1)` heap buffers)
/// and supercolumn amalgamation.
///
/// # Errors
///
/// Returns [`SolveError`] wrapping `StructureError::WrongMajor` if `pattern` is not column-major.
pub fn colamd_order<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<Vec<usize>, SolveError> {
    super::check_csc(pattern)?;
    let (nrows, ncols) = pattern.shape();
    Ok(colamd_order_raw(
        nrows,
        ncols,
        pattern.ptrs(),
        pattern.indices(),
    ))
}

pub(crate) fn colamd_order_raw<I: SparseIndex>(
    nrows: usize,
    ncols: usize,
    ptrs: &[I],
    indices: &[I],
) -> Vec<usize> {
    if ncols <= 2 {
        return (0..ncols).collect();
    }

    let dense_col_thresh = dense_threshold(nrows);

    // Empty rows create no edges. Compact very sparse row numbers before
    // building the arena, retaining the original density threshold.
    if nrows > indices.len().saturating_mul(2) {
        let mut rows = indices.to_vec();
        rows.sort_unstable();
        rows.dedup();
        let compact: Vec<_> = indices
            .iter()
            .map(|r| rows.partition_point(|other| other < r))
            .collect();
        return colamd_graph(rows.len(), ncols, ptrs, &compact, dense_col_thresh);
    }

    colamd_graph(nrows, ncols, ptrs, indices, dense_col_thresh)
}

fn colamd_graph<P: SparseIndex, I: SparseIndex>(
    nrows: usize,
    ncols: usize,
    ptrs: &[P],
    indices: &[I],
    dense_col_thresh: usize,
) -> Vec<usize> {
    let dense_row_thresh = dense_threshold(ncols);

    // 1. Identify dense columns and count per-row incidences of sparse columns.
    let mut col_alive = vec![true; ncols];
    let mut dense_cols = Vec::new();
    let mut row_deg = vec![0usize; nrows];

    for c in 0..ncols {
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();
        let deg = end - start;
        if deg > dense_col_thresh {
            col_alive[c] = false;
            dense_cols.push(c);
            continue;
        }
        for &r_i in &indices[start..end] {
            row_deg[r_i.to_usize()] += 1;
        }
    }

    // Drop empty/singleton/dense rows (they contribute 0 or O(n^2) fill-in coupling).
    let mut row_alive = vec![false; nrows];
    let mut col_deg = vec![0usize; ncols];
    for (r, &d) in row_deg.iter().enumerate() {
        if d >= 2 && d <= dense_row_thresh {
            row_alive[r] = true;
        }
    }
    let mut total_incidences = 0usize;
    for c in 0..ncols {
        if !col_alive[c] {
            continue;
        }
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();
        for &r_i in &indices[start..end] {
            let r = r_i.to_usize();
            if row_alive[r] {
                col_deg[c] += 1;
                total_incidences += 1;
            }
        }
    }

    // Arena slots `0..ncols` hold `col_rows[c]`; slots `ncols..ncols + nrows` hold `row_cols[r]`.
    let mut init_caps = vec![0usize; ncols + nrows];
    for c in 0..ncols {
        if col_alive[c] {
            init_caps[c] = col_deg[c];
        }
    }
    for r in 0..nrows {
        if row_alive[r] {
            init_caps[ncols + r] = row_deg[r];
        }
    }
    let extra_words = total_incidences.saturating_add(2 * (ncols + nrows)).max(64);
    let mut arena = FlatArena::with_capacities(&init_caps, extra_words);

    for c in 0..ncols {
        if !col_alive[c] {
            continue;
        }
        let start = ptrs[c].to_usize();
        let end = ptrs[c + 1].to_usize();
        for &r_i in &indices[start..end] {
            let r = r_i.to_usize();
            if row_alive[r] {
                arena.push(c, r);
                arena.push(ncols + r, c);
            }
        }
    }

    let mut row_weight = vec![0usize; nrows];
    for r in 0..nrows {
        if row_alive[r] {
            row_weight[r] = arena.len[ncols + r];
        }
    }

    // 2. Initialize approximate column degree buckets: score[c] = sum_{r in col_rows[c]} (|row[r]| - 1).
    let mut buckets = DegreeBuckets::new(ncols);
    let mut col_nv = vec![0usize; ncols];
    let mut member_next = vec![NONE; ncols];
    let mut member_tail: Vec<usize> = (0..ncols).collect();
    let mut sparse_count = 0usize;

    for c in 0..ncols {
        if col_alive[c] {
            col_nv[c] = 1;
            let cs = arena.start[c];
            let cl = arena.len[c];
            let mut init_score = 0usize;
            for idx in 0..cl {
                let r = arena.data[cs + idx];
                init_score += row_weight[r].saturating_sub(1);
            }
            buckets.insert(c, init_score.min(ncols - 1));
            sparse_count += 1;
        }
    }

    let mut col_mark = vec![0usize; ncols];
    let mut row_mark = vec![0usize; nrows];
    let mut row_shared = vec![0usize; nrows];
    let mut ext_deg_base = vec![0usize; ncols];
    let mut col_hash = vec![0usize; ncols];
    let mut hash_head = vec![NONE; ncols];
    let mut hash_next = vec![NONE; ncols];
    let mut stamp = 0usize;

    let mut merged_cols = Vec::with_capacity(ncols);
    let mut touched_rows = Vec::with_capacity(nrows.min(ncols).max(16));
    let mut perm = Vec::with_capacity(ncols);

    while perm.len() < sparse_count {
        let Some(piv_col) = buckets.pop_min() else {
            break;
        };
        col_alive[piv_col] = false;
        col_nv[piv_col] = 0;

        let mut member = piv_col;
        while member != NONE {
            perm.push(member);
            member = member_next[member];
        }

        // Merge all alive rows incident to `piv_col` into one pivot super-row.
        let mut super_row_id = NONE;
        stamp += 1;
        let c_stamp = stamp;
        col_mark[piv_col] = c_stamp;
        merged_cols.clear();

        let ps = arena.start[piv_col];
        let pl = arena.len[piv_col];
        for idx in 0..pl {
            let r = arena.data[ps + idx];
            if !row_alive[r] {
                continue;
            }
            if super_row_id == NONE {
                super_row_id = r;
            }
            row_alive[r] = false;
            let r_slot = ncols + r;
            let rs = arena.start[r_slot];
            let rl = arena.len[r_slot];
            for j in 0..rl {
                let c = arena.data[rs + j];
                if col_alive[c] && col_mark[c] != c_stamp {
                    col_mark[c] = c_stamp;
                    merged_cols.push(c);
                }
            }
            arena.clear_list(r_slot);
        }
        arena.clear_list(piv_col);

        if merged_cols.is_empty() || super_row_id == NONE {
            continue;
        }

        let mut super_weight = 0usize;
        for &c in &merged_cols {
            super_weight += col_nv[c];
        }

        // Compute remaining external weights `row_shared[r]` for every active row touching `merged_cols`.
        stamp += 1;
        let r_stamp = stamp;
        touched_rows.clear();
        for &c in &merged_cols {
            let c_w = col_nv[c];
            let cs = arena.start[c];
            let cl = arena.len[c];
            let mut write = 0usize;
            for idx in 0..cl {
                let r = arena.data[cs + idx];
                if row_alive[r] {
                    arena.data[cs + write] = r;
                    write += 1;
                    if row_mark[r] != r_stamp {
                        row_mark[r] = r_stamp;
                        row_shared[r] = row_weight[r];
                        touched_rows.push(r);
                    }
                    row_shared[r] = row_shared[r].saturating_sub(c_w);
                }
            }
            arena.len[c] = write;
        }

        // Absorb rows whose remaining columns are completely covered by `merged_cols`.
        for &r in &touched_rows {
            if row_shared[r] == 0 {
                row_alive[r] = false;
                arena.clear_list(ncols + r);
            }
        }

        for &c in &merged_cols {
            let cs = arena.start[c];
            let cl = arena.len[c];
            let mut write = 0usize;
            let mut base_deg = 0usize;
            let mut h = 0usize;
            for idx in 0..cl {
                let r = arena.data[cs + idx];
                if row_alive[r] {
                    arena.data[cs + write] = r;
                    write += 1;
                    base_deg = base_deg.saturating_add(row_shared[r]);
                    h = h.wrapping_add(r.wrapping_mul(0x9e37_79b9));
                }
            }
            arena.len[c] = write;
            ext_deg_base[c] = base_deg;
            let bh = h % ncols;
            col_hash[c] = bh;
            hash_next[c] = hash_head[bh];
            hash_head[bh] = c;
        }

        // Supercolumn amalgamation: merge indistinguishable columns in `merged_cols` sharing identical `col_rows`.
        for &seed in &merged_cols {
            let bh = col_hash[seed];
            let first = hash_head[bh];
            if first == NONE {
                continue;
            }
            hash_head[bh] = NONE;

            let mut u = first;
            while u != NONE {
                let mut prev = u;
                let mut v = hash_next[u];
                while v != NONE {
                    let next_v = hash_next[v];
                    if arena.len[u] == arena.len[v] && arena.slice(u) == arena.slice(v) {
                        col_nv[u] += col_nv[v];
                        col_nv[v] = 0;
                        col_alive[v] = false;
                        let tail_u = member_tail[u];
                        member_next[tail_u] = v;
                        member_tail[u] = member_tail[v];
                        buckets.remove(v);
                        arena.clear_list(v);
                        hash_next[prev] = next_v;
                    } else {
                        prev = v;
                    }
                    v = next_v;
                }
                u = hash_next[u];
            }
        }
        merged_cols.retain(|&c| col_alive[c]);

        let rem_cols = sparse_count - perm.len();
        if merged_cols.len() == 1 {
            // Merged super-row touches only 1 remaining supercolumn so it no longer couples any pair.
            let c_only = merged_cols[0];
            buckets.update(
                c_only,
                ext_deg_base[c_only].min(rem_cols.saturating_sub(col_nv[c_only])),
            );
            continue;
        }

        row_alive[super_row_id] = true;
        row_weight[super_row_id] = super_weight;
        arena.set_from_slice(ncols + super_row_id, &merged_cols);
        for &c in &merged_cols {
            let ext_deg = ext_deg_base[c].saturating_add(super_weight - col_nv[c]);
            arena.push(c, super_row_id);
            buckets.update(c, ext_deg.min(rem_cols.saturating_sub(col_nv[c])));
        }
    }

    for (c, &alive) in col_alive.iter().enumerate() {
        if alive {
            let mut member = c;
            while member != NONE {
                perm.push(member);
                member = member_next[member];
            }
        }
    }
    perm.extend(dense_cols);
    debug_assert_eq!(perm.len(), ncols);
    perm
}

/// Compute a Reverse Cuthill–McKee (`RCM`) bandwidth-reducing symmetric permutation on the
/// undirected graph of `A + Aᵀ` for a square CSC or CSR pattern.
///
/// Returns `perm` (`len == n`) where `perm[new_idx] = orig_idx`. Uses George–Liu pseudo-peripheral
/// starting vertices per connected component and sorts neighbors by ascending degree for
/// deterministic bandwidth and profile reduction.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn rcm_order<I: SparseIndex>(pattern: &CompressedPattern<I>) -> Result<Vec<usize>, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }
    let n = pattern.nrows();
    if n <= 1 {
        return Ok((0..n).collect());
    }
    Ok(rcm_order_raw(n, pattern.ptrs(), pattern.indices()))
}

/// Internal Reverse Cuthill–McKee ordering directly from raw square CSC/CSR arrays `(ptrs, indices)`.
pub(crate) fn rcm_order_raw<I: SparseIndex>(n: usize, ptrs: &[I], indices: &[I]) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }

    // 1. Build undirected adjacency lists of `A + Aᵀ` (deduplicated, excluding self-loops).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for lane in 0..n {
        let s = ptrs[lane].to_usize();
        let e = ptrs[lane + 1].to_usize();
        for &nbr_i in &indices[s..e] {
            let nbr = nbr_i.to_usize();
            if nbr != lane {
                adj[lane].push(nbr);
                adj[nbr].push(lane);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }
    let degrees: Vec<usize> = adj.iter().map(Vec::len).collect();

    // Sort each neighbor list by `(degree, vertex_index)` once for fast deterministic CM BFS.
    for list in &mut adj {
        list.sort_unstable_by_key(|&v| (degrees[v], v));
    }

    let mut visited = vec![false; n];
    let mut perm = Vec::with_capacity(n);
    let mut queue = std::collections::VecDeque::new();
    let mut bfs_dist = vec![usize::MAX; n];
    let mut bfs_seen = Vec::new();

    for start_scan in 0..n {
        if visited[start_scan] {
            continue;
        }
        // Pick the minimum-degree unvisited vertex as the initial seed for this component.
        // Wait: scanning linearly for the first unvisited node and finding the minimum-degree
        // vertex inside its connected component handles arbitrary disconnected graphs cleanly.
        let mut root = start_scan;
        let mut best_ecc = 0usize;

        // George–Liu pseudo-peripheral vertex search (typically converges in 2–3 passes).
        for _ in 0..8 {
            queue.clear();
            bfs_seen.clear();
            bfs_dist[root] = 0;
            queue.push_back(root);
            bfs_seen.push(root);

            let mut max_d = 0usize;
            while let Some(u) = queue.pop_front() {
                let du = bfs_dist[u];
                if du > max_d {
                    max_d = du;
                }
                for &v in &adj[u] {
                    if bfs_dist[v] == usize::MAX {
                        bfs_dist[v] = du + 1;
                        queue.push_back(v);
                        bfs_seen.push(v);
                    }
                }
            }

            // Choose minimum-degree vertex in the deepest BFS level (tie-break by smallest index).
            let mut next_root = root;
            let mut next_deg = usize::MAX;
            for &u in &bfs_seen {
                if bfs_dist[u] == max_d {
                    let deg = degrees[u];
                    if deg < next_deg || (deg == next_deg && u < next_root) {
                        next_deg = deg;
                        next_root = u;
                    }
                }
                bfs_dist[u] = usize::MAX;
            }

            if max_d > best_ecc {
                best_ecc = max_d;
                root = next_root;
            } else {
                // On the first pass when `max_d == 0` (isolated vertex), `root` is already optimal.
                break;
            }
        }

        // Cuthill–McKee BFS from `root`, appending neighbors in ascending degree order, then reverse.
        let comp_start = perm.len();
        visited[root] = true;
        queue.clear();
        queue.push_back(root);
        while let Some(u) = queue.pop_front() {
            perm.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        perm[comp_start..].reverse();
    }

    debug_assert_eq!(perm.len(), n);
    perm
}

/// Compute a Nested Dissection (`ND`) fill-reducing symmetric permutation on the undirected
/// graph of `A + Aᵀ` for a square CSC or CSR pattern.
///
/// Recursively bisects connected components using George–Liu pseudo-peripheral BFS level
/// separators with greedy vertex-separator refinement, ordering left and right subdomains
/// recursively ahead of their separator and switching to local AMD on small leaf subgraphs.
/// Returns `perm` (`len == n`) where `perm[new_idx] = orig_idx`.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn nested_dissection_order<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<Vec<usize>, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = pattern.nrows();
    if n <= 1 {
        return Ok((0..n).collect());
    }

    Ok(nested_dissection_order_raw(
        n,
        pattern.ptrs(),
        pattern.indices(),
    ))
}

/// Internal Nested Dissection ordering directly from raw square CSC/CSR arrays `(ptrs, indices)`.
pub(crate) fn nested_dissection_order_raw<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }
    if n <= 32 {
        return amd_order_raw(n, ptrs, indices);
    }

    // Build deduplicated undirected adjacency lists of `A + Aᵀ`.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for lane in 0..n {
        let s = ptrs[lane].to_usize();
        let e = ptrs[lane + 1].to_usize();
        for &nbr_i in &indices[s..e] {
            let nbr = nbr_i.to_usize();
            if nbr != lane {
                adj[lane].push(nbr);
                adj[nbr].push(lane);
            }
        }
    }
    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    let mut work = NdWork {
        in_sub: vec![false; n],
        local_id: vec![NONE; n],
        dist: vec![usize::MAX; n],
        part: vec![0u8; n],
        queue: std::collections::VecDeque::with_capacity(n),
        bfs_order: Vec::with_capacity(n),
    };

    let all_nodes: Vec<usize> = (0..n).collect();
    let mut perm = Vec::with_capacity(n);
    nd_recurse(&all_nodes, &adj, &mut work, &mut perm);

    debug_assert_eq!(perm.len(), n);
    perm
}

struct NdWork {
    in_sub: Vec<bool>,
    local_id: Vec<usize>,
    dist: Vec<usize>,
    /// Partition tag inside the active subgraph: 0 = outside, 1 = left (A), 2 = right (B), 3 = separator (S).
    part: Vec<u8>,
    queue: std::collections::VecDeque<usize>,
    bfs_order: Vec<usize>,
}

fn order_subgraph_amd(
    nodes: &[usize],
    adj: &[Vec<usize>],
    work: &mut NdWork,
    out: &mut Vec<usize>,
) {
    let m = nodes.len();
    if m <= 2 {
        out.extend_from_slice(nodes);
        return;
    }

    for (loc, &v) in nodes.iter().enumerate() {
        work.local_id[v] = loc;
    }

    let mut sub_ptrs = Vec::with_capacity(m + 1);
    let mut sub_rows = Vec::new();
    sub_ptrs.push(0usize);
    for &u in nodes {
        for &v in &adj[u] {
            let loc_v = work.local_id[v];
            if loc_v != NONE {
                sub_rows.push(loc_v);
            }
        }
        sub_ptrs.push(sub_rows.len());
    }

    for &v in nodes {
        work.local_id[v] = NONE;
    }

    let local_perm = amd_order_raw(m, &sub_ptrs, &sub_rows);
    for p in local_perm {
        out.push(nodes[p]);
    }
}

fn nd_recurse(nodes: &[usize], adj: &[Vec<usize>], work: &mut NdWork, out: &mut Vec<usize>) {
    const LEAF_THRESHOLD: usize = 32;

    let m = nodes.len();
    if m == 0 {
        return;
    }
    if m <= LEAF_THRESHOLD {
        order_subgraph_amd(nodes, adj, work, out);
        return;
    }

    for &u in nodes {
        work.in_sub[u] = true;
    }

    // 1. Check connected components inside `nodes`.
    let mut components: Vec<Vec<usize>> = Vec::new();
    for &seed in nodes {
        if work.dist[seed] != usize::MAX {
            continue;
        }
        let mut comp = Vec::new();
        work.queue.clear();
        work.dist[seed] = 0;
        work.queue.push_back(seed);
        while let Some(u) = work.queue.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if work.in_sub[v] && work.dist[v] == usize::MAX {
                    work.dist[v] = 1;
                    work.queue.push_back(v);
                }
            }
        }
        components.push(comp);
    }
    for &u in nodes {
        work.dist[u] = usize::MAX;
    }

    if components.len() > 1 {
        for &u in nodes {
            work.in_sub[u] = false;
        }
        for comp in &components {
            nd_recurse(comp, adj, work, out);
        }
        return;
    }

    // 2. Single connected component: George–Liu pseudo-peripheral vertex search.
    let mut root = nodes[0];
    let mut min_deg = usize::MAX;
    for &u in nodes {
        let deg = adj[u].iter().filter(|&&v| work.in_sub[v]).count();
        if deg < min_deg {
            min_deg = deg;
            root = u;
        }
    }

    let mut best_ecc = 0usize;
    let mut final_max_d = 0usize;

    for _ in 0..6 {
        work.queue.clear();
        work.bfs_order.clear();
        work.dist[root] = 0;
        work.queue.push_back(root);
        work.bfs_order.push(root);

        let mut max_d = 0usize;
        while let Some(u) = work.queue.pop_front() {
            let du = work.dist[u];
            if du > max_d {
                max_d = du;
            }
            for &v in &adj[u] {
                if work.in_sub[v] && work.dist[v] == usize::MAX {
                    work.dist[v] = du + 1;
                    work.queue.push_back(v);
                    work.bfs_order.push(v);
                }
            }
        }
        final_max_d = max_d;

        let mut next_root = root;
        let mut next_deg = usize::MAX;
        for &u in &work.bfs_order {
            if work.dist[u] == max_d {
                let deg = adj[u].iter().filter(|&&v| work.in_sub[v]).count();
                if deg < next_deg || (deg == next_deg && u < next_root) {
                    next_deg = deg;
                    next_root = u;
                }
            }
        }

        if max_d > best_ecc {
            best_ecc = max_d;
            root = next_root;
            for &u in &work.bfs_order {
                work.dist[u] = usize::MAX;
            }
        } else {
            break;
        }
    }

    // Re-run BFS from the selected pseudo-peripheral root if dist was cleared.
    if work.dist[root] == usize::MAX {
        work.queue.clear();
        work.bfs_order.clear();
        work.dist[root] = 0;
        work.queue.push_back(root);
        work.bfs_order.push(root);

        final_max_d = 0;
        while let Some(u) = work.queue.pop_front() {
            let du = work.dist[u];
            if du > final_max_d {
                final_max_d = du;
            }
            for &v in &adj[u] {
                if work.in_sub[v] && work.dist[v] == usize::MAX {
                    work.dist[v] = du + 1;
                    work.queue.push_back(v);
                    work.bfs_order.push(v);
                }
            }
        }
    }

    if final_max_d <= 1 {
        for &u in nodes {
            work.dist[u] = usize::MAX;
            work.in_sub[u] = false;
        }
        order_subgraph_amd(nodes, adj, work, out);
        return;
    }

    // 3. Choose median BFS level and extract minimal vertex separator.
    let mut level_counts = vec![0usize; final_max_d + 1];
    for &u in nodes {
        level_counts[work.dist[u]] += 1;
    }

    let half = m / 2;
    let mut accum = 0usize;
    let mut mid_level = 0usize;
    for (lvl, &cnt) in level_counts.iter().enumerate() {
        accum += cnt;
        if accum >= half {
            mid_level = lvl;
            break;
        }
    }
    if mid_level == final_max_d {
        mid_level = final_max_d.saturating_sub(1);
    }

    let mut left_cnt = 0usize;
    let mut right_cnt = 0usize;
    let mut sep_nodes = Vec::new();

    for &u in nodes {
        let d = work.dist[u];
        if d < mid_level {
            work.part[u] = 1;
            left_cnt += 1;
        } else if d > mid_level {
            work.part[u] = 2;
            right_cnt += 1;
        } else {
            let touches_right = adj[u]
                .iter()
                .any(|&v| work.in_sub[v] && work.dist[v] > mid_level);
            if touches_right {
                work.part[u] = 3;
                sep_nodes.push(u);
            } else {
                work.part[u] = 1;
                left_cnt += 1;
            }
        }
    }

    // 4. Greedy separator refinement: shrink |S| while maintaining balance.
    let min_side = (m / 4).max(1);
    for _pass in 0..2 {
        let mut improved = false;
        let mut idx = 0usize;
        while idx < sep_nodes.len() {
            let s = sep_nodes[idx];
            if work.part[s] != 3 {
                sep_nodes.swap_remove(idx);
                continue;
            }

            let mut n_left = 0usize;
            let mut n_right = 0usize;
            for &v in &adj[s] {
                if !work.in_sub[v] {
                    continue;
                }
                match work.part[v] {
                    1 => n_left += 1,
                    2 => n_right += 1,
                    _ => {}
                }
            }

            if n_left == 0 {
                work.part[s] = 2;
                right_cnt += 1;
                sep_nodes.swap_remove(idx);
                improved = true;
                continue;
            }
            if n_right == 0 {
                work.part[s] = 1;
                left_cnt += 1;
                sep_nodes.swap_remove(idx);
                improved = true;
                continue;
            }

            // Try moving `s` into A (pulling its B neighbors into S) if |S| strictly shrinks,
            // or into B (pulling its A neighbors into S) if |S| strictly shrinks.
            if n_right == 0 || (n_right < 1 && left_cnt <= right_cnt) {
                idx += 1;
                continue;
            }

            // Moving `s` into A is net neutral when n_right == 1 and helps balance if left < right.
            if n_right == 1 && left_cnt + 1 < right_cnt && right_cnt > min_side {
                let mut pulled = NONE;
                for &v in &adj[s] {
                    if work.in_sub[v] && work.part[v] == 2 {
                        pulled = v;
                        break;
                    }
                }
                if pulled != NONE {
                    work.part[s] = 1;
                    left_cnt += 1;
                    work.part[pulled] = 3;
                    right_cnt -= 1;
                    sep_nodes[idx] = pulled;
                    improved = true;
                    continue;
                }
            } else if n_left == 1 && right_cnt + 1 < left_cnt && left_cnt > min_side {
                let mut pulled = NONE;
                for &v in &adj[s] {
                    if work.in_sub[v] && work.part[v] == 1 {
                        pulled = v;
                        break;
                    }
                }
                if pulled != NONE {
                    work.part[s] = 2;
                    right_cnt += 1;
                    work.part[pulled] = 3;
                    left_cnt -= 1;
                    sep_nodes[idx] = pulled;
                    improved = true;
                    continue;
                }
            }

            idx += 1;
        }

        if !improved {
            break;
        }
    }

    let mut left_nodes = Vec::with_capacity(left_cnt);
    let mut right_nodes = Vec::with_capacity(right_cnt);
    let mut final_sep = Vec::with_capacity(sep_nodes.len());

    for &u in nodes {
        match work.part[u] {
            1 => left_nodes.push(u),
            2 => right_nodes.push(u),
            _ => final_sep.push(u),
        }
        work.dist[u] = usize::MAX;
        work.part[u] = 0;
        work.in_sub[u] = false;
    }

    if left_nodes.is_empty() || right_nodes.is_empty() {
        order_subgraph_amd(nodes, adj, work, out);
        return;
    }

    nd_recurse(&left_nodes, adj, work, out);
    nd_recurse(&right_nodes, adj, work, out);
    order_subgraph_amd(&final_sep, adj, work, out);
}

/// Compute a Markowitz minimum-degree fill-reducing symmetric permutation `perm` of a square
/// sparse pattern (`n × n`), minimizing `(row_deg - 1) * (col_deg - 1)` on the directed incidence
/// graph while deferring dense power/ground hub nodes to the end.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn markowitz_order<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<Vec<usize>, SolveError> {
    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = pattern.nrows();

    if n <= 1 {
        return Ok((0..n).collect());
    }

    Ok(markowitz_order_raw(n, pattern.ptrs(), pattern.indices()))
}

/// Directed Markowitz minimum-degree ordering on a square `n × n` CSC/CSR pattern.
pub(crate) fn markowitz_order_raw<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
) -> Vec<usize> {
    if n <= 1 {
        return (0..n).collect();
    }

    let mut rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut cols: Vec<Vec<usize>> = vec![Vec::new(); n];

    for c in 0..n {
        let p0 = ptrs[c].to_usize();
        let p1 = ptrs[c + 1].to_usize();

        for &r_i in &indices[p0..p1] {
            let r = r_i.to_usize();

            if r < n && r != c {
                cols[c].push(r);
                rows[r].push(c);
            }
        }
    }

    for v in 0..n {
        rows[v].sort_unstable();
        rows[v].dedup();
        cols[v].sort_unstable();
        cols[v].dedup();
    }

    let dense_thresh = dense_threshold(n);
    let mut deferred = vec![false; n];
    let mut deferred_nodes: Vec<usize> = Vec::new();

    for v in 0..n {
        if rows[v].len() > dense_thresh || cols[v].len() > dense_thresh {
            deferred[v] = true;
            deferred_nodes.push(v);
        }
    }

    // Strip deferred hubs from active adjacency lists so active degrees reflect non-hub fill.
    if !deferred_nodes.is_empty() {
        for v in 0..n {
            if deferred[v] {
                rows[v].clear();
                cols[v].clear();
            } else {
                rows[v].retain(|&u| !deferred[u]);
                cols[v].retain(|&u| !deferred[u]);
            }
        }
    }

    let mut heap: BinaryHeap<Reverse<(usize, usize, usize)>> = BinaryHeap::with_capacity(n);

    for v in 0..n {
        if !deferred[v] {
            let r_deg = rows[v].len();
            let c_deg = cols[v].len();
            heap.push(Reverse((r_deg.saturating_mul(c_deg), r_deg + c_deg, v)));
        }
    }

    let mut perm = Vec::with_capacity(n);
    let mut eliminated = vec![false; n];
    let mut marker = vec![0usize; n];
    let mut mark_tag = 0usize;
    let mut fill_budget = n.saturating_mul(dense_thresh).max(4096);

    while let Some(Reverse((score, deg_sum, v))) = heap.pop() {
        if eliminated[v] || deferred[v] {
            continue;
        }

        let r_deg = rows[v].len();
        let c_deg = cols[v].len();

        if r_deg.saturating_mul(c_deg) != score || r_deg + c_deg != deg_sum {
            continue;
        }

        eliminated[v] = true;
        perm.push(v);

        let v_row = std::mem::take(&mut rows[v]);
        let v_col = std::mem::take(&mut cols[v]);

        // Remove `v` from all active row/column neighbor lists.
        for &r in &v_col {
            if let Some(pos) = rows[r].iter().position(|&x| x == v) {
                rows[r].swap_remove(pos);
            }
        }

        for &c in &v_row {
            if let Some(pos) = cols[c].iter().position(|&x| x == v) {
                cols[c].swap_remove(pos);
            }
        }

        // Insert directed fill-in edges `(r, c)` for `r in v_col`, `c in v_row`.
        if !v_col.is_empty() && !v_row.is_empty() && fill_budget > 0 {
            for &r in &v_col {
                if eliminated[r] || deferred[r] {
                    continue;
                }

                mark_tag += 1;

                for &c_existing in &rows[r] {
                    marker[c_existing] = mark_tag;
                }

                for &c in &v_row {
                    if c == r || eliminated[c] || deferred[c] || marker[c] == mark_tag {
                        continue;
                    }

                    marker[c] = mark_tag;
                    rows[r].push(c);
                    cols[c].push(r);
                    fill_budget = fill_budget.saturating_sub(1);

                    if fill_budget == 0 {
                        break;
                    }
                }

                if fill_budget == 0 {
                    break;
                }
            }
        }

        // Defer newly dense vertices and push updated Markowitz scores onto the heap.
        mark_tag += 1;

        for &u in v_col.iter().chain(v_row.iter()) {
            if eliminated[u] || deferred[u] || marker[u] == mark_tag {
                continue;
            }

            marker[u] = mark_tag;
            let ur = rows[u].len();
            let uc = cols[u].len();

            if ur > dense_thresh || uc > dense_thresh {
                deferred[u] = true;
                deferred_nodes.push(u);
                let u_row = std::mem::take(&mut rows[u]);
                let u_col = std::mem::take(&mut cols[u]);

                for &r in &u_col {
                    if let Some(pos) = rows[r].iter().position(|&x| x == u) {
                        rows[r].swap_remove(pos);
                    }
                }

                for &c in &u_row {
                    if let Some(pos) = cols[c].iter().position(|&x| x == u) {
                        cols[c].swap_remove(pos);
                    }
                }
            } else {
                heap.push(Reverse((ur.saturating_mul(uc), ur + uc, u)));
            }
        }
    }

    // Append any remaining non-eliminated vertices and deferred dense hubs.
    for v in 0..n {
        if !eliminated[v] && !deferred[v] {
            perm.push(v);
        }
    }

    perm.extend(deferred_nodes);
    debug_assert_eq!(perm.len(), n);
    perm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coo::Coo;

    fn assert_valid_permutation(perm: &[usize], n: usize) {
        assert_eq!(perm.len(), n);
        let mut seen = vec![false; n];
        for &v in perm {
            assert!(v < n, "vertex {v} out of range 0..{n}");
            assert!(!seen[v], "duplicate vertex {v}");
            seen[v] = true;
        }
    }

    #[test]
    fn amd_and_colamd_produce_valid_bijections_and_defer_arrow_hub() {
        // 30x30 arrow matrix: hub at node 0!
        // Natural order causes O(n^2) fill-in (~435 entries); AMD & COLAMD must put node 0 LAST
        // (zero fill-in!).
        let n = 30;
        let mut coo = Coo::<f64, u32>::new(n, n);
        coo.push(0, 0, 100.0);
        for i in 1..n {
            coo.push(i, i, 10.0);
            coo.push(i, 0, 1.0);
            coo.push(0, i, 1.0);
        }
        let (mat, _) = coo.compile_csc().unwrap();

        let p_amd = amd_order(mat.pattern()).unwrap();
        let p_colamd = colamd_order(mat.pattern()).unwrap();
        let p_markowitz = markowitz_order(mat.pattern()).unwrap();

        for perm in [&p_amd, &p_colamd, &p_markowitz] {
            assert_valid_permutation(perm, n);
            // Hub node 0 must be deferred to the final 2 vertices (eliminating either of the
            // last 2 vertices produces zero fill-in!).
            assert!(
                perm[n - 2..].contains(&0),
                "hub node 0 was eliminated too early: {perm:?}"
            );
        }
    }

    #[test]
    fn amd_and_colamd_handle_trivial_disconnected_dense_rails_meshes_and_cliques() {
        // 1. 0x0 and 1x1
        let empty = CompressedPattern::new(crate::Major::Col, 0, 0, vec![0u32], vec![]).unwrap();
        assert!(amd_order(&empty).unwrap().is_empty());
        assert!(colamd_order(&empty).unwrap().is_empty());

        let one = CompressedPattern::new(crate::Major::Col, 1, 1, vec![0u32, 1], vec![0]).unwrap();
        assert_eq!(amd_order(&one).unwrap(), vec![0]);
        assert_eq!(colamd_order(&one).unwrap(), vec![0]);

        // 2. Disconnected components + isolated vertices + dense power/ground rails
        let n_disc = 80usize;
        let mut coo_disc = Coo::<f64, u32>::new(n_disc, n_disc);
        for i in 0..n_disc {
            coo_disc.push(i, i, 4.0);
        }
        // Dense rail at node 3 connected to almost all vertices
        for i in 5..n_disc {
            coo_disc.push(3, i, -0.01);
            coo_disc.push(i, 3, -0.01);
        }
        // Disconnected 8-node cliques (e.g. multi-terminal subcircuit blocks)
        for base in [10usize, 25, 45] {
            for u in base..base + 8 {
                for v in base..base + 8 {
                    if u != v {
                        coo_disc.push(u, v, -0.1);
                    }
                }
            }
        }
        let (mat_disc, _) = coo_disc.compile_csc().unwrap();
        let p_amd_disc = amd_order(mat_disc.pattern()).unwrap();
        let p_col_disc = colamd_order(mat_disc.pattern()).unwrap();
        let p_mk_disc = markowitz_order(mat_disc.pattern()).unwrap();
        assert_valid_permutation(&p_amd_disc, n_disc);
        assert_valid_permutation(&p_col_disc, n_disc);
        assert_valid_permutation(&p_mk_disc, n_disc);
        // Dense rail node 3 (> dense_thresh) must be deferred to the very end!
        assert_eq!(*p_amd_disc.last().unwrap(), 3);
        assert_eq!(*p_col_disc.last().unwrap(), 3);
        assert_eq!(*p_mk_disc.last().unwrap(), 3);

        // 3. 64x64 5-point and 9-point 2D meshes (4,096 vertices)
        let side = 64usize;
        let n_mesh = side * side;
        for nine_pt in [false, true] {
            let mut coo = Coo::<f64, u32>::with_capacity(n_mesh, n_mesh, n_mesh * 9);
            for r in 0..side {
                for c in 0..side {
                    let u = r * side + c;
                    coo.push(u, u, 8.0);
                    if c + 1 < side {
                        coo.push(u, u + 1, -1.0);
                        coo.push(u + 1, u, -1.0);
                    }
                    if r + 1 < side {
                        coo.push(u, u + side, -1.0);
                        coo.push(u + side, u, -1.0);
                    }
                    if nine_pt && r + 1 < side && c + 1 < side {
                        coo.push(u, u + side + 1, -0.5);
                        coo.push(u + side + 1, u, -0.5);
                        coo.push(u + 1, u + side, -0.5);
                        coo.push(u + side, u + 1, -0.5);
                    }
                }
            }
            let (mesh, _) = coo.compile_csc().unwrap();
            let p_amd = amd_order(mesh.pattern()).unwrap();
            let p_colamd = colamd_order(mesh.pattern()).unwrap();
            assert_valid_permutation(&p_amd, n_mesh);
            assert_valid_permutation(&p_colamd, n_mesh);
        }
    }
}
