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

mod camd;
mod colamd_rcm;
mod portfolio;
#[cfg(test)]
mod tests;

pub use camd::{amf_order, camd_order, incomplete_nd_camd_order};
pub use colamd_rcm::{colamd_order, markowitz_order, nested_dissection_order, rcm_order};
pub(crate) use colamd_rcm::{
    colamd_order_raw, markowitz_order_raw, nested_dissection_order_raw, rcm_order_raw,
};
pub use portfolio::{
    CircuitOrderingKind, CircuitOrderingResult, select_best_circuit_ordering,
    select_best_circuit_ordering_with_executor,
};
