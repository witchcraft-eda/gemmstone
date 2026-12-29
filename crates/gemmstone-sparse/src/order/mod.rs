//! Multilevel hypergraph partitioning and fill-reducing nested dissection orderings.
//!
//! This module provides deterministic, pure-Rust (`#![forbid(unsafe_code)]`) implementations of:
//! - [`partition_hypergraph_kway`] and [`partition_graph_kway`]: multilevel heavy-edge
//!   coarsening, spectral Fiedler + greedy hypergraph growing initial bisection,
//!   Fiduccia–Mattheyses (`FM`) boundary refinement, recursive balanced $k$-way splitting, and
//!   direct $k$-way `(λ - 1)` connectivity polish.
//! - [`multilevel_nested_dissection_order`] and
//!   [`multilevel_nested_dissection_order_with_options`]: multilevel vertex-separator nested
//!   dissection combining fast CSR heavy-edge graph coarsening, exact minimum-weight bipartite
//!   vertex-separator extraction, two-sided and one-sided vertex-separator FM (`FM-VSEP`)
//!   refinement, and halo-aware constrained `AMD` on leaf subgraphs.

mod coarsen;
mod fm;
pub mod multilevel;
mod nd;
mod rng;

pub(crate) use multilevel::multilevel_nested_dissection_order_raw;
pub use multilevel::{
    Hypergraph, HypergraphPartition, MultilevelNdOptions, PartitionOptions,
    multilevel_nested_dissection_order, multilevel_nested_dissection_order_with_options,
    partition_graph_kway, partition_hypergraph_kway,
};
pub(crate) use nd::multilevel_nd_group_constraints_raw;
