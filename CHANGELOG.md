# Changelog

## 3.0.0

A restructuring release. Each algorithm now exists once rather than twice, which is what
made most of the fixes below possible — and, in several cases, is what revealed them.

### Fixed

Wrong answers:

- **Leiden did not produce connected communities**, contrary to its defining guarantee and
  to this crate's own documentation. On a graph of two disconnected components, roughly a
  third of runs placed nodes from both into one community. Three index spaces were being
  mixed: aggregation indexed the current adjacency list with original node indices from the
  second level onwards, node moves wrote community labels into the level that holds
  aggregation mappings, and undersized communities were merged before the hierarchy was
  resolved. The failure depended on hash iteration order as much as on the seed.
- **Parallel edges were reported as bridges**, in both graph types and by two different
  routes. A traversal that ignores the edge it arrived on must exclude that edge, not every
  edge back to the parent node. The same mistake also hid a two-edge cycle from undirected
  cycle detection.
- **Betweenness and closeness on the heterogeneous graph mixed weights into a
  breadth-first sweep**: nodes came off the queue in hop order while distances accumulated
  weights, so the shortest-path counts were wrong for any non-uniform weighting.
- **The heterogeneous centrality measures enumerated nodes as `0..node_count`**, silently
  dropping any node whose identifier exceeded the count.
- **Betweenness on a two-node graph divided by `(n-1)(n-2)`** and returned NaN.
- **`is_dominating_set` checked the wrong edge direction.** A node is dominated when a set
  member has an edge *to* it; the two coincide on undirected graphs, so it passed
  everywhere it was tested.
- **The CSV reader split its input on newlines before parsing**, so a field containing a
  line break — which the writer correctly quotes — came back as a parse failure.
- **The heterogeneous CSV loader did not remap node identifiers**, so after saving a graph
  that had had nodes removed, the edges pointed at the wrong nodes. It also turned a failed
  `add_edge` into edge 0 via `unwrap_or_default`, writing attributes onto an unrelated edge.
- **Graph conversion passed a node identifier where an edge identifier was expected**, and
  copied only the first parallel edge's attributes onto all of them.

Crashes and resource use:

- **Every recursive traversal is now iterative.** A path graph of a few hundred thousand
  nodes aborted the process with a stack overflow; it is now a regression test.
- **The adjacency matrix was sized by the largest node identifier**, so three nodes with
  identifiers 0, 1 and 1,000,000 attempted to allocate a matrix of roughly a trillion cells.
  Rows are indexed by position now.
- **Each PageRank iteration rediscovered inbound links by scanning every node**, costing
  O(|V|²) per round instead of O(|V| + |E|).
- **`get_edges_between` on the heterogeneous graph scanned the entire edge store** — a
  linear scan in the type whose reason for existing is holding many parallel edges.

### Changed

- **Rust edition 2024, and a minimum supported Rust version of 1.85.** The edition sets the
  floor; 1.85 is also comfortably above what every dependency asks for, so no feature
  carries a higher minimum of its own. Edition 2024's stricter pattern rules caught three
  places where an explicit `&` sat inside an already-borrowing pattern, which read as
  dereferencing something it did not.
- **Node and edge identifiers are distinct types carrying a generation.** One can no longer
  be passed where the other is expected, and one held across a removal fails to resolve
  rather than silently naming whatever took the slot.
- **Every algorithm is written against `core::GraphView`** and applies to both graph types,
  to filtered views, to the frozen `CsrView`, and to an `Observed` graph. The per-graph
  algorithm traits remain as deprecated shims that delegate.
- **The heterogeneous graph's `*_by_types` methods are superseded by filtered views.**
  `graph.of_edge_kinds(&["rail"]).has_path(a, b)` replaces `has_path_by_types`, and the same
  applies to every other pair. `filter_edges` takes an arbitrary predicate over the edge.
- **Dijkstra accepts partially ordered weights**, so `f64` works — the trait previously
  demanded `Ord`, which excluded the weights every example in the documentation used.
  Negative and self-incomparable weights are reported instead of yielding a wrong answer.
- **`Graph::remove_edge` is deprecated** in favour of `remove_edges_between` (the same
  pair-scoped behaviour, named for what it does) and `remove_edge_by_id` (one edge).
- **The heterogeneous graph reports typed errors** rather than `String` messages and bare
  `bool` returns.
- **`Node::set_attribute` and `Edge::set_attribute` return the replaced value** instead of a
  `Result` whose error variant was never constructed.
- **`thiserror` throughout**, and a crate-level `xgraph::Error` every error converts into.
- MSRV is declared as 1.75 and checked in CI.

### Added

- Minimum spanning forests, topological ordering, articulation points, and A\*.
- Eigenvector centrality, PageRank and Katz centrality for the homogeneous graph, which
  previously had only degree, betweenness and closeness.
- Graphviz DOT export for any graph or view. The two Python visualisation scripts this
  replaces are removed.
- `CsrView`, a read-optimised projection. Measured: about a fifth off Dijkstra on a
  40,000-node graph, and nothing off a single breadth-first sweep — the module documents
  the numbers and says when not to use it.
- `Observed`, which pairs a graph with something watching it change, and
  `IncrementalComponents`, which maintains connectivity for the cost of a union-find
  operation instead of a fresh sweep per edit.
- `HeterogeneousGraph::remove_node`, which did not exist, along with `Clone` and an edge
  index.
- `serde` support and rayon-backed `par_betweenness_centrality` /
  `par_closeness_centrality`, both behind feature flags.
- CI, property tests, an architecture test that enforces the layering rule, and a fuzz
  target for the CSV loader. The `tests/` directory was empty.

### Removed

- `graph::utils::reverse`, an unused reimplementation of `std::cmp::Reverse`.
- `NodeError` and `EdgeError`, placeholder types whose only variant was never constructed.
- `float-cmp` as a runtime dependency; it was only ever used by tests. `rand` is now behind
  the `community` feature, so a build without it depends on `slab` and `thiserror` alone.
