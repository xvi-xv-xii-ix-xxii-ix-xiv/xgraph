```text
 ____   ____._____  .______  .______  ._______ .___.__  
 \   \_/   /:_ ___\ : __   \ :      \ : ____  |:   |  \ 
  \___ ___/ |   |___|  \____||   .   ||    :  ||   :   |
  /   _   \ |   /  ||   :  \ |   :   ||   |___||   .   |
 /___/ \___\|. __  ||   |___\|___|   ||___|    |___|   |
             :/ |. ||___|        |___|             |___|
             :   :/                                     
                 :                                      
```
[![Crates.io](https://img.shields.io/crates/v/xgraph.svg)](https://crates.io/crates/xgraph)
[![Docs.rs](https://docs.rs/xgraph/badge.svg)](https://docs.rs/xgraph)
![Rust](https://img.shields.io/badge/Rust-1.75+-orange)
![License](https://img.shields.io/badge/License-MIT-blue)

## XGraph: Advanced Graph Algorithms in Rust

XGraph is a Rust library providing high-performance graph algorithms for real-world
problems such as social network analysis, transportation network optimization, and
recommendation systems.

It offers both a generic homogeneous `Graph` and a `HeterogeneousGraph` multigraph in
which nodes and edges can carry multiple distinct types — letting you model intricate
systems featuring:

- *Diverse node types (e.g. users, items, or locations)*
- *Multiple edge types between the same pair of nodes (e.g. friendships, transactions, or routes)*

## 🌟 Why XGraph?

- **Each algorithm written once.** Everything is expressed against one `GraphView`
  abstraction, so the same implementation serves both graph types — and any restricted or
  frozen view of either.
- **Restriction is a view, not a variant.** "Only the rail routes" wraps the graph in a
  filter; every algorithm then applies unchanged, with no `*_by_types` twin of each method.
- **Identifiers that cannot lie.** Node and edge identifiers are distinct types carrying a
  generation, so one cannot be passed for the other and one held across a removal fails to
  resolve rather than silently naming its replacement.
- **Flexible data model**: custom node/edge data, weighted edges, parallel edges, and
  arbitrary string attributes, on both graph types.
- **Easy integration**: CSV import/export, Graphviz DOT output, optional `serde`.

## 💼 Applications

- **Social network analysis**: detect key influencers and communities.
- **Logistics & routing**: find shortest and most reliable paths.
- **Telecommunication networks**: identify critical nodes and links.
- **Recommendation systems**: analyze user–item interaction graphs.

## 📦 Installation

Add XGraph to your `Cargo.toml`:

```toml
[dependencies]
xgraph = "3.0"
```

To pull in only the homogeneous graph, and leave out the one algorithm with a dependency of
its own:

```toml
[dependencies]
xgraph = { version = "3.0", default-features = false, features = ["graph"] }
```

## Features 🌟

### Flexible Graph Structure
- Directed and undirected graphs
- Custom node/edge data types and weighted edges
- Arbitrary string attributes on nodes and edges
- Heterogeneous multigraphs: multiple node/edge types and parallel edges between the same pair of nodes

### Heterogeneous Multigraph Support

`HeterogeneousGraph` (in the `hgraph` module) extends the core graph with:

- **Heterogeneous nodes**: nodes can hold different data types within the same graph, representing distinct entity types (e.g. users and items in a recommendation system).
- **Multiple edge types**: several edges between the same pair of nodes are allowed, each with its own data type and attributes (e.g. "friendship" and "colleague" relationships).
- **Static typing**: node and edge types are defined through the `NodeType` and `EdgeType` traits, so all core functionality is preserved while adding multigraph capabilities.

This is ideal for modeling multi-modal transportation networks (roads, rails, flights)
or social networks with varied interaction types.

### Algorithms

All of them live in `xgraph::core` and apply to either graph type, and to any view of one.

- **Shortest paths**: Dijkstra (distances, predecessor tree, or a reconstructed route) and
  A\*. Weights need only be partially ordered, so `f64` works; negative and NaN weights are
  reported rather than silently producing a wrong answer.
- **Traversal**: reachability, breadth-first paths, depth-first pre- and post-order, cycle
  detection. All iterative — a graph hundreds of thousands of nodes deep is fine.
- **Connectivity**: weakly and strongly connected components (Kosaraju), connectivity
  predicates.
- **Critical structure**: bridges (by edge or by node pair) and articulation points.
- **Spanning trees**: minimum spanning forest (Kruskal).
- **Ordering**: topological sort (Kahn), which names the offending nodes when the graph is
  cyclic.
- **Centrality**: degree, betweenness, closeness, eigenvector, PageRank, Katz.
- **Community detection**: Leiden, with connected communities guaranteed.
- **Dominating sets**: greedy, with a checker for a candidate set.

### Advanced Operations
- Graphviz DOT export, for any graph or filtered view
- `serde` support behind a feature flag
- Adjacency matrix conversion
- Graph validation
- Batch node/edge operations
- Attribute management
- CSV import/export

## Quick Start 🚀

### Homogeneous graph

```rust
use xgraph::core::ShortestPath;
use xgraph::graph::Graph;

let mut graph = Graph::<u32, &str, &str>::new(false);
let a = graph.add_node("A");
let b = graph.add_node("B");
let c = graph.add_node("C");
graph.add_edge(a, b, 5, "road").unwrap();
graph.add_edge(b, c, 3, "road").unwrap();

// Distances, or the route itself with its cost.
assert_eq!(graph.dijkstra(a).unwrap()[&c], 8);
assert_eq!(graph.shortest_path_to(a, c).unwrap(), Some((vec![a, b, c], 8)));
```

### Heterogeneous multigraph

```rust
use xgraph::hgraph::h_graph::HeterogeneousGraph;
use xgraph::hgraph::h_node::NodeType;
use xgraph::hgraph::h_edge::EdgeType;

#[derive(Clone, Eq, PartialEq, Hash, Debug)]
struct City(String);
impl NodeType for City {
    fn as_string(&self) -> String {
        self.0.clone()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Route(String);
impl EdgeType for Route {
    fn as_string(&self) -> String {
        self.0.clone()
    }
}

let mut graph = HeterogeneousGraph::<f64, City, Route>::new(false);
let oslo = graph.add_node(City("Oslo".into()));
let bergen = graph.add_node(City("Bergen".into()));

// Parallel edges of different types between the same pair of nodes.
graph.add_edge(oslo, bergen, 500.0, Route("rail".into())).unwrap();
graph.add_edge(oslo, bergen, 460.0, Route("road".into())).unwrap();

assert_eq!(graph.get_edges_between(oslo, bergen).len(), 2);
```

### Restricting a graph to part of itself

A filtered view is a graph, so every algorithm applies to it. There is no separate
"by types" version of anything.

```rust
use xgraph::core::{ShortestPath, Traversal};
# use xgraph::hgraph::h_edge::EdgeType;
# use xgraph::hgraph::h_node::NodeType;
# use xgraph::hgraph::HeterogeneousGraph;
# #[derive(Clone, Eq, PartialEq, Hash, Debug)]
# struct City(String);
# impl NodeType for City { fn as_string(&self) -> String { self.0.clone() } }
# #[derive(Clone, Debug, Default, PartialEq)]
# struct Route(String);
# impl EdgeType for Route { fn as_string(&self) -> String { self.0.clone() } }
# let mut graph = HeterogeneousGraph::<f64, City, Route>::new(false);
# let oslo = graph.add_node(City("Oslo".into()));
# let bergen = graph.add_node(City("Bergen".into()));
# let tromso = graph.add_node(City("Tromso".into()));
# graph.add_edge(oslo, bergen, 500.0, Route("rail".into())).unwrap();
# graph.add_edge(bergen, tromso, 1600.0, Route("sea".into())).unwrap();

// The whole network connects Oslo to Tromso...
assert!(graph.has_path(oslo, tromso).unwrap());
// ...but the rail network alone does not.
assert!(!graph.of_edge_kinds(&["rail"]).has_path(oslo, tromso).unwrap());
```

### Runnable examples

The repository ships two complete, runnable examples (both features are on by default):

```bash
cargo run --example basic_usage      # homogeneous Graph
cargo run --example h_basic_usage    # heterogeneous multigraph (Viking trade routes)
```

## Cargo Features

- `graph` (default): the homogeneous `Graph` type and its algorithms.
- `hgraph` (default): the `HeterogeneousGraph` multigraph type and its algorithms.
- `community` (default): Leiden community detection. Split out because it is the only
  algorithm here with a dependency of its own — turning it off leaves the crate with a
  single dependency, `slab`.
- `serde`: derives `Serialize`/`Deserialize` on the graph types and their identifiers.
- `parallel`: adds `par_betweenness_centrality` and `par_closeness_centrality`, which
  spread their per-source work across cores. The results are identical to the serial
  methods; only the wall time differs.

## Visualization

Any graph — or any filtered view of one — renders to Graphviz DOT:

```rust
use xgraph::core::ToDot;
use xgraph::graph::Graph;

let mut graph = Graph::<u32, &str, &str>::new(false);
let oslo = graph.add_node("Oslo");
let bergen = graph.add_node("Bergen");
graph.add_edge(oslo, bergen, 500, "rail").unwrap();

std::fs::write("routes.dot", graph.to_dot("routes")).unwrap();
// dot -Tpng routes.dot -o routes.png
```

## Testing ✅

```bash
cargo test --all-features
```

Beyond the usual unit tests, the suite includes:

- **Property tests** driving random sequences of edits and asserting the invariants that
  must hold afterwards — that the structure stays self-consistent, that components
  partition the nodes, that reported bridges are exactly the edges whose removal
  disconnects something, that Dijkstra's distances cannot be improved along any edge.
- **An architecture test** that reads the source and fails if the layering rule is broken.
- **A fuzz target** for the CSV loader, the one place the library consumes input it did not
  produce (`cargo +nightly fuzz run csv_loader`).

## Documentation 📚

Full API documentation is available on [docs.rs](https://docs.rs/xgraph).

## License 📄

MIT License — see [LICENSE](LICENSE) for details.
