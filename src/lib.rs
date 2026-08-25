//! # xgraph
//!
//! A comprehensive graph theory library providing data structures and algorithms
//! for working with directed and undirected graphs.

pub mod core;
pub mod error;

#[cfg(feature = "graph")]
pub mod graph;
#[cfg(feature = "hgraph")]
pub mod hgraph;

pub mod prelude;

pub use error::{Error, Result};

#[cfg(all(feature = "graph", feature = "community"))]
pub use graph::leiden_clustering;
#[cfg(feature = "graph")]
pub use graph::{
    bridges, centrality, connectivity, search, shortest_path, wiedemann_ford, Edge, Graph, Node,
};

#[cfg(all(feature = "hgraph", feature = "community"))]
pub use hgraph::h_leiden_clustering;
#[cfg(feature = "hgraph")]
pub use hgraph::{
    h_bridges, h_centrality, h_connectivity, h_search, h_shortest_path, h_wiedemann_ford, HEdge,
    HGraphError, HNode, HeterogeneousGraph,
};
