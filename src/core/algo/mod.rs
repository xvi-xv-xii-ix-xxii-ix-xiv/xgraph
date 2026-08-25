//! Algorithms written once against [`GraphView`](crate::core::GraphView).

pub mod bridges;
pub mod centrality;
pub mod community;
pub mod connectivity;
pub mod dominating_set;
pub mod shortest_path;
pub mod spanning_tree;
pub mod topological;
pub mod traversal;

pub use bridges::{Bridges, TarjanState};
pub use centrality::{Centrality, CentralityError};
pub use community::{CommunityConfig, CommunityDetection, CommunityDetectionError};
pub use connectivity::{Connectivity, Predecessors};
pub use dominating_set::DominatingSet;
pub use shortest_path::{ShortestPath, ShortestPathError};
pub use spanning_tree::{DisjointSets, SpanningTree};
pub use topological::{TopologicalError, TopologicalSort};
pub use traversal::{Traversal, TraversalError};
