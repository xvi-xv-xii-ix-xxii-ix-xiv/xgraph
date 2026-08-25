//! Algorithms written once against [`GraphView`](crate::core::GraphView).

pub mod bridges;
pub mod centrality;
pub mod connectivity;
pub mod traversal;

pub use bridges::{Bridges, TarjanState};
pub use centrality::{Centrality, CentralityError};
pub use connectivity::{Connectivity, Predecessors};
pub use traversal::{Traversal, TraversalError};
