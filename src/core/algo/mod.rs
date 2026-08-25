//! Algorithms written once against [`GraphView`](crate::core::GraphView).

pub mod connectivity;
pub mod traversal;

pub use connectivity::{Connectivity, Predecessors};
pub use traversal::{Traversal, TraversalError};
