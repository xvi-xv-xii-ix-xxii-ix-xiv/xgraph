//! Algorithms written once against [`GraphView`](crate::core::GraphView).

pub mod traversal;

pub use traversal::{Traversal, TraversalError};
