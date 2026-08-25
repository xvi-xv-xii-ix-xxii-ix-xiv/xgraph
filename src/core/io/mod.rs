//! Export formats, written against [`GraphView`](crate::core::GraphView) so that every
//! graph type — and every filtered view of one — can be written out the same way.

pub mod dot;

pub use dot::{DotAttributes, DotStyle, ToDot};
