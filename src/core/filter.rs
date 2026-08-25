//! Views that restrict an underlying graph without copying it.
//!
//! These exist so that "run this algorithm over only these edges" needs no second copy of
//! the algorithm. The heterogeneous graph used to carry a `*_by_types` twin of every
//! method — `has_path` and `has_path_by_types`, `has_cycle` and `has_cycle_by_types`, and
//! so on — each duplicating its sibling's traversal. Filtering the *view* instead of the
//! *algorithm* collapses every one of those pairs back into a single implementation, and
//! composes: an edge filter and a node filter can be stacked.

use crate::core::view::{EdgeId, GraphView, Link, NodeId};

/// A view of a graph restricted to the edges a predicate accepts.
///
/// # Examples
/// ```rust
/// # #[cfg(feature = "graph")] {
/// use xgraph::core::{EdgeFiltered, GraphView};
/// use xgraph::graph::Graph;
///
/// let mut graph = Graph::<u32, &str, &str>::new(false);
/// let a = graph.add_node("A");
/// let b = graph.add_node("B");
/// let rail = graph.add_edge(a, b, 1, "rail").unwrap();
/// graph.add_edge(a, b, 2, "road").unwrap();
///
/// // Only the rail edge survives the filter, so `a` has exactly one link.
/// let rail_only = EdgeFiltered::new(&graph, |edge| edge == rail);
/// assert_eq!(rail_only.links(a).count(), 1);
/// assert_eq!(rail_only.edge_count(), 1);
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct EdgeFiltered<G, F> {
    inner: G,
    predicate: F,
}

impl<G, F> EdgeFiltered<G, F>
where
    G: GraphView,
    F: Fn(EdgeId) -> bool,
{
    /// Restricts `inner` to the edges `predicate` accepts.
    pub fn new(inner: G, predicate: F) -> Self {
        Self { inner, predicate }
    }

    /// Returns the unrestricted view underneath.
    pub fn inner(&self) -> &G {
        &self.inner
    }
}

/// The link iterator of an [`EdgeFiltered`] view.
pub struct EdgeFilteredLinks<'a, G: GraphView + 'a, F> {
    links: G::Links<'a>,
    predicate: &'a F,
}

impl<'a, G, F> Iterator for EdgeFilteredLinks<'a, G, F>
where
    G: GraphView + 'a,
    F: Fn(EdgeId) -> bool,
{
    type Item = Link<G::Weight>;

    fn next(&mut self) -> Option<Self::Item> {
        self.links.by_ref().find(|link| (self.predicate)(link.edge))
    }
}

impl<G, F> GraphView for EdgeFiltered<G, F>
where
    G: GraphView,
    F: Fn(EdgeId) -> bool,
{
    type Weight = G::Weight;
    type NodeIds<'a>
        = G::NodeIds<'a>
    where
        Self: 'a;
    type Links<'a>
        = EdgeFilteredLinks<'a, G, F>
    where
        Self: 'a;

    fn is_directed(&self) -> bool {
        self.inner.is_directed()
    }

    fn node_count(&self) -> usize {
        self.inner.node_count()
    }

    fn edge_count(&self) -> usize {
        // Counted rather than delegated: the filter is expressed over edges, so the answer
        // has to reflect it. Each undirected edge is reported once by walking the node IDs
        // in ascending order and only counting a link whose far end is not behind us.
        self.inner
            .node_ids()
            .map(|node| {
                self.links(node)
                    .filter(|link| self.inner.is_directed() || link.target >= node)
                    .count()
            })
            .sum()
    }

    fn contains_node(&self, node: NodeId) -> bool {
        self.inner.contains_node(node)
    }

    fn node_ids(&self) -> Self::NodeIds<'_> {
        self.inner.node_ids()
    }

    fn links(&self, node: NodeId) -> Self::Links<'_> {
        EdgeFilteredLinks {
            links: self.inner.links(node),
            predicate: &self.predicate,
        }
    }

    fn edge_endpoints(&self, edge: EdgeId) -> Option<(NodeId, NodeId)> {
        if (self.predicate)(edge) {
            self.inner.edge_endpoints(edge)
        } else {
            None
        }
    }
}

/// A view of a graph restricted to the nodes a predicate accepts.
///
/// Edges to rejected nodes disappear along with them, which is what makes this an induced
/// subgraph rather than a graph with dangling links.
///
/// # Examples
/// ```rust
/// # #[cfg(feature = "graph")] {
/// use xgraph::core::{GraphView, NodeFiltered};
/// use xgraph::graph::Graph;
///
/// let mut graph = Graph::<u32, u32, &str>::new(false);
/// let a = graph.add_node(1);
/// let b = graph.add_node(2);
/// let c = graph.add_node(3);
/// graph.add_edge(a, b, 1, "").unwrap();
/// graph.add_edge(b, c, 1, "").unwrap();
///
/// let without_b = NodeFiltered::new(&graph, move |node| node != b);
/// assert_eq!(without_b.node_count(), 2);
/// assert_eq!(without_b.links(a).count(), 0);
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct NodeFiltered<G, F> {
    inner: G,
    predicate: F,
}

impl<G, F> NodeFiltered<G, F>
where
    G: GraphView,
    F: Fn(NodeId) -> bool,
{
    /// Restricts `inner` to the nodes `predicate` accepts.
    pub fn new(inner: G, predicate: F) -> Self {
        Self { inner, predicate }
    }

    /// Returns the unrestricted view underneath.
    pub fn inner(&self) -> &G {
        &self.inner
    }
}

/// The node iterator of a [`NodeFiltered`] view.
pub struct NodeFilteredIds<'a, G: GraphView + 'a, F> {
    ids: G::NodeIds<'a>,
    predicate: &'a F,
}

impl<'a, G, F> Iterator for NodeFilteredIds<'a, G, F>
where
    G: GraphView + 'a,
    F: Fn(NodeId) -> bool,
{
    type Item = NodeId;

    fn next(&mut self) -> Option<Self::Item> {
        self.ids.by_ref().find(|&id| (self.predicate)(id))
    }
}

/// The link iterator of a [`NodeFiltered`] view.
pub struct NodeFilteredLinks<'a, G: GraphView + 'a, F> {
    links: G::Links<'a>,
    predicate: &'a F,
    node_admitted: bool,
}

impl<'a, G, F> Iterator for NodeFilteredLinks<'a, G, F>
where
    G: GraphView + 'a,
    F: Fn(NodeId) -> bool,
{
    type Item = Link<G::Weight>;

    fn next(&mut self) -> Option<Self::Item> {
        if !self.node_admitted {
            return None;
        }
        self.links
            .by_ref()
            .find(|link| (self.predicate)(link.target))
    }
}

impl<G, F> GraphView for NodeFiltered<G, F>
where
    G: GraphView,
    F: Fn(NodeId) -> bool,
{
    type Weight = G::Weight;
    type NodeIds<'a>
        = NodeFilteredIds<'a, G, F>
    where
        Self: 'a;
    type Links<'a>
        = NodeFilteredLinks<'a, G, F>
    where
        Self: 'a;

    fn is_directed(&self) -> bool {
        self.inner.is_directed()
    }

    fn node_count(&self) -> usize {
        self.node_ids().count()
    }

    fn edge_count(&self) -> usize {
        self.node_ids()
            .map(|node| {
                self.links(node)
                    .filter(|link| self.inner.is_directed() || link.target >= node)
                    .count()
            })
            .sum()
    }

    fn contains_node(&self, node: NodeId) -> bool {
        (self.predicate)(node) && self.inner.contains_node(node)
    }

    fn node_ids(&self) -> Self::NodeIds<'_> {
        NodeFilteredIds {
            ids: self.inner.node_ids(),
            predicate: &self.predicate,
        }
    }

    fn links(&self, node: NodeId) -> Self::Links<'_> {
        NodeFilteredLinks {
            links: self.inner.links(node),
            predicate: &self.predicate,
            node_admitted: (self.predicate)(node),
        }
    }

    fn edge_endpoints(&self, edge: EdgeId) -> Option<(NodeId, NodeId)> {
        self.inner
            .edge_endpoints(edge)
            .filter(|&(from, to)| (self.predicate)(from) && (self.predicate)(to))
    }
}
