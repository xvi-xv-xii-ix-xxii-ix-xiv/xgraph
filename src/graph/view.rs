//! [`GraphView`] adapter for the homogeneous [`Graph`].
//!
//! The adapter lives with the concrete type and depends on `core`, never the other way
//! round, so the abstraction stays free of any knowledge of slab storage.

use crate::core::view::{EdgeId, Generations, GraphView, Link, NodeId};
use crate::graph::edge::Edge;
use crate::graph::graph::Graph;
use crate::graph::node::Node;
use std::fmt::Debug;
use std::hash::Hash;

/// Iterator over the node IDs of a [`Graph`].
///
/// Slab slots are addressed by position, so each is paired with its current generation to
/// form the identifier callers see.
pub struct GraphNodeIds<'a, W, N> {
    inner: slab::Iter<'a, Node<W, N>>,
    generations: &'a Generations,
}

impl<'a, W, N> Iterator for GraphNodeIds<'a, W, N> {
    type Item = NodeId;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .next()
            .map(|(index, _)| NodeId::new(index as u32, self.generations.generation(index)))
    }
}

/// Iterator over the links leading out of one node of a [`Graph`].
pub struct GraphLinks<'a, W> {
    inner: std::slice::Iter<'a, (NodeId, EdgeId, W)>,
}

impl<'a, W: Copy> Iterator for GraphLinks<'a, W> {
    type Item = Link<W>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner
            .next()
            .map(|&(target, edge, weight)| Link::new(target, edge, weight))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<W, N, E> GraphView for Graph<W, N, E>
where
    W: Copy + PartialEq,
    N: Clone + Eq + Hash + Debug,
    E: Clone + Debug,
{
    type Weight = W;
    type NodeIds<'a>
        = GraphNodeIds<'a, W, N>
    where
        Self: 'a;
    type Links<'a>
        = GraphLinks<'a, W>
    where
        Self: 'a;

    fn is_directed(&self) -> bool {
        self.directed
    }

    fn node_count(&self) -> usize {
        self.nodes.len()
    }

    fn edge_count(&self) -> usize {
        self.edges.len()
    }

    fn contains_node(&self, node: NodeId) -> bool {
        self.node(node).is_some()
    }

    fn node_ids(&self) -> Self::NodeIds<'_> {
        GraphNodeIds {
            inner: self.nodes.iter(),
            generations: self.node_generations(),
        }
    }

    fn links(&self, node: NodeId) -> Self::Links<'_> {
        GraphLinks {
            inner: match self.node(node) {
                Some(node) => node.neighbors.iter(),
                // An unknown node has no links rather than being an error, which keeps the
                // trait total and lets algorithms decide for themselves whether a missing
                // node is worth reporting.
                None => [].iter(),
            },
        }
    }

    fn edge_endpoints(&self, edge: EdgeId) -> Option<(NodeId, NodeId)> {
        self.edge(edge).map(|e: &Edge<W, E>| (e.from, e.to))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_view_reports_parallel_edges_separately() {
        let mut graph = Graph::<u32, &str, &str>::new(false);
        let a = graph.add_node("A");
        let b = graph.add_node("B");
        let rail = graph.add_edge(a, b, 1, "rail").unwrap();
        let road = graph.add_edge(a, b, 2, "road").unwrap();

        let edges: Vec<_> = graph.links(a).map(|link| link.edge).collect();
        assert_eq!(edges, vec![rail, road]);
        assert_eq!(graph.degree(a), 2);
        assert_eq!(graph.edge_count(), 2);
        assert_eq!(graph.edge_endpoints(rail), Some((a, b)));
    }

    #[test]
    fn test_view_skips_removed_node_ids() {
        let mut graph = Graph::<u32, u32, ()>::new(false);
        let a = graph.add_node(1);
        let b = graph.add_node(2);
        let c = graph.add_node(3);
        graph.remove_node(b).unwrap();

        assert_eq!(graph.node_id_vec(), vec![a, c]);
        assert!(!graph.contains_node(b));
        assert_eq!(graph.links(b).count(), 0);
    }
}
