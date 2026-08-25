//! [`GraphView`] adapter for the [`HeterogeneousGraph`].
//!
//! The heterogeneous graph groups its adjacency by neighbour — `(NodeId, Vec<(EdgeId, W)>)`
//! — while the view is a flat sequence of links, so the iterator below walks both levels.

use crate::core::view::{EdgeId, GraphView, Link, NodeId};
use crate::hgraph::h_edge::EdgeType;
use crate::hgraph::h_graph::HeterogeneousGraph;
use crate::hgraph::h_node::{HNode, NodeType};
use std::fmt::Debug;

/// Iterator over the node IDs of a [`HeterogeneousGraph`].
pub struct HGraphNodeIds<'a, W, N: NodeType> {
    inner: slab::Iter<'a, HNode<W, N>>,
}

impl<'a, W, N: NodeType> Iterator for HGraphNodeIds<'a, W, N> {
    type Item = NodeId;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next().map(|(id, _)| id)
    }
}

/// Iterator over the links leading out of one node of a [`HeterogeneousGraph`].
///
/// Flattens the graph's two-level adjacency into one link per incident edge.
pub struct HGraphLinks<'a, W> {
    neighbors: std::slice::Iter<'a, (NodeId, Vec<(EdgeId, W)>)>,
    current: Option<(NodeId, std::slice::Iter<'a, (EdgeId, W)>)>,
}

impl<'a, W: Copy> Iterator for HGraphLinks<'a, W> {
    type Item = Link<W>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some((target, edges)) = self.current.as_mut() {
                if let Some(&(edge, weight)) = edges.next() {
                    return Some(Link::new(*target, edge, weight));
                }
            }
            let (target, edges) = self.neighbors.next()?;
            self.current = Some((*target, edges.iter()));
        }
    }
}

impl<W, N, E> GraphView for HeterogeneousGraph<W, N, E>
where
    W: Copy + PartialEq + Debug,
    N: NodeType,
    E: EdgeType,
{
    type Weight = W;
    type NodeIds<'a>
        = HGraphNodeIds<'a, W, N>
    where
        Self: 'a;
    type Links<'a>
        = HGraphLinks<'a, W>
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
        self.nodes.contains(node)
    }

    fn node_ids(&self) -> Self::NodeIds<'_> {
        HGraphNodeIds {
            inner: self.nodes.iter(),
        }
    }

    fn links(&self, node: NodeId) -> Self::Links<'_> {
        HGraphLinks {
            neighbors: match self.nodes.get(node) {
                Some(node) => node.neighbors.iter(),
                None => [].iter(),
            },
            current: None,
        }
    }

    fn edge_endpoints(&self, edge: EdgeId) -> Option<(NodeId, NodeId)> {
        self.edges.get(edge).map(|e| (e.from, e.to))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Eq, PartialEq, Hash, Debug)]
    struct City(String);
    impl NodeType for City {
        fn as_string(&self) -> String {
            self.0.clone()
        }
    }

    #[derive(Clone, Debug, Default)]
    struct Route(String);
    impl EdgeType for Route {
        fn as_string(&self) -> String {
            self.0.clone()
        }
    }

    #[test]
    fn test_links_flatten_the_two_level_adjacency() {
        let mut graph = HeterogeneousGraph::<f64, City, Route>::new(false);
        let a = graph.add_node(City("A".into()));
        let b = graph.add_node(City("B".into()));
        let c = graph.add_node(City("C".into()));

        let rail = graph.add_edge(a, b, 1.0, Route("rail".into())).unwrap();
        let road = graph.add_edge(a, b, 2.0, Route("road".into())).unwrap();
        let ferry = graph.add_edge(a, c, 3.0, Route("ferry".into())).unwrap();

        // Two parallel edges to `b` plus one to `c`, as three separate links.
        let mut seen: Vec<_> = graph.links(a).map(|link| (link.target, link.edge)).collect();
        seen.sort_unstable();
        assert_eq!(seen, vec![(b, rail), (b, road), (c, ferry)]);
        assert_eq!(graph.degree(a), 3);
        assert_eq!(graph.node_id_vec(), vec![a, b, c]);
    }
}
