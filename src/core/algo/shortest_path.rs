//! Weighted shortest paths, written once against [`GraphView`].
//!
//! Dijkstra's algorithm, reporting either distances alone, distances with the predecessor
//! tree, or one reconstructed route.
//!
//! Weights need only be partially ordered, so floating-point weights work — the homogeneous
//! trait used to demand `Ord`, which excluded `f64` from the library's flagship algorithm
//! while every example in the documentation used it. Preconditions the algorithm actually
//! depends on are checked rather than assumed: a negative weight or a weight that does not
//! compare with itself is reported, instead of yielding a plausible-looking wrong answer.

use crate::core::view::{GraphView, NodeId};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Add;

/// Error type for shortest path computation failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShortestPathError {
    /// The start node does not exist in the graph.
    InvalidStartNode(NodeId),
    /// The target node does not exist in the graph.
    InvalidTargetNode(NodeId),
    /// A neighbour referenced during the search does not exist.
    InvalidNeighborNode(NodeId),
    /// An edge carries a negative weight, which Dijkstra's algorithm cannot handle.
    ///
    /// Use a Bellman-Ford style algorithm for graphs with negative weights.
    NegativeWeight {
        /// The node the offending edge leaves.
        from: NodeId,
        /// The node the offending edge enters.
        to: NodeId,
    },
    /// An edge carries a weight that does not compare with itself, such as a NaN.
    IncomparableWeight {
        /// The node the offending edge leaves.
        from: NodeId,
        /// The node the offending edge enters.
        to: NodeId,
    },
}

impl std::fmt::Display for ShortestPathError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShortestPathError::InvalidStartNode(id) => {
                write!(f, "Invalid start node: node ID {} not found", id)
            }
            ShortestPathError::InvalidTargetNode(id) => {
                write!(f, "Invalid target node: node ID {} not found", id)
            }
            ShortestPathError::InvalidNeighborNode(id) => {
                write!(f, "Invalid neighbor node: node ID {} not found", id)
            }
            ShortestPathError::NegativeWeight { from, to } => write!(
                f,
                "Edge {} -> {} has a negative weight; Dijkstra requires non-negative weights",
                from, to
            ),
            ShortestPathError::IncomparableWeight { from, to } => write!(
                f,
                "Edge {} -> {} has a weight that does not compare with itself (such as NaN)",
                from, to
            ),
        }
    }
}

impl std::error::Error for ShortestPathError {}

/// A node queued in Dijkstra's algorithm, ordered by the cost of reaching it.
///
/// The ordering is inverted so that Rust's max-heap behaves as the min-heap the algorithm
/// needs. Every cost is checked to compare with itself before it reaches the queue, so the
/// fallback to `Ordering::Equal` below is unreachable and never silently reorders it.
#[derive(Copy, Clone)]
struct State<W> {
    cost: W,
    node: NodeId,
}

impl<W: PartialOrd> PartialEq for State<W> {
    fn eq(&self, other: &Self) -> bool {
        self.cost.partial_cmp(&other.cost) == Some(Ordering::Equal)
    }
}

impl<W: PartialOrd> Eq for State<W> {}

impl<W: PartialOrd> Ord for State<W> {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.partial_cmp(&self.cost).unwrap_or(Ordering::Equal)
    }
}

impl<W: PartialOrd> PartialOrd for State<W> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Weighted shortest paths, available on every [`GraphView`] whose weights can be added
/// and compared.
pub trait ShortestPath: GraphView {
    /// Shortest-path distances from `start` to every reachable node.
    ///
    /// Unreachable nodes are absent from the map rather than present with an infinite
    /// distance, so the weight type needs no notion of infinity.
    fn dijkstra(&self, start: NodeId) -> Result<HashMap<NodeId, Self::Weight>, ShortestPathError>
    where
        Self::Weight: Add<Output = Self::Weight> + PartialOrd + Default,
    {
        self.dijkstra_with_predecessors(start)
            .map(|(distances, _)| distances)
    }

    /// Shortest-path distances together with the predecessor tree.
    ///
    /// The second map sends each reachable node other than `start` to the node preceding it
    /// on some shortest route, which is what makes a route reconstructable.
    #[allow(clippy::type_complexity)]
    fn dijkstra_with_predecessors(
        &self,
        start: NodeId,
    ) -> Result<(HashMap<NodeId, Self::Weight>, HashMap<NodeId, NodeId>), ShortestPathError>
    where
        Self::Weight: Add<Output = Self::Weight> + PartialOrd + Default,
    {
        if !self.contains_node(start) {
            return Err(ShortestPathError::InvalidStartNode(start));
        }

        let zero = Self::Weight::default();
        let mut distances = HashMap::from([(start, zero)]);
        let mut predecessors = HashMap::new();
        let mut heap = BinaryHeap::from([State {
            cost: zero,
            node: start,
        }]);

        while let Some(State { cost, node }) = heap.pop() {
            // Skip stale queue entries: a shorter route to this node was settled after this
            // entry was pushed.
            match distances.get(&node) {
                Some(best) if cost > *best => continue,
                None => continue,
                _ => {}
            }

            // One link per incident edge, so parallel edges are all relaxed and the
            // cheapest of them wins without needing a separate minimum-weight step.
            for link in self.links(node) {
                if !self.contains_node(link.target) {
                    return Err(ShortestPathError::InvalidNeighborNode(link.target));
                }
                if link.weight < zero {
                    return Err(ShortestPathError::NegativeWeight {
                        from: node,
                        to: link.target,
                    });
                }

                let next_cost = cost + link.weight;
                // A value that does not compare with itself would make the queue's ordering
                // incoherent, so it is rejected before it can enter.
                if next_cost.partial_cmp(&next_cost).is_none() {
                    return Err(ShortestPathError::IncomparableWeight {
                        from: node,
                        to: link.target,
                    });
                }

                let improved = match distances.get(&link.target) {
                    Some(current) => next_cost < *current,
                    None => true,
                };
                if improved {
                    distances.insert(link.target, next_cost);
                    predecessors.insert(link.target, node);
                    heap.push(State {
                        cost: next_cost,
                        node: link.target,
                    });
                }
            }
        }

        Ok((distances, predecessors))
    }

    /// Reconstructs one shortest route between two nodes.
    ///
    /// # Returns
    /// - `Ok(Some((route, cost)))` where `route` starts at `start` and ends at `target`.
    /// - `Ok(None)` if `target` is unreachable from `start`.
    #[allow(clippy::type_complexity)]
    fn shortest_path_to(
        &self,
        start: NodeId,
        target: NodeId,
    ) -> Result<Option<(Vec<NodeId>, Self::Weight)>, ShortestPathError>
    where
        Self::Weight: Add<Output = Self::Weight> + PartialOrd + Default,
    {
        // Validated in argument order, so a call with two bad IDs names the first one.
        if !self.contains_node(start) {
            return Err(ShortestPathError::InvalidStartNode(start));
        }
        if !self.contains_node(target) {
            return Err(ShortestPathError::InvalidTargetNode(target));
        }

        let (distances, predecessors) = self.dijkstra_with_predecessors(start)?;
        let Some(&total) = distances.get(&target) else {
            return Ok(None);
        };

        let mut route = vec![target];
        let mut current = target;
        while current != start {
            current = *predecessors
                .get(&current)
                .expect("every reachable node other than the start has a predecessor");
            route.push(current);
        }
        route.reverse();

        Ok(Some((route, total)))
    }
}

impl<G: GraphView + ?Sized> ShortestPath for G {}

#[cfg(test)]
#[cfg(feature = "graph")]
mod tests {
    use super::*;
    use crate::core::EdgeFiltered;
    use crate::graph::Graph;

    #[test]
    fn test_float_weights_are_supported() {
        let mut graph = Graph::<f64, u32, ()>::new(false);
        let a = graph.add_node(0);
        let b = graph.add_node(1);
        let c = graph.add_node(2);
        graph.add_edge(a, b, 1.5, ()).unwrap();
        graph.add_edge(b, c, 2.25, ()).unwrap();
        graph.add_edge(a, c, 10.0, ()).unwrap();

        assert_eq!(graph.dijkstra(a).unwrap()[&c], 3.75);
    }

    #[test]
    fn test_the_cheapest_of_several_parallel_edges_wins() {
        let mut graph = Graph::<u32, u32, ()>::new(false);
        let a = graph.add_node(0);
        let b = graph.add_node(1);
        graph.add_edge(a, b, 9, ()).unwrap();
        graph.add_edge(a, b, 3, ()).unwrap();
        graph.add_edge(a, b, 7, ()).unwrap();

        assert_eq!(graph.dijkstra(a).unwrap()[&b], 3);
    }

    #[test]
    fn test_route_reconstruction() {
        let mut graph = Graph::<u32, u32, ()>::new(false);
        let a = graph.add_node(0);
        let b = graph.add_node(1);
        let c = graph.add_node(2);
        let d = graph.add_node(3);
        graph.add_edge(a, b, 1, ()).unwrap();
        graph.add_edge(b, d, 1, ()).unwrap();
        graph.add_edge(a, c, 5, ()).unwrap();
        graph.add_edge(c, d, 5, ()).unwrap();

        assert_eq!(
            graph.shortest_path_to(a, d).unwrap(),
            Some((vec![a, b, d], 2))
        );
        assert_eq!(graph.shortest_path_to(a, a).unwrap(), Some((vec![a], 0)));
    }

    #[test]
    fn test_unreachable_is_none_and_unknown_is_an_error() {
        let mut graph = Graph::<u32, u32, ()>::new(true);
        let a = graph.add_node(0);
        let b = graph.add_node(1);

        assert_eq!(graph.shortest_path_to(a, b).unwrap(), None);
        assert_eq!(
            graph.shortest_path_to(a, 999),
            Err(ShortestPathError::InvalidTargetNode(999))
        );
        assert_eq!(
            graph.dijkstra(999),
            Err(ShortestPathError::InvalidStartNode(999))
        );
    }

    #[test]
    fn test_violated_preconditions_are_reported() {
        let mut negative = Graph::<i32, u32, ()>::new(true);
        let a = negative.add_node(0);
        let b = negative.add_node(1);
        negative.add_edge(a, b, -3, ()).unwrap();
        assert!(matches!(
            negative.dijkstra(a),
            Err(ShortestPathError::NegativeWeight { .. })
        ));

        let mut nan = Graph::<f64, u32, ()>::new(true);
        let a = nan.add_node(0);
        let b = nan.add_node(1);
        nan.add_edge(a, b, f64::NAN, ()).unwrap();
        assert!(matches!(
            nan.dijkstra(a),
            Err(ShortestPathError::IncomparableWeight { .. })
        ));
    }

    #[test]
    fn test_dijkstra_over_a_filtered_view() {
        let mut graph = Graph::<u32, u32, &str>::new(false);
        let a = graph.add_node(0);
        let b = graph.add_node(1);
        let slow = graph.add_edge(a, b, 10, "road").unwrap();
        graph.add_edge(a, b, 2, "rail").unwrap();

        assert_eq!(graph.dijkstra(a).unwrap()[&b], 2);
        let road_only = EdgeFiltered::new(&graph, |edge| edge == slow);
        assert_eq!(road_only.dijkstra(a).unwrap()[&b], 10);
    }
}
