//! Shortest path algorithms for weighted graphs
//!
//! This module provides Dijkstra's algorithm for graphs with non-negative edge weights,
//! reporting either the distances alone, the distances together with the predecessor tree,
//! or a single reconstructed route.
//!
//! # Features
//! - Dijkstra's algorithm from a single source, for directed and undirected graphs
//! - Path reconstruction, not just distances
//! - Weights only need to be partially ordered, so floating-point weights are supported
//! - Violated preconditions (negative or incomparable weights) are reported as errors
//!   rather than silently producing a wrong answer
//!
//! # Examples
//!
//! Integer weights:
//! ```rust
//! use xgraph::graph::graph::Graph;
//! use xgraph::graph::algorithms::shortest_path::ShortestPath;
//!
//! let mut graph = Graph::<u32, &str, &str>::new(false);
//! let a = graph.add_node("A");
//! let b = graph.add_node("B");
//! graph.add_edge(a, b, 10, "road").unwrap();
//!
//! let distances = graph.dijkstra(a).unwrap();
//! assert_eq!(distances[&b], 10);
//! ```
//!
//! Floating-point weights and a reconstructed route:
//! ```rust
//! use xgraph::graph::graph::Graph;
//! use xgraph::graph::algorithms::shortest_path::ShortestPath;
//!
//! let mut graph = Graph::<f64, &str, &str>::new(false);
//! let a = graph.add_node("A");
//! let b = graph.add_node("B");
//! let c = graph.add_node("C");
//! graph.add_edge(a, b, 1.5, "road").unwrap();
//! graph.add_edge(b, c, 2.25, "road").unwrap();
//!
//! let (route, cost) = graph.shortest_path_to(a, c).unwrap().unwrap();
//! assert_eq!(route, vec![a, b, c]);
//! assert_eq!(cost, 3.75);
//! ```

use crate::graph::graph::{Graph, NodeId};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fmt::Debug;
use std::hash::Hash;
use std::ops::Add;

/// Error type for shortest path computation failures.
#[derive(Debug)]
pub enum ShortestPathError {
    /// Indicates that the starting node does not exist in the graph.
    InvalidStartNode(NodeId),
    /// Indicates that the target node does not exist in the graph.
    InvalidTargetNode(NodeId),
    /// Indicates that a neighbor node referenced in the graph does not exist.
    InvalidNeighborNode(NodeId),
    /// Indicates an edge with a negative weight, which Dijkstra's algorithm cannot handle.
    ///
    /// Rather than returning a plausible-looking but wrong distance map, the precondition
    /// is reported. Use a Bellman-Ford style algorithm for graphs with negative weights.
    NegativeWeight {
        /// The node the offending edge leaves.
        from: NodeId,
        /// The node the offending edge enters.
        to: NodeId,
    },
    /// Indicates a weight that does not compare with itself, such as a floating-point NaN.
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
/// needs. Weights are only required to be partially ordered; every cost that reaches the
/// queue is checked to compare with itself beforehand, so the fallback to `Ordering::Equal`
/// below is unreachable in practice and never silently reorders the queue.
#[derive(Copy, Clone)]
struct State<W> {
    /// The current shortest known cost to reach this node.
    cost: W,
    /// The node this state refers to.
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
        other
            .cost
            .partial_cmp(&self.cost)
            .unwrap_or(Ordering::Equal)
    }
}

impl<W: PartialOrd> PartialOrd for State<W> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Trait for shortest path calculations in weighted graphs.
///
/// # Type Parameters
/// - `W`: Edge weight type. Must be addable, copyable, partially ordered, and have a
///   `Default` that represents zero.
/// - `N`: Node data type, must be clonable, equatable, hashable, and debuggable.
/// - `E`: Edge data type, must be clonable and debuggable.
pub trait ShortestPath<W, N, E>
where
    W: Add<Output = W> + PartialOrd + Copy + Default,
    N: Clone + Eq + Hash + Debug,
    E: Clone + Default + Debug,
{
    /// Calculates shortest path distances from a start node using Dijkstra's algorithm.
    ///
    /// # Returns
    /// - `Ok(HashMap<NodeId, W>)` mapping every reachable node to its distance from `start`.
    ///   Unreachable nodes are absent from the map.
    /// - `Err(ShortestPathError)` if the start node is invalid, or if an edge violates the
    ///   algorithm's preconditions.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::graph::Graph;
    /// use xgraph::graph::algorithms::shortest_path::{ShortestPath, ShortestPathError};
    ///
    /// let mut graph = Graph::<u32, i32, &str>::new(true);
    /// let a = graph.add_node(0);
    /// let b = graph.add_node(1);
    /// graph.add_edge(a, b, 5, "edge").unwrap();
    ///
    /// let distances = graph.dijkstra(a).unwrap();
    /// assert_eq!(distances.get(&b), Some(&5));
    /// assert!(matches!(
    ///     graph.dijkstra(999),
    ///     Err(ShortestPathError::InvalidStartNode(999))
    /// ));
    /// ```
    fn dijkstra(&self, start: NodeId) -> Result<HashMap<NodeId, W>, ShortestPathError>;

    /// Calculates shortest path distances together with the predecessor tree.
    ///
    /// The second map sends each reachable node other than `start` to the node preceding it
    /// on some shortest route, which is what makes a route reconstructable.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::graph::Graph;
    /// use xgraph::graph::algorithms::shortest_path::ShortestPath;
    ///
    /// let mut graph = Graph::<u32, i32, &str>::new(true);
    /// let a = graph.add_node(0);
    /// let b = graph.add_node(1);
    /// let c = graph.add_node(2);
    /// graph.add_edge(a, b, 1, "").unwrap();
    /// graph.add_edge(b, c, 1, "").unwrap();
    ///
    /// let (distances, predecessors) = graph.dijkstra_with_predecessors(a).unwrap();
    /// assert_eq!(distances[&c], 2);
    /// assert_eq!(predecessors[&c], b);
    /// ```
    #[allow(clippy::type_complexity)]
    fn dijkstra_with_predecessors(
        &self,
        start: NodeId,
    ) -> Result<(HashMap<NodeId, W>, HashMap<NodeId, NodeId>), ShortestPathError>;

    /// Reconstructs one shortest route between two nodes.
    ///
    /// # Returns
    /// - `Ok(Some((route, cost)))` where `route` starts at `start` and ends at `target`.
    /// - `Ok(None)` if `target` is unreachable from `start`.
    /// - `Err(ShortestPathError)` if either endpoint is invalid, or an edge violates the
    ///   algorithm's preconditions.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::graph::Graph;
    /// use xgraph::graph::algorithms::shortest_path::ShortestPath;
    ///
    /// let mut graph = Graph::<u32, i32, &str>::new(true);
    /// let a = graph.add_node(0);
    /// let b = graph.add_node(1);
    /// let unreachable = graph.add_node(2);
    /// graph.add_edge(a, b, 4, "").unwrap();
    ///
    /// assert_eq!(graph.shortest_path_to(a, b).unwrap(), Some((vec![a, b], 4)));
    /// assert_eq!(graph.shortest_path_to(a, unreachable).unwrap(), None);
    /// ```
    fn shortest_path_to(
        &self,
        start: NodeId,
        target: NodeId,
    ) -> Result<Option<(Vec<NodeId>, W)>, ShortestPathError>;
}

impl<W, N, E> ShortestPath<W, N, E> for Graph<W, N, E>
where
    W: Add<Output = W> + PartialOrd + Copy + Default,
    N: Clone + Eq + Hash + Debug,
    E: Clone + Default + Debug,
{
    fn dijkstra(&self, start: NodeId) -> Result<HashMap<NodeId, W>, ShortestPathError> {
        self.dijkstra_with_predecessors(start)
            .map(|(distances, _)| distances)
    }

    fn dijkstra_with_predecessors(
        &self,
        start: NodeId,
    ) -> Result<(HashMap<NodeId, W>, HashMap<NodeId, NodeId>), ShortestPathError> {
        if !self.nodes.contains(start) {
            return Err(ShortestPathError::InvalidStartNode(start));
        }

        let zero = W::default();
        let mut distances = HashMap::new();
        let mut predecessors = HashMap::new();
        let mut heap = BinaryHeap::new();

        distances.insert(start, zero);
        heap.push(State {
            cost: zero,
            node: start,
        });

        while let Some(State { cost, node }) = heap.pop() {
            // Skip stale queue entries: a shorter route to this node was settled after this
            // entry was pushed.
            match distances.get(&node) {
                Some(best) if cost > *best => continue,
                None => continue,
                _ => {}
            }

            for &(neighbor, _, weight) in &self.nodes[node].neighbors {
                if !self.nodes.contains(neighbor) {
                    return Err(ShortestPathError::InvalidNeighborNode(neighbor));
                }
                if weight < zero {
                    return Err(ShortestPathError::NegativeWeight {
                        from: node,
                        to: neighbor,
                    });
                }

                let next_cost = cost + weight;
                // A value that does not compare with itself (a NaN, say) would make the
                // queue's ordering incoherent, so it is rejected before it can enter.
                if next_cost.partial_cmp(&next_cost).is_none() {
                    return Err(ShortestPathError::IncomparableWeight {
                        from: node,
                        to: neighbor,
                    });
                }

                let improved = match distances.get(&neighbor) {
                    Some(current) => next_cost < *current,
                    None => true,
                };
                if improved {
                    distances.insert(neighbor, next_cost);
                    predecessors.insert(neighbor, node);
                    heap.push(State {
                        cost: next_cost,
                        node: neighbor,
                    });
                }
            }
        }

        Ok((distances, predecessors))
    }

    fn shortest_path_to(
        &self,
        start: NodeId,
        target: NodeId,
    ) -> Result<Option<(Vec<NodeId>, W)>, ShortestPathError> {
        if !self.nodes.contains(target) {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Test to check basic functionality of Dijkstra's algorithm.
    #[test]
    fn test_dijkstra_basic() {
        let mut graph = Graph::<u32, (), ()>::new(false);
        let n0 = graph.add_node(());
        let n1 = graph.add_node(());
        let n2 = graph.add_node(());

        graph.add_edge(n0, n1, 2, ()).unwrap();
        graph.add_edge(n1, n2, 3, ()).unwrap();

        let distances = graph.dijkstra(n0).unwrap();
        assert_eq!(distances[&n0], 0);
        assert_eq!(distances[&n1], 2);
        assert_eq!(distances[&n2], 5);
    }

    /// Test to check handling of an unreachable node in the graph.
    #[test]
    fn test_unreachable_node() {
        let mut graph = Graph::<u64, (), ()>::new(true);
        let n0 = graph.add_node(());
        let n1 = graph.add_node(());

        let distances = graph.dijkstra(n0).unwrap();
        assert_eq!(distances.get(&n1), None);
    }

    /// Test to check error handling for an invalid start node.
    #[test]
    fn test_invalid_start_node() {
        let graph = Graph::<u32, (), ()>::new(false);
        assert!(matches!(
            graph.dijkstra(999),
            Err(ShortestPathError::InvalidStartNode(999))
        ));
    }

    /// Floating-point weights were rejected outright while the trait demanded `W: Ord`.
    #[test]
    fn test_dijkstra_with_float_weights() {
        let mut graph = Graph::<f64, (), ()>::new(false);
        let n0 = graph.add_node(());
        let n1 = graph.add_node(());
        let n2 = graph.add_node(());

        graph.add_edge(n0, n1, 1.5, ()).unwrap();
        graph.add_edge(n1, n2, 2.25, ()).unwrap();
        graph.add_edge(n0, n2, 10.0, ()).unwrap();

        let distances = graph.dijkstra(n0).unwrap();
        assert_eq!(distances[&n2], 3.75);
    }

    #[test]
    fn test_shortest_path_reconstruction() {
        let mut graph = Graph::<u32, (), ()>::new(false);
        let n0 = graph.add_node(());
        let n1 = graph.add_node(());
        let n2 = graph.add_node(());
        let n3 = graph.add_node(());

        graph.add_edge(n0, n1, 1, ()).unwrap();
        graph.add_edge(n1, n3, 1, ()).unwrap();
        graph.add_edge(n0, n2, 5, ()).unwrap();
        graph.add_edge(n2, n3, 5, ()).unwrap();

        assert_eq!(
            graph.shortest_path_to(n0, n3).unwrap(),
            Some((vec![n0, n1, n3], 2))
        );
        // A node is trivially reachable from itself at zero cost.
        assert_eq!(graph.shortest_path_to(n0, n0).unwrap(), Some((vec![n0], 0)));
    }

    #[test]
    fn test_unreachable_target_is_none_not_an_error() {
        let mut graph = Graph::<u32, (), ()>::new(true);
        let n0 = graph.add_node(());
        let n1 = graph.add_node(());

        assert_eq!(graph.shortest_path_to(n0, n1).unwrap(), None);
        assert!(matches!(
            graph.shortest_path_to(n0, 999),
            Err(ShortestPathError::InvalidTargetNode(999))
        ));
    }

    /// Dijkstra is simply wrong on negative weights, so the precondition is reported
    /// instead of a plausible-looking distance map.
    #[test]
    fn test_negative_weight_is_rejected() {
        let mut graph = Graph::<i32, (), ()>::new(true);
        let n0 = graph.add_node(());
        let n1 = graph.add_node(());
        graph.add_edge(n0, n1, -3, ()).unwrap();

        assert!(matches!(
            graph.dijkstra(n0),
            Err(ShortestPathError::NegativeWeight { .. })
        ));
    }

    /// A NaN weight would make the priority queue's ordering incoherent.
    #[test]
    fn test_nan_weight_is_rejected() {
        let mut graph = Graph::<f64, (), ()>::new(true);
        let n0 = graph.add_node(());
        let n1 = graph.add_node(());
        graph.add_edge(n0, n1, f64::NAN, ()).unwrap();

        assert!(matches!(
            graph.dijkstra(n0),
            Err(ShortestPathError::IncomparableWeight { .. })
        ));
    }
}
