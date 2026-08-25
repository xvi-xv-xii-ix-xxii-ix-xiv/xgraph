//! A comprehensive graph implementation supporting directed/undirected graphs,
//! generic node/edge types, weights, and attributes.
//!
//! This module provides a flexible and efficient graph data structure with support for:
//! - Directed and undirected graphs
//! - Generic node and edge data types
//! - Weighted edges
//! - Node and edge attributes
//!
//! # Examples
//!
//! Basic usage:
//!
//! ```rust
//! use xgraph::graph::Graph;
//!
//! let mut graph = Graph::<i32, &str, &str>::new(false);
//! let london = graph.add_node("London");
//! let paris = graph.add_node("Paris");
//! graph.add_edge(london, paris, 343, "Eurostar").unwrap();
//! ```

use crate::core::view::Generations;
use crate::graph::edge::Edge;
use crate::graph::node::Node;
use slab::Slab;
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;

pub use crate::core::view::{EdgeId, NodeId};

/// Error type for graph operations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GraphError {
    /// Indicates that a node with the given ID does not exist.
    #[error("Invalid node ID: {0}")]
    InvalidNodeId(NodeId),
    /// Indicates that an edge between the specified nodes does not exist.
    #[error("Edge not found between nodes {from} and {to}")]
    EdgeNotFound {
        /// The source node of the missing edge.
        from: NodeId,
        /// The target node of the missing edge.
        to: NodeId,
    },
    /// Indicates that no edge with the given ID exists.
    #[error("Invalid edge ID: {0}")]
    InvalidEdgeId(EdgeId),
    /// Indicates an error during adjacency matrix creation or parsing.
    #[error("Matrix error: {0}")]
    MatrixError(String),
}

impl From<GraphError> for std::io::Error {
    /// Lets graph failures propagate out of I/O routines with `?`.
    fn from(error: GraphError) -> Self {
        std::io::Error::new(std::io::ErrorKind::InvalidData, error)
    }
}

/// A generic graph structure with configurable node/edge types and weights.
///
/// # Type Parameters
/// - `W`: Edge weight type (must implement `Copy + PartialEq`)
/// - `N`: Node data type (must implement `Clone + Eq + Hash + Debug`)
/// - `E`: Edge data type (must implement `Clone + Debug`)
///
/// # Fields
/// - `nodes`: Storage for nodes using slab allocation
/// - `edges`: Storage for edges using slab allocation
/// - `directed`: Directionality flag (true for directed graphs)
///
/// # Examples
///
/// Creating a directed graph:
/// ```rust
/// use xgraph::graph::Graph;
/// let mut directed_graph = Graph::<f64, String, ()>::new(true);
/// ```
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Graph<W, N, E>
where
    W: Copy + PartialEq,
    N: Clone + Eq + Hash + Debug,
    E: Clone + Debug,
{
    pub nodes: Slab<Node<W, N>>,
    pub edges: Slab<Edge<W, E>>,
    pub directed: bool,
    /// Maps a normalized `(from, to)` pair to the IDs of the edges connecting them, so that
    /// edge lookups, attribute access, and removal run in time proportional to the number of
    /// parallel edges between the two nodes rather than scanning every edge in the graph.
    #[cfg_attr(
        feature = "serde",
        serde(with = "crate::core::serde_util::map_as_pairs")
    )]
    edge_index: HashMap<(NodeId, NodeId), Vec<EdgeId>>,
    /// Reuse counters for node slots, so an identifier held across a removal stops
    /// resolving instead of silently addressing whatever node took the slot.
    node_generations: Generations,
    /// Reuse counters for edge slots.
    edge_generations: Generations,
}

/// Identifier-level access, available under the struct's own bounds so that the
/// [`GraphView`](crate::core::GraphView) adapter — which is implemented more loosely than
/// the mutating API — can rely on it.
impl<W, N, E> Graph<W, N, E>
where
    W: Copy + PartialEq,
    N: Clone + Eq + Hash + Debug,
    E: Clone + Debug,
{
    /// Returns a node, provided the identifier still names its current occupant.
    pub fn node(&self, node: NodeId) -> Option<&Node<W, N>> {
        self.node_generations
            .is_current(node.index(), node.generation())
            .then(|| self.nodes.get(node.index()))
            .flatten()
    }

    /// Returns a node mutably, provided the identifier is still current.
    pub fn node_mut(&mut self, node: NodeId) -> Option<&mut Node<W, N>> {
        if self
            .node_generations
            .is_current(node.index(), node.generation())
        {
            self.nodes.get_mut(node.index())
        } else {
            None
        }
    }

    /// Whether a node with this identifier exists.
    ///
    /// Mirrors [`GraphView::contains_node`](crate::core::GraphView::contains_node); named
    /// to match it so that neither shadows the other confusingly.
    pub fn contains_node(&self, node: NodeId) -> bool {
        self.node(node).is_some()
    }

    /// Returns an edge mutably, provided the identifier is still current.
    pub fn edge_mut(&mut self, edge: EdgeId) -> Option<&mut Edge<W, E>> {
        if self
            .edge_generations
            .is_current(edge.index(), edge.generation())
        {
            self.edges.get_mut(edge.index())
        } else {
            None
        }
    }

    /// Returns a reference to a single edge by its ID.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// let id = graph.add_edge(a, b, 7, "rail").unwrap();
    /// assert_eq!(graph.edge(id).unwrap().weight, 7);
    /// ```
    pub fn edge(&self, edge_id: EdgeId) -> Option<&Edge<W, E>> {
        self.edge_generations
            .is_current(edge_id.index(), edge_id.generation())
            .then(|| self.edges.get(edge_id.index()))
            .flatten()
    }

    /// The reuse counters for node slots, for adapters that pair a slot with its
    /// generation to form an identifier.
    pub(crate) fn node_generations(&self) -> &Generations {
        &self.node_generations
    }

    /// Every node identifier in the graph, in ascending slot order.
    pub fn node_ids(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.nodes
            .iter()
            .map(|(index, _)| NodeId::new(index as u32, self.node_generations.generation(index)))
    }

    /// Every edge identifier in the graph, in ascending slot order.
    pub fn edge_ids(&self) -> impl Iterator<Item = EdgeId> + '_ {
        self.edges
            .iter()
            .map(|(index, _)| EdgeId::new(index as u32, self.edge_generations.generation(index)))
    }
}

impl<W, N, E> Graph<W, N, E>
where
    W: Copy + Default + PartialEq,
    N: Clone + Eq + Hash + Debug,
    E: Clone + Default + Debug,
{
    /// Creates a new empty graph with specified directionality.
    ///
    /// # Arguments
    /// - `directed`: Set to `true` for a directed graph, `false` for an undirected graph.
    ///
    /// # Returns
    /// A new `Graph` instance.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let undirected_graph = Graph::<i32, &str, ()>::new(false);
    /// ```
    pub fn new(directed: bool) -> Self {
        Self {
            nodes: Slab::new(),
            edges: Slab::new(),
            directed,
            edge_index: HashMap::new(),
            node_generations: Generations::new(),
            edge_generations: Generations::new(),
        }
    }

    /// Adds a node to the graph with associated data.
    ///
    /// # Arguments
    /// - `data`: The data to store in the node.
    ///
    /// # Returns
    /// The `NodeId` of the newly created node.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, ()>::new(false);
    /// let node_id = graph.add_node("Node Data");
    /// ```
    pub fn add_node(&mut self, data: N) -> NodeId {
        let index = self.nodes.insert(Node {
            data,
            neighbors: Vec::new(),
            attributes: HashMap::new(),
        });
        NodeId::new(index as u32, self.node_generations.issue(index))
    }

    /// Removes a node and all its connected edges from the graph.
    ///
    /// # Arguments
    /// - `node`: The `NodeId` of the node to remove.
    ///
    /// # Returns
    /// - `Ok(true)` if the node existed and was removed.
    /// - `Ok(false)` if the node did not exist.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, ()>::new(false);
    /// let node = graph.add_node("Data");
    /// assert!(graph.remove_node(node).unwrap());
    /// ```
    pub fn remove_node(&mut self, node: NodeId) -> Result<bool, GraphError> {
        if !self.contains_node(node) {
            return Ok(false);
        }
        let edges_to_remove: Vec<(EdgeId, NodeId, NodeId)> = self
            .edges
            .iter()
            .filter(|(_, e)| e.from == node || e.to == node)
            .map(|(index, e)| {
                (
                    EdgeId::new(index as u32, self.edge_generations.generation(index)),
                    e.from,
                    e.to,
                )
            })
            .collect();

        for (edge_id, from, to) in edges_to_remove {
            self.edges.remove(edge_id.index());
            self.edge_generations.retire(edge_id.index());
            if let Some(ids) = self.edge_index.get_mut(&(from, to)) {
                ids.retain(|&id| id != edge_id);
                if ids.is_empty() {
                    self.edge_index.remove(&(from, to));
                }
            }
        }

        // Drop neighbor references to the removed node from every other node so the
        // adjacency lists stay consistent with the surviving edges.
        for (_, other) in self.nodes.iter_mut() {
            other.neighbors.retain(|&(neighbor, _, _)| neighbor != node);
        }

        self.nodes.remove(node.index());
        self.node_generations.retire(node.index());
        Ok(true)
    }

    /// Adds an edge between two nodes with a weight and data.
    ///
    /// # Arguments
    /// - `from`: Source node ID.
    /// - `to`: Target node ID.
    /// - `weight`: Edge weight.
    /// - `edge_data`: Edge metadata.
    ///
    /// Parallel edges are permitted: adding an edge between a pair that is already
    /// connected creates an additional, independently addressable edge rather than
    /// replacing the existing one. Use the returned [`EdgeId`] to act on exactly that edge.
    ///
    /// # Returns
    /// - `Ok(EdgeId)` identifying the newly created edge.
    /// - `Err(GraphError::InvalidNodeId)` if either node does not exist.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// let edge = graph.add_edge(a, b, 1, "connection").unwrap();
    /// assert_eq!(graph.edges_between(a, b), vec![edge]);
    /// ```
    pub fn add_edge(
        &mut self,
        from: NodeId,
        to: NodeId,
        weight: W,
        edge_data: E,
    ) -> Result<EdgeId, GraphError> {
        let (from, to) = self.normalize_edge(from, to);

        if !self.contains_node(from) {
            return Err(GraphError::InvalidNodeId(from));
        }
        if !self.contains_node(to) {
            return Err(GraphError::InvalidNodeId(to));
        }

        let edge = Edge {
            from,
            to,
            weight,
            data: edge_data,
            attributes: HashMap::new(),
        };

        let index = self.edges.insert(edge);
        let edge_id = EdgeId::new(index as u32, self.edge_generations.issue(index));
        self.edge_index.entry((from, to)).or_default().push(edge_id);

        self.nodes[from.index()]
            .neighbors
            .push((to, edge_id, weight));
        if !self.directed {
            // An undirected self-loop is recorded twice, so it contributes 2 to the degree,
            // matching the usual graph-theoretic convention.
            self.nodes[to.index()]
                .neighbors
                .push((from, edge_id, weight));
        }

        Ok(edge_id)
    }

    /// Adds multiple nodes to the graph in a batch.
    ///
    /// # Arguments
    /// - `data_iter`: An iterator yielding node data to add.
    ///
    /// # Returns
    /// A vector of `NodeId`s for the added nodes.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let ids = graph.add_nodes_batch(vec!["A", "B", "C"].into_iter());
    /// assert_eq!(ids.len(), 3);
    /// ```
    pub fn add_nodes_batch(&mut self, data_iter: impl Iterator<Item = N>) -> Vec<NodeId> {
        data_iter.map(|data| self.add_node(data)).collect()
    }

    /// Adds multiple edges to the graph in a batch.
    ///
    /// # Arguments
    /// - `edges`: A vector of tuples `(from, to, weight, edge_data)`.
    ///
    /// # Returns
    /// - `Ok(Vec<EdgeId>)` with the IDs of the added edges, in input order.
    /// - `Err(GraphError)` with details of the first failure. Edges added before the
    ///   failure remain in the graph.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// let edges = vec![(a, b, 1, "AB")];
    /// assert_eq!(graph.add_edges_batch(edges).unwrap().len(), 1);
    /// ```
    pub fn add_edges_batch(
        &mut self,
        edges: Vec<(NodeId, NodeId, W, E)>,
    ) -> Result<Vec<EdgeId>, GraphError> {
        edges
            .into_iter()
            .map(|(from, to, weight, data)| self.add_edge(from, to, weight, data))
            .collect()
    }

    /// Returns the IDs of every edge connecting `from` to `to`, in insertion order.
    ///
    /// For an undirected graph the pair is normalized, so the argument order does not
    /// matter. The returned vector is empty when the two nodes are not connected.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// let rail = graph.add_edge(a, b, 1, "rail").unwrap();
    /// let road = graph.add_edge(b, a, 2, "road").unwrap();
    /// assert_eq!(graph.edges_between(a, b), vec![rail, road]);
    /// ```
    pub fn edges_between(&self, from: NodeId, to: NodeId) -> Vec<EdgeId> {
        let (a, b) = self.normalize_edge(from, to);
        self.edge_index.get(&(a, b)).cloned().unwrap_or_default()
    }

    /// Removes exactly one edge, identified by its ID.
    ///
    /// Unlike [`remove_edges_between`](Graph::remove_edges_between), parallel edges between
    /// the same pair of nodes are left untouched.
    ///
    /// # Returns
    /// - `Ok(())` if the edge existed and was removed.
    /// - `Err(GraphError::InvalidEdgeId)` if no edge with that ID exists.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// let rail = graph.add_edge(a, b, 1, "rail").unwrap();
    /// let road = graph.add_edge(a, b, 2, "road").unwrap();
    /// graph.remove_edge_by_id(rail).unwrap();
    /// assert_eq!(graph.edges_between(a, b), vec![road]);
    /// ```
    pub fn remove_edge_by_id(&mut self, edge_id: EdgeId) -> Result<(), GraphError> {
        if !self
            .edge_generations
            .is_current(edge_id.index(), edge_id.generation())
        {
            return Err(GraphError::InvalidEdgeId(edge_id));
        }
        let edge = self
            .edges
            .try_remove(edge_id.index())
            .ok_or(GraphError::InvalidEdgeId(edge_id))?;
        self.edge_generations.retire(edge_id.index());

        let key = (edge.from, edge.to);
        if let Some(ids) = self.edge_index.get_mut(&key) {
            ids.retain(|&id| id != edge_id);
            if ids.is_empty() {
                self.edge_index.remove(&key);
            }
        }

        // Drop only the adjacency entries created by this edge; entries belonging to
        // parallel edges carry a different edge ID and survive.
        for endpoint in [edge.from, edge.to] {
            if let Some(node) = self.nodes.get_mut(endpoint.index()) {
                node.neighbors.retain(|&(_, eid, _)| eid != edge_id);
            }
        }

        Ok(())
    }

    /// Removes every edge connecting `from` to `to`.
    ///
    /// This is a pair-scoped operation: when several parallel edges join the two nodes,
    /// all of them are removed. To remove one specific edge use
    /// [`remove_edge_by_id`](Graph::remove_edge_by_id).
    ///
    /// # Returns
    /// - `Ok(count)` with the number of edges removed.
    /// - `Err(GraphError::EdgeNotFound)` if the two nodes are not connected.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// graph.add_edge(a, b, 1, "rail").unwrap();
    /// graph.add_edge(a, b, 2, "road").unwrap();
    /// assert_eq!(graph.remove_edges_between(a, b).unwrap(), 2);
    /// ```
    pub fn remove_edges_between(&mut self, from: NodeId, to: NodeId) -> Result<usize, GraphError> {
        let (a, b) = self.normalize_edge(from, to);
        let edge_ids = match self.edge_index.remove(&(a, b)) {
            Some(ids) if !ids.is_empty() => ids,
            _ => return Err(GraphError::EdgeNotFound { from, to }),
        };

        let removed = edge_ids.len();
        for &edge_id in &edge_ids {
            self.edges.remove(edge_id.index());
            self.edge_generations.retire(edge_id.index());
        }

        for endpoint in [a, b] {
            if let Some(node) = self.nodes.get_mut(endpoint.index()) {
                node.neighbors
                    .retain(|&(_, eid, _)| !edge_ids.contains(&eid));
            }
        }

        Ok(removed)
    }

    /// Removes every edge between two nodes.
    ///
    /// # Deprecated
    /// The name suggests a single edge is removed, while the operation is pair-scoped.
    /// Use [`remove_edges_between`](Graph::remove_edges_between) for the same behaviour, or
    /// [`remove_edge_by_id`](Graph::remove_edge_by_id) to remove one specific edge.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// graph.add_edge(a, b, 1, "").unwrap();
    /// assert!(graph.remove_edges_between(a, b).is_ok());
    /// ```
    #[deprecated(
        since = "3.0.0",
        note = "removes every parallel edge; use `remove_edges_between` or `remove_edge_by_id`"
    )]
    pub fn remove_edge(&mut self, from: NodeId, to: NodeId) -> Result<(), GraphError> {
        self.remove_edges_between(from, to).map(|_| ())
    }

    /// Creates a graph from an adjacency matrix.
    ///
    /// # Arguments
    /// - `matrix`: A 2D vector representing edge weights.
    /// - `directed`: Graph directionality.
    /// - `default_node`: Default node data for all nodes.
    /// - `default_edge`: Default edge data for all edges.
    ///
    /// # Returns
    /// - `Ok(Graph)` on success.
    /// - `Err(GraphError::MatrixError)` if the matrix is invalid.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let matrix = vec![vec![0, 1], vec![1, 0]];
    /// let graph = Graph::from_adjacency_matrix(&matrix, false, "Node", "").unwrap();
    /// ```
    pub fn from_adjacency_matrix(
        matrix: &[Vec<W>],
        directed: bool,
        default_node: N,
        default_edge: E,
    ) -> Result<Self, GraphError>
    where
        W: PartialEq + Default,
        N: Clone,
        E: Clone,
    {
        if matrix.is_empty() || matrix.iter().any(|row| row.len() != matrix.len()) {
            return Err(GraphError::MatrixError(
                "Matrix must be non-empty and square".to_string(),
            ));
        }

        let mut graph = Graph::new(directed);
        let n = matrix.len();

        // The matrix is positional, so the identifiers are collected in the order the rows
        // describe rather than assumed to equal the row numbers.
        let ids: Vec<NodeId> = (0..n)
            .map(|_| graph.add_node(default_node.clone()))
            .collect();

        let edges: Vec<_> = (0..n)
            .flat_map(|i| {
                let range = if directed { 0..n } else { i..n };
                let edge_data = default_edge.clone();
                let ids = &ids;
                range.filter_map(move |j| {
                    if matrix[i][j] != W::default() {
                        Some((ids[i], ids[j], matrix[i][j], edge_data.clone()))
                    } else {
                        None
                    }
                })
            })
            .collect();

        graph.add_edges_batch(edges)?;
        Ok(graph)
    }

    /// Converts the graph to a dense adjacency matrix.
    ///
    /// Rows and columns are indexed by the node's **position** in ascending node-ID order,
    /// not by the node ID itself. The two coincide while IDs are contiguous, but after a
    /// removal they diverge: sizing the matrix by the largest ID would make a graph holding
    /// three nodes with IDs `0`, `1` and `1_000_000` allocate a matrix of a trillion cells.
    /// Use [`to_adjacency_matrix_with_nodes`](Graph::to_adjacency_matrix_with_nodes) when the
    /// mapping back to node IDs is needed.
    ///
    /// When parallel edges connect a pair of nodes, the last one added determines the cell.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<i32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// graph.add_edge(a, b, 1, "").unwrap();
    /// let matrix = graph.to_adjacency_matrix();
    /// // Rows are positions, not identifiers, so the index comes from the identifier.
    /// assert_eq!(matrix[a.index()][b.index()], 1);
    /// ```
    pub fn to_adjacency_matrix(&self) -> Vec<Vec<W>>
    where
        W: Default + Copy,
    {
        self.to_adjacency_matrix_with_nodes().0
    }

    /// Converts the graph to a dense adjacency matrix along with its row ordering.
    ///
    /// The second element maps each matrix row (and column) to the node ID it stands for,
    /// in ascending ID order.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<i32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// let c = graph.add_node("C");
    /// graph.add_edge(a, c, 7, "").unwrap();
    /// graph.remove_node(b).unwrap();
    ///
    /// let (matrix, nodes) = graph.to_adjacency_matrix_with_nodes();
    /// // Two surviving nodes give a 2x2 matrix, whatever their IDs happen to be.
    /// assert_eq!(nodes, vec![a, c]);
    /// assert_eq!(matrix.len(), 2);
    /// assert_eq!(matrix[0][1], 7);
    /// ```
    pub fn to_adjacency_matrix_with_nodes(&self) -> (Vec<Vec<W>>, Vec<NodeId>)
    where
        W: Default + Copy,
    {
        // `Slab::iter` yields entries in ascending key order, so the row ordering is stable
        // and reproducible across calls.
        let order: Vec<NodeId> = self.node_ids().collect();
        let position: HashMap<NodeId, usize> = order
            .iter()
            .enumerate()
            .map(|(index, &id)| (id, index))
            .collect();

        let size = order.len();
        let mut matrix = vec![vec![W::default(); size]; size];

        for (_, edge) in self.edges.iter() {
            let (Some(&from), Some(&to)) = (position.get(&edge.from), position.get(&edge.to))
            else {
                continue;
            };
            matrix[from][to] = edge.weight;
            if !self.directed {
                matrix[to][from] = edge.weight;
            }
        }

        (matrix, order)
    }

    /// Sets an attribute on a node.
    ///
    /// # Arguments
    /// - `node`: Node ID.
    /// - `key`: Attribute key.
    /// - `value`: Attribute value.
    ///
    /// # Returns
    /// - `Ok(true)` if the attribute was set.
    /// - `Err(GraphError::InvalidNodeId)` if the node does not exist.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, ()>::new(false);
    /// let node = graph.add_node("Data");
    /// graph.set_node_attribute(node, "color".into(), "red".into()).unwrap();
    /// ```
    pub fn set_node_attribute(
        &mut self,
        node: NodeId,
        key: String,
        value: String,
    ) -> Result<bool, GraphError> {
        if let Some(node) = self.node_mut(node) {
            node.attributes.insert(key, value);
            Ok(true)
        } else {
            Err(GraphError::InvalidNodeId(node))
        }
    }

    /// Sets an attribute on every edge connecting two nodes.
    ///
    /// This is a pair-scoped operation: when parallel edges join `from` and `to`, the
    /// attribute is written to all of them. Use
    /// [`set_edge_attribute_by_id`](Graph::set_edge_attribute_by_id) to target one edge.
    ///
    /// # Arguments
    /// - `from`: Source node ID.
    /// - `to`: Target node ID.
    /// - `key`: Attribute key.
    /// - `value`: Attribute value.
    ///
    /// # Returns
    /// - `Ok(true)` if the attribute was set.
    /// - `Err(GraphError::EdgeNotFound)` if no edge exists.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// graph.add_edge(a, b, 1, "").unwrap();
    /// graph.set_edge_attribute(a, b, "type".into(), "road".into()).unwrap();
    /// ```
    pub fn set_edge_attribute(
        &mut self,
        from: NodeId,
        to: NodeId,
        key: String,
        value: String,
    ) -> Result<bool, GraphError> {
        let (a, b) = self.normalize_edge(from, to);
        let edge_ids = match self.edge_index.get(&(a, b)) {
            Some(ids) if !ids.is_empty() => ids.clone(),
            _ => return Err(GraphError::EdgeNotFound { from, to }),
        };
        for id in edge_ids {
            if let Some(edge) = self.edge_mut(id) {
                edge.attributes.insert(key.clone(), value.clone());
            }
        }
        Ok(true)
    }

    /// Sets an attribute on one specific edge.
    ///
    /// # Returns
    /// - `Ok(true)` if the attribute was set.
    /// - `Err(GraphError::InvalidEdgeId)` if no edge with that ID exists.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// let rail = graph.add_edge(a, b, 1, "rail").unwrap();
    /// let road = graph.add_edge(a, b, 2, "road").unwrap();
    /// graph.set_edge_attribute_by_id(rail, "mode".into(), "train".into()).unwrap();
    /// assert_eq!(graph.get_edge_attribute_by_id(rail, "mode"), Some(&"train".into()));
    /// assert_eq!(graph.get_edge_attribute_by_id(road, "mode"), None);
    /// ```
    pub fn set_edge_attribute_by_id(
        &mut self,
        edge_id: EdgeId,
        key: String,
        value: String,
    ) -> Result<bool, GraphError> {
        let edge = self
            .edge_mut(edge_id)
            .ok_or(GraphError::InvalidEdgeId(edge_id))?;
        edge.attributes.insert(key, value);
        Ok(true)
    }

    /// Gets an attribute of one specific edge.
    ///
    /// # Returns
    /// - `Some(&String)` if the edge and the attribute both exist.
    /// - `None` otherwise.
    pub fn get_edge_attribute_by_id(&self, edge_id: EdgeId, key: &str) -> Option<&String> {
        self.edge(edge_id).and_then(|e| e.attributes.get(key))
    }

    /// Gets all attributes of one specific edge.
    ///
    /// # Returns
    /// - `Some(&HashMap<String, String>)` if the edge exists.
    /// - `None` otherwise.
    pub fn get_all_edge_attributes_by_id(
        &self,
        edge_id: EdgeId,
    ) -> Option<&HashMap<String, String>> {
        self.edge(edge_id).map(|e| &e.attributes)
    }

    /// Gets a node attribute value.
    ///
    /// # Arguments
    /// - `node`: Node ID.
    /// - `key`: Attribute key.
    ///
    /// # Returns
    /// - `Some(&String)` if the attribute exists.
    /// - `None` if the node or attribute does not exist.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, ()>::new(false);
    /// let node = graph.add_node("Data");
    /// graph.set_node_attribute(node, "color".into(), "blue".into()).unwrap();
    /// assert_eq!(graph.get_node_attribute(node, "color"), Some(&"blue".into()));
    /// ```
    pub fn get_node_attribute(&self, node: NodeId, key: &str) -> Option<&String> {
        self.node(node).and_then(|n| n.attributes.get(key))
    }

    /// Gets an edge attribute value from the first edge connecting two nodes.
    ///
    /// When parallel edges join `from` and `to`, only the oldest one is consulted. Use
    /// [`edges_between`](Graph::edges_between) together with
    /// [`get_edge_attribute_by_id`](Graph::get_edge_attribute_by_id) to inspect each edge.
    ///
    /// # Arguments
    /// - `from`: Source node ID.
    /// - `to`: Target node ID.
    /// - `key`: Attribute key.
    ///
    /// # Returns
    /// - `Some(&String)` if the attribute exists.
    /// - `None` if the edge or attribute does not exist.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// graph.add_edge(a, b, 1, "").unwrap();
    /// graph.set_edge_attribute(a, b, "type".into(), "rail".into()).unwrap();
    /// assert_eq!(graph.get_edge_attribute(a, b, "type"), Some(&"rail".into()));
    /// ```
    pub fn get_edge_attribute(&self, from: NodeId, to: NodeId, key: &str) -> Option<&String> {
        let (a, b) = self.normalize_edge(from, to);
        self.edge_index
            .get(&(a, b))
            .and_then(|ids| ids.first())
            .and_then(|&id| self.edge(id))
            .and_then(|edge| edge.attributes.get(key))
    }

    /// Gets all attributes of the first edge connecting two nodes.
    ///
    /// When parallel edges join `from` and `to`, only the oldest one is consulted. Use
    /// [`get_all_edge_attributes_by_id`](Graph::get_all_edge_attributes_by_id) for a
    /// specific edge.
    ///
    /// # Arguments
    /// - `from`: Source node ID.
    /// - `to`: Target node ID.
    ///
    /// # Returns
    /// - `Some(&HashMap<String, String>)` if the edge exists.
    /// - `None` if the edge does not exist.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// graph.add_edge(a, b, 1, "").unwrap();
    /// graph.set_edge_attribute(a, b, "type".into(), "air".into()).unwrap();
    /// let attrs = graph.get_all_edge_attributes(a, b).unwrap();
    /// assert_eq!(attrs.get("type"), Some(&"air".into()));
    /// ```
    pub fn get_all_edge_attributes(
        &self,
        from: NodeId,
        to: NodeId,
    ) -> Option<&HashMap<String, String>> {
        let (a, b) = self.normalize_edge(from, to);
        self.edge_index
            .get(&(a, b))
            .and_then(|ids| ids.first())
            .and_then(|&id| self.edge(id))
            .map(|edge| &edge.attributes)
    }

    /// Gets all edges in the graph.
    ///
    /// # Returns
    /// A vector of tuples `(from, to, weight, edge_data)` representing all edges.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// graph.add_edge(a, b, 1, "AB").unwrap();
    /// let edges = graph.get_all_edges();
    /// assert_eq!(edges.len(), 1);
    /// ```
    pub fn get_all_edges(&self) -> Vec<(NodeId, NodeId, W, E)> {
        self.edges
            .iter()
            .map(|(_, e)| (e.from, e.to, e.weight, e.data.clone()))
            .collect()
    }

    /// Iterates over every edge together with its ID, without cloning the edge data.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// let id = graph.add_edge(a, b, 1, "AB").unwrap();
    /// let ids: Vec<_> = graph.all_edges().map(|(id, _)| id).collect();
    /// assert_eq!(ids, vec![id]);
    /// ```
    pub fn all_edges(&self) -> impl Iterator<Item = (EdgeId, &Edge<W, E>)> + '_ {
        self.edges.iter().map(|(index, edge)| {
            (
                EdgeId::new(index as u32, self.edge_generations.generation(index)),
                edge,
            )
        })
    }

    /// Gets all neighbors of a node.
    ///
    /// # Arguments
    /// - `node`: Node ID.
    ///
    /// # Returns
    /// A vector of tuples `(neighbor_id, weight)` for all neighbors.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// graph.add_edge(a, b, 1, "").unwrap();
    /// let neighbors = graph.get_neighbors(a);
    /// assert_eq!(neighbors.len(), 1);
    /// ```
    pub fn get_neighbors(&self, node: NodeId) -> Vec<(NodeId, W)> {
        self.node(node)
            .map(|n| n.neighbors.iter().map(|&(id, _, w)| (id, w)).collect())
            .unwrap_or_default()
    }

    /// Gets all neighbors of a node together with the edge connecting them.
    ///
    /// A neighbour reachable through several parallel edges is yielded once per edge.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// let rail = graph.add_edge(a, b, 1, "rail").unwrap();
    /// let road = graph.add_edge(a, b, 2, "road").unwrap();
    /// let edges: Vec<_> = graph.neighbors_with_edges(a).map(|(_, e, _)| e).collect();
    /// assert_eq!(edges, vec![rail, road]);
    /// ```
    pub fn neighbors_with_edges(
        &self,
        node: NodeId,
    ) -> impl Iterator<Item = (NodeId, EdgeId, W)> + '_ {
        self.node(node)
            .into_iter()
            .flat_map(|n| n.neighbors.iter().copied())
    }

    /// Validates the consistency of the graph.
    ///
    /// Checks that all edges reference valid nodes and all neighbor lists are consistent.
    ///
    /// # Returns
    /// - `true` if the graph is valid.
    /// - `false` if inconsistencies are found.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, &str>::new(false);
    /// let a = graph.add_node("A");
    /// let b = graph.add_node("B");
    /// graph.add_edge(a, b, 1, "").unwrap();
    /// assert!(graph.validate_graph());
    /// ```
    pub fn validate_graph(&self) -> bool {
        let edges_valid = self
            .edges
            .iter()
            .all(|(_, e)| self.contains_node(e.from) && self.contains_node(e.to));

        let neighbors_valid = self.nodes.iter().all(|(_, n)| {
            n.neighbors
                .iter()
                .all(|&(id, eid, _)| self.contains_node(id) && self.edge(eid).is_some())
        });

        // Every indexed edge ID must still resolve, and every edge must be indexed under
        // its own normalized endpoint pair.
        let index_valid = self.edge_index.iter().all(|(&(a, b), ids)| {
            ids.iter()
                .all(|&id| self.edge(id).is_some_and(|e| (e.from, e.to) == (a, b)))
        }) && self.all_edges().all(|(id, e)| {
            self.edge_index
                .get(&(e.from, e.to))
                .is_some_and(|ids| ids.contains(&id))
        });

        edges_valid && neighbors_valid && index_valid
    }

    /// Returns an iterator over all nodes in the graph.
    ///
    /// # Returns
    /// An iterator yielding tuples `(NodeId, &N)` for each node.
    ///
    /// # Examples
    /// ```rust
    /// use xgraph::graph::Graph;
    /// let mut graph = Graph::<u32, &str, ()>::new(false);
    /// graph.add_node("A");
    /// graph.add_node("B");
    /// for (id, data) in graph.all_nodes() {
    ///     println!("Node {}: {:?}", id, data);
    /// }
    /// ```
    pub fn all_nodes(&self) -> impl Iterator<Item = (NodeId, &N)> + '_ {
        self.nodes.iter().map(|(index, node)| {
            (
                NodeId::new(index as u32, self.node_generations.generation(index)),
                &node.data,
            )
        })
    }

    /// Normalizes edge direction for undirected graphs.
    fn normalize_edge(&self, mut from: NodeId, mut to: NodeId) -> (NodeId, NodeId) {
        if !self.directed && from > to {
            std::mem::swap(&mut from, &mut to);
        }
        (from, to)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mixed_types() {
        let mut graph = Graph::<u32, String, &str>::new(false);
        let paris = graph.add_node("Paris".into());
        let london = graph.add_node("London".into());
        assert!(graph.add_edge(paris, london, 343, "Eurostar").is_ok());
        assert_eq!(graph.get_all_edges()[0].3, "Eurostar");
    }

    #[test]
    fn test_directed_graph() {
        let mut graph = Graph::<f64, i32, String>::new(true);
        let a = graph.add_node(1);
        let b = graph.add_node(2);
        graph.add_edge(a, b, 1.5, "AB".into()).unwrap();
        graph.add_edge(b, a, 2.5, "BA".into()).unwrap();
        assert_eq!(graph.get_all_edges().len(), 2);
    }

    #[test]
    fn test_attributes() {
        let mut graph = Graph::<i32, &str, ()>::new(false);
        let n1 = graph.add_node("Node1");
        let n2 = graph.add_node("Node2");
        graph
            .set_node_attribute(n1, "color".into(), "red".into())
            .unwrap();
        graph.add_edge(n1, n2, 10, ()).unwrap();
        graph
            .set_edge_attribute(n1, n2, "type".into(), "road".into())
            .unwrap();
        assert_eq!(graph.get_node_attribute(n1, "color"), Some(&"red".into()));
        assert_eq!(
            graph.get_edge_attribute(n1, n2, "type"),
            Some(&"road".into())
        );
    }

    #[test]
    fn test_empty_graph() {
        let graph: Graph<u32, (), ()> = Graph::new(false);
        assert!(graph.nodes.is_empty());
        assert!(graph.edges.is_empty());
    }

    #[test]
    fn test_complete_graph() {
        let mut graph = Graph::<u32, i32, ()>::new(false);
        let nodes: Vec<_> = (0..5).map(|i| graph.add_node(i)).collect();
        for &a in &nodes {
            for &b in &nodes {
                if a != b {
                    graph.add_edge(a, b, 1, ()).unwrap();
                }
            }
        }
        assert_eq!(graph.edges.len(), 20);
    }

    #[test]
    fn test_disconnected_graph() {
        let mut graph = Graph::<u32, &str, ()>::new(false);
        graph.add_node("A");
        graph.add_node("B");
        assert_eq!(graph.get_all_edges().len(), 0);
    }

    #[test]
    fn test_graph_validation() {
        let mut graph = Graph::<u32, &str, ()>::new(false);
        let a = graph.add_node("A");
        let b = graph.add_node("B");
        graph.add_edge(a, b, 1, ()).unwrap();
        assert!(graph.validate_graph());
    }

    #[test]
    fn test_varied_node_edge_types() {
        let mut graph = Graph::<f32, &str, char>::new(false);
        let a = graph.add_node("Alpha");
        let b = graph.add_node("Beta");
        let c = graph.add_node("Gamma");
        graph.add_edge(a, b, 2.5, 'X').unwrap();
        graph.add_edge(b, c, 3.1, 'Y').unwrap();
        assert_eq!(graph.get_all_edges().len(), 2);
    }

    #[test]
    fn test_mixed_weight_types() {
        let mut graph = Graph::<i64, u32, &str>::new(true);
        let n1 = graph.add_node(100);
        let n2 = graph.add_node(200);
        graph.add_edge(n1, n2, 50, "Highway").unwrap();
        assert_eq!(graph.get_neighbors(n1).len(), 1);
    }

    #[test]
    fn test_remove_node_keeps_graph_consistent() {
        let mut graph = Graph::<u32, &str, ()>::new(false);
        let a = graph.add_node("A");
        let b = graph.add_node("B");
        let c = graph.add_node("C");
        graph.add_edge(a, b, 1, ()).unwrap();
        graph.add_edge(b, c, 1, ()).unwrap();

        assert!(graph.remove_node(b).unwrap());

        // The incident edges are gone and no stale neighbor references remain.
        assert_eq!(graph.get_all_edges().len(), 0);
        assert!(graph.get_neighbors(a).is_empty());
        assert!(graph.get_neighbors(c).is_empty());
        assert!(graph.validate_graph());
        // A fresh edge between the survivors still works after the removal.
        graph.add_edge(a, c, 5, ()).unwrap();
        assert_eq!(graph.get_edge_attribute(a, c, "x"), None);
        assert_eq!(graph.get_all_edges().len(), 1);
    }

    #[test]
    fn test_edge_attributes_with_parallel_edges() {
        // Undirected lookups must succeed regardless of the argument order, and setting an
        // attribute must reach every parallel edge between the pair.
        let mut graph = Graph::<u32, &str, &str>::new(false);
        let a = graph.add_node("A");
        let b = graph.add_node("B");
        graph.add_edge(a, b, 1, "first").unwrap();
        graph.add_edge(b, a, 2, "second").unwrap();

        graph
            .set_edge_attribute(b, a, "lane".into(), "fast".into())
            .unwrap();
        assert_eq!(graph.get_edge_attribute(a, b, "lane"), Some(&"fast".into()));

        assert_eq!(graph.remove_edges_between(b, a).unwrap(), 2);
        assert_eq!(graph.get_all_edges().len(), 0);
        assert!(matches!(
            graph.remove_edges_between(a, b),
            Err(GraphError::EdgeNotFound { .. })
        ));
    }

    #[test]
    fn test_remove_edge_by_id_keeps_parallel_edges() {
        // Removing one edge of a parallel pair must leave the other one addressable, and
        // must not strip the surviving edge from either adjacency list.
        let mut graph = Graph::<u32, &str, &str>::new(false);
        let a = graph.add_node("A");
        let b = graph.add_node("B");
        let rail = graph.add_edge(a, b, 1, "rail").unwrap();
        let road = graph.add_edge(b, a, 2, "road").unwrap();

        graph.remove_edge_by_id(rail).unwrap();

        assert_eq!(graph.edges_between(a, b), vec![road]);
        assert_eq!(graph.get_neighbors(a), vec![(b, 2)]);
        assert_eq!(graph.get_neighbors(b), vec![(a, 2)]);
        assert!(graph.validate_graph());
        assert!(matches!(
            graph.remove_edge_by_id(rail),
            Err(GraphError::InvalidEdgeId(_))
        ));
    }

    #[test]
    fn test_per_edge_attributes_are_independent() {
        let mut graph = Graph::<u32, &str, &str>::new(false);
        let a = graph.add_node("A");
        let b = graph.add_node("B");
        let rail = graph.add_edge(a, b, 1, "rail").unwrap();
        let road = graph.add_edge(a, b, 2, "road").unwrap();

        graph
            .set_edge_attribute_by_id(rail, "mode".into(), "train".into())
            .unwrap();

        assert_eq!(
            graph.get_edge_attribute_by_id(rail, "mode"),
            Some(&"train".into())
        );
        assert_eq!(graph.get_edge_attribute_by_id(road, "mode"), None);
        // The pair-scoped setter still reaches every parallel edge.
        graph
            .set_edge_attribute(a, b, "mode".into(), "any".into())
            .unwrap();
        assert_eq!(
            graph.get_edge_attribute_by_id(road, "mode"),
            Some(&"any".into())
        );
    }

    #[test]
    fn test_remove_node_leaves_index_consistent() {
        let mut graph = Graph::<u32, &str, ()>::new(false);
        let a = graph.add_node("A");
        let b = graph.add_node("B");
        graph.add_edge(a, b, 1, ()).unwrap();
        graph.add_edge(a, b, 2, ()).unwrap();

        assert!(graph.remove_node(b).unwrap());

        assert!(graph.edges_between(a, b).is_empty());
        assert!(graph.get_neighbors(a).is_empty());
        assert!(graph.validate_graph());
    }

    #[test]
    fn test_adjacency_matrix_is_sized_by_node_count() {
        // Sizing by the largest node ID would try to allocate a 1_000_001-square matrix for
        // these three nodes.
        let mut graph = Graph::<i32, usize, ()>::new(false);
        let a = graph.add_node(0);
        let filler: Vec<_> = (1..1000).map(|i| graph.add_node(i)).collect();
        let b = graph.add_node(1000);
        graph.add_edge(a, b, 5, ()).unwrap();

        for id in filler {
            graph.remove_node(id).unwrap();
        }

        let (matrix, order) = graph.to_adjacency_matrix_with_nodes();
        assert_eq!(order, vec![a, b]);
        assert_eq!(matrix.len(), 2);
        assert_eq!(matrix[0][1], 5);
        assert_eq!(matrix[1][0], 5);
    }

    #[test]
    fn test_adjacency_matrix_round_trip() {
        let source = vec![vec![0, 2, 0], vec![2, 0, 3], vec![0, 3, 0]];
        let graph = Graph::from_adjacency_matrix(&source, false, "n", ()).unwrap();
        assert_eq!(graph.to_adjacency_matrix(), source);
    }

    /// Slab slots are reused, so an identifier held across a removal used to start naming
    /// whatever node took the slot. The generation makes it fail to resolve instead.
    #[test]
    fn test_a_stale_node_identifier_stops_resolving() {
        let mut graph = Graph::<u32, &str, ()>::new(false);
        let doomed = graph.add_node("first");
        graph.remove_node(doomed).unwrap();
        let replacement = graph.add_node("second");

        // The replacement occupies the same slot but is a different node.
        assert_eq!(doomed.index(), replacement.index());
        assert_ne!(doomed, replacement);

        assert!(!graph.contains_node(doomed));
        assert_eq!(graph.node(doomed), None);
        assert_eq!(graph.node(replacement).unwrap().data, "second");
        assert_eq!(graph.get_node_attribute(doomed, "anything"), None);
        assert!(matches!(
            graph.set_node_attribute(doomed, "k".into(), "v".into()),
            Err(GraphError::InvalidNodeId(_))
        ));
        assert!(matches!(
            graph.add_edge(doomed, replacement, 1, ()),
            Err(GraphError::InvalidNodeId(_))
        ));
    }

    #[test]
    fn test_a_stale_edge_identifier_stops_resolving() {
        let mut graph = Graph::<u32, &str, &str>::new(false);
        let a = graph.add_node("A");
        let b = graph.add_node("B");
        let doomed = graph.add_edge(a, b, 1, "rail").unwrap();
        graph.remove_edge_by_id(doomed).unwrap();
        let replacement = graph.add_edge(a, b, 2, "road").unwrap();

        assert_eq!(doomed.index(), replacement.index());
        assert_ne!(doomed, replacement);

        assert_eq!(graph.edge(doomed), None);
        assert_eq!(graph.edge(replacement).unwrap().data, "road");
        assert!(matches!(
            graph.remove_edge_by_id(doomed),
            Err(GraphError::InvalidEdgeId(_))
        ));
        assert!(graph.validate_graph());
    }

    /// A node identifier and an edge identifier are different types, so one cannot be
    /// passed where the other is expected. This crate's own graph conversion code had that
    /// bug before the identifiers were distinguished.
    #[test]
    fn test_identifiers_carry_their_own_meaning() {
        let mut graph = Graph::<u32, &str, &str>::new(false);
        let a = graph.add_node("A");
        let b = graph.add_node("B");
        let edge = graph.add_edge(a, b, 1, "rail").unwrap();

        // Both name slot 0, and they are still not interchangeable.
        assert_eq!(a.index(), 0);
        assert_eq!(edge.index(), 0);
        graph
            .set_edge_attribute_by_id(edge, "mode".into(), "train".into())
            .unwrap();
        assert_eq!(
            graph.get_edge_attribute_by_id(edge, "mode"),
            Some(&"train".into())
        );
    }
}
