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

use crate::graph::edge::Edge;
use crate::graph::node::Node;
use slab::Slab;
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;

/// Unique identifier for nodes in the graph.
pub type NodeId = usize;

/// Unique identifier for a single edge in the graph.
///
/// Because the graph admits parallel edges between the same pair of nodes, the node pair
/// alone does not identify an edge. Operations that must act on exactly one edge take an
/// `EdgeId`, which [`Graph::add_edge`] returns and [`Graph::edges_between`] enumerates.
pub type EdgeId = usize;

/// Error type for graph operations.
#[derive(Debug)]
pub enum GraphError {
    /// Indicates that a node with the given ID does not exist.
    InvalidNodeId(NodeId),
    /// Indicates that an edge between the specified nodes does not exist.
    EdgeNotFound { from: NodeId, to: NodeId },
    /// Indicates that no edge with the given ID exists.
    InvalidEdgeId(EdgeId),
    /// Indicates an error during adjacency matrix creation or parsing.
    MatrixError(String),
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphError::InvalidNodeId(id) => write!(f, "Invalid node ID: {}", id),
            GraphError::EdgeNotFound { from, to } => {
                write!(f, "Edge not found between nodes {} and {}", from, to)
            }
            GraphError::InvalidEdgeId(id) => write!(f, "Invalid edge ID: {}", id),
            GraphError::MatrixError(msg) => write!(f, "Matrix error: {}", msg),
        }
    }
}

impl std::error::Error for GraphError {}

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
    edge_index: HashMap<(NodeId, NodeId), Vec<EdgeId>>,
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
        self.nodes.insert(Node {
            data,
            neighbors: Vec::new(),
            attributes: HashMap::new(),
        })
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
        if !self.nodes.contains(node) {
            return Ok(false);
        }
        let edges_to_remove: Vec<(usize, NodeId, NodeId)> = self
            .edges
            .iter()
            .filter(|(_, e)| e.from == node || e.to == node)
            .map(|(id, e)| (id, e.from, e.to))
            .collect();

        for (edge_id, from, to) in edges_to_remove {
            self.edges.remove(edge_id);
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

        self.nodes.remove(node);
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

        if !self.nodes.contains(from) {
            return Err(GraphError::InvalidNodeId(from));
        }
        if !self.nodes.contains(to) {
            return Err(GraphError::InvalidNodeId(to));
        }

        let edge = Edge {
            from,
            to,
            weight,
            data: edge_data,
            attributes: HashMap::new(),
        };

        let edge_id = self.edges.insert(edge);
        self.edge_index.entry((from, to)).or_default().push(edge_id);

        self.nodes[from].neighbors.push((to, edge_id, weight));
        if !self.directed {
            // An undirected self-loop is recorded twice, so it contributes 2 to the degree,
            // matching the usual graph-theoretic convention.
            self.nodes[to].neighbors.push((from, edge_id, weight));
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
        self.edges.get(edge_id)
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
        let edge = self
            .edges
            .try_remove(edge_id)
            .ok_or(GraphError::InvalidEdgeId(edge_id))?;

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
            if let Some(node) = self.nodes.get_mut(endpoint) {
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
    pub fn remove_edges_between(
        &mut self,
        from: NodeId,
        to: NodeId,
    ) -> Result<usize, GraphError> {
        let (a, b) = self.normalize_edge(from, to);
        let edge_ids = match self.edge_index.remove(&(a, b)) {
            Some(ids) if !ids.is_empty() => ids,
            _ => return Err(GraphError::EdgeNotFound { from, to }),
        };

        let removed = edge_ids.len();
        for &edge_id in &edge_ids {
            self.edges.remove(edge_id);
        }

        for endpoint in [a, b] {
            if let Some(node) = self.nodes.get_mut(endpoint) {
                node.neighbors.retain(|&(_, eid, _)| !edge_ids.contains(&eid));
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

        for _ in 0..n {
            graph.add_node(default_node.clone());
        }

        let edges: Vec<_> = (0..n)
            .flat_map(|i| {
                let range = if directed { 0..n } else { i..n };
                let edge_data = default_edge.clone();
                range.filter_map(move |j| {
                    if matrix[i][j] != W::default() {
                        Some((i, j, matrix[i][j], edge_data.clone()))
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
    /// assert_eq!(matrix[a][b], 1);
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
        let order: Vec<NodeId> = self.nodes.iter().map(|(id, _)| id).collect();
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
        if let Some(node) = self.nodes.get_mut(node) {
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
            if let Some(edge) = self.edges.get_mut(id) {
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
            .edges
            .get_mut(edge_id)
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
        self.edges.get(edge_id).and_then(|e| e.attributes.get(key))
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
        self.edges.get(edge_id).map(|e| &e.attributes)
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
        self.nodes.get(node).and_then(|n| n.attributes.get(key))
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
            .and_then(|&id| self.edges.get(id))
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
            .and_then(|&id| self.edges.get(id))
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
        self.edges.iter()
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
        self.nodes
            .get(node)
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
        self.nodes
            .get(node)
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
            .all(|(_, e)| self.nodes.contains(e.from) && self.nodes.contains(e.to));

        let neighbors_valid = self.nodes.iter().all(|(_, n)| {
            n.neighbors
                .iter()
                .all(|&(id, eid, _)| self.nodes.contains(id) && self.edges.contains(eid))
        });

        // Every indexed edge ID must still resolve, and every edge must be indexed under
        // its own normalized endpoint pair.
        let index_valid = self.edge_index.iter().all(|(&(a, b), ids)| {
            ids.iter().all(|&id| {
                self.edges
                    .get(id)
                    .is_some_and(|e| (e.from, e.to) == (a, b))
            })
        }) && self.edges.iter().all(|(id, e)| {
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
        self.nodes.iter().map(|(id, node)| (id, &node.data))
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
}
