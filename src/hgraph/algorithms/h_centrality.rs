//! Heterogeneous centrality measure algorithms for analyzing heterogeneous multigraphs.
//!
//! This module provides implementations of various centrality measures tailored for heterogeneous
//! multigraphs, where nodes and edges can have distinct types. Each measure is available in two forms:
//! one that considers all edges in the graph and another that operates only on edges of specified types.
//! The centrality measures include degree, betweenness, closeness, eigenvector, PageRank, and Katz centrality.

#[cfg(feature = "hgraph")]
use crate::hgraph::h_graph::HeterogeneousGraph;
#[cfg(feature = "hgraph")]
use std::collections::HashMap;
#[cfg(feature = "hgraph")]
use std::fmt::Debug;
#[cfg(feature = "hgraph")]
use std::hash::Hash;

#[cfg(feature = "hgraph")]
impl From<crate::core::CentralityError> for CentralityError {
    fn from(error: crate::core::CentralityError) -> Self {
        match error {
            crate::core::CentralityError::InvalidNode(id) => {
                CentralityError::InvalidNodeReference(id)
            }
            crate::core::CentralityError::InvalidParameter {
                name,
                value,
                expected,
            } => CentralityError::InvalidParameter {
                name,
                value,
                expected,
            },
        }
    }
}

// Error handling additions

/// Error type for centrality computation failures.
///
/// Represents errors that may occur during centrality calculations, such as referencing non-existent edges.
#[derive(Debug)]
pub enum CentralityError {
    /// Indicates an edge referenced in the graph does not exist.
    InvalidEdgeReference(usize),
    /// Indicates a node referenced in the graph does not exist.
    InvalidNodeReference(usize),
    /// Indicates a parameter outside the range the measure is defined for.
    InvalidParameter {
        /// The parameter's name.
        name: &'static str,
        /// The value supplied.
        value: f64,
        /// What the measure requires.
        expected: &'static str,
    },
}

impl std::fmt::Display for CentralityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CentralityError::InvalidNodeReference(id) => {
                write!(f, "Invalid node reference: node ID {} not found", id)
            }
            CentralityError::InvalidParameter {
                name,
                value,
                expected,
            } => write!(f, "Parameter `{}` is {}, expected {}", name, value, expected),
            CentralityError::InvalidEdgeReference(id) => {
                write!(f, "Invalid edge reference: edge ID {} not found", id)
            }
        }
    }
}

impl std::error::Error for CentralityError {}

/// Result type alias for centrality computations.
///
/// Wraps the result of centrality calculations, allowing for error handling.
pub type Result<T> = std::result::Result<T, CentralityError>;

// Enhanced trait with documentation and error handling

/// Trait defining centrality measures for heterogeneous graphs.
///
/// Provides methods to compute various centrality metrics on a `HeterogeneousGraph`. Each method
/// comes in two variants: one for all edges and one filtered by edge types. All methods return
/// a `Result` to handle potential errors gracefully instead of panicking.
#[cfg(feature = "hgraph")]
#[deprecated(
    since = "3.0.0",
    note = "superseded by `xgraph::core::Centrality`; the `*_by_types` variants become \
            `graph.of_edge_kinds(&[..])` followed by the ordinary method"
)]
pub trait HeteroCentrality<W, N, E> {
    /// Computes the degree centrality for each node.
    ///
    /// Degree centrality is the number of edges incident to a node, reflecting its direct connectivity.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their degree centrality values.
    fn degree_centrality(&self) -> Result<HashMap<usize, usize>>;

    /// Computes the degree centrality for each node, considering only specified edge types.
    ///
    /// # Arguments
    /// * `edge_types` - A slice of edge type strings to filter edges by.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their degree centrality values.
    fn degree_centrality_by_types(&self, edge_types: &[&str]) -> Result<HashMap<usize, usize>>;

    /// Computes the betweenness centrality for each node.
    ///
    /// Betweenness centrality measures the proportion of shortest paths passing through a node,
    /// indicating its role as a bridge in the network.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their betweenness centrality values.
    fn betweenness_centrality(&self) -> Result<HashMap<usize, f64>>;

    /// Computes the betweenness centrality for each node, considering only specified edge types.
    ///
    /// # Arguments
    /// * `edge_types` - A slice of edge type strings to filter edges by.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their betweenness centrality values.
    fn betweenness_centrality_by_types(&self, edge_types: &[&str]) -> Result<HashMap<usize, f64>>;

    /// Computes the closeness centrality for each node.
    ///
    /// Closeness centrality measures a node's average distance to all other nodes, reflecting its
    /// accessibility within the network.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their closeness centrality values.
    fn closeness_centrality(&self) -> Result<HashMap<usize, f64>>;

    /// Computes the closeness centrality for each node, considering only specified edge types.
    ///
    /// # Arguments
    /// * `edge_types` - A slice of edge type strings to filter edges by.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their closeness centrality values.
    fn closeness_centrality_by_types(&self, edge_types: &[&str]) -> Result<HashMap<usize, f64>>;

    /// Computes the eigenvector centrality for each node.
    ///
    /// Eigenvector centrality measures a node's importance based on the importance of its neighbors,
    /// computed iteratively until convergence.
    ///
    /// # Arguments
    /// * `max_iter` - Maximum number of iterations to perform.
    /// * `tolerance` - Convergence threshold for stopping iterations.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their eigenvector centrality values.
    fn eigenvector_centrality(
        &self,
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>>;

    /// Computes the eigenvector centrality for each node, considering only specified edge types.
    ///
    /// # Arguments
    /// * `edge_types` - A slice of edge type strings to filter edges by.
    /// * `max_iter` - Maximum number of iterations to perform.
    /// * `tolerance` - Convergence threshold for stopping iterations.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their eigenvector centrality values.
    fn eigenvector_centrality_by_types(
        &self,
        edge_types: &[&str],
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>>;

    /// Computes the PageRank centrality for each node.
    ///
    /// PageRank measures a node's importance based on incoming links, adjusted by a damping factor,
    /// simulating a random walk on the graph.
    ///
    /// # Arguments
    /// * `damping` - Damping factor (typically 0.85) for the random walk.
    /// * `max_iter` - Maximum number of iterations to perform.
    /// * `tolerance` - Convergence threshold for stopping iterations.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their PageRank values.
    fn pagerank(
        &self,
        damping: f64,
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>>;

    /// Computes the PageRank centrality for each node, considering only specified edge types.
    ///
    /// # Arguments
    /// * `edge_types` - A slice of edge type strings to filter edges by.
    /// * `damping` - Damping factor (typically 0.85) for the random walk.
    /// * `max_iter` - Maximum number of iterations to perform.
    /// * `tolerance` - Convergence threshold for stopping iterations.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their PageRank values.
    fn pagerank_by_types(
        &self,
        edge_types: &[&str],
        damping: f64,
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>>;

    /// Computes the Katz centrality for each node.
    ///
    /// Katz centrality measures a node's influence by considering attenuated contributions from all
    /// paths, parameterized by an attenuation factor `alpha` and a constant `beta`.
    ///
    /// # Arguments
    /// * `alpha` - Attenuation factor for path contributions.
    /// * `beta` - Constant term added to each node's centrality.
    /// * `max_iter` - Maximum number of iterations to perform.
    /// * `tolerance` - Convergence threshold for stopping iterations.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their Katz centrality values.
    fn katz_centrality(
        &self,
        alpha: f64,
        beta: f64,
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>>;

    /// Computes the Katz centrality for each node, considering only specified edge types.
    ///
    /// # Arguments
    /// * `edge_types` - A slice of edge type strings to filter edges by.
    /// * `alpha` - Attenuation factor for path contributions.
    /// * `beta` - Constant term added to each node's centrality.
    /// * `max_iter` - Maximum number of iterations to perform.
    /// * `tolerance` - Convergence threshold for stopping iterations.
    ///
    /// # Returns
    /// A `Result` containing a `HashMap` mapping node IDs to their Katz centrality values.
    fn katz_centrality_by_types(
        &self,
        edge_types: &[&str],
        alpha: f64,
        beta: f64,
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>>;
}

#[cfg(feature = "hgraph")]
#[cfg(feature = "hgraph")]
#[allow(deprecated)]
impl<W, N, E> HeteroCentrality<W, N, E> for HeterogeneousGraph<W, N, E>
where
    W: Copy + Default + PartialEq + Debug + Into<f64> + std::ops::Add<Output = W> + PartialOrd,
    N: Clone + Eq + Hash + Debug + crate::hgraph::h_node::NodeType,
    E: Clone + Default + Debug + crate::hgraph::h_edge::EdgeType,
{
    fn degree_centrality(&self) -> Result<HashMap<usize, usize>> {
        Ok(crate::core::Centrality::degree_centrality(self))
    }

    fn degree_centrality_by_types(&self, edge_types: &[&str]) -> Result<HashMap<usize, usize>> {
        Ok(crate::core::Centrality::degree_centrality(
            &self.of_edge_kinds(edge_types),
        ))
    }

    fn betweenness_centrality(&self) -> Result<HashMap<usize, f64>> {
        crate::core::Centrality::betweenness_centrality(self).map_err(CentralityError::from)
    }

    fn betweenness_centrality_by_types(&self, edge_types: &[&str]) -> Result<HashMap<usize, f64>> {
        // This measure has always been reported over the subgraph *induced* by the chosen
        // edge types: nodes left with no edge of those types drop out entirely, and the
        // normalisation counts only the nodes that remain. Composing a node filter on top
        // of the edge filter says exactly that, with no algorithm of its own.
        let by_kind = self.of_edge_kinds(edge_types);
        let connected: std::collections::HashSet<usize> = crate::core::GraphView::node_ids(&by_kind)
            .filter(|&node| crate::core::GraphView::links(&by_kind, node).next().is_some())
            .collect();
        let induced = crate::core::NodeFiltered::new(&by_kind, move |node| connected.contains(&node));

        crate::core::Centrality::betweenness_centrality(&induced).map_err(CentralityError::from)
    }

    fn closeness_centrality(&self) -> Result<HashMap<usize, f64>> {
        crate::core::Centrality::closeness_centrality(self).map_err(CentralityError::from)
    }

    fn closeness_centrality_by_types(&self, edge_types: &[&str]) -> Result<HashMap<usize, f64>> {
        crate::core::Centrality::closeness_centrality(&self.of_edge_kinds(edge_types))
            .map_err(CentralityError::from)
    }

    fn eigenvector_centrality(
        &self,
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>> {
        crate::core::Centrality::eigenvector_centrality(self, max_iter, tolerance)
            .map_err(CentralityError::from)
    }

    fn eigenvector_centrality_by_types(
        &self,
        edge_types: &[&str],
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>> {
        crate::core::Centrality::eigenvector_centrality(
            &self.of_edge_kinds(edge_types),
            max_iter,
            tolerance,
        )
        .map_err(CentralityError::from)
    }

    fn pagerank(
        &self,
        damping: f64,
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>> {
        crate::core::Centrality::pagerank(self, damping, max_iter, tolerance)
            .map_err(CentralityError::from)
    }

    fn pagerank_by_types(
        &self,
        edge_types: &[&str],
        damping: f64,
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>> {
        crate::core::Centrality::pagerank(
            &self.of_edge_kinds(edge_types),
            damping,
            max_iter,
            tolerance,
        )
        .map_err(CentralityError::from)
    }

    fn katz_centrality(
        &self,
        alpha: f64,
        beta: f64,
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>> {
        crate::core::Centrality::katz_centrality(self, alpha, beta, max_iter, tolerance)
            .map_err(CentralityError::from)
    }

    fn katz_centrality_by_types(
        &self,
        edge_types: &[&str],
        alpha: f64,
        beta: f64,
        max_iter: usize,
        tolerance: f64,
    ) -> Result<HashMap<usize, f64>> {
        crate::core::Centrality::katz_centrality(
            &self.of_edge_kinds(edge_types),
            alpha,
            beta,
            max_iter,
            tolerance,
        )
        .map_err(CentralityError::from)
    }
}

#[cfg(test)]
#[allow(deprecated)]
#[cfg(feature = "hgraph")]
mod tests {
    use super::*;
    use crate::hgraph::h_edge::EdgeType;
    use crate::hgraph::h_node::NodeType;
    use float_cmp::approx_eq;

    const TOLERANCE: f64 = 1e-5;

    fn assert_approx_eq(a: f64, b: f64) {
        assert!(approx_eq!(f64, a, b, epsilon = TOLERANCE), "{} ≈ {}", a, b);
    }

    #[derive(Clone, Eq, PartialEq, Hash, Debug)]
    struct TestNode(String);
    impl NodeType for TestNode {
        fn as_string(&self) -> String {
            self.0.clone()
        }
    }

    #[derive(Clone, Debug, Default)]
    struct TestEdge(String);
    impl EdgeType for TestEdge {
        fn as_string(&self) -> String {
            self.0.clone()
        }
    }

    #[test]
    fn test_degree_centrality() {
        let mut graph = HeterogeneousGraph::<u32, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));

        graph
            .add_edge(n0, n1, 1, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n0, n1, 2, TestEdge("path".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1, TestEdge("bridge".to_string()))
            .unwrap();

        let centrality = graph.degree_centrality().unwrap();
        assert_eq!(centrality[&n0], 2);
        assert_eq!(centrality[&n1], 3);
        assert_eq!(centrality[&n2], 1);
    }

    #[test]
    fn test_degree_centrality_by_types() {
        let mut graph = HeterogeneousGraph::<u32, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));

        graph
            .add_edge(n0, n1, 1, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n0, n1, 2, TestEdge("path".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1, TestEdge("bridge".to_string()))
            .unwrap();

        let centrality = graph
            .degree_centrality_by_types(&["road", "bridge"])
            .unwrap();
        assert_eq!(centrality[&n0], 1); // Only "road" edge
        assert_eq!(centrality[&n1], 2); // "road" and "bridge" edges
        assert_eq!(centrality[&n2], 1); // "bridge" edge
    }

    #[test]
    fn test_betweenness_centrality() {
        let mut graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));
        let n3 = graph.add_node(TestNode("D".to_string()));

        graph
            .add_edge(n0, n1, 1.0, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1.0, TestEdge("bridge".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n3, 1.0, TestEdge("path".to_string()))
            .unwrap();

        let betweenness = graph.betweenness_centrality().unwrap();
        assert_approx_eq(betweenness[&n1], 1.0);
        assert_approx_eq(betweenness[&n0], 0.0);
    }

    #[test]
    fn test_betweenness_centrality_by_types() {
        let mut graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));
        let n3 = graph.add_node(TestNode("D".to_string()));

        graph
            .add_edge(n0, n1, 1.0, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1.0, TestEdge("bridge".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n3, 1.0, TestEdge("path".to_string()))
            .unwrap();

        let betweenness = graph
            .betweenness_centrality_by_types(&["road", "bridge"])
            .unwrap();
        assert_approx_eq(betweenness[&n1], 1.0);
        assert_approx_eq(betweenness[&n0], 0.0);
    }

    #[test]
    fn test_closeness_centrality() {
        let mut graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));

        graph
            .add_edge(n0, n1, 1.0, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1.0, TestEdge("bridge".to_string()))
            .unwrap();

        let closeness = graph.closeness_centrality().unwrap();
        assert_approx_eq(closeness[&n1], 1.0);
        assert_approx_eq(closeness[&n0], 2.0 / 3.0);
    }

    #[test]
    fn test_closeness_centrality_by_types() {
        let mut graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));

        graph
            .add_edge(n0, n1, 1.0, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1.0, TestEdge("bridge".to_string()))
            .unwrap();

        let closeness = graph
            .closeness_centrality_by_types(&["road", "bridge"])
            .unwrap();
        assert_approx_eq(closeness[&n1], 1.0);
        assert_approx_eq(closeness[&n0], 2.0 / 3.0);
    }

    #[test]
    fn test_eigenvector_centrality() {
        let mut graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));

        graph
            .add_edge(n0, n1, 1.3, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1.3, TestEdge("bridge".to_string()))
            .unwrap();

        let centrality = graph.eigenvector_centrality(1000, 1e-8).unwrap();
        assert!(centrality[&n1] > centrality[&n0]);
        assert!(centrality[&n1] > centrality[&n2]);
    }

    #[test]
    fn test_eigenvector_centrality_by_types() {
        let mut graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));

        graph
            .add_edge(n0, n1, 1.3, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1.3, TestEdge("bridge".to_string()))
            .unwrap();

        let centrality = graph
            .eigenvector_centrality_by_types(&["road", "bridge"], 1000, 1e-8)
            .unwrap();
        assert!(centrality[&n1] > centrality[&n0]);
        assert!(centrality[&n1] > centrality[&n2]);
    }

    #[test]
    fn test_pagerank() {
        let mut graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));

        graph
            .add_edge(n0, n1, 1.0, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1.0, TestEdge("bridge".to_string()))
            .unwrap();
        graph
            .add_edge(n2, n1, 2.0, TestEdge("path".to_string()))
            .unwrap();

        let pagerank = graph.pagerank(0.85, 100, 1e-6).unwrap();
        assert!(pagerank[&n1] > pagerank[&n0]);
        assert!(pagerank[&n1] > pagerank[&n2]);
    }

    #[test]
    fn test_pagerank_by_types() {
        let mut graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));

        graph
            .add_edge(n0, n1, 1.0, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1.0, TestEdge("bridge".to_string()))
            .unwrap();
        graph
            .add_edge(n2, n1, 2.0, TestEdge("path".to_string()))
            .unwrap();

        let pagerank = graph
            .pagerank_by_types(&["road", "bridge"], 0.85, 100, 1e-6)
            .unwrap();
        assert!(pagerank[&n1] > pagerank[&n0]);
        assert!(pagerank[&n1] > pagerank[&n2]);
    }

    #[test]
    fn test_katz_centrality() {
        let mut graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));

        graph
            .add_edge(n0, n1, 1.0, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1.0, TestEdge("bridge".to_string()))
            .unwrap();

        let katz = graph.katz_centrality(0.1, 1.0, 100, 1e-6).unwrap();
        assert!(katz[&n1] > katz[&n0]);
        assert!(katz[&n1] > katz[&n2]);
    }

    #[test]
    fn test_katz_centrality_by_types() {
        let mut graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        let n0 = graph.add_node(TestNode("A".to_string()));
        let n1 = graph.add_node(TestNode("B".to_string()));
        let n2 = graph.add_node(TestNode("C".to_string()));

        graph
            .add_edge(n0, n1, 1.0, TestEdge("road".to_string()))
            .unwrap();
        graph
            .add_edge(n1, n2, 1.0, TestEdge("bridge".to_string()))
            .unwrap();

        let katz = graph
            .katz_centrality_by_types(&["road", "bridge"], 0.1, 1.0, 100, 1e-6)
            .unwrap();
        assert!(katz[&n1] > katz[&n0]);
        assert!(katz[&n1] > katz[&n2]);
    }

    #[test]
    fn test_empty_graph() {
        let graph = HeterogeneousGraph::<f64, TestNode, TestEdge>::new(false);
        assert!(graph.degree_centrality().unwrap().is_empty());
        assert!(graph.betweenness_centrality().unwrap().is_empty());
        assert!(graph.closeness_centrality().unwrap().is_empty());
        assert!(graph.eigenvector_centrality(100, 1e-6).unwrap().is_empty());
        assert!(graph.pagerank(0.85, 100, 1e-6).unwrap().is_empty());
        assert!(graph
            .katz_centrality(0.1, 1.0, 100, 1e-6)
            .unwrap()
            .is_empty());
    }
}
