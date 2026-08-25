//! Compares traversal over the mutable graph against traversal over its frozen projection.
//!
//! The write model scatters each node's neighbours across the heap; the read model lays
//! them out contiguously. This measures whether that is worth the build pass.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use xgraph::core::{Connectivity, CsrView, EdgeFiltered, GraphView, ShortestPath, Traversal};
use xgraph::graph::Graph;

/// A grid graph, which has the branching factor and locality of a real road network.
fn grid(side: usize) -> Graph<u32, usize, ()> {
    let mut graph = Graph::<u32, usize, ()>::new(false);
    let ids: Vec<Vec<_>> = (0..side)
        .map(|row| {
            (0..side)
                .map(|col| graph.add_node(row * side + col))
                .collect::<Vec<_>>()
        })
        .collect();
    for row in 0..side {
        for col in 0..side {
            if row + 1 < side {
                graph
                    .add_edge(ids[row][col], ids[row + 1][col], 1, ())
                    .unwrap();
            }
            if col + 1 < side {
                graph
                    .add_edge(ids[row][col], ids[row][col + 1], 1, ())
                    .unwrap();
            }
        }
    }
    graph
}

fn benchmark_csr(c: &mut Criterion) {
    let graph = grid(200);
    let frozen = CsrView::from_view(&graph);
    let start = GraphView::node_ids(&graph).next().unwrap();

    let mut group = c.benchmark_group("traversal over 40,000 nodes");

    group.bench_function("dijkstra / mutable graph", |b| {
        b.iter(|| black_box(graph.dijkstra(start).unwrap()))
    });
    group.bench_function("dijkstra / frozen projection", |b| {
        b.iter(|| black_box(frozen.dijkstra(start).unwrap()))
    });

    group.bench_function("reachability / mutable graph", |b| {
        b.iter(|| black_box(graph.reachable_from(start).unwrap()))
    });
    group.bench_function("reachability / frozen projection", |b| {
        b.iter(|| black_box(frozen.reachable_from(start).unwrap()))
    });

    group.bench_function("components / mutable graph", |b| {
        b.iter(|| black_box(graph.weakly_connected_components().unwrap()))
    });
    group.bench_function("components / frozen projection", |b| {
        b.iter(|| black_box(frozen.weakly_connected_components().unwrap()))
    });

    // A filtered view re-runs its predicate on every link of every traversal. Freezing it
    // evaluates the filter once, which is where the projection should pay off most.
    let expensive = EdgeFiltered::new(&graph, |edge| edge.index() % 3 != 0);
    let frozen_filtered = CsrView::from_view(&expensive);

    group.bench_function("dijkstra / filtered view", |b| {
        b.iter(|| black_box(expensive.dijkstra(start).unwrap()))
    });
    group.bench_function("dijkstra / frozen filtered view", |b| {
        b.iter(|| black_box(frozen_filtered.dijkstra(start).unwrap()))
    });

    group.finish();

    c.bench_function("building the projection from 40,000 nodes", |b| {
        b.iter(|| black_box(CsrView::from_view(&graph)))
    });
}

criterion_group!(benches, benchmark_csr);
criterion_main!(benches);
