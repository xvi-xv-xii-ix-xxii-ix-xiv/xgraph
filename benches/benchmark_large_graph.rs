use criterion::{Criterion, black_box, criterion_group, criterion_main};
use xgraph::core::NodeId;
use xgraph::core::ShortestPath;
use xgraph::graph::graph::Graph;

fn benchmark_large_graph(c: &mut Criterion) {
    // Создание большого графа
    let mut graph = Graph::new(false);
    for i in 0..10_000 {
        graph.add_node(i);
        if i > 0 {
            let _ = graph.add_edge(NodeId::from_index(i - 1), NodeId::from_index(i), 1, ());
        }
    }

    c.bench_function("large graph creation 10,000 nodes", |b| {
        b.iter(|| {
            // Просто создаем граф, но без изменений
            black_box(&graph);
        });
    });

    c.bench_function("large graph dijkstra 10,000 nodes", |b| {
        b.iter(|| {
            // Вызываем алгоритм Dijkstra для поиска кратчайшего пути
            let _ = black_box(graph.dijkstra(NodeId::from_index(0)));
        });
    });
}

criterion_group!(large_graph_benchmarks, benchmark_large_graph);
criterion_main!(large_graph_benchmarks);
