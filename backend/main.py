import csv
import json
import time
from uuid import uuid4
from threading import RLock
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from random import Random
from base64 import b64encode
from io import BytesIO
from math import cos, sin, sqrt
from collections import deque
from heapq import heappop, heappush
from typing import Annotated
from time import perf_counter

import networkx as nx
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from matplotlib.figure import Figure
from pyvis.network import Network

app = FastAPI(title="Prote-Prote API")

DATASET_CACHE_TTL_SECONDS = 30 * 60
DATASET_CACHE_MAX_ITEMS = 1


@dataclass
class ParsedDataset:
    proteins: dict[str, list[str]]
    edges: dict[tuple[str, str], None]
    row_count: int
    component: list[str] | None
    expires_at: float


_dataset_cache: OrderedDict[str, ParsedDataset] = OrderedDict()
_dataset_cache_lock = RLock()


def _cache_dataset(dataset_id: str, proteins: dict[str, list[str]], edges: dict, row_count: int) -> ParsedDataset:
    dataset = ParsedDataset(proteins, edges, row_count, None, time.monotonic() + DATASET_CACHE_TTL_SECONDS)
    with _dataset_cache_lock:
        _dataset_cache[dataset_id] = dataset
        _dataset_cache.move_to_end(dataset_id)
        while len(_dataset_cache) > DATASET_CACHE_MAX_ITEMS:
            _dataset_cache.popitem(last=False)
    return dataset


def dataset_component(dataset: ParsedDataset) -> list[str]:
    with _dataset_cache_lock:
        if dataset.component is None:
            dataset.component = largest_component(dataset.proteins)
        return dataset.component


def resolve_dataset(file: UploadFile | None, has_header: bool | None, dataset_id: str | None) -> tuple[str, ParsedDataset]:
    if dataset_id:
        with _dataset_cache_lock:
            cached = _dataset_cache.get(dataset_id)
            if cached and cached.expires_at > time.monotonic():
                cached.expires_at = time.monotonic() + DATASET_CACHE_TTL_SECONDS
                _dataset_cache.move_to_end(dataset_id)
                return dataset_id, cached
            _dataset_cache.pop(dataset_id, None)
    if file is None:
        raise HTTPException(status_code=410, detail="La caché del dataset expiró; vuelve a registrarlo.")
    proteins, edges, row_count = read_dataset(file, has_header)
    resolved_id = dataset_id or str(uuid4())
    return resolved_id, _cache_dataset(resolved_id, proteins, edges, row_count)

COMPARISON_COLORS = {
    "protein_a": "#ff941f",
    "protein_b": "#20c9c3",
    "shared": "#7a68cf",
    "exclusive": "#83cfee",
    "direct_edge": "#ff941f",
    "mst_edge": "#176978",
    "edge": "#176978",
}

PROTEIN_SELECTION_SCRIPT = """
<script>
  network.on('click', function (event) {
    if (!event.nodes.length) return;
    const node = nodes.get(event.nodes[0]);
    if (node) {
      window.parent.postMessage({ type: 'prote-prote:protein-selected', id: String(node.id), details: node.protein_details, visible_neighbors: network.getConnectedNodes(node.id).map(String) }, '*');
    }
  });
</script>
"""

EXPANDED_GRAPH_FOCUS_SCRIPT = """
<script>
  const originalExpandedEdges = {};
  edges.get().forEach(function (edge) {
    originalExpandedEdges[edge.id] = { color: edge.color, width: edge.width };
  });

  function restoreExpandedGraph() {
    nodes.update(nodes.getIds().map(function (id) { return { id: id, opacity: 1 }; }));
    edges.update(edges.getIds().map(function (id) {
      const original = originalExpandedEdges[id] || {};
      return { id: id, color: original.color || '#176978', width: original.width || 1 };
    }));
    network.unselectAll();
    network.redraw();
  }

  function focusExpandedNode(nodeId) {
    const connectedEdges = new Set(network.getConnectedEdges(nodeId));
    const connectedNodes = new Set([nodeId, ...network.getConnectedNodes(nodeId)]);
    nodes.update(nodes.getIds().map(function (id) {
      return { id: id, opacity: connectedNodes.has(id) ? 1 : 0.1 };
    }));
    edges.update(edges.getIds().map(function (id) {
      const original = originalExpandedEdges[id] || {};
      return connectedEdges.has(id)
        ? { id: id, color: original.color || '#176978', width: Math.max(Number(original.width) || 1, 2.6) }
        : { id: id, color: 'rgba(23,105,120,0.06)', width: 0.4 };
    }));
    network.redraw();
  }

  network.on('selectNode', function (event) {
    if (event.nodes.length) focusExpandedNode(event.nodes[0]);
  });
  network.on('click', function (event) {
    if (!event.nodes.length) {
      restoreExpandedGraph();
      window.parent.postMessage({ type: 'prote-prote:protein-cleared' }, '*');
    }
  });
  window.addEventListener('message', function (event) {
    if (event.source === window.parent && event.data && event.data.type === 'prote-prote:graph-control' && event.data.action === 'reset-focus') {
      restoreExpandedGraph();
    }
  });
</script>
"""

GRAPH_CONTROL_SCRIPT = """
<script>
  const originalNodeColors = new Map(nodes.get().map(function (node) { return [node.id, node.color]; }));
  let currentHighlights = { selected: '', origin: '', destination: '', pickingPath: false };
  function refreshNodeHighlights() {
    nodes.update(nodes.getIds().map(function (id) {
      const selected = String(id) === currentHighlights.selected;
      const roleColor = String(id) === currentHighlights.origin ? '#9857c8'
        : String(id) === currentHighlights.destination ? '#20a464' : null;
      const color = currentHighlights.pickingPath ? roleColor
        : selected ? '#1550bd' : roleColor;
      const selectedBorder = !currentHighlights.pickingPath && selected ? '#1550bd' : color;
      return { id: id, color: color ? { background: color, border: color,
        highlight: { background: color, border: selectedBorder },
        hover: { background: color, border: color } } : originalNodeColors.get(id) };
    }));
    network.redraw();
    if (typeof schedulePhysicsRest === 'function') schedulePhysicsRest();
  }
  window.addEventListener('message', function (event) {
    if (event.source !== window.parent || !event.data) return;
    if (event.data.type === 'prote-prote:highlight-proteins') {
      currentHighlights = { selected: event.data.selected, origin: event.data.origin, destination: event.data.destination, pickingPath: event.data.pickingPath === true };
      refreshNodeHighlights();
      return;
    }
    if (event.data.type !== 'prote-prote:graph-control') return;
    if (event.data.action === 'resize') {
      const position = network.getViewPosition();
      const scale = network.getScale();
      network.setSize('100%', '100%');
      network.redraw();
      network.moveTo({ position: position, scale: scale, animation: false });
      return;
    }
    const scale = network.getScale();
    if (event.data.action === 'zoom-in') network.moveTo({ scale: Math.min(scale * 1.25, 5), animation: true });
    if (event.data.action === 'zoom-out') network.moveTo({ scale: Math.max(scale / 1.25, 0.1), animation: true });
    if (event.data.action === 'fit') network.fit({ animation: true });
    if (event.data.action === 'download') {
      network.redraw();
      window.parent.postMessage({ type: 'prote-prote:graph-image', image: network.canvas.frame.canvas.toDataURL('image/png') }, '*');
    }
  });
</script>
"""

def graph_controls_script() -> str:
    # Read on each render: uvicorn's Python reload does not watch standalone JS edits.
    exploration_script = Path(__file__).with_name("exploration.js").read_text(encoding="utf-8")
    return GRAPH_CONTROL_SCRIPT + "<script>" + exploration_script + "</script>"


class UnionFind:
    """UFDS con compresión de caminos y unión por tamaño."""

    def __init__(self, nodes):
        self.parent = {node: node for node in nodes}
        self.size = {node: 1 for node in nodes}

    def find(self, node: str) -> str:
        root = node
        while root != self.parent[root]:
            root = self.parent[root]
        while node != root:
            parent = self.parent[node]
            self.parent[node] = root
            node = parent
        return root

    def union(self, first: str, second: str) -> None:
        root_a = self.find(first)
        root_b = self.find(second)
        if root_a == root_b:
            return
        if self.size[root_a] < self.size[root_b]:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a
        self.size[root_a] += self.size[root_b]

    def component_size(self, node: str) -> int:
        return self.size[self.find(node)]


def compare_proteins_ufds(
    proteins: dict[str, list[str]],
    edges: dict[tuple[str, str], None],
    protein_a: str,
    protein_b: str,
) -> dict:
    protein_a, protein_b = protein_a.strip(), protein_b.strip()
    if not protein_a or not protein_b:
        raise HTTPException(status_code=422, detail="Ingresa los identificadores de ambas proteínas.")
    for protein_id in (protein_a, protein_b):
        if protein_id not in proteins:
            raise HTTPException(status_code=404, detail=f"No se encontró la proteína {protein_id} en el dataset.")

    ufds = UnionFind(proteins)
    for source, target in edges:
        ufds.union(source, target)

    neighbors_a = set(proteins[protein_a])
    neighbors_b = set(proteins[protein_b])
    shared_neighbors = sorted(neighbors_a & neighbors_b)
    root_a = ufds.find(protein_a)
    root_b = ufds.find(protein_b)

    def details(protein_id: str, neighbors: set[str], root: str) -> dict:
        return {
            "id": protein_id,
            "degree": len(neighbors) + (1 if protein_id in neighbors else 0),
            "neighbors": sorted(neighbors),
            "component_id": root,
            "component_size": ufds.component_size(protein_id),
        }

    result_a = details(protein_a, neighbors_a, root_a)
    result_b = details(protein_b, neighbors_b, root_b)
    return {
        "protein_a": result_a,
        "protein_b": result_b,
        "shared_neighbors": shared_neighbors,
        "shared_neighbors_count": len(shared_neighbors),
        "degree_difference": abs(result_a["degree"] - result_b["degree"]),
        "directly_connected": protein_b in neighbors_a,
        "same_component": root_a == root_b,
    }


def comparison_node_details(
    proteins: dict[str, list[str]],
    edges: dict[tuple[str, str], None],
    nodes: set[str],
) -> dict[str, dict]:
    ufds = UnionFind(proteins)
    for source, target in edges:
        ufds.union(source, target)
    details = {}
    for node in nodes:
        neighbors = sorted(set(proteins[node]))
        details[node] = {
            "id": node,
            "degree": len(neighbors) + (1 if node in neighbors else 0),
            "neighbors": neighbors,
            "component": ufds.find(node),
            "component_size": ufds.component_size(node),
        }
    return details


def protein_details(proteins: dict[str, list[str]], nodes: list[str], component_size: int) -> dict:
    details = {}
    for node in nodes:
        neighbors = list(proteins[node])
        details[node] = {
            "id": node,
            "degree": len(neighbors) + (1 if node in neighbors else 0),
            "neighbors": neighbors,
            "component": "Principal",
            "component_size": component_size,
        }
    return details


@app.post("/api/datasets")
def recibir_dataset(file: UploadFile, has_header: Annotated[bool | None, Form()] = None):
    proteins, edges, row_count = read_dataset(file, has_header)
    dataset_id = str(uuid4())
    _cache_dataset(dataset_id, proteins, edges, row_count)
    return {
        "dataset_id": dataset_id,
        "filename": file.filename,
        "size_bytes": file.size,
        "rows": row_count,
        "nodes": len(proteins),
        "edges": len(edges),
    }


@app.post("/api/datasets/compare")
def compare_dataset_proteins(
    file: UploadFile | None = None,
    has_header: Annotated[bool | None, Form()] = None,
    protein_a: Annotated[str, Form()] = "",
    protein_b: Annotated[str, Form()] = "",
    dataset_id: Annotated[str | None, Form()] = None,
):
    _, dataset = resolve_dataset(file, has_header, dataset_id)
    proteins, edges = dataset.proteins, dataset.edges
    started = perf_counter()
    ufds_result = compare_proteins_ufds(proteins, edges, protein_a, protein_b)
    result = compare_proteins_mst(proteins, protein_a, protein_b)
    result["shared_neighbors_count"] = len(result["shared_neighbors"])
    for side in ("a", "b"):
        result[f"protein_{side}"]["neighbors"] = ufds_result[f"protein_{side}"]["neighbors"]
        result[f"protein_{side}"]["component_id"] = ufds_result[f"protein_{side}"]["component_id"]
        graph = result[f"graph_{side}"]
        center = result[f"protein_{side}"]["id"]
        colors = {node: COMPARISON_COLORS["shared"] for node in result["shared_neighbors"]}
        colors[center] = COMPARISON_COLORS[f"protein_{side}"]
        graph_details = comparison_node_details(proteins, edges, set(graph["nodes"]))
        html = render_subgraph_html(
            graph["nodes"], graph["edges"], center,
            details=graph_details,
            highlights=colors, default_color=COMPARISON_COLORS["exclusive"],
            edge_color=COMPARISON_COLORS["mst_edge"],
        )
        graph["html"] = html.body.decode("utf-8")
    result["elapsed_ms"] = (perf_counter() - started) * 1000
    return result


def read_dataset(file: UploadFile, has_header: bool | None):
    filename = file.filename or ""

    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Elige un archivo CSV.")

    proteins: dict[str, list[str]] = {}
    edges: dict[tuple[str, str], None] = {}
    row_count = 0

    try:
        lines = (line.decode("utf-8-sig") for line in file.file)
        for index, row in enumerate(csv.reader(lines, strict=True)):
            skip_header = has_header if has_header is not None else row == ["protein_a_id", "protein_b_id"]
            if index == 0 and skip_header:
                continue

            if len(row) != 2 or not all(value.strip() for value in row):
                raise HTTPException(
                    status_code=422,
                    detail="Cada fila debe tener dos identificadores de proteína.",
                )

            source, target = (value.strip() for value in row)
            row_count += 1
            source_neighbors = proteins.setdefault(source, [])
            target_neighbors = proteins.setdefault(target, [])
            edge = (source, target) if source <= target else (target, source)
            if edge not in edges:
                edges[edge] = None
                source_neighbors.append(target)
                if source != target:
                    target_neighbors.append(source)
    except (UnicodeDecodeError, csv.Error) as error:
        raise HTTPException(status_code=422, detail="El CSV no se pudo leer.") from error

    if not edges:
        raise HTTPException(status_code=422, detail="El CSV no tiene interacciones.")

    return proteins, edges, row_count


def parse_visible_graph(serialized: str, proteins: dict[str, list[str]], edges: dict):
    try:
        snapshot = json.loads(serialized)
        graph_nodes = snapshot["nodes"]
        pairs = snapshot["edges"]
        if not isinstance(graph_nodes, list) or not all(isinstance(node, str) and node in proteins for node in graph_nodes):
            raise ValueError()
        if not isinstance(pairs, list):
            raise ValueError()
        node_set = set(graph_nodes)
        scoped_edges = {}
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(node, str) and node in node_set for node in pair):
                raise ValueError()
            edge = tuple(sorted(pair))
            if edge not in edges:
                raise ValueError()
            scoped_edges[edge] = None
    except (ValueError, TypeError, KeyError):
        raise HTTPException(status_code=422, detail="La red original no es válida.")
    traversal = {node: [] for node in graph_nodes}
    for source, target in scoped_edges:
        traversal[source].append(target)
        if source != target:
            traversal[target].append(source)
    return graph_nodes, scoped_edges, traversal


def largest_component(proteins: dict[str, list[str]]) -> list[str]:
    visited: set[str] = set()
    largest: list[str] = []
    for start in proteins:
        if start in visited:
            continue

        stack = [start]
        visited.add(start)
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in proteins[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)

        if len(component) > len(largest):
            largest = component

    return largest


def select_graph_nodes(component: list[str], limit: int, seed: int | None = None) -> list[str]:
    if seed is None:
        return component[:limit]
    return Random(seed).sample(component, min(limit, len(component)))


HOP_COLORS = {0: "#ff6b16", 1: "#ff8539", 2: "#ffb36c", 3: "#ffdab5"}


def render_graph_image(nodes: list[str], edges: list[tuple[str, str]], node_colors: dict[str, str] | None = None) -> Response:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    positions = nx.spring_layout(graph, seed=42, k=0.20, iterations=50)
    show_labels = len(nodes) <= 20
    node_size = max(28, 900 / sqrt(len(nodes)))

    figure = Figure(figsize=(10, 8))
    axes = figure.subplots()
    nx.draw_networkx_edges(
        graph, positions, ax=axes, edge_color="#164c5c",
        width=1.4 if show_labels else 0.65, alpha=0.65 if show_labels else 0.4,
        node_size=node_size,
    )
    nx.draw_networkx_nodes(
        graph, positions, ax=axes, node_color=[node_colors.get(node, "#ff8539") for node in nodes] if node_colors else "#ff8539",
        node_size=node_size, edgecolors="#fff3dd",
        linewidths=1.3 if show_labels else 0.45,
    )
    if show_labels:
        for protein_id, position in positions.items():
            axes.annotate(
                protein_id, position, xytext=(0, -sqrt(node_size) / 2 - 5),
                textcoords="offset points", ha="center", va="top",
                fontsize=16 if len(nodes) == 1 else 12, color="#12333f",
                bbox={"boxstyle": "round,pad=0.3", "fc": "#e4f7fb", "ec": "none"},
                annotation_clip=False, parse_math=False,
            )

    axes.margins(0.15)
    axes.set_axis_off()

    with BytesIO() as output:
        figure.savefig(output, format="png", backend="agg", transparent=True, bbox_inches="tight", dpi=160)
        return Response(output.getvalue(), media_type="image/png")


@app.post("/api/datasets/graph")
def generate_graph(
    file: UploadFile | None = None,
    has_header: Annotated[bool | None, Form()] = None,
    node_limit: Annotated[int, Form(ge=1)] = 1,
    interactive: Annotated[bool, Form()] = True,
    selection_seed: Annotated[int | None, Form()] = None,
    dataset_id: Annotated[str | None, Form()] = None,
):
    _, dataset = resolve_dataset(file, has_header, dataset_id)
    proteins, edges = dataset.proteins, dataset.edges
    component = dataset_component(dataset)
    nodes = select_graph_nodes(list(proteins) if selection_seed is not None else component, node_limit, selection_seed)
    selected = set(nodes)
    visible_edges = [(source, target) for source, target in edges if source in selected and target in selected]
    if not interactive:
        response = render_graph_image(nodes, visible_edges)
        response.headers["X-Graph-Node-Count"] = str(len(nodes))
        return response

    net = Network(
        height="100vh",
        width="100%",
        cdn_resources="in_line",
        bgcolor="transparent",
    )

    details = comparison_node_details(proteins, edges, set(nodes)) if selection_seed is not None else protein_details(proteins, nodes, len(component))
    for protein_id in nodes:
        net.add_node(protein_id, label=protein_id,
                     color="#ff8539", title=protein_id, protein_details=details[protein_id])

    for source, target in visible_edges:
        net.add_edge(source, target)

    styles = """
    <style>
      html, body {
        margin: 0;
        overflow: hidden;
        background: transparent;
      }

      body > .card,
      #mynetwork {
        background: transparent;
        border: 0;
        padding: 0;
      }

      #loadingBar {
        display: none !important;
      }
    </style>
    """

    html = net.generate_html()
    html = html.replace("</head>", styles + "</head>", 1)
    ready_script = """
    <script>
      function notifyGraphReady() {
        window.parent.postMessage('prote-prote:graph-ready', '*');
      }

      if (nodes.length <= 1) {
        notifyGraphReady();
      } else {
        network.once('stabilizationIterationsDone', notifyGraphReady);
      }
    </script>
    """
    document, closing_tag, tail = html.rpartition("</body>")
    html = document + ready_script + PROTEIN_SELECTION_SCRIPT + graph_controls_script() + closing_tag + tail
    return HTMLResponse(html, headers={"X-Graph-Node-Count": str(len(nodes))})


NEIGHBORHOOD_NODE_LIMIT = 150


def select_neighborhood_nodes(distances: dict[str, int], parents: dict[str, str], root: str, limit: int) -> list[str]:
    """Alternate distance levels and parent branches, preserving complete shortest routes."""
    layers = {}
    for node, depth in distances.items():
        if depth:
            layers.setdefault(depth, {}).setdefault(parents[node], deque()).append(node)
    candidates = {}
    for depth, branches in layers.items():
        iterators = deque(branches.values())
        order = deque()
        while iterators:
            branch = iterators.popleft()
            order.append(branch.popleft())
            if branch:
                iterators.append(branch)
        candidates[depth] = order
    selected = {root}
    ordered = [root]
    while len(ordered) < limit:
        changed = False
        for depth in sorted(candidates):
            queue = candidates[depth]
            while queue:
                node = queue.popleft()
                if node in selected:
                    continue
                route = []
                current = node
                while current not in selected:
                    route.append(current)
                    current = parents[current]
                if len(ordered) + len(route) > limit:
                    continue
                for current in reversed(route):
                    selected.add(current)
                    ordered.append(current)
                changed = True
                break
            if len(ordered) == limit:
                break
        if not changed:
            break
    return ordered


@app.post("/api/datasets/subgraph")
def generate_subgraph(
    file: UploadFile | None = None,
    has_header: Annotated[bool | None, Form()] = None,
    protein_id: Annotated[str, Form()] = "",
    distance: Annotated[int, Form(ge=1, le=3)] = 1,
    node_limit: Annotated[int, Form(ge=1)] = 1,
    interactive: Annotated[bool, Form()] = True,
    include_details: Annotated[bool, Form()] = False,
    selection_seed: Annotated[int | None, Form()] = None,
    global_scope: Annotated[bool, Form()] = False,
    visible_graph: Annotated[str | None, Form()] = None,
    dataset_id: Annotated[str | None, Form()] = None,
):
    _, dataset = resolve_dataset(file, has_header, dataset_id)
    proteins, edges = dataset.proteins, dataset.edges
    protein_id = protein_id.strip()
    if not protein_id:
        raise HTTPException(status_code=422, detail="Ingresa un identificador de proteína.")
    if protein_id not in proteins:
        raise HTTPException(status_code=404, detail=f"No se encontró la proteína {protein_id} en el dataset.")

    component = dataset_component(dataset)
    graph_nodes = list(proteins) if global_scope else select_graph_nodes(list(proteins) if selection_seed is not None else component, node_limit, selection_seed)
    scoped_edges = edges
    traversal = proteins
    if visible_graph is not None:
        graph_nodes, scoped_edges, traversal = parse_visible_graph(visible_graph, proteins, edges)
    graph_node_set = set(graph_nodes)
    if protein_id not in graph_node_set:
        raise HTTPException(
            status_code=422,
            detail=f"La proteína {protein_id} no está entre los {node_limit} nodos del grafo generado. Aumenta el límite de nodos y vuelve a generarlo.",
        )

    distances = {protein_id: 0}
    parents = {}
    queue = deque([protein_id])
    while queue:
        node = queue.popleft()
        if distances[node] == distance:
            continue
        for neighbor in traversal[node]:
            if neighbor in graph_node_set and neighbor not in distances:
                distances[neighbor] = distances[node] + 1
                parents[neighbor] = node
                queue.append(neighbor)

    total_nodes = len(distances)
    bounded = global_scope and visible_graph is None
    nodes = select_neighborhood_nodes(distances, parents, protein_id, NEIGHBORHOOD_NODE_LIMIT) if bounded else list(distances)
    selected = set(nodes)
    induced_edges = [(source, target) for source, target in scoped_edges if source in selected and target in selected]
    if bounded:
        route_edges = {tuple(sorted((node, parents[node]))) for node in nodes if node != protein_id}
        visible_edges = [edge for edge in induced_edges if edge in route_edges]
        extra_edges = [edge for edge in induced_edges if edge not in route_edges]
    else:
        visible_edges = induced_edges
        extra_edges = []
    neighborhood = {
        "node_limit": NEIGHBORHOOD_NODE_LIMIT if bounded else None,
        "node_count": len(nodes), "total_node_count": total_nodes,
        "partial": len(nodes) < total_nodes,
        "extra_edges": extra_edges,
        "requested_distance": distance,
        "reached_distance": max(distances[node] for node in nodes),
    }
    details = comparison_node_details(proteins, edges, set(nodes)) if visible_graph is not None or global_scope or selection_seed is not None else protein_details(proteins, graph_nodes, len(component))
    if not interactive:
        image = render_graph_image(nodes, visible_edges, {node: HOP_COLORS[distances[node]] for node in nodes})
        if include_details:
            return {"details": details[protein_id], "neighborhood": neighborhood, "image_base64": b64encode(image.body).decode("ascii")}
        return image

    html = render_subgraph_html(nodes, visible_edges, protein_id, details, hop_distances=distances)
    if include_details:
        return {"details": details[protein_id], "neighborhood": neighborhood, "html": html.body.decode("utf-8")}
    return html


def render_subgraph_html(nodes: list[str], edges: list[tuple[str, str]], origin: str, details: dict | None = None, highlights: dict[str, str] | None = None, default_color: str = "#ff8539", edge_color: str | None = None, hop_distances: dict[str, int] | None = None) -> HTMLResponse:
    net = Network(height="100vh", width="100%", cdn_resources="in_line", bgcolor="transparent")
    net.set_options('{"physics":{"stabilization":{"iterations":35,"updateInterval":10}}}')
    for node in nodes:
        is_origin = node == origin
        hops = hop_distances.get(node) if hop_distances is not None else None
        base_color = HOP_COLORS.get(hops, default_color)
        color = (highlights or {}).get(node, base_color)
        title = f"Proteína de origen: {node}" if is_origin else node
        if hops is not None:
            title += f" · {hops} {'salto' if hops == 1 else 'saltos'} desde {origin}"
        net.add_node(node, label=node, color=color, title=title, size=32 if is_origin or node in (highlights or {}) else 22, protein_details=details.get(node) if details else None)
    for source, target in edges:
        net.add_edge(source, target, color=edge_color) if edge_color else net.add_edge(source, target)

    styles = """
    <style>
      html, body { margin: 0; overflow: hidden; background: transparent; }
      body > .card, #mynetwork { background: transparent; border: 0; padding: 0; }
      #loadingBar { display: none !important; }
    </style>
    """
    html = net.generate_html().replace("</head>", styles + "</head>", 1)
    ready_script = """
    <script>
      let graphReadyNotified = false;
      function notifyGraphReady() {
        if (graphReadyNotified) return;
        graphReadyNotified = true;
        network.stopSimulation();
        network.fit({ animation: false });
        window.parent.postMessage('prote-prote:graph-ready', '*');
      }
      if (nodes.length <= 1) {
        window.requestAnimationFrame(notifyGraphReady);
      } else {
        network.once('stabilizationIterationsDone', notifyGraphReady);
        network.once('stabilized', notifyGraphReady);
        window.setTimeout(notifyGraphReady, 8000);
      }
    </script>
    """
    document, closing_tag, tail = html.rpartition("</body>")
    return HTMLResponse(document + ready_script + PROTEIN_SELECTION_SCRIPT + graph_controls_script() + closing_tag + tail)


def multi_source_neighborhood(
    proteins: dict[str, list[str]],
    origins: tuple[str, str],
    distance: int,
    node_limit: int,
) -> list[str]:
    """BFS multiorigen con expansión intercalada para representar ambos entornos."""
    nodes = list(dict.fromkeys(origins))
    selected = set(nodes)
    frontier = nodes[:]

    for _ in range(distance):
        if not frontier or len(nodes) >= node_limit:
            break
        iterators = deque(iter(proteins[node]) for node in frontier)
        next_frontier = []
        while iterators and len(nodes) < node_limit:
            neighbors = iterators.popleft()
            try:
                neighbor = next(neighbors)
            except StopIteration:
                continue
            iterators.append(neighbors)
            if neighbor in selected:
                continue
            selected.add(neighbor)
            nodes.append(neighbor)
            next_frontier.append(neighbor)
        frontier = next_frontier
    return nodes


def render_expanded_comparison_html(
    nodes: list[str],
    edges: list[tuple[str, str]],
    protein_a: str,
    protein_b: str,
    shared_neighbors: set[str],
    details: dict[str, dict],
) -> HTMLResponse:
    net = Network(height="100vh", width="100%", cdn_resources="in_line", bgcolor="transparent")
    net.set_options('{"physics":{"stabilization":{"iterations":100,"updateInterval":25}}}')
    for node in nodes:
        if node == protein_a:
            color, size, title = COMPARISON_COLORS["protein_a"], 34, f"Proteína A: {node}"
        elif node == protein_b:
            color, size, title = COMPARISON_COLORS["protein_b"], 34, f"Proteína B: {node}"
        elif node in shared_neighbors:
            color, size, title = COMPARISON_COLORS["shared"], 25, f"Vecino compartido: {node}"
        else:
            color, size, title = COMPARISON_COLORS["exclusive"], 19, node
        net.add_node(node, label=node, color=color, size=size, title=title, protein_details=details[node])
    for source, target in edges:
        direct = {source, target} == {protein_a, protein_b}
        net.add_edge(
            source, target,
            color=COMPARISON_COLORS["direct_edge"] if direct else COMPARISON_COLORS["edge"],
            width=5 if direct else 1,
            title="Asociación directa" if direct else None,
        )

    styles = """
    <style>
      html, body { margin: 0; overflow: hidden; background: transparent; }
      body > .card, #mynetwork { background: transparent; border: 0; padding: 0; }
      #loadingBar { display: none !important; }
    </style>
    """
    html = net.generate_html().replace("</head>", styles + "</head>", 1)
    ready_script = """
    <script>
      let graphReadyNotified = false;
      function notifyGraphReady() {
        if (graphReadyNotified) return;
        graphReadyNotified = true;
        network.fit({ animation: false });
        window.parent.postMessage('prote-prote:comparison-graph-ready', '*');
      }
      if (nodes.length <= 1) {
        window.requestAnimationFrame(notifyGraphReady);
      } else {
        network.once('stabilizationIterationsDone', notifyGraphReady);
        network.once('stabilized', notifyGraphReady);
        window.setTimeout(notifyGraphReady, 8000);
      }
    </script>
    """
    document, closing_tag, tail = html.rpartition("</body>")
    return HTMLResponse(document + ready_script + PROTEIN_SELECTION_SCRIPT + EXPANDED_GRAPH_FOCUS_SCRIPT + GRAPH_CONTROL_SCRIPT + closing_tag + tail)


def build_comparison_layout(
    proteins: dict[str, list[str]],
    protein_a: str,
    protein_b: str,
    max_exclusive: int = 12,
    max_shared: int = 5,
):
    neighbors_a = set(proteins[protein_a])
    neighbors_b = set(proteins[protein_b])
    shared = sorted(neighbors_a & neighbors_b)
    exclusive_a = sorted(neighbors_a - neighbors_b - {protein_b})
    exclusive_b = sorted(neighbors_b - neighbors_a - {protein_a})
    visible_a = exclusive_a[:max_exclusive]
    visible_b = exclusive_b[:max_exclusive]
    visible_shared = shared[:max_shared]
    return {
        "exclusive_a": exclusive_a,
        "exclusive_b": exclusive_b,
        "shared": shared,
        "visible_a": visible_a,
        "visible_b": visible_b,
        "visible_shared": visible_shared,
    }


def render_structured_comparison_html(
    proteins: dict[str, list[str]],
    protein_a: str,
    protein_b: str,
    details: dict[str, dict],
) -> HTMLResponse:
    layout = build_comparison_layout(proteins, protein_a, protein_b)
    net = Network(height="100vh", width="100%", cdn_resources="in_line", bgcolor="transparent")
    net.set_options(
        '{"physics":{"enabled":false},"interaction":{"hover":true,"navigationButtons":false},'
        '"edges":{"smooth":{"enabled":true,"type":"continuous","roundness":0.12}}}'
    )

    def depth_color(key: str, border: str) -> dict:
        background = COMPARISON_COLORS[key]
        return {
            "background": background,
            "border": border,
            "highlight": {"background": background, "border": "#ffffff"},
            "hover": {"background": background, "border": "#ffffff"},
        }

    center_shadow = {"enabled": True, "color": "rgba(9,47,61,0.30)", "size": 16, "x": 4, "y": 6}
    neighbor_shadow = {"enabled": True, "color": "rgba(9,47,61,0.22)", "size": 10, "x": 3, "y": 4}
    color_a = depth_color("protein_a", "#c96800")
    color_b = depth_color("protein_b", "#007f83")
    color_shared = depth_color("shared", "#5543ae")
    color_exclusive = depth_color("exclusive", "#3a93b8")

    net.add_node(protein_a, label=protein_a, color=color_a, size=42, x=-380, y=0,
                 borderWidth=3, shadow=center_shadow, fixed={"x": True, "y": True},
                 title=f"Proteína A: {protein_a}", protein_details=details[protein_a])
    net.add_node(protein_b, label=protein_b, color=color_b, size=42, x=380, y=0,
                 borderWidth=3, shadow=center_shadow, fixed={"x": True, "y": True},
                 title=f"Proteína B: {protein_b}", protein_details=details[protein_b])

    visible_a = layout["visible_a"]
    visible_b = layout["visible_b"]
    visible_shared = layout["visible_shared"]
    for index, node in enumerate(visible_a):
        angle = 2.0 + (2.25 * index / max(1, len(visible_a) - 1))
        x, y = -380 + 190 * cos(angle), 190 * sin(angle)
        net.add_node(node, label=node, color=color_exclusive, size=20, x=x, y=y,
                     borderWidth=2, shadow=neighbor_shadow, fixed={"x": True, "y": True},
                     title=f"Vecino exclusivo de A: {node}", protein_details=details[node])
        net.add_edge(protein_a, node, color="#176978", width=1.4)
    for index, node in enumerate(visible_b):
        angle = -1.12 + (2.24 * index / max(1, len(visible_b) - 1))
        x, y = 380 + 190 * cos(angle), 190 * sin(angle)
        net.add_node(node, label=node, color=color_exclusive, size=20, x=x, y=y,
                     borderWidth=2, shadow=neighbor_shadow, fixed={"x": True, "y": True},
                     title=f"Vecino exclusivo de B: {node}", protein_details=details[node])
        net.add_edge(protein_b, node, color="#176978", width=1.4)
    for index, node in enumerate(visible_shared):
        y = -150 + (300 * index / max(1, len(visible_shared) - 1))
        net.add_node(node, label=node, color=color_shared, size=23, x=0, y=y,
                     borderWidth=2, shadow=neighbor_shadow, fixed={"x": True, "y": True},
                     title=f"Vecino compartido: {node}", protein_details=details[node])
        net.add_edge(protein_a, node, color="#176978", width=1.8)
        net.add_edge(protein_b, node, color="#176978", width=1.8)

    if protein_b in set(proteins[protein_a]):
        net.add_edge(protein_a, protein_b, color=COMPARISON_COLORS["direct_edge"], width=5, title="Asociación directa")

    badges = [
        ("__more_a__", len(layout["exclusive_a"]) - len(visible_a), -380, 245, "exclusivos A"),
        ("__more_shared__", len(layout["shared"]) - len(visible_shared), 0, 245, "compartidos"),
        ("__more_b__", len(layout["exclusive_b"]) - len(visible_b), 380, 245, "exclusivos B"),
    ]
    for node_id, hidden, x, y, description in badges:
        if hidden > 0:
            label = f"+{hidden}" + (" compartidos" if description == "compartidos" else "")
            net.add_node(node_id, label=label, shape="box", color="#edfaff", font={"color": "#164c5c"},
                         x=x, y=y, fixed={"x": True, "y": True}, title=f"{hidden} vecinos {description} adicionales")

    styles = """
    <style>
      html, body { margin: 0; overflow: hidden; background: transparent; }
      body > .card, #mynetwork { background: transparent; border: 0; padding: 0; }
      #loadingBar { display: none !important; }
    </style>
    """
    html = net.generate_html().replace("</head>", styles + "</head>", 1)
    ready_script = """
    <script>
      window.requestAnimationFrame(function () {
        network.fit({ animation: false });
        window.requestAnimationFrame(function () {
          window.parent.postMessage('prote-prote:comparison-graph-ready', '*');
        });
      });
    </script>
    """
    document, closing_tag, tail = html.rpartition("</body>")
    return HTMLResponse(document + ready_script + PROTEIN_SELECTION_SCRIPT + GRAPH_CONTROL_SCRIPT + closing_tag + tail)


def render_comparison_image(
    nodes: list[str],
    edges: list[tuple[str, str]],
    protein_a: str,
    protein_b: str,
    shared_neighbors: set[str],
) -> Response:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    positions = nx.spring_layout(graph, seed=42, k=0.20, iterations=50)
    colors = [
        COMPARISON_COLORS["protein_a"] if node == protein_a else
        COMPARISON_COLORS["protein_b"] if node == protein_b else
        COMPARISON_COLORS["shared"] if node in shared_neighbors else
        COMPARISON_COLORS["exclusive"]
        for node in nodes
    ]
    sizes = [600 if node in (protein_a, protein_b) else 220 for node in nodes]
    figure = Figure(figsize=(10, 8))
    axes = figure.subplots()
    nx.draw_networkx_edges(graph, positions, ax=axes, edge_color="#164c5c", width=0.8, alpha=0.45)
    nx.draw_networkx_nodes(
        graph, positions, ax=axes, node_color=colors, node_size=sizes,
        edgecolors="#ffffff", linewidths=0.8,
    )
    if len(nodes) <= 80:
        nx.draw_networkx_labels(graph, positions, ax=axes, font_size=7, font_color="#12333f")
    axes.margins(0.12)
    axes.set_axis_off()
    with BytesIO() as output:
        figure.savefig(output, format="png", backend="agg", transparent=True, bbox_inches="tight", dpi=160)
        return Response(output.getvalue(), media_type="image/png")


def render_structured_comparison_image(
    proteins: dict[str, list[str]],
    protein_a: str,
    protein_b: str,
) -> Response:
    layout = build_comparison_layout(proteins, protein_a, protein_b)
    positions = {protein_a: (-380, 0), protein_b: (380, 0)}
    for index, node in enumerate(layout["visible_a"]):
        angle = 2.0 + (2.25 * index / max(1, len(layout["visible_a"]) - 1))
        positions[node] = (-380 + 190 * cos(angle), 190 * sin(angle))
    for index, node in enumerate(layout["visible_b"]):
        angle = -1.12 + (2.24 * index / max(1, len(layout["visible_b"]) - 1))
        positions[node] = (380 + 190 * cos(angle), 190 * sin(angle))
    for index, node in enumerate(layout["visible_shared"]):
        positions[node] = (0, -150 + (300 * index / max(1, len(layout["visible_shared"]) - 1)))

    figure = Figure(figsize=(14, 7))
    axes = figure.subplots()
    for node in layout["visible_a"]:
        axes.plot(*zip(positions[protein_a], positions[node]), color="#176978", linewidth=1.2)
    for node in layout["visible_b"]:
        axes.plot(*zip(positions[protein_b], positions[node]), color="#176978", linewidth=1.2)
    for node in layout["visible_shared"]:
        axes.plot(*zip(positions[protein_a], positions[node]), color="#176978", linewidth=1.4)
        axes.plot(*zip(positions[protein_b], positions[node]), color="#176978", linewidth=1.4)
    if protein_b in set(proteins[protein_a]):
        axes.plot(*zip(positions[protein_a], positions[protein_b]), color=COMPARISON_COLORS["direct_edge"], linewidth=4)

    for node, (x, y) in positions.items():
        if node == protein_a:
            color, size = COMPARISON_COLORS["protein_a"], 2100
        elif node == protein_b:
            color, size = COMPARISON_COLORS["protein_b"], 2100
        elif node in layout["visible_shared"]:
            color, size = COMPARISON_COLORS["shared"], 800
        else:
            color, size = COMPARISON_COLORS["exclusive"], 620
        axes.scatter(x, y, s=size, c=color, edgecolors="white", linewidths=1.6, zorder=3)
        axes.text(x, y, node, ha="center", va="center", fontsize=8 if size < 2000 else 12, color="#12333f", zorder=4)

    badges = [
        (len(layout["exclusive_a"]) - len(layout["visible_a"]), -380, 245, ""),
        (len(layout["shared"]) - len(layout["visible_shared"]), 0, 245, " compartidos"),
        (len(layout["exclusive_b"]) - len(layout["visible_b"]), 380, 245, ""),
    ]
    for hidden, x, y, suffix in badges:
        if hidden > 0:
            axes.text(x, y, f"+{hidden}{suffix}", ha="center", va="center", fontsize=11, color="#164c5c",
                      bbox={"boxstyle": "round,pad=0.35", "fc": "#edfaff", "ec": "white"})
    axes.set_xlim(-650, 650)
    axes.set_ylim(-300, 300)
    axes.set_axis_off()
    with BytesIO() as output:
        figure.savefig(output, format="png", backend="agg", transparent=True, bbox_inches="tight", dpi=160)
        return Response(output.getvalue(), media_type="image/png")


@app.post("/api/datasets/compare-subgraph")
def generate_comparison_subgraph(
    file: UploadFile | None = None,
    has_header: Annotated[bool | None, Form()] = None,
    protein_a: Annotated[str, Form()] = "",
    protein_b: Annotated[str, Form()] = "",
    distance: Annotated[int, Form(ge=1, le=3)] = 1,
    node_limit: Annotated[int, Form(ge=2, le=1500)] = 300,
    interactive: Annotated[bool, Form()] = True,
    view_mode: Annotated[str, Form()] = "comparison",
    dataset_id: Annotated[str | None, Form()] = None,
):
    _, dataset = resolve_dataset(file, has_header, dataset_id)
    proteins, edges = dataset.proteins, dataset.edges
    comparison = compare_proteins(proteins, edges, protein_a, protein_b)
    protein_a = comparison["protein_a"]["id"]
    protein_b = comparison["protein_b"]["id"]
    if view_mode not in {"comparison", "expanded", "mst"}:
        raise HTTPException(status_code=422, detail="La vista solicitada no es válida.")
    if view_mode == "mst":
        mst = compare_proteins_mst(proteins, protein_a, protein_b)
        nodes = list(dict.fromkeys([*mst["graph_a"]["nodes"], *mst["graph_b"]["nodes"]]))
        visible_edges = list(dict.fromkeys(
            tuple(sorted(edge))
            for edge in [*mst["graph_a"]["edges"], *mst["graph_b"]["edges"]]
        ))
        shared = set(comparison["shared_neighbors"])
        details = comparison_node_details(proteins, edges, set(nodes))
        result = {"node_count": len(nodes), "edge_count": len(visible_edges)}
        if interactive:
            renderer = render_expanded_comparison_html(
                nodes, visible_edges, protein_a, protein_b, shared, details,
            )
            result["html"] = renderer.body.decode("utf-8")
        else:
            image = render_comparison_image(nodes, visible_edges, protein_a, protein_b, shared)
            result["image_base64"] = b64encode(image.body).decode("ascii")
        return result
    nodes = multi_source_neighborhood(proteins, (protein_a, protein_b), distance, node_limit)
    selected = set(nodes)
    visible_edges = [(source, target) for source, target in edges if source in selected and target in selected]
    shared = set(comparison["shared_neighbors"])
    if view_mode == "comparison":
        layout = build_comparison_layout(proteins, protein_a, protein_b)
        detail_nodes = {
            protein_a, protein_b,
            *layout["visible_a"], *layout["visible_b"], *layout["visible_shared"],
        }
    else:
        detail_nodes = selected
    details = comparison_node_details(proteins, edges, detail_nodes)
    if view_mode == "comparison":
        unique_neighbors = set(proteins[protein_a]) | set(proteins[protein_b]) | {protein_a, protein_b}
        result = {
            "node_count": len(unique_neighbors),
            "edge_count": len(proteins[protein_a]) + len(proteins[protein_b]) - (1 if protein_b in proteins[protein_a] else 0),
        }
    else:
        result = {"node_count": len(nodes), "edge_count": len(visible_edges)}
    if interactive:
        renderer = render_structured_comparison_html(proteins, protein_a, protein_b, details) if view_mode == "comparison" else render_expanded_comparison_html(nodes, visible_edges, protein_a, protein_b, shared, details)
        result["html"] = renderer.body.decode("utf-8")
    else:
        image = render_structured_comparison_image(proteins, protein_a, protein_b) if view_mode == "comparison" else render_comparison_image(nodes, visible_edges, protein_a, protein_b, shared)
        result["image_base64"] = b64encode(image.body).decode("ascii")
    return result


def shortest_path(proteins: dict[str, list[str]], selected: set[str], origin: str, destination: str) -> list[str]:
    parents: dict[str, str | None] = {origin: None}
    queue = deque([origin])
    while queue:
        node = queue.popleft()
        if node == destination:
            path = []
            while node is not None:
                path.append(node)
                node = parents[node]
            return path[::-1]
        for neighbor in proteins[node]:
            if neighbor in selected and neighbor not in parents:
                parents[neighbor] = node
                queue.append(neighbor)
    return []


@app.post("/api/datasets/proteins")
def list_proteins(
    file: UploadFile | None = None,
    has_header: Annotated[bool | None, Form()] = None,
    dataset_id: Annotated[str | None, Form()] = None,
):
    _, dataset = resolve_dataset(file, has_header, dataset_id)
    proteins = dataset.proteins
    return {"proteins": sorted(proteins)}


def prim_mst(nodes: list[str], edges: list[tuple[str, str, int]], start: str) -> tuple[list[tuple[str, str]], int]:
    # Adaptación del Ejercicio 3: lista de adyacencia, key, parent y min-heap.
    # heapq reemplaza decreaseKey con nuevas entradas; se omiten las ya visitadas.
    adjacency: dict[str, list[tuple[str, int]]] = {node: [] for node in nodes}
    for source, target, weight in edges:
        adjacency[source].append((target, weight))
        adjacency[target].append((source, weight))

    key = {node: float('inf') for node in nodes}
    parent: dict[str, str | None] = {node: None for node in nodes}
    order = {node: index for index, node in enumerate(nodes)}
    key[start] = 0
    heap = [(0, order[start], start)]
    visited: set[str] = set()
    tree = []
    total_weight = 0
    while heap:
        weight, _, node = heappop(heap)
        if node in visited:
            continue
        visited.add(node)
        if parent[node] is not None:
            tree.append((parent[node], node))
            total_weight += weight
        for neighbor, edge_weight in adjacency[node]:
            if neighbor not in visited and edge_weight < key[neighbor]:
                key[neighbor] = edge_weight
                parent[neighbor] = node
                heappush(heap, (edge_weight, order[neighbor], neighbor))

    if len(visited) != len(nodes):
        raise ValueError('Prim requiere un subgrafo conectado.')
    return tree, total_weight


def compare_proteins_mst(proteins: dict[str, list[str]], protein_a: str, protein_b: str) -> dict:
    protein_a, protein_b = protein_a.strip(), protein_b.strip()
    if not protein_a or not protein_b:
        raise HTTPException(status_code=422, detail="Ingresa las dos proteínas que deseas comparar.")
    for protein_id in (protein_a, protein_b):
        if protein_id not in proteins:
            raise HTTPException(status_code=404, detail=f"No se encontró la proteína {protein_id} en el dataset.")
    if protein_a == protein_b:
        raise HTTPException(status_code=422, detail="Selecciona dos proteínas diferentes.")

    components: dict[str, int] = {}
    sizes: dict[int, int] = {}
    for start in proteins:
        if start in components:
            continue
        component_id = len(sizes) + 1
        stack = [start]
        components[start] = component_id
        size = 0
        while stack:
            node = stack.pop()
            size += 1
            for neighbor in proteins[node]:
                if neighbor not in components:
                    components[neighbor] = component_id
                    stack.append(neighbor)
        sizes[component_id] = size

    def details(node: str):
        neighbors = proteins[node]
        return {
            "id": node,
            "degree": len(neighbors) + (1 if node in neighbors else 0),
            "neighbor_count": len(neighbors),
            "component": components[node],
            "component_size": sizes[components[node]],
        }

    neighbors_a, neighbors_b = set(proteins[protein_a]), set(proteins[protein_b])
    centers = {protein_a, protein_b}
    shared = sorted((neighbors_a & neighbors_b) - centers)
    detail_a, detail_b = details(protein_a), details(protein_b)

    def neighborhood(center: str) -> dict:
        nodes = [center, *sorted(set(proteins[center]) - {center})]
        selected = set(nodes)
        edges = set()
        for source in nodes:
            for target in proteins[source]:
                if target in selected:
                    edges.add(tuple(sorted((source, target))))
        # El dataset es no ponderado: todas las asociaciones tienen peso 1.
        tree, total_weight = prim_mst(nodes, [(a, b, 1) for a, b in sorted(edges)], center)
        return {
            "nodes": nodes, "edges": tree, "original_edge_count": len(edges),
            "mst_weight": total_weight, "edge_weight": 1,
        }

    return {
        "protein_a": detail_a,
        "protein_b": detail_b,
        "shared_neighbors": shared,
        "degree_difference": abs(detail_a["degree"] - detail_b["degree"]),
        "same_component": components[protein_a] == components[protein_b],
        "directly_connected": protein_b in neighbors_a,
        "graph_a": neighborhood(protein_a),
        "graph_b": neighborhood(protein_b),
    }


def compare_proteins(
    proteins: dict[str, list[str]],
    edges_or_protein_a,
    protein_a_or_b: str,
    protein_b: str | None = None,
) -> dict:
    """Compatibilidad entre la comparación UFDS nueva y la comparación MST existente."""
    if protein_b is None:
        return compare_proteins_mst(proteins, edges_or_protein_a, protein_a_or_b)
    return compare_proteins_ufds(proteins, edges_or_protein_a, protein_a_or_b, protein_b)


@app.post("/api/datasets/compare-mst")
def compare_dataset_proteins_mst(
    file: UploadFile | None = None,
    has_header: Annotated[bool | None, Form()] = None,
    protein_a: Annotated[str, Form()] = "",
    protein_b: Annotated[str, Form()] = "",
    dataset_id: Annotated[str | None, Form()] = None,
):
    _, dataset = resolve_dataset(file, has_header, dataset_id)
    proteins, edges = dataset.proteins, dataset.edges
    result = compare_proteins_mst(proteins, protein_a, protein_b)
    for side in ("a", "b"):
        graph = result[f"graph_{side}"]
        center = result[f"protein_{side}"]["id"]
        colors = {node: COMPARISON_COLORS["shared"] for node in result["shared_neighbors"]}
        colors[center] = COMPARISON_COLORS[f"protein_{side}"]
        graph_details = comparison_node_details(proteins, edges, set(graph["nodes"]))
        html = render_subgraph_html(
            graph["nodes"], graph["edges"], center,
            details=graph_details,
            highlights=colors, default_color=COMPARISON_COLORS["exclusive"],
            edge_color=COMPARISON_COLORS["mst_edge"],
        )
        graph["html"] = html.body.decode("utf-8")
    return result


@app.post("/api/datasets/shortest-path")
def generate_shortest_path(
    file: UploadFile | None = None,
    has_header: Annotated[bool | None, Form()] = None,
    origin: Annotated[str, Form()] = "",
    destination: Annotated[str, Form()] = "",
    node_limit: Annotated[int, Form(ge=1)] = 1,
    interactive: Annotated[bool, Form()] = True,
    selection_seed: Annotated[int | None, Form()] = None,
    global_scope: Annotated[bool, Form()] = False,
    visible_graph: Annotated[str | None, Form()] = None,
    dataset_id: Annotated[str | None, Form()] = None,
):
    _, dataset = resolve_dataset(file, has_header, dataset_id)
    proteins, edges = dataset.proteins, dataset.edges
    origin, destination = origin.strip(), destination.strip()
    if not origin or not destination:
        raise HTTPException(status_code=422, detail="Ingresa las proteínas de origen y destino.")
    selected = set(proteins) if global_scope else set(select_graph_nodes(list(proteins) if selection_seed is not None else dataset_component(dataset), node_limit, selection_seed))
    traversal = proteins
    if not global_scope and visible_graph is not None:
        graph_nodes, _, traversal = parse_visible_graph(visible_graph, proteins, edges)
        selected = set(graph_nodes)
    for protein_id in (origin, destination):
        if protein_id not in proteins:
            raise HTTPException(status_code=404, detail=f"No se encontró la proteína {protein_id} en el dataset.")
        if protein_id not in selected:
            raise HTTPException(status_code=422, detail=f"La proteína {protein_id} no está entre los {node_limit} nodos del grafo generado. Aumenta el límite de nodos y vuelve a generarlo.")

    started = perf_counter()
    path = shortest_path(traversal, selected, origin, destination)
    elapsed_ms = (perf_counter() - started) * 1000
    result = {"path": path, "length": len(path) - 1 if path else None, "elapsed_ms": elapsed_ms}
    if not path:
        return result

    path_edges = list(zip(path, path[1:]))
    if interactive:
        result["html"] = render_subgraph_html(path, path_edges, origin, comparison_node_details(proteins, edges, set(path)), {origin: "#9857c8", destination: "#20a464"}).body.decode("utf-8")
    else:
        result["image_base64"] = b64encode(render_graph_image(path, path_edges).body).decode("ascii")
    return result


@app.post("/api/datasets/explore")
def explore_dataset(
    file: UploadFile | None = None,
    has_header: Annotated[bool | None, Form()] = None,
    protein_id: Annotated[str, Form()] = "",
    visible_nodes: Annotated[str, Form()] = "[]",
    count: Annotated[int, Form(ge=1, le=20)] = 10,
    visible_neighbors: Annotated[str, Form()] = "[]",
    include_html: Annotated[bool, Form()] = False,
    dataset_id: Annotated[str | None, Form()] = None,
):
    """Read neighbors from the full dataset, independently of any initial sample."""
    _, dataset = resolve_dataset(file, has_header, dataset_id)
    proteins, all_edges = dataset.proteins, dataset.edges
    root = protein_id.strip()
    if root not in proteins:
        raise HTTPException(status_code=404, detail=f"No se encontró la proteína {root} en el dataset.")
    try:
        visible = json.loads(visible_nodes)
        if not isinstance(visible, list) or not all(isinstance(node, str) for node in visible):
            raise ValueError()
    except (ValueError, TypeError):
        raise HTTPException(status_code=422, detail="La lista de proteínas visibles no es válida.")
    try:
        connected = json.loads(visible_neighbors)
        if not isinstance(connected, list) or not all(isinstance(node, str) for node in connected):
            raise ValueError()
    except (ValueError, TypeError):
        raise HTTPException(status_code=422, detail="La lista de conexiones visibles no es válida.")
    visible = set(visible)
    connected = set(connected)
    if not connected <= visible:
        raise HTTPException(status_code=422, detail="Las conexiones visibles deben pertenecer a la red actual.")
    if visible - proteins.keys():
        raise HTTPException(status_code=422, detail="Hay proteínas visibles que no pertenecen al dataset.")
    neighbors = list(dict.fromkeys(proteins[root]))
    targets = set([node for node in neighbors if node not in connected][:count])
    added = ([root] if root not in visible else []) + [node for node in neighbors if node in targets and node not in visible and node != root]
    selected = visible | set(added)
    added_set = set(added)
    patch_edges = [(a, b) for a, b in all_edges if a in selected and b in selected and (
        (a == root and b in targets) or (b == root and a in targets)
        or (a != root and b != root and (a in added_set or b in added_set))
    )]
    details = comparison_node_details(proteins, all_edges, set(added) | {root})
    result = {
        "root": root,
        "details": details[root],
        "nodes": [{"id": node, "label": node, "title": node, "color": "#ff8539",
                   "shape": "dot", "size": 22, "protein_details": details[node]} for node in added],
        "edges": [{"id": "explore:" + json.dumps(sorted((a, b))), "from": a, "to": b}
                  for a, b in patch_edges],
    }
    if include_html:
        if visible:
            raise HTTPException(status_code=422, detail="Inicia un visor nuevo sin nodos previos.")
        result["html"] = render_subgraph_html(added, patch_edges, root, details).body.decode("utf-8")
    return result


WEB_DIST = Path(__file__).resolve().parent.parent / "dist"


@app.get("/{requested_path:path}", include_in_schema=False)
def serve_frontend(requested_path: str = ""):
    if requested_path == "api" or requested_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="No se encontró el endpoint.")

    index_file = WEB_DIST / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=503, detail="La interfaz web todavía no está compilada.")

    requested_file = (WEB_DIST / requested_path).resolve()
    if requested_file.is_relative_to(WEB_DIST) and requested_file.is_file():
        return FileResponse(requested_file)
    return FileResponse(index_file)
