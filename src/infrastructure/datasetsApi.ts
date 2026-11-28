import { getStoredDataset, saveServerDatasetId } from './datasetsStorage'

interface UploadResult {
    dataset_id: string
    filename: string
    size_bytes: number | null
    rows: number
    nodes: number
    edges: number
}

const datasetIds = new Map<string, string>()
const pendingRegistrations = new Map<string, Promise<string>>()

function datasetKey(file: File, hasHeader: boolean) {
    return `${file.name}\u0000${file.size}\u0000${file.lastModified}\u0000${hasHeader}`
}

export interface ProteinDetails {
    id: string
    degree: number
    neighbors: string[]
    component: string
    component_size: number
}

export interface ComparedProteinMst {
    id: string
    degree: number
    neighbor_count: number
    component: number
    component_size: number
}

export interface ComparisonGraph {
    nodes: string[]
    edges: [string, string][]
    html: string
    original_edge_count: number
    mst_weight: number
    edge_weight: number
}

export interface ProteinComparisonMst {
    protein_a: ComparedProteinMst
    protein_b: ComparedProteinMst
    shared_neighbors: string[]
    degree_difference: number
    same_component: boolean
    directly_connected: boolean
    graph_a: ComparisonGraph
    graph_b: ComparisonGraph
}

async function requestProteinAnalysis<T>(endpoint: string, file: File, hasHeader: boolean, signal: AbortSignal, fields: Record<string, string> = {}): Promise<T> {
    const response = await postDatasetRequest(endpoint, file, hasHeader, fields, signal)
    if (!response.ok) {
        let message = `No se pudo consultar el dataset (HTTP ${response.status}).`
        try {
            const result = await response.json() as { detail?: unknown }
            if (typeof result.detail === 'string') message = result.detail
        } catch { /* Conserva el mensaje HTTP. */ }
        throw new Error(message)
    }
    return response.json()
}

async function ensureDatasetId(file: File, hasHeader: boolean): Promise<string> {
    const key = datasetKey(file, hasHeader)
    const existing = datasetIds.get(key)
    if (existing) return existing
    const pending = pendingRegistrations.get(key)
    if (pending) return pending
    try {
        const stored = await getStoredDataset(file.name)
        if (stored?.file.size === file.size && stored.file.lastModified === file.lastModified && stored.hasHeader === hasHeader && stored.serverDatasetId) {
            datasetIds.set(key, stored.serverDatasetId)
            return stored.serverDatasetId
        }
    } catch { /* Si el almacenamiento local falla, registra el archivo de nuevo. */ }
    return registerDataset(file, hasHeader)
}

function registerDataset(file: File, hasHeader: boolean): Promise<string> {
    const key = datasetKey(file, hasHeader)
    const pending = pendingRegistrations.get(key)
    if (pending) return pending
    const registration = uploadDataset(file, hasHeader)
        .then(result => result.dataset_id)
        .finally(() => pendingRegistrations.delete(key))
    pendingRegistrations.set(key, registration)
    return registration
}

async function postDatasetRequest(endpoint: string, file: File, hasHeader: boolean, fields: Record<string, string>, signal?: AbortSignal): Promise<Response> {
    const key = datasetKey(file, hasHeader)
    let datasetId = await ensureDatasetId(file, hasHeader)
    const send = (id: string) => {
        const body = new FormData()
        body.append('dataset_id', id)
        for (const [field, value] of Object.entries(fields)) body.append(field, value)
        return fetch(`/api/datasets/${endpoint}`, { method: 'POST', body, signal })
    }
    let response = await send(datasetId)
    // Azure may recycle the worker or evict the bounded cache. Re-register once and retry.
    if (response.status === 410 && !signal?.aborted) {
        const refreshedId = datasetIds.get(key)
        if (refreshedId && refreshedId !== datasetId) datasetId = refreshedId
        else {
            datasetIds.delete(key)
            datasetId = await registerDataset(file, hasHeader)
        }
        response = await send(datasetId)
    }
    return response
}

export function requestDatasetProteins(file: File, hasHeader: boolean, signal: AbortSignal) {
    return requestProteinAnalysis<{ proteins: string[] }>('proteins', file, hasHeader, signal)
}

export function requestProteinMstComparison(file: File, hasHeader: boolean, proteinA: string, proteinB: string, signal: AbortSignal) {
    return requestProteinAnalysis<ProteinComparisonMst>('compare-mst', file, hasHeader, signal, { protein_a: proteinA, protein_b: proteinB })
}

export interface NeighborhoodInfo {
    node_limit: number | null
    node_count: number
    total_node_count: number
    partial: boolean
    extra_edges: [string, string][]
    requested_distance: number
    reached_distance: number
}

type GraphResponse = ({ html: string } | { image: Blob }) & { details?: ProteinDetails, nodeCount?: number, neighborhood?: NeighborhoodInfo }

export interface ShortestPathResult {
    path: string[]
    length: number | null
    elapsed_ms: number
    html?: string
    image_base64?: string
}

export interface ComparedProtein {
    id: string
    degree: number
    neighbors: string[]
    component_id: string
    component_size: number
}

export interface ProteinComparisonResult {
    protein_a: ComparedProtein
    protein_b: ComparedProtein
    shared_neighbors: string[]
    shared_neighbors_count: number
    degree_difference: number
    directly_connected: boolean
    same_component: boolean
    elapsed_ms: number
}

export interface ComparisonSubgraphResult {
    node_count: number
    edge_count: number
    html?: string
    image_base64?: string
}

export async function requestComparisonSubgraph(
    file: File,
    hasHeader: boolean,
    proteinA: string,
    proteinB: string,
    distance: number,
    nodeLimit: number,
    interactive: boolean,
    viewMode: 'comparison' | 'expanded' | 'mst',
    signal: AbortSignal,
): Promise<ComparisonSubgraphResult> {
    const response = await postDatasetRequest('compare-subgraph', file, hasHeader, {
        protein_a: proteinA, protein_b: proteinB, distance: String(distance),
        node_limit: String(nodeLimit), interactive: String(interactive), view_mode: viewMode,
    }, signal)
    if (!response.ok) {
        let message = `No se pudo generar el subgrafo conjunto (HTTP ${response.status}).`
        try {
            const result = await response.json() as { detail?: string }
            if (typeof result.detail === 'string') message = result.detail
        } catch { /* Conserva el mensaje HTTP si la respuesta no es JSON. */ }
        throw new Error(message)
    }
    return response.json()
}

export async function requestProteinComparison(
    file: File,
    hasHeader: boolean,
    proteinA: string,
    proteinB: string,
    signal: AbortSignal,
): Promise<ProteinComparisonResult> {
    const response = await postDatasetRequest('compare', file, hasHeader, { protein_a: proteinA, protein_b: proteinB }, signal)
    if (!response.ok) {
        let message = `No se pudieron comparar las proteínas (HTTP ${response.status}).`
        try {
            const result = await response.json() as { detail?: string }
            if (typeof result.detail === 'string') message = result.detail
        } catch { /* Conserva el mensaje HTTP si la respuesta no es JSON. */ }
        throw new Error(message)
    }
    return response.json()
}

export async function requestDatasetShortestPath(
    file: File,
    hasHeader: boolean,
    origin: string,
    destination: string,
    nodeLimit: number,
    interactive: boolean,
    signal: AbortSignal,
    selectionSeed?: number,
    globalScope = false,
    visibleGraph?: GraphSnapshot,
): Promise<ShortestPathResult> {
    const fields: Record<string, string> = {
        global_scope: String(globalScope), origin, destination,
        node_limit: String(nodeLimit), interactive: String(interactive),
    }
    if (!globalScope && visibleGraph) fields.visible_graph = JSON.stringify(visibleGraph)
    if (selectionSeed !== undefined) fields.selection_seed = String(selectionSeed)
    const response = await postDatasetRequest('shortest-path', file, hasHeader, fields, signal)
    if (!response.ok) {
        let message = `No se pudo encontrar el camino (HTTP ${response.status}).`
        try {
            const result = await response.json() as { detail?: string }
            if (typeof result.detail === 'string') message = result.detail
        } catch { /* Conserva el mensaje HTTP si la respuesta no es JSON. */ }
        throw new Error(message)
    }
    return response.json()
}

export async function requestDatasetGraph(
    file: File,
    hasHeader: boolean,
    nodeLimit: number,
    interactive: boolean,
    signal: AbortSignal,
    selectionSeed?: number,
): Promise<GraphResponse> {
    const fields: Record<string, string> = { node_limit: String(nodeLimit), interactive: String(interactive) }
    if (selectionSeed !== undefined) fields.selection_seed = String(selectionSeed)
    const response = await postDatasetRequest('graph', file, hasHeader, fields, signal)
    if (!response.ok) {
        throw new Error(`No se pudo generar el grafo (HTTP ${response.status}).`)
    }
    const countHeader = response.headers.get('X-Graph-Node-Count')
    const count = countHeader === null ? NaN : Number(countHeader)
    const nodeCount = Number.isSafeInteger(count) && count >= 0 ? count : undefined
    return interactive ? { html: await response.text(), nodeCount } : { image: await response.blob(), nodeCount }
}

export async function requestDatasetSubgraph(
    file: File,
    hasHeader: boolean,
    proteinId: string,
    distance: number,
    nodeLimit: number,
    interactive: boolean,
    signal: AbortSignal,
    selectionSeed?: number,
    visibleGraph?: GraphSnapshot,
    globalScope = false,
): Promise<GraphResponse> {
    const fields: Record<string, string> = {
        global_scope: String(globalScope), protein_id: proteinId,
        distance: String(distance), include_details: 'true',
        node_limit: String(nodeLimit), interactive: String(interactive),
    }
    if (!globalScope && visibleGraph) fields.visible_graph = JSON.stringify(visibleGraph)
    if (selectionSeed !== undefined) fields.selection_seed = String(selectionSeed)

    const requestController = new AbortController()
    let timedOut = false
    const timeout = window.setTimeout(() => {
        timedOut = true
        requestController.abort()
    }, 60_000)
    const abortRequest = () => requestController.abort()
    signal.addEventListener('abort', abortRequest, { once: true })

    try {
        const response = await postDatasetRequest('subgraph', file, hasHeader, fields, requestController.signal)
        if (!response.ok) {
            let message = `No se pudo generar el subgrafo (HTTP ${response.status}).`
            try {
                const body = await response.json() as { detail?: string }
                if (body.detail) message = body.detail
            } catch {
                message = `No se pudo generar el subgrafo (HTTP ${response.status}).`
            }
            throw new Error(message)
        }
        const result = await response.json() as { details: ProteinDetails, html: string, image_base64: string, neighborhood?: NeighborhoodInfo }
        if (interactive) return { html: result.html, details: result.details, neighborhood: result.neighborhood }
        const bytes = Uint8Array.from(atob(result.image_base64), character => character.charCodeAt(0))
        return { image: new Blob([bytes], { type: 'image/png' }), details: result.details, neighborhood: result.neighborhood }
    } catch (error) {
        if (timedOut && !signal.aborted) {
            throw new Error('La generación del subgrafo tardó más de 60 segundos. Prueba con una distancia menor o desactiva el modo interactivo.')
        }
        throw error
    } finally {
        window.clearTimeout(timeout)
        signal.removeEventListener('abort', abortRequest)
    }
}

export async function uploadDataset(file: File, hasHeader: boolean): Promise<UploadResult> {
    const body = new FormData()
    body.append('file', file)
    body.append('has_header', String(hasHeader))

    const response = await fetch('/api/datasets', {
        method: 'POST',
        body,
    })

    if (!response.ok) {
        throw new Error(`La carga falló (HTTP ${response.status}).`)
    }

    const result = await response.json() as UploadResult
    datasetIds.set(datasetKey(file, hasHeader), result.dataset_id)
    try {
        await saveServerDatasetId(file.name, file.size, file.lastModified, hasHeader, result.dataset_id)
    } catch { /* La caché de IndexedDB es opcional; el dataset sigue disponible en esta sesión. */ }
    return result
}


export interface GeneAnnotation {
    id: string
    symbol: string | null
    name: string | null
    summary: string | null
}

export async function requestGeneAnnotation(id: string, signal: AbortSignal): Promise<GeneAnnotation | null> {
    // Exact gene IDs only: arbitrary graph labels must not become fuzzy biological matches.
    if (!/^(?:[0-9]+|ENS[A-Z]*G[0-9]+)$/.test(id)) return null
    const response = await fetch(`https://mygene.info/v3/gene/${encodeURIComponent(id)}?fields=symbol,name,summary`, { signal })
    if (response.status === 404) return null
    if (!response.ok) throw new Error('MyGene.info no está disponible en este momento.')
    const data = await response.json() as Record<string, unknown>
    const text = (value: unknown) => typeof value === 'string' && value.trim() ? value : null
    const annotation = { id: text(data._id) ?? id, symbol: text(data.symbol), name: text(data.name), summary: text(data.summary) }
    return annotation.symbol || annotation.name || annotation.summary ? annotation : null
}


export interface GraphExpansion {
    root: string
    details: ProteinDetails
    nodes: { id: string, label: string, title: string, color: string, protein_details: ProteinDetails }[]
    edges: { id: string, from: string, to: string }[]
    html?: string
}

export function requestGraphExpansion(file: File, hasHeader: boolean, proteinId: string, visibleNodes: string[], visibleNeighbors: string[], count: number, includeHtml: boolean, signal: AbortSignal) {
    return requestProteinAnalysis<GraphExpansion>('explore', file, hasHeader, signal, {
        protein_id: proteinId, visible_nodes: JSON.stringify(visibleNodes), visible_neighbors: JSON.stringify(visibleNeighbors), count: String(count), include_html: String(includeHtml),
    })
}


export interface GraphSnapshot {
    nodes: string[]
    edges: [string, string][]
}
