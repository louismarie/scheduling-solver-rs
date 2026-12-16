// Each lane owns one candidate. A ready heap preserves priority/index ordering.
// GPU_* macros adapt this implementation to Metal, CUDA and native CPU builds.
GPU_FN bool candidate_less(GPU_IN unsigned int* genes, unsigned int base,
                           unsigned int left, unsigned int right) {
    return genes[base + left] < genes[base + right] ||
           (genes[base + left] == genes[base + right] && left < right);
}

GPU_FN void heap_push(GPU_LOCAL unsigned int* heap, GPU_LOCAL unsigned int& count,
                      GPU_IN unsigned int* genes, unsigned int base, unsigned int op) {
    unsigned int at = count++;
    while (at > 0) {
        unsigned int parent = (at - 1) / 2;
        if (!candidate_less(genes, base, op, heap[parent])) {
            break;
        }
        heap[at] = heap[parent];
        at = parent;
    }
    heap[at] = op;
}

GPU_FN unsigned int heap_pop(GPU_LOCAL unsigned int* heap, GPU_LOCAL unsigned int& count,
                             GPU_IN unsigned int* genes, unsigned int base) {
    unsigned int result = heap[0];
    unsigned int last = heap[--count];
    if (count > 0) {
        unsigned int at = 0;
        while (at * 2 + 1 < count) {
            unsigned int child = at * 2 + 1;
            if (child + 1 < count && candidate_less(genes, base, heap[child + 1], heap[child])) {
                ++child;
            }
            if (!candidate_less(genes, base, heap[child], last)) {
                break;
            }
            heap[at] = heap[child];
            at = child;
        }
        heap[at] = last;
    }
    return result;
}

GPU_FN void evaluate_candidate(GPU_IN unsigned int* p, GPU_IN unsigned int* genes,
                              GPU_OUT GPU_U64* scores, unsigned int candidate) {
    const unsigned int n = p[2];
    const unsigned int m = p[3];
    const unsigned int edges = p[4];
    const unsigned int release_offset = 6;
    const unsigned int due_offset = release_offset + n;
    const unsigned int weight_offset = due_offset + n;
    const unsigned int pred_offsets = weight_offset + n;
    const unsigned int pred_indices = pred_offsets + n + 1;
    const unsigned int alt_offsets = pred_indices + edges;
    const unsigned int alt_machines = alt_offsets + n + 1;
    const unsigned int alt_durations = alt_machines + p[5];
    const unsigned int succ_offsets = alt_durations + p[5];
    const unsigned int succ_indices = succ_offsets + n + 1;
    const unsigned int base = candidate * n * 2;
    unsigned int earliest[2048];
    unsigned int remaining[2048];
    unsigned int heap[2048];
    unsigned int machine_ends[256];
    unsigned int ready_count = 0;
    for (unsigned int i = 0; i < n; ++i) {
        earliest[i] = p[release_offset + i];
        remaining[i] = p[pred_offsets + i + 1] - p[pred_offsets + i];
        if (remaining[i] == 0) {
            heap_push(heap, ready_count, genes, base, i);
        }
    }
    for (unsigned int i = 0; i < m; ++i) {
        machine_ends[i] = 0;
    }
    unsigned int makespan = 0;
    GPU_U64 tardiness = 0;
    for (unsigned int step = 0; step < n; ++step) {
        if (ready_count == 0) {
            scores[candidate * 2] = 0xffffffffffffffffull;
            scores[candidate * 2 + 1] = 0xffffffffffffffffull;
            return;
        }
        unsigned int selected = heap_pop(heap, ready_count, genes, base);
        unsigned int first = p[alt_offsets + selected];
        unsigned int count = p[alt_offsets + selected + 1] - first;
        unsigned int alt = first + genes[base + n + selected] % count;
        unsigned int machine = p[alt_machines + alt];
        unsigned int start = earliest[selected] > machine_ends[machine] ? earliest[selected] : machine_ends[machine];
        unsigned int end = start + p[alt_durations + alt];
        machine_ends[machine] = end;
        makespan = makespan > end ? makespan : end;
        unsigned int due = p[due_offset + selected];
        if (end > due) {
            tardiness += (GPU_U64)(end - due) * (GPU_U64)p[weight_offset + selected];
        }
        for (unsigned int k = p[succ_offsets + selected]; k < p[succ_offsets + selected + 1]; ++k) {
            unsigned int successor = p[succ_indices + k];
            earliest[successor] = earliest[successor] > end ? earliest[successor] : end;
            if (--remaining[successor] == 0) {
                heap_push(heap, ready_count, genes, base, successor);
            }
        }
    }
    scores[candidate * 2] = makespan;
    scores[candidate * 2 + 1] = tardiness;
}
