#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

// Native entry points validate the internal wire format independently of Python.
inline void validate_problem_words(const std::vector<unsigned int>& p) {
    auto reject = []() { throw std::runtime_error("Invalid or unsupported problem binary"); };
    if (p.size() < 9 || p[0] != 0x47534348 || p[1] != 2 || p[2] > 2048 || p[3] > 256) {
        reject();
    }
    const size_t n = p[2], m = p[3], edges = p[4], alternatives = p[5];
    if (p.size() != 9 + n * 6 + edges * 2 + alternatives * 2) {
        reject();
    }
    const size_t release = 6, weight = release + n * 2, pred_offsets = weight + n;
    const size_t pred_indices = pred_offsets + n + 1, alt_offsets = pred_indices + edges;
    const size_t alt_machines = alt_offsets + n + 1, alt_durations = alt_machines + alternatives;
    const size_t succ_offsets = alt_durations + alternatives, succ_indices = succ_offsets + n + 1;
    if (p[pred_offsets] != 0 || p[pred_offsets + n] != edges ||
        p[alt_offsets] != 0 || p[alt_offsets + n] != alternatives ||
        p[succ_offsets] != 0 || p[succ_offsets + n] != edges) {
        reject();
    }
    uint64_t max_release = 0, total_duration = 0, total_weight = 0;
    std::vector<std::vector<size_t>> successors(n);
    std::vector<size_t> indegree(n, 0);
    for (size_t op = 0; op < n; ++op) {
        if (p[pred_offsets + op] > p[pred_offsets + op + 1] || p[pred_offsets + op + 1] > edges ||
            p[alt_offsets + op] >= p[alt_offsets + op + 1] || p[alt_offsets + op + 1] > alternatives) {
            reject();
        }
        std::vector<bool> seen(n, false);
        for (size_t k = p[pred_offsets + op]; k < p[pred_offsets + op + 1]; ++k) {
            size_t pred = p[pred_indices + k];
            if (pred >= n || seen[pred]) {
                reject();
            }
            seen[pred] = true;
            successors[pred].push_back(op);
            ++indegree[op];
        }
        uint64_t maximum = 0;
        for (size_t k = p[alt_offsets + op]; k < p[alt_offsets + op + 1]; ++k) {
            if (p[alt_machines + k] >= m || p[alt_durations + k] == 0) {
                reject();
            }
            maximum = std::max<uint64_t>(maximum, p[alt_durations + k]);
        }
        total_duration += maximum;
        total_weight += p[weight + op];
        max_release = std::max<uint64_t>(max_release, p[release + op]);
    }
    for (size_t op = 0; op < n; ++op) {
        if (p[succ_offsets + op] > p[succ_offsets + op + 1] || p[succ_offsets + op + 1] > edges ||
            p[succ_offsets + op + 1] - p[succ_offsets + op] != successors[op].size()) {
            reject();
        }
        for (size_t k = 0; k < successors[op].size(); ++k) {
            if (p[succ_indices + p[succ_offsets + op] + k] != successors[op][k]) {
                reject();
            }
        }
    }
    std::vector<size_t> ready;
    for (size_t op = 0; op < n; ++op) {
        if (indegree[op] == 0) {
            ready.push_back(op);
        }
    }
    size_t visited = 0;
    while (!ready.empty()) {
        size_t op = ready.back();
        ready.pop_back();
        ++visited;
        for (size_t successor : successors[op]) {
            if (--indegree[successor] == 0) {
                ready.push_back(successor);
            }
        }
    }
    uint64_t horizon = total_duration + max_release;
    if (visited != n || horizon > std::numeric_limits<unsigned int>::max() ||
        (total_weight && horizon > std::numeric_limits<uint64_t>::max() / total_weight)) {
        reject();
    }
}
