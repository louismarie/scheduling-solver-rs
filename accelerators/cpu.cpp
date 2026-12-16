#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>
#include "protocol.h"

#define GPU_FN
#define GPU_IN const
#define GPU_OUT
#define GPU_LOCAL
#define GPU_U64 unsigned long long
#include "evaluate.h"

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            throw std::runtime_error("Usage: cpu-native-runner PROBLEM.bin");
        }
        std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
        if (!file) {
            throw std::runtime_error("Cannot read problem");
        }
        auto bytes = static_cast<size_t>(file.tellg());
        if (bytes < 24 || bytes % 4 != 0) {
            throw std::runtime_error("Invalid problem header");
        }
        std::vector<unsigned int> problem(bytes / 4);
        file.seekg(0);
        file.read(reinterpret_cast<char*>(problem.data()), bytes);
        validate_problem_words(problem);
        unsigned int n = problem[2];
        unsigned int threads = std::max(1u, std::thread::hardware_concurrency());
        if (const char* setting = std::getenv("SCHEDULING_CPU_THREADS")) {
            int requested = std::stoi(setting);
            if (requested < 1 || requested > 1024) {
                throw std::runtime_error("SCHEDULING_CPU_THREADS must be in [1, 1024]");
            }
            threads = static_cast<unsigned int>(requested);
        }
        std::cerr << "Native CPU threads: " << threads << std::endl;
        unsigned int count;
        while (true) {
            size_t received = std::fread(&count, 1, sizeof(count), stdin);
            if (received == 0 && std::feof(stdin)) {
                break;
            }
            if (received != sizeof(count)) {
                throw std::runtime_error("Truncated batch header");
            }
            if (count == 0) {
                break;
            }
            if (count > 1000000) {
                throw std::runtime_error("Batch exceeds 1000000 candidates");
            }
            std::vector<unsigned int> genes(static_cast<size_t>(count) * n * 2);
            size_t gene_bytes = genes.size() * sizeof(unsigned int);
            if (std::fread(genes.data(), 1, gene_bytes, stdin) != gene_bytes) {
                throw std::runtime_error("Truncated genome payload");
            }
            auto start = std::chrono::steady_clock::now();
            std::vector<unsigned long long> scores(static_cast<size_t>(count) * 2);
            std::vector<std::thread> workers;
            unsigned int used_threads = std::min(threads, count);
            for (unsigned int worker = 0; worker < used_threads; ++worker) {
                workers.emplace_back([&, worker]() {
                    unsigned int begin = static_cast<uint64_t>(count) * worker / used_threads;
                    unsigned int end = static_cast<uint64_t>(count) * (worker + 1) / used_threads;
                    for (unsigned int candidate = begin; candidate < end; ++candidate) {
                        evaluate_candidate(problem.data(), genes.data(), scores.data(), candidate);
                    }
                });
            }
            for (auto& worker : workers) {
                worker.join();
            }
            uint64_t wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start).count();
            uint64_t header[] = {wall, 0, 0, count};
            size_t score_bytes = scores.size() * sizeof(unsigned long long);
            if (std::fwrite(header, 1, sizeof(header), stdout) != sizeof(header) ||
                std::fwrite(scores.data(), 1, score_bytes, stdout) != score_bytes || std::fflush(stdout) != 0) {
                throw std::runtime_error("Cannot write batch result");
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
