#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "protocol.h"

#define GPU_FN __device__
#define GPU_IN const
#define GPU_OUT
#define GPU_LOCAL
#define GPU_U64 unsigned long long
#include "evaluate.h"

__global__ void evaluate(const unsigned int* problem, const unsigned int* genes,
                         unsigned long long* scores, unsigned int count) {
    unsigned int candidate = blockIdx.x * blockDim.x + threadIdx.x;
    if (candidate < count) {
        evaluate_candidate(problem, genes, scores, candidate);
    }
}

void checked(cudaError_t code) {
    if (code != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(code));
    }
}

using Clock = std::chrono::steady_clock;
uint64_t elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            throw std::runtime_error("Usage: cuda-runner PROBLEM.bin");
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
        cudaDeviceProp properties;
        checked(cudaGetDeviceProperties(&properties, 0));
        std::cerr << "CUDA device: " << properties.name << std::endl;
        unsigned int* device_problem = nullptr;
        checked(cudaMalloc(&device_problem, bytes));
        checked(cudaMemcpy(device_problem, problem.data(), bytes, cudaMemcpyHostToDevice));
        cudaEvent_t start, stop;
        checked(cudaEventCreate(&start));
        checked(cudaEventCreate(&stop));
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
            size_t input_bytes = genes.size() * sizeof(unsigned int);
            if (std::fread(genes.data(), 1, input_bytes, stdin) != input_bytes) {
                throw std::runtime_error("Truncated genome payload");
            }
            auto wall_start = Clock::now();
            unsigned int* device_genes = nullptr;
            unsigned long long* device_scores = nullptr;
            size_t gene_bytes = genes.size() * sizeof(unsigned int);
            size_t score_bytes = static_cast<size_t>(count) * 2 * sizeof(unsigned long long);
            checked(cudaMalloc(&device_genes, std::max<size_t>(4, gene_bytes)));
            checked(cudaMalloc(&device_scores, score_bytes));
            auto transfer_start = Clock::now();
            if (gene_bytes > 0) {
                checked(cudaMemcpy(device_genes, genes.data(), gene_bytes, cudaMemcpyHostToDevice));
            }
            auto transfer_end = Clock::now();
            checked(cudaEventRecord(start));
            evaluate<<<(count + 127) / 128, 128>>>(device_problem, device_genes, device_scores, count);
            checked(cudaGetLastError());
            checked(cudaEventRecord(stop));
            checked(cudaEventSynchronize(stop));
            float kernel_ms = 0;
            checked(cudaEventElapsedTime(&kernel_ms, start, stop));
            auto return_start = Clock::now();
            std::vector<unsigned long long> scores(static_cast<size_t>(count) * 2);
            checked(cudaMemcpy(scores.data(), device_scores, score_bytes, cudaMemcpyDeviceToHost));
            auto return_end = Clock::now();
            checked(cudaFree(device_genes));
            checked(cudaFree(device_scores));
            uint64_t header[] = {elapsed(wall_start, Clock::now()),
                                 static_cast<uint64_t>(kernel_ms * 1000000.0),
                                 elapsed(transfer_start, transfer_end) + elapsed(return_start, return_end), count};
            if (std::fwrite(header, 1, sizeof(header), stdout) != sizeof(header) ||
                std::fwrite(scores.data(), 1, score_bytes, stdout) != score_bytes || std::fflush(stdout) != 0) {
                throw std::runtime_error("Cannot write batch result");
            }
        }
        checked(cudaEventDestroy(start));
        checked(cudaEventDestroy(stop));
        checked(cudaFree(device_problem));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
