import Foundation
import Metal

enum RunnerError: Error {
    case failure(String)
}

func fail(_ message: String) throws -> Never {
    throw RunnerError.failure(message)
}

func readExactly(_ count: Int) throws -> Data {
    var data = Data()
    while data.count < count {
        guard let part = try FileHandle.standardInput.read(upToCount: count - data.count), !part.isEmpty else {
            if data.isEmpty {
                return data
            }
            try fail("Truncated input")
        }
        data.append(part)
    }
    return data
}

func validateProblem(_ p: [UInt32]) throws {
    guard p.count >= 9, p[0] == 0x47534348, p[1] == 2, p[2] <= 2048, p[3] <= 256 else {
        try fail("Invalid or unsupported problem binary")
    }
    let n = Int(p[2]), m = Int(p[3]), edges = Int(p[4]), alternatives = Int(p[5])
    guard p.count == 9 + n * 6 + edges * 2 + alternatives * 2 else {
        try fail("Invalid problem binary length")
    }
    let release = 6, weight = release + n * 2, predOffsets = weight + n
    let predIndices = predOffsets + n + 1, altOffsets = predIndices + edges
    let altMachines = altOffsets + n + 1, altDurations = altMachines + alternatives
    let succOffsets = altDurations + alternatives, succIndices = succOffsets + n + 1
    guard p[predOffsets] == 0, Int(p[predOffsets + n]) == edges,
          p[altOffsets] == 0, Int(p[altOffsets + n]) == alternatives,
          p[succOffsets] == 0, Int(p[succOffsets + n]) == edges else {
        try fail("Invalid problem offsets")
    }
    var maxRelease: UInt64 = 0, totalDuration: UInt64 = 0, totalWeight: UInt64 = 0
    var successors = Array(repeating: [Int](), count: n)
    var indegrees = Array(repeating: 0, count: n)
    for op in 0..<n {
        guard p[predOffsets + op] <= p[predOffsets + op + 1], Int(p[predOffsets + op + 1]) <= edges,
              p[altOffsets + op] < p[altOffsets + op + 1], Int(p[altOffsets + op + 1]) <= alternatives else {
            try fail("Invalid operation offsets")
        }
        var seen = Set<Int>()
        for k in Int(p[predOffsets + op])..<Int(p[predOffsets + op + 1]) {
            let pred = Int(p[predIndices + k])
            guard pred < n, seen.insert(pred).inserted else {
                try fail("Invalid or duplicate predecessor")
            }
            successors[pred].append(op)
            indegrees[op] += 1
        }
        var maximum: UInt64 = 0
        for k in Int(p[altOffsets + op])..<Int(p[altOffsets + op + 1]) {
            guard Int(p[altMachines + k]) < m, p[altDurations + k] > 0 else {
                try fail("Invalid machine alternative")
            }
            maximum = max(maximum, UInt64(p[altDurations + k]))
        }
        totalDuration += maximum
        totalWeight += UInt64(p[weight + op])
        maxRelease = max(maxRelease, UInt64(p[release + op]))
    }
    for op in 0..<n {
        guard p[succOffsets + op] <= p[succOffsets + op + 1], Int(p[succOffsets + op + 1]) <= edges else {
            try fail("Invalid successor offsets")
        }
        let actual = (Int(p[succOffsets + op])..<Int(p[succOffsets + op + 1])).map { Int(p[succIndices + $0]) }
        guard actual == successors[op] else {
            try fail("Successor edges differ from predecessor edges")
        }
    }
    var ready = (0..<n).filter { indegrees[$0] == 0 }
    var visited = 0
    while let op = ready.popLast() {
        visited += 1
        for successor in successors[op] {
            indegrees[successor] -= 1
            if indegrees[successor] == 0 {
                ready.append(successor)
            }
        }
    }
    let horizon = totalDuration + maxRelease
    guard visited == n, horizon <= UInt32.max, !horizon.multipliedReportingOverflow(by: totalWeight).overflow else {
        try fail("Cyclic problem or arithmetic overflow")
    }
}

func run() throws {
    guard CommandLine.arguments.count == 3 else {
        try fail("Usage: metal-runner PROBLEM.bin EVALUATE.h")
    }
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        try fail("No Metal compute device")
    }
    let problem = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
    guard problem.count >= 24, problem.count % 4 == 0 else {
        try fail("Invalid problem header")
    }
    let words = problem.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
    let n = Int(words[2])
    try validateProblem(words)
    let source = """
    #include <metal_stdlib>
    using namespace metal;
    #define GPU_FN inline
    #define GPU_IN device const
    #define GPU_OUT device
    #define GPU_LOCAL thread
    #define GPU_U64 ulong
    """ + "\n" + (try String(contentsOfFile: CommandLine.arguments[2], encoding: .utf8)) + """

    kernel void evaluate(device const uint* p [[buffer(0)]],
                         device const uint* genes [[buffer(1)]],
                         device ulong* scores [[buffer(2)]],
                         uint candidate [[thread_position_in_grid]]) {
        evaluate_candidate(p, genes, scores, candidate);
    }
    """
    let library = try device.makeLibrary(source: source, options: nil)
    guard let function = library.makeFunction(name: "evaluate") else {
        try fail("Missing evaluate function")
    }
    let pipeline = try device.makeComputePipelineState(function: function)
    guard let problemBuffer = device.makeBuffer(bytes: words, length: problem.count, options: .storageModeShared) else {
        try fail("Cannot allocate problem buffer")
    }
    fputs("Metal device: \(device.name)\n", stderr)
    while true {
        let header = try readExactly(4)
        if header.isEmpty {
            break
        }
        let count = Int(header.withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) })
        if count == 0 {
            break
        }
        guard count <= 1_000_000 else {
            try fail("Batch exceeds 1000000 candidates")
        }
        let input = try readExactly(count * n * 8)
        guard input.count == count * n * 8 else {
            try fail("Missing genome payload")
        }
        let wallStart = DispatchTime.now().uptimeNanoseconds
        guard let geneBuffer = device.makeBuffer(length: max(4, input.count), options: .storageModeShared),
              let outputBuffer = device.makeBuffer(length: count * 16, options: .storageModeShared) else {
            try fail("Cannot allocate batch buffers")
        }
        input.withUnsafeBytes { bytes in
            if let base = bytes.baseAddress, !input.isEmpty {
                geneBuffer.contents().copyMemory(from: base, byteCount: input.count)
            }
        }
        let transferEnd = DispatchTime.now().uptimeNanoseconds
        guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
            try fail("Cannot encode command")
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(problemBuffer, offset: 0, index: 0)
        encoder.setBuffer(geneBuffer, offset: 0, index: 1)
        encoder.setBuffer(outputBuffer, offset: 0, index: 2)
        let width = min(pipeline.threadExecutionWidth, pipeline.maxTotalThreadsPerThreadgroup)
        encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error {
            throw error
        }
        let copyStart = DispatchTime.now().uptimeNanoseconds
        let result = Data(bytes: outputBuffer.contents(), count: count * 16)
        let wallEnd = DispatchTime.now().uptimeNanoseconds
        var response: [UInt64] = [wallEnd - wallStart,
                                  UInt64(max(0, command.gpuEndTime - command.gpuStartTime) * 1_000_000_000),
                                  transferEnd - wallStart + wallEnd - copyStart,
                                  UInt64(count)]
        let responseData = response.withUnsafeMutableBytes { Data($0) }
        try FileHandle.standardOutput.write(contentsOf: responseData)
        try FileHandle.standardOutput.write(contentsOf: result)
    }
}

do {
    try run()
} catch {
    fputs("\(error)\n", stderr)
    exit(1)
}
