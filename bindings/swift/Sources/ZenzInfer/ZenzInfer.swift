import CZenzInfer

public enum ZenzError: Error, Equatable, CustomStringConvertible, Sendable {
    case engine(String)

    public var description: String {
        switch self {
        case .engine(let name): return name
        }
    }
}

@frozen
public struct ZenzScore: Equatable, Sendable {
    // Mirrors `zenz_score_t` layout directly for zero-copy scoring.
    public var logProbability: Float
    public var matchedTokens: Int32
    public var nextToken: Int32

    @inlinable
    public init(logProbability: Float = 0, matchedTokens: Int32 = 0, nextToken: Int32 = -1) {
        self.logProbability = logProbability
        self.matchedTokens = matchedTokens
        self.nextToken = nextToken
    }
}

public final class ZenzEngine {
    private var handle: OpaquePointer?

    public init(modelPath: String, threads: Int = 4, context: Int = 256) throws {
        var ptr: OpaquePointer?
        let err = modelPath.withCString { pathPtr in
            zenz_open(pathPtr, threads, context, &ptr)
        }
        if let err {
            throw ZenzError.engine(String(cString: err))
        }
        self.handle = ptr
    }

    deinit {
        if let handle {
            zenz_close(handle)
        }
    }

    public func reset() {
        zenz_reset(handle)
    }

    public func convert(reading: String, before: String? = nil, maxTokens: Int = 96) throws -> String {
        var out: UnsafePointer<CChar>?
        let err: UnsafePointer<CChar>? = reading.withCString { readingPtr in
            if let before {
                return before.withCString { beforePtr in
                    zenz_convert(handle, readingPtr, beforePtr, maxTokens, &out)
                }
            }
            return zenz_convert(handle, readingPtr, nil, maxTokens, &out)
        }
        if let err {
            throw ZenzError.engine(String(cString: err))
        }
        return String(cString: out!)
    }

    /// Scores candidates into a caller-provided buffer with stack-allocated UTF-8 staging.
    public func score(
        reading: String,
        candidates: [String],
        before: String? = nil,
        into outScores: UnsafeMutableBufferPointer<ZenzScore>
    ) throws {
        precondition(
            MemoryLayout<ZenzScore>.stride == MemoryLayout<zenz_score_t>.stride,
            "ZenzScore layout mismatch with zenz_score_t"
        )
        let count = candidates.count
        if count == 0 { return }
        if outScores.count < count {
            throw ZenzError.engine("InvalidOutputLength")
        }

        // Pack all NUL-terminated UTF-8 candidates into one contiguous temporary buffer.
        var totalBytes = 0
        for c in candidates {
            totalBytes += c.utf8.count + 1
        }

        try withUnsafeTemporaryAllocation(of: CChar.self, capacity: totalBytes) { bytesBuf in
            try withUnsafeTemporaryAllocation(of: UnsafePointer<CChar>?.self, capacity: count) { ptrsBuf in
                var offset = 0
                for (i, c) in candidates.enumerated() {
                    ptrsBuf[i] = UnsafePointer(bytesBuf.baseAddress!.advanced(by: offset))
                    for b in c.utf8 {
                        bytesBuf[offset] = CChar(bitPattern: b)
                        offset += 1
                    }
                    bytesBuf[offset] = 0
                    offset += 1
                }

                let rawOut = UnsafeMutableRawPointer(outScores.baseAddress!)
                    .assumingMemoryBound(to: zenz_score_t.self)

                let err: UnsafePointer<CChar>? = reading.withCString { readingPtr in
                    if let before {
                        return before.withCString { beforePtr in
                            zenz_score(handle, readingPtr, beforePtr, ptrsBuf.baseAddress, count, rawOut)
                        }
                    }
                    return zenz_score(handle, readingPtr, nil, ptrsBuf.baseAddress, count, rawOut)
                }
                if let err {
                    throw ZenzError.engine(String(cString: err))
                }
            }
        }
    }

    public func score(reading: String, candidates: [String], before: String? = nil) throws -> [ZenzScore] {
        if candidates.isEmpty { return [] }
        return try Array<ZenzScore>(unsafeUninitializedCapacity: candidates.count) { buffer, initializedCount in
            try self.score(reading: reading, candidates: candidates, before: before, into: buffer)
            initializedCount = candidates.count
        }
    }
}
