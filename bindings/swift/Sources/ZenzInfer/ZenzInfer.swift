import CZenzInfer

public enum ZenzError: Error, Equatable, CustomStringConvertible, Sendable {
    case engine(String)

    public var description: String {
        switch self {
        case .engine(let name): return name
        }
    }
}

public struct ZenzContext: Equatable, Sendable {
    public var before: String?
    public var after: String?
    public var profile: String?
    public var topic: String?
    public var style: String?
    public var preference: String?

    public init(
        before: String? = nil,
        after: String? = nil,
        profile: String? = nil,
        topic: String? = nil,
        style: String? = nil,
        preference: String? = nil
    ) {
        self.before = before
        self.after = after
        self.profile = profile
        self.topic = topic
        self.style = style
        self.preference = preference
    }
}

public struct ZenzConversionResult: Equatable, Sendable {
    public var text: String
    public var logProbability: Float

    public init(text: String, logProbability: Float) {
        self.text = text
        self.logProbability = logProbability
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

private func withOptionalCString<R>(_ value: String?, _ body: (UnsafePointer<CChar>?) throws -> R) rethrows -> R {
    if let value {
        return try value.withCString { try body($0) }
    }
    return try body(nil)
}

private func withCContext<R>(_ context: ZenzContext?, _ body: (UnsafePointer<zenz_context_t>?) throws -> R) rethrows -> R {
    guard let context else {
        return try body(nil)
    }
    return try withOptionalCString(context.before) { beforePtr in
        try withOptionalCString(context.after) { afterPtr in
            try withOptionalCString(context.profile) { profilePtr in
                try withOptionalCString(context.topic) { topicPtr in
                    try withOptionalCString(context.style) { stylePtr in
                        try withOptionalCString(context.preference) { prefPtr in
                            var cCtx = zenz_context_t(
                                before: beforePtr,
                                after: afterPtr,
                                profile: profilePtr,
                                topic: topicPtr,
                                style: stylePtr,
                                preference: prefPtr
                            )
                            return try withUnsafePointer(to: &cCtx) { try body($0) }
                        }
                    }
                }
            }
        }
    }
}

private final class AbortCallbackBox {
    let body: () -> Bool
    init(_ body: @escaping () -> Bool) {
        self.body = body
    }
}

private func swiftAbortTrampoline(_ userData: UnsafeMutableRawPointer?) -> Bool {
    guard let userData else { return false }
    let box = Unmanaged<AbortCallbackBox>.fromOpaque(userData).takeUnretainedValue()
    return box.body()
}

public final class ZenzEngine {
    private var handle: OpaquePointer?
    private var abortBox: UnsafeMutableRawPointer?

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
        if let abortBox {
            Unmanaged<AbortCallbackBox>.fromOpaque(abortBox).release()
        }
    }

    public func setAbortCallback(_ callback: (() -> Bool)?) {
        if let old = abortBox {
            zenz_set_abort_callback(handle, nil, nil)
            Unmanaged<AbortCallbackBox>.fromOpaque(old).release()
            abortBox = nil
        }
        if let callback {
            let ptr = Unmanaged.passRetained(AbortCallbackBox(callback)).toOpaque()
            abortBox = ptr
            zenz_set_abort_callback(handle, swiftAbortTrampoline, ptr)
        }
    }

    public var vocabSize: Int {
        zenz_vocab_size(handle)
    }

    public var contextSize: Int {
        zenz_context_size(handle)
    }

    public func reset() {
        zenz_reset(handle)
    }

    public func convert(reading: String, context: ZenzContext? = nil, maxTokens: Int = 96) throws -> String {
        var out: UnsafePointer<CChar>?
        let err: UnsafePointer<CChar>? = reading.withCString { readingPtr in
            withCContext(context) { ctxPtr in
                zenz_convert(handle, readingPtr, ctxPtr, maxTokens, &out)
            }
        }
        if let err {
            throw ZenzError.engine(String(cString: err))
        }
        return String(cString: out!)
    }

    public func convertWithScore(
        reading: String,
        context: ZenzContext? = nil,
        maxTokens: Int = 96
    ) throws -> ZenzConversionResult {
        var out: UnsafePointer<CChar>?
        var logProb: Float = 0
        let err: UnsafePointer<CChar>? = reading.withCString { readingPtr in
            withCContext(context) { ctxPtr in
                zenz_convert_with_score(handle, readingPtr, ctxPtr, maxTokens, &out, &logProb)
            }
        }
        if let err {
            throw ZenzError.engine(String(cString: err))
        }
        return ZenzConversionResult(text: String(cString: out!), logProbability: logProb)
    }

    public func tokenize(_ text: String, maxTokens: Int = 256) throws -> [UInt16] {
        if text.isEmpty { return [] }
        var buf = [UInt16](repeating: 0, count: maxTokens)
        var count = 0
        let err: UnsafePointer<CChar>? = text.withCString { textPtr in
            buf.withUnsafeMutableBufferPointer { outBuf in
                zenz_tokenize(handle, textPtr, outBuf.baseAddress, maxTokens, &count)
            }
        }
        if let err {
            throw ZenzError.engine(String(cString: err))
        }
        return Array(buf.prefix(count))
    }

    public func piece(_ token: UInt16) throws -> [UInt8] {
        var bytesPtr: UnsafePointer<CChar>?
        var len = 0
        let err = zenz_piece(handle, token, &bytesPtr, &len)
        if let err {
            throw ZenzError.engine(String(cString: err))
        }
        guard let bytesPtr, len > 0 else { return [] }
        return Array(UnsafeRawBufferPointer(start: bytesPtr, count: len))
    }

    public func evaluate(_ tokens: [UInt16]) throws -> [Float] {
        var logitsPtr: UnsafePointer<Float>?
        var vocab = 0
        let err: UnsafePointer<CChar>? = tokens.withUnsafeBufferPointer { buf in
            zenz_evaluate(handle, buf.baseAddress, buf.count, &logitsPtr, &vocab)
        }
        if let err {
            throw ZenzError.engine(String(cString: err))
        }
        guard let logitsPtr, vocab > 0 else { return [] }
        return Array(UnsafeBufferPointer(start: logitsPtr, count: vocab))
    }

    /// Scores candidates into a caller-provided buffer with stack-allocated UTF-8 staging.
    public func score(
        reading: String,
        candidates: [String],
        context: ZenzContext? = nil,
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
                    withCContext(context) { ctxPtr in
                        zenz_score(handle, readingPtr, ctxPtr, ptrsBuf.baseAddress, count, rawOut)
                    }
                }
                if let err {
                    throw ZenzError.engine(String(cString: err))
                }
            }
        }
    }

    public func score(reading: String, candidates: [String], context: ZenzContext? = nil) throws -> [ZenzScore] {
        if candidates.isEmpty { return [] }
        return try Array<ZenzScore>(unsafeUninitializedCapacity: candidates.count) { buffer, initializedCount in
            try self.score(reading: reading, candidates: candidates, context: context, into: buffer)
            initializedCount = candidates.count
        }
    }
}
