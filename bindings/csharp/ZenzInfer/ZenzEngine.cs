using System.Buffers;
using System.Runtime.InteropServices;
using System.Text;

namespace ZenzInfer;

public sealed class ZenzException(string errorName) : Exception(errorName)
{
    public string ErrorName { get; } = errorName;
}

public readonly record struct ZenzContext(
    string? Before = null,
    string? After = null,
    string? Profile = null,
    string? Topic = null,
    string? Style = null,
    string? Preference = null
);

public readonly record struct ZenzConversionResult(string Text, float LogProbability);

/// Mirrors `zenz_score_t` layout directly for zero-copy scoring.
[StructLayout(LayoutKind.Sequential)]
public readonly record struct ZenzScore(float LogProbability, int MatchedTokens, int NextToken);

/// Thin wrapper around `zenz_engine`. Callers must serialize access per instance.
public sealed unsafe class ZenzEngine : IDisposable
{
    private const int StackBytesLimit = 512;
    private const int StackCandidateLimit = 64;

    private nint _handle;
    private GCHandle _abortHandle;

    public ZenzEngine(string modelPath, int threads = 4, int context = 256)
    {
        ArgumentNullException.ThrowIfNull(modelPath);

        int maxBytes = Encoding.UTF8.GetMaxByteCount(modelPath.Length) + 1;
        byte[]? rented = maxBytes > StackBytesLimit ? ArrayPool<byte>.Shared.Rent(maxBytes) : null;
        try
        {
            Span<byte> buf = rented is not null ? rented.AsSpan(0, maxBytes) : stackalloc byte[maxBytes];
            int len = Encoding.UTF8.GetBytes(modelPath, buf);
            buf[len] = 0;

            nint handle = 0;
            fixed (byte* pathPtr = buf)
            {
                byte* err = NativeMethods.zenz_open(pathPtr, (nuint)threads, (nuint)context, &handle);
                ThrowIfError(err);
            }
            _handle = handle;
        }
        finally
        {
            if (rented is not null) ArrayPool<byte>.Shared.Return(rented);
        }
    }

    ~ZenzEngine() => ReleaseHandle();

    public void Dispose()
    {
        ReleaseHandle();
        GC.SuppressFinalize(this);
    }

    private void ReleaseHandle()
    {
        nint handle = Interlocked.Exchange(ref _handle, 0);
        if (handle != 0)
        {
            NativeMethods.zenz_close(handle);
        }
        if (_abortHandle.IsAllocated)
        {
            _abortHandle.Free();
        }
    }

    private nint GetHandle()
    {
        nint handle = Volatile.Read(ref _handle);
        ObjectDisposedException.ThrowIf(handle == 0, this);
        return handle;
    }

    public int VocabSize
    {
        get
        {
            int size = (int)NativeMethods.zenz_vocab_size(GetHandle());
            GC.KeepAlive(this);
            return size;
        }
    }

    public int ContextSize
    {
        get
        {
            int size = (int)NativeMethods.zenz_context_size(GetHandle());
            GC.KeepAlive(this);
            return size;
        }
    }

    public void Reset()
    {
        NativeMethods.zenz_reset(GetHandle());
        GC.KeepAlive(this);
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static byte AbortTrampoline(void* userData)
    {
        if (userData is null) return 0;
        var handle = GCHandle.FromIntPtr((nint)userData);
        return handle.Target is Func<bool> cb && cb() ? (byte)1 : (byte)0;
    }

    public void SetAbortCallback(Func<bool>? callback)
    {
        nint handle = GetHandle();
        NativeMethods.zenz_set_abort_callback(handle, null, null);
        if (_abortHandle.IsAllocated)
        {
            _abortHandle.Free();
        }
        if (callback is not null)
        {
            _abortHandle = GCHandle.Alloc(callback);
            NativeMethods.zenz_set_abort_callback(handle, &AbortTrampoline, (void*)GCHandle.ToIntPtr(_abortHandle));
        }
        GC.KeepAlive(this);
    }

    public string Convert(string reading, ZenzContext? context = null, int maxTokens = 96)
    {
        ArgumentNullException.ThrowIfNull(reading);
        nint handle = GetHandle();

        int totalMax = GetReadingAndContextMaxBytes(reading, context);
        byte[]? rented = totalMax > StackBytesLimit ? ArrayPool<byte>.Shared.Rent(totalMax) : null;
        try
        {
            Span<byte> buf = rented is not null ? rented.AsSpan(0, totalMax) : stackalloc byte[totalMax];
            int offset = WriteUtf8(reading, buf, 0);
            Span<int> offsets = stackalloc int[6];
            EncodeContext(context, buf, ref offset, offsets);

            byte* outText = null;
            fixed (byte* basePtr = buf)
            {
                NativeZenzContext cCtx = BuildNativeContext(basePtr, context, offsets);
                NativeZenzContext* ctxPtr = context.HasValue ? &cCtx : null;
                byte* err = NativeMethods.zenz_convert(handle, basePtr, ctxPtr, (nuint)maxTokens, &outText);
                ThrowIfError(err);
            }
            return Marshal.PtrToStringUTF8((nint)outText) ?? string.Empty;
        }
        finally
        {
            GC.KeepAlive(this);
            if (rented is not null) ArrayPool<byte>.Shared.Return(rented);
        }
    }

    public ZenzConversionResult ConvertWithScore(string reading, ZenzContext? context = null, int maxTokens = 96)
    {
        ArgumentNullException.ThrowIfNull(reading);
        nint handle = GetHandle();

        int totalMax = GetReadingAndContextMaxBytes(reading, context);
        byte[]? rented = totalMax > StackBytesLimit ? ArrayPool<byte>.Shared.Rent(totalMax) : null;
        try
        {
            Span<byte> buf = rented is not null ? rented.AsSpan(0, totalMax) : stackalloc byte[totalMax];
            int offset = WriteUtf8(reading, buf, 0);
            Span<int> offsets = stackalloc int[6];
            EncodeContext(context, buf, ref offset, offsets);

            byte* outText = null;
            float logProb = 0;
            fixed (byte* basePtr = buf)
            {
                NativeZenzContext cCtx = BuildNativeContext(basePtr, context, offsets);
                NativeZenzContext* ctxPtr = context.HasValue ? &cCtx : null;
                byte* err = NativeMethods.zenz_convert_with_score(handle, basePtr, ctxPtr, (nuint)maxTokens, &outText, &logProb);
                ThrowIfError(err);
            }
            return new ZenzConversionResult(Marshal.PtrToStringUTF8((nint)outText) ?? string.Empty, logProb);
        }
        finally
        {
            GC.KeepAlive(this);
            if (rented is not null) ArrayPool<byte>.Shared.Return(rented);
        }
    }

    public ushort[] Tokenize(string text, int maxTokens = 256)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length == 0) return [];
        nint handle = GetHandle();

        int maxBytes = Encoding.UTF8.GetMaxByteCount(text.Length) + 1;
        byte[]? rented = maxBytes > StackBytesLimit ? ArrayPool<byte>.Shared.Rent(maxBytes) : null;
        var outTokens = new ushort[maxTokens];
        try
        {
            Span<byte> buf = rented is not null ? rented.AsSpan(0, maxBytes) : stackalloc byte[maxBytes];
            _ = WriteUtf8(text, buf, 0);
            nuint count = 0;
            fixed (byte* textPtr = buf)
            fixed (ushort* outPtr = outTokens)
            {
                byte* err = NativeMethods.zenz_tokenize(handle, textPtr, outPtr, (nuint)maxTokens, &count);
                ThrowIfError(err);
            }
            return outTokens[..(int)count];
        }
        finally
        {
            GC.KeepAlive(this);
            if (rented is not null) ArrayPool<byte>.Shared.Return(rented);
        }
    }

    public byte[] Piece(ushort token)
    {
        nint handle = GetHandle();
        try
        {
            byte* bytesPtr = null;
            nuint len = 0;
            byte* err = NativeMethods.zenz_piece(handle, token, &bytesPtr, &len);
            ThrowIfError(err);
            if (bytesPtr is null || len == 0) return [];
            var result = new byte[(int)len];
            new ReadOnlySpan<byte>(bytesPtr, (int)len).CopyTo(result);
            return result;
        }
        finally
        {
            GC.KeepAlive(this);
        }
    }

    public float[] Evaluate(ReadOnlySpan<ushort> tokens)
    {
        nint handle = GetHandle();
        try
        {
            float* logitsPtr = null;
            nuint vocab = 0;
            fixed (ushort* tokPtr = tokens)
            {
                byte* err = NativeMethods.zenz_evaluate(handle, tokPtr, (nuint)tokens.Length, &logitsPtr, &vocab);
                ThrowIfError(err);
            }
            if (logitsPtr is null || vocab == 0) return [];
            var result = new float[(int)vocab];
            new ReadOnlySpan<float>(logitsPtr, (int)vocab).CopyTo(result);
            return result;
        }
        finally
        {
            GC.KeepAlive(this);
        }
    }

    /// Scores candidates directly into `destination` with stack/pooled UTF-8 staging.
    public void Score(
        string reading,
        ReadOnlySpan<string> candidates,
        Span<ZenzScore> destination,
        ZenzContext? context = null
    )
    {
        ArgumentNullException.ThrowIfNull(reading);
        nint handle = GetHandle();

        int count = candidates.Length;
        if (count == 0) return;
        if (destination.Length < count) throw new ZenzException("InvalidOutputLength");

        int totalMax = GetReadingAndContextMaxBytes(reading, context);
        for (int i = 0; i < count; i++)
        {
            if (candidates[i] is null) throw new ZenzException("InvalidArgument");
            totalMax += Encoding.UTF8.GetMaxByteCount(candidates[i].Length) + 1;
        }

        byte[]? rentedBytes = totalMax > StackBytesLimit ? ArrayPool<byte>.Shared.Rent(totalMax) : null;
        nint[]? rentedPtrs = count > StackCandidateLimit ? ArrayPool<nint>.Shared.Rent(count) : null;
        try
        {
            Span<byte> buf = rentedBytes is not null ? rentedBytes.AsSpan(0, totalMax) : stackalloc byte[totalMax];
            Span<nint> ptrs = rentedPtrs is not null ? rentedPtrs.AsSpan(0, count) : stackalloc nint[count];

            int offset = WriteUtf8(reading, buf, 0);
            Span<int> offsets = stackalloc int[6];
            EncodeContext(context, buf, ref offset, offsets);

            fixed (byte* basePtr = buf)
            fixed (nint* ptrsPtr = ptrs)
            fixed (ZenzScore* outPtr = destination)
            {
                for (int i = 0; i < count; i++)
                {
                    ptrsPtr[i] = (nint)(basePtr + offset);
                    offset = WriteUtf8(candidates[i], buf, offset);
                }

                NativeZenzContext cCtx = BuildNativeContext(basePtr, context, offsets);
                NativeZenzContext* ctxPtr = context.HasValue ? &cCtx : null;
                byte* err = NativeMethods.zenz_score(
                    handle,
                    basePtr,
                    ctxPtr,
                    (byte**)ptrsPtr,
                    (nuint)count,
                    outPtr
                );
                ThrowIfError(err);
            }
        }
        finally
        {
            GC.KeepAlive(this);
            if (rentedBytes is not null) ArrayPool<byte>.Shared.Return(rentedBytes);
            if (rentedPtrs is not null) ArrayPool<nint>.Shared.Return(rentedPtrs);
        }
    }

    public ZenzScore[] Score(string reading, ReadOnlySpan<string> candidates, ZenzContext? context = null)
    {
        if (candidates.Length == 0) return [];
        var scores = new ZenzScore[candidates.Length];
        Score(reading, candidates, scores, context);
        return scores;
    }

    private static int GetReadingAndContextMaxBytes(string reading, ZenzContext? context)
    {
        int total = Encoding.UTF8.GetMaxByteCount(reading.Length) + 1;
        if (context is { } c)
        {
            if (c.Before is not null) total += Encoding.UTF8.GetMaxByteCount(c.Before.Length) + 1;
            if (c.After is not null) total += Encoding.UTF8.GetMaxByteCount(c.After.Length) + 1;
            if (c.Profile is not null) total += Encoding.UTF8.GetMaxByteCount(c.Profile.Length) + 1;
            if (c.Topic is not null) total += Encoding.UTF8.GetMaxByteCount(c.Topic.Length) + 1;
            if (c.Style is not null) total += Encoding.UTF8.GetMaxByteCount(c.Style.Length) + 1;
            if (c.Preference is not null) total += Encoding.UTF8.GetMaxByteCount(c.Preference.Length) + 1;
        }
        return total;
    }

    private static int WriteUtf8(string value, Span<byte> buf, int offset)
    {
        int len = Encoding.UTF8.GetBytes(value, buf[offset..]);
        buf[offset + len] = 0;
        return offset + len + 1;
    }

    private static void EncodeContext(ZenzContext? context, Span<byte> buf, ref int offset, Span<int> offsets)
    {
        offsets.Fill(-1);
        if (context is not { } c) return;
        if (c.Before is not null) { offsets[0] = offset; offset = WriteUtf8(c.Before, buf, offset); }
        if (c.After is not null) { offsets[1] = offset; offset = WriteUtf8(c.After, buf, offset); }
        if (c.Profile is not null) { offsets[2] = offset; offset = WriteUtf8(c.Profile, buf, offset); }
        if (c.Topic is not null) { offsets[3] = offset; offset = WriteUtf8(c.Topic, buf, offset); }
        if (c.Style is not null) { offsets[4] = offset; offset = WriteUtf8(c.Style, buf, offset); }
        if (c.Preference is not null) { offsets[5] = offset; offset = WriteUtf8(c.Preference, buf, offset); }
    }

    private static NativeZenzContext BuildNativeContext(byte* basePtr, ZenzContext? context, Span<int> offsets)
    {
        if (!context.HasValue) return default;
        return new NativeZenzContext
        {
            Before = offsets[0] >= 0 ? basePtr + offsets[0] : null,
            After = offsets[1] >= 0 ? basePtr + offsets[1] : null,
            Profile = offsets[2] >= 0 ? basePtr + offsets[2] : null,
            Topic = offsets[3] >= 0 ? basePtr + offsets[3] : null,
            Style = offsets[4] >= 0 ? basePtr + offsets[4] : null,
            Preference = offsets[5] >= 0 ? basePtr + offsets[5] : null,
        };
    }

    private static void ThrowIfError(byte* err)
    {
        if (err is not null)
        {
            throw new ZenzException(Marshal.PtrToStringUTF8((nint)err) ?? "UnknownError");
        }
    }
}
