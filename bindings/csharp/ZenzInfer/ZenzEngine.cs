using System.Buffers;
using System.Runtime.InteropServices;
using System.Text;

namespace ZenzInfer;

public sealed class ZenzException(string errorName) : Exception(errorName)
{
    public string ErrorName { get; } = errorName;
}

/// Mirrors `zenz_score_t` layout directly for zero-copy scoring.
[StructLayout(LayoutKind.Sequential)]
public readonly record struct ZenzScore(float LogProbability, int MatchedTokens, int NextToken);

/// Thin wrapper around `zenz_engine`. Callers must serialize access per instance.
public sealed unsafe class ZenzEngine : IDisposable
{
    private const int StackBytesLimit = 512;
    private const int StackCandidateLimit = 64;

    private nint _handle;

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
    }

    private nint GetHandle()
    {
        nint handle = Volatile.Read(ref _handle);
        ObjectDisposedException.ThrowIf(handle == 0, this);
        return handle;
    }

    public void Reset()
    {
        NativeMethods.zenz_reset(GetHandle());
        GC.KeepAlive(this);
    }

    public string Convert(string reading, string? before = null, int maxTokens = 96)
    {
        ArgumentNullException.ThrowIfNull(reading);
        nint handle = GetHandle();

        int readingMax = Encoding.UTF8.GetMaxByteCount(reading.Length) + 1;
        int beforeMax = before is not null ? Encoding.UTF8.GetMaxByteCount(before.Length) + 1 : 0;
        int totalMax = readingMax + beforeMax;

        byte[]? rented = totalMax > StackBytesLimit ? ArrayPool<byte>.Shared.Rent(totalMax) : null;
        try
        {
            Span<byte> buf = rented is not null ? rented.AsSpan(0, totalMax) : stackalloc byte[totalMax];
            int readingLen = Encoding.UTF8.GetBytes(reading, buf);
            buf[readingLen] = 0;

            int beforeOffset = readingLen + 1;
            if (before is not null)
            {
                int beforeLen = Encoding.UTF8.GetBytes(before, buf[beforeOffset..]);
                buf[beforeOffset + beforeLen] = 0;
            }

            byte* outText = null;
            fixed (byte* basePtr = buf)
            {
                byte* beforePtr = before is not null ? basePtr + beforeOffset : null;
                byte* err = NativeMethods.zenz_convert(handle, basePtr, beforePtr, (nuint)maxTokens, &outText);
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

    /// Scores candidates directly into `destination` with stack/pooled UTF-8 staging.
    public void Score(string reading, ReadOnlySpan<string> candidates, Span<ZenzScore> destination, string? before = null)
    {
        ArgumentNullException.ThrowIfNull(reading);
        nint handle = GetHandle();

        int count = candidates.Length;
        if (count == 0) return;
        if (destination.Length < count) throw new ZenzException("InvalidOutputLength");

        int totalMax = Encoding.UTF8.GetMaxByteCount(reading.Length) + 1;
        if (before is not null) totalMax += Encoding.UTF8.GetMaxByteCount(before.Length) + 1;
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

            int offset = Encoding.UTF8.GetBytes(reading, buf);
            buf[offset++] = 0;

            int beforeOffset = -1;
            if (before is not null)
            {
                beforeOffset = offset;
                offset += Encoding.UTF8.GetBytes(before, buf[offset..]);
                buf[offset++] = 0;
            }

            fixed (byte* basePtr = buf)
            fixed (nint* ptrsPtr = ptrs)
            fixed (ZenzScore* outPtr = destination)
            {
                for (int i = 0; i < count; i++)
                {
                    ptrsPtr[i] = (nint)(basePtr + offset);
                    offset += Encoding.UTF8.GetBytes(candidates[i], buf[offset..]);
                    buf[offset++] = 0;
                }

                byte* beforePtr = beforeOffset >= 0 ? basePtr + beforeOffset : null;
                byte* err = NativeMethods.zenz_score(
                    handle,
                    basePtr,
                    beforePtr,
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

    public ZenzScore[] Score(string reading, ReadOnlySpan<string> candidates, string? before = null)
    {
        if (candidates.Length == 0) return [];
        var scores = new ZenzScore[candidates.Length];
        Score(reading, candidates, scores, before);
        return scores;
    }

    private static void ThrowIfError(byte* err)
    {
        if (err is not null)
        {
            throw new ZenzException(Marshal.PtrToStringUTF8((nint)err) ?? "UnknownError");
        }
    }
}
