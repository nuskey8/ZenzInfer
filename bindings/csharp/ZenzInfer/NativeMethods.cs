using System.Runtime.InteropServices;

namespace ZenzInfer;

[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeZenzContext
{
    internal byte* Before;
    internal byte* After;
    internal byte* Profile;
    internal byte* Topic;
    internal byte* Style;
    internal byte* Preference;
}

internal static unsafe partial class NativeMethods
{
    private const string LibraryName = "zenzinfer";

    static NativeMethods()
    {
        NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, static (name, assembly, searchPath) =>
        {
            if (name == LibraryName && OperatingSystem.IsWindows())
            {
                return NativeLibrary.TryLoad("libzenzinfer.dll", assembly, searchPath, out nint handle)
                    ? handle
                    : nint.Zero;
            }
            return nint.Zero;
        });
    }

    [LibraryImport(LibraryName)]
    internal static partial byte* zenz_open(
        byte* path,
        nuint threads,
        nuint context,
        nint* outEngine
    );

    [LibraryImport(LibraryName)]
    internal static partial void zenz_close(nint engine);

    [LibraryImport(LibraryName)]
    internal static partial void zenz_reset(nint engine);

    [LibraryImport(LibraryName)]
    internal static partial byte* zenz_convert(
        nint engine,
        byte* reading,
        NativeZenzContext* context,
        nuint maxTokens,
        byte** outText
    );

    [LibraryImport(LibraryName)]
    internal static partial byte* zenz_score(
        nint engine,
        byte* reading,
        NativeZenzContext* context,
        byte** candidates,
        nuint count,
        ZenzScore* outScores
    );
}
