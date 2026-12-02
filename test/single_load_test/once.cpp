// A library that refuses to be loaded twice from the same file in one process.
//
// llama.cpp's ggml does the same by another road: a static initializer
// installs a terminate handler and asserts that the handler was not its own
// already, which it is when the file is unloaded and loaded again at the same
// address. This fixture states the rule by the file instead of by an address:
// what it is on disk (device or volume, file number, size, time written). A
// relink writes another file, and that one may load.
//
// The record of what was loaded is the PROCESS's environment, which outlives
// an unload.
#include <cstdio>
#include <cstdlib>
#include <string>

#ifdef _WIN32
#include <windows.h>
#define ONCE_EXPORT __declspec(dllexport)
#else
#include <dlfcn.h>
#include <sys/stat.h>
#define ONCE_EXPORT __attribute__((visibility("default")))
#endif

namespace {

const char *const kVar = "REPLIBUILD_ONCE_LOADED";

void anchor() {}

// "<what the file is>" for the image this code is in; empty when it cannot
// be found, and then nothing is refused.
std::string file_identity() {
    char id[512];
    id[0] = 0;
#ifdef _WIN32
    HMODULE module = nullptr;
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCSTR>(&anchor), &module))
        return std::string();
    char path[MAX_PATH];
    DWORD n = GetModuleFileNameA(module, path, MAX_PATH);
    if (n == 0 || n >= MAX_PATH)
        return std::string();
    WIN32_FILE_ATTRIBUTE_DATA data;
    if (!GetFileAttributesExA(path, GetFileExInfoStandard, &data))
        return std::string();
    std::snprintf(id, sizeof id, "%lu.%lu.%lu.%lu",
                  static_cast<unsigned long>(data.nFileSizeHigh),
                  static_cast<unsigned long>(data.nFileSizeLow),
                  static_cast<unsigned long>(data.ftLastWriteTime.dwHighDateTime),
                  static_cast<unsigned long>(data.ftLastWriteTime.dwLowDateTime));
#else
    Dl_info info;
    if (!dladdr(reinterpret_cast<void *>(&anchor), &info) || !info.dli_fname)
        return std::string();
    struct stat st;
    if (stat(info.dli_fname, &st) != 0)
        return std::string();
    std::snprintf(id, sizeof id, "%llu.%llu.%lld.%lld.%ld",
                  static_cast<unsigned long long>(st.st_dev),
                  static_cast<unsigned long long>(st.st_ino),
                  static_cast<long long>(st.st_size),
                  static_cast<long long>(st.st_mtim.tv_sec),
                  static_cast<long>(st.st_mtim.tv_nsec));
#endif
    return std::string(id);
}

std::string loaded_so_far() {
#ifdef _WIN32
    char buf[8192];
    DWORD n = GetEnvironmentVariableA(kVar, buf, sizeof buf);
    return (n == 0 || n >= sizeof buf) ? std::string() : std::string(buf, n);
#else
    const char *v = std::getenv(kVar);
    return v ? std::string(v) : std::string();
#endif
}

void record(const std::string &all) {
#ifdef _WIN32
    SetEnvironmentVariableA(kVar, all.c_str());
#else
    setenv(kVar, all.c_str(), 1);
#endif
}

const bool loaded_once = [] {
    const std::string id = file_identity();
    if (id.empty())
        return false;
    const std::string before = loaded_so_far();
    const std::string entry = "|" + id + "|";
    if (before.find(entry) != std::string::npos) {
        std::fprintf(stderr, "once: the same library file was loaded twice in one process\n");
        std::fflush(stderr);
        std::abort();
    }
    record(before + entry);
    return true;
}();

} // namespace

namespace once {

// A std::string parameter and a std::string returned by value: the build
// records the string's layout and the constructor a wrapper builds one with,
// and compiles the unit that describes the returned type, so the library is
// linked more than once.
ONCE_EXPORT std::string greet(const std::string &name) { return "hello, " + name; }

// The constructor from a pointer and a length, used here so that this unit's
// debug info declares it on every standard library.
ONCE_EXPORT std::string head(const char *p, unsigned long n) { return std::string(p, n); }

ONCE_EXPORT int size_of(const std::string &s) { return static_cast<int>(s.size()); }

ONCE_EXPORT bool guarded() { return loaded_once; }

} // namespace once
