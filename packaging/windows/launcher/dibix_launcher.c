/*
 * DIBIX Studio - Standalone Windows GUI Launcher (Path A, DoD #10)
 *
 * Minimal Win32 Unicode GUI-subsystem wrapper (zero console window) that:
 *   1. Calls SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32) first.
 *   2. Resolves <AppDir> via GetModuleFileNameW, checks ASCII-safe path & no reparse points.
 *   3. Parses strict fixed enum CLI args ONLY (--mode demo|clinic, --headless-smoke);
 *      defaults to clinic mode (demo is reached via the "DIBIX Studio (Demo)" shortcut).
 *   4. Resolves per-user data root:
 *        - ASCII %LOCALAPPDATA%: <LOCALAPPDATA>\DIBIXStudio
 *        - Non-ASCII %LOCALAPPDATA%: C:\DIBIXData\u_<12hex_sha256_user_SID>
 *          where C:\DIBIXData uses a protected DACL (SYSTEM/Admins full, Users
 *          RX+AD non-inheriting, no Authenticated Users Modify), and u_<12hex>
 *          plus every data subdir (logs, cases, config, reports, seg, tmp, cache)
 *          are created atomically via SDDL SECURITY_ATTRIBUTES with icacls and
 *          GetNamedSecurityInfoW owner + SE_DACL_PROTECTED verification as
 *          defense-in-depth (refuses start if ACL check fails).
 *   5. Redirects TMP/TEMP/TMPDIR to per-instance <data_root>\tmp\p_<pid>_<ticks>
 *      (reaps only dead-PID p_<pid>_* dirs on start, removes only this instance on
 *      exit), exports DIBIX_DATA_ROOT, overrides PHI/data env vars unconditionally
 *      in shared-machine mode, strips inherited Python env vars, and enforces
 *      UTF-8 & offline locks (including PIP_NO_INDEX/PIP_DISABLE_PIP_VERSION_CHECK).
 *   6. Redirects child stdout/stderr to rotating launch_YYYYMMDD_HHMMSS.log files using
 *      STARTUPINFOEXW with an explicit PROC_THREAD_ATTRIBUTE_HANDLE_LIST.
 *   7. Spawns bundled portable Slicer.exe using absolute lpApplicationName,
 *      CommandLineToArgvW-compliant quoting, CREATE_NO_WINDOW, --ignore-slicerrc,
 *      and --disable-settings.
 *   8. Shows fixed, PHI-free, path-free Vietnamese MessageBoxW dialogs on failure.
 *
 * Build with MSVC (x64 Native Tools Command Prompt):
 *   rc.exe /nologo dibix_launcher.rc
 *   cl.exe /nologo /O2 /W4 /DUNICODE /D_UNICODE dibix_launcher.c dibix_launcher.res ^
 *          user32.lib shell32.lib advapi32.lib /Fe:DIBIXStudio.exe /link /SUBSYSTEM:WINDOWS
 *
 * Build with MinGW-w64:
 *   x86_64-w64-mingw32-windres dibix_launcher.rc -O coff -o dibix_launcher.res
 *   x86_64-w64-mingw32-gcc -O2 -Wall -Wextra -mwindows -municode -DUNICODE -D_UNICODE ^
 *          dibix_launcher.c dibix_launcher.res -o DIBIXStudio.exe -lshell32 -luser32 -ladvapi32
 */

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#if !defined(_WIN32_WINNT) || (_WIN32_WINNT < 0x0602)
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <aclapi.h>
#include <sddl.h>
#include <shellapi.h>
#include <shlobj.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif

#ifndef PROC_THREAD_ATTRIBUTE_HANDLE_LIST
#define PROC_THREAD_ATTRIBUTE_HANDLE_LIST 0x00020002
#endif

#ifndef EXTENDED_STARTUPINFO_PRESENT
#define EXTENDED_STARTUPINFO_PRESENT 0x00080000
#endif

#define DIBIX_APP_TITLE        L"DIBIX Studio"
#define DIBIX_AUMID            L"DITHABI.DIBIXStudio.Implant"
#define DIBIX_DATA_DIR_NAME    L"DIBIXStudio"
#define DIBIX_SHARED_DATA_ROOT L"C:\\DIBIXData"
#define DIBIX_MAX_PATH_BUF     4096
#define DIBIX_MAX_CMD_BUF      32768
#define DIBIX_MAX_ARG_LEN      128
#define DIBIX_MAX_LOG_FILES    20
#define DIBIX_MAX_SCAN_LOGS    4096
#define DIBIX_MAX_TMP_DEPTH    16
#define DIBIX_MAX_TMP_TRIES    16
#define DIBIX_ICACLS_TIMEOUT   15000

/*
 * Protected DACL for C:\DIBIXData (shared root on non-ASCII profiles):
 *   - SYSTEM (SY) and Builtin Administrators (BA): Full Control, OI+CI.
 *   - Builtin Users (BU): 0x001200ad = RX (0x001200a9) | FILE_ADD_SUBDIRECTORY (0x0004),
 *     applied to this folder only (no OI/CI inheritance, no FILE_ADD_FILE, no
 *     FILE_DELETE_CHILD, no DELETE/WRITE_DAC/WRITE_OWNER). Required so standard
 *     users can traverse/list and create their own atomic SDDL-locked u_<12hex>
 *     bucket on first launch without granting Authenticated Users Modify.
 */
static const wchar_t kSharedDataRootSddl[] =
    L"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;;0x001200ad;;;BU)";

/* Shell metacharacters rejected in forwarded CLI arguments and install paths. */
static const wchar_t kForbiddenMetaChars[] = L"&|<>^%!\"\r\n";

/* Host Python isolation variables stripped before spawning Slicer. */
static const wchar_t *const kStripPythonVars[] = {
    L"PYTHONHOME",
    L"PYTHONPATH",
    L"PYTHONNOUSERSITE",
    L"VIRTUAL_ENV",
    L"PYTHONOPTIMIZE",
    L"PYTHONSTARTUP",
    L"PYTHONUSERBASE",
    L"PYTHONCASEOK",
};

/* Fixed, path-free Vietnamese error dialogs (R-PKG2-9). */
static const wchar_t kErrSecurity[] =
    L"Kh\u00F4ng th\u1EC3 kh\u1EDFi t\u1EA1o m\u00F4i tr\u01B0\u1EDDng b\u1EA3o m\u1EADt cho DIBIX Studio.";
static const wchar_t kErrInvalidArgs[] =
    L"Tham s\u1ED1 kh\u1EDFi \u0111\u1ED9ng DIBIX Studio kh\u00F4ng h\u1EE3p l\u1EC7.";
static const wchar_t kErrBadInstallPath[] =
    L"\u0110\u01B0\u1EDDng d\u1EABn c\u00E0i \u0111\u1EB7t DIBIX Studio kh\u00F4ng h\u1EE3p l\u1EC7 (y\u00EAu c\u1EA7u k\u00FD t\u1EF1 ASCII).";
static const wchar_t kErrDataAcl[] =
    L"Kh\u00F4ng th\u1EC3 thi\u1EBFt l\u1EADp ho\u1EB7c x\u00E1c minh quy\u1EC1n b\u1EA3o v\u1EC7 th\u01B0 m\u1EE5c d\u1EEF li\u1EC7u DIBIX Studio.";
static const wchar_t kErrMissingRuntime[] =
    L"Thi\u1EBFu th\u00E0nh ph\u1EA7n kh\u1EDFi \u0111\u1ED9ng c\u1EE7a DIBIX Studio. Vui l\u00F2ng c\u00E0i \u0111\u1EB7t l\u1EA1i \u1EE9ng d\u1EE5ng.";
static const wchar_t kErrLaunchFailed[] =
    L"DIBIX Studio kh\u00F4ng th\u1EC3 kh\u1EDFi ch\u1EA1y ho\u1EB7c \u0111\u00E3 d\u1EEBng b\u1EA5t th\u01B0\u1EDDng. Vui l\u00F2ng thu th\u1EADp nh\u1EADt k\u00FD \u1EE9ng d\u1EE5ng.";

typedef HRESULT (WINAPI *PFN_SetCurrentProcessExplicitAppUserModelID)(PCWSTR AppID);

/* ---------------------------------------------------------------------------
 * Minimal RFC 6234 SHA-256 (self-contained, zero extra Win32 library needed)
 * --------------------------------------------------------------------------- */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} dibix_sha256_ctx;

static const uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t sha256_rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(dibix_sha256_ctx *ctx, const uint8_t block[64]) {
    uint32_t m[64];
    uint32_t a, b, c, d, e, f, g, h;
    size_t i;

    for (i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               ((uint32_t)block[i * 4 + 3]);
    }
    for (i = 16; i < 64; ++i) {
        uint32_t s0 = sha256_rotr(m[i - 15], 7) ^ sha256_rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = sha256_rotr(m[i - 2], 17) ^ sha256_rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }

    a = ctx->state[0];
    b = ctx->state[1];
    c = ctx->state[2];
    d = ctx->state[3];
    e = ctx->state[4];
    f = ctx->state[5];
    g = ctx->state[6];
    h = ctx->state[7];

    for (i = 0; i < 64; ++i) {
        uint32_t S1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + kSha256K[i] + m[i];
        uint32_t S0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void dibix_sha256(const uint8_t *data, size_t len, uint8_t digest[32]) {
    dibix_sha256_ctx ctx;
    size_t i;

    ctx.state[0] = 0x6a09e667u;
    ctx.state[1] = 0xbb67ae85u;
    ctx.state[2] = 0x3c6ef372u;
    ctx.state[3] = 0xa54ff53au;
    ctx.state[4] = 0x510e527fu;
    ctx.state[5] = 0x9b05688cu;
    ctx.state[6] = 0x1f83d9abu;
    ctx.state[7] = 0x5be0cd19u;
    ctx.bitlen = 0;
    ctx.datalen = 0;

    for (i = 0; i < len; ++i) {
        ctx.data[ctx.datalen++] = data[i];
        if (ctx.datalen == 64) {
            sha256_transform(&ctx, ctx.data);
            ctx.bitlen += 512;
            ctx.datalen = 0;
        }
    }

    ctx.bitlen += (uint64_t)ctx.datalen * 8u;
    i = ctx.datalen;
    ctx.data[i++] = 0x80u;
    if (i > 56) {
        while (i < 64) {
            ctx.data[i++] = 0u;
        }
        sha256_transform(&ctx, ctx.data);
        i = 0;
    }
    while (i < 56) {
        ctx.data[i++] = 0u;
    }

    ctx.data[56] = (uint8_t)(ctx.bitlen >> 56);
    ctx.data[57] = (uint8_t)(ctx.bitlen >> 48);
    ctx.data[58] = (uint8_t)(ctx.bitlen >> 40);
    ctx.data[59] = (uint8_t)(ctx.bitlen >> 32);
    ctx.data[60] = (uint8_t)(ctx.bitlen >> 24);
    ctx.data[61] = (uint8_t)(ctx.bitlen >> 16);
    ctx.data[62] = (uint8_t)(ctx.bitlen >> 8);
    ctx.data[63] = (uint8_t)(ctx.bitlen);
    sha256_transform(&ctx, ctx.data);

    for (i = 0; i < 4; ++i) {
        digest[i]      = (uint8_t)((ctx.state[0] >> (24 - i * 8)) & 0xFFu);
        digest[i + 4]  = (uint8_t)((ctx.state[1] >> (24 - i * 8)) & 0xFFu);
        digest[i + 8]  = (uint8_t)((ctx.state[2] >> (24 - i * 8)) & 0xFFu);
        digest[i + 12] = (uint8_t)((ctx.state[3] >> (24 - i * 8)) & 0xFFu);
        digest[i + 16] = (uint8_t)((ctx.state[4] >> (24 - i * 8)) & 0xFFu);
        digest[i + 20] = (uint8_t)((ctx.state[5] >> (24 - i * 8)) & 0xFFu);
        digest[i + 24] = (uint8_t)((ctx.state[6] >> (24 - i * 8)) & 0xFFu);
        digest[i + 28] = (uint8_t)((ctx.state[7] >> (24 - i * 8)) & 0xFFu);
    }
}

static void set_app_user_model_id(void) {
    HMODULE hShell = GetModuleHandleW(L"shell32.dll");
    if (hShell == NULL) {
        hShell = LoadLibraryExW(L"shell32.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    if (hShell != NULL) {
        union {
            FARPROC proc;
            PFN_SetCurrentProcessExplicitAppUserModelID fn;
        } u;
        u.proc = GetProcAddress(hShell, "SetCurrentProcessExplicitAppUserModelID");
        if (u.fn != NULL) {
            (void)u.fn(DIBIX_AUMID);
        }
    }
}

static BOOL is_ascii_safe_path(const wchar_t *path) {
    size_t i;
    if (path == NULL || path[0] == L'\0') {
        return FALSE;
    }
    for (i = 0; path[i] != L'\0'; ++i) {
        wchar_t ch = path[i];
        if (ch < 0x20 || ch > 0x7E) {
            return FALSE;
        }
        if (wcschr(kForbiddenMetaChars, ch) != NULL) {
            return FALSE;
        }
    }
    return TRUE;
}

static BOOL is_safe_cli_arg(const wchar_t *arg) {
    size_t i;
    if (arg == NULL || arg[0] == L'\0') {
        return FALSE;
    }
    for (i = 0; arg[i] != L'\0'; ++i) {
        wchar_t ch = arg[i];
        if (i >= DIBIX_MAX_ARG_LEN) {
            return FALSE;
        }
        if (ch < 0x20 || ch > 0x7E) {
            return FALSE;
        }
        if (wcschr(kForbiddenMetaChars, ch) != NULL) {
            return FALSE;
        }
        if (ch == L';' || ch == L'`') {
            return FALSE;
        }
    }
    return TRUE;
}

static BOOL is_valid_sid_string(const wchar_t *sid_str) {
    size_t i;
    int dashes = 0;
    if (sid_str == NULL || sid_str[0] != L'S' || sid_str[1] != L'-') {
        return FALSE;
    }
    for (i = 2; sid_str[i] != L'\0'; ++i) {
        wchar_t ch = sid_str[i];
        if (ch == L'-') {
            if (sid_str[i - 1] == L'-') {
                return FALSE;
            }
            dashes++;
        } else if (ch < L'0' || ch > L'9') {
            return FALSE;
        }
        if (i >= 184) {
            return FALSE;
        }
    }
    return dashes >= 1 && sid_str[i - 1] != L'-';
}

static BOOL is_reparse_point(const wchar_t *path) {
    DWORD attr = GetFileAttributesW(path);
    if (attr == INVALID_FILE_ATTRIBUTES) {
        return FALSE;
    }
    return (attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
}

static BOOL get_app_dir(wchar_t *out, size_t cap) {
    DWORD len;
    wchar_t *sep;
    if (out == NULL || cap < 4) {
        return FALSE;
    }
    len = GetModuleFileNameW(NULL, out, (DWORD)cap);
    if (len == 0 || len >= (DWORD)(cap - 1)) {
        return FALSE;
    }
    out[len] = L'\0';
    sep = wcsrchr(out, L'\\');
    if (sep == NULL) {
        sep = wcsrchr(out, L'/');
    }
    if (sep == NULL || sep == out) {
        return FALSE;
    }
    *sep = L'\0';
    return out[0] != L'\0';
}

static BOOL get_local_appdata_dir(wchar_t *out, size_t cap) {
    DWORD len;
    if (out == NULL || cap < MAX_PATH) {
        return FALSE;
    }
    /* Prefer Shell API over env var so spoofed LOCALAPPDATA cannot redirect user data. */
    if (SUCCEEDED(SHGetFolderPathW(NULL, CSIDL_LOCAL_APPDATA, NULL, SHGFP_TYPE_CURRENT, out))) {
        if (out[0] != L'\0') {
            return TRUE;
        }
    }
    len = GetEnvironmentVariableW(L"LOCALAPPDATA", out, (DWORD)cap);
    return (len > 0 && len < (DWORD)cap);
}

static BOOL create_security_attrs_from_sddl(
    const wchar_t *sddl,
    SECURITY_ATTRIBUTES *sa_out,
    PSECURITY_DESCRIPTOR *sd_out
) {
    PSECURITY_DESCRIPTOR pSD = NULL;
    if (sddl == NULL || sa_out == NULL || sd_out == NULL) {
        return FALSE;
    }
    ZeroMemory(sa_out, sizeof(*sa_out));
    *sd_out = NULL;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl, SDDL_REVISION_1, &pSD, NULL) || pSD == NULL) {
        return FALSE;
    }
    sa_out->nLength = sizeof(*sa_out);
    sa_out->lpSecurityDescriptor = pSD;
    sa_out->bInheritHandle = FALSE;
    *sd_out = pSD;
    return TRUE;
}

static BOOL build_user_sddl(const wchar_t *sid_str, wchar_t *out, size_t cap) {
    int n;
    if (!is_valid_sid_string(sid_str) || out == NULL || cap < 64) {
        return FALSE;
    }
    n = _snwprintf(
        out,
        cap,
        L"D:P(A;OICI;FA;;;%ls)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)",
        sid_str
    );
    out[cap - 1] = L'\0';
    return (n > 0 && (size_t)n < cap);
}

static BOOL ensure_dir_no_reparse_with_sddl(
    const wchar_t *path,
    const wchar_t *sddl,
    BOOL *created_out
) {
    SECURITY_ATTRIBUTES sa;
    PSECURITY_DESCRIPTOR pSD = NULL;
    BOOL dir_ok = FALSE;
    DWORD last_err = 0;
    DWORD attr;

    if (created_out != NULL) {
        *created_out = FALSE;
    }
    if (sddl != NULL) {
        if (!create_security_attrs_from_sddl(sddl, &sa, &pSD)) {
            return FALSE;
        }
        dir_ok = CreateDirectoryW(path, &sa);
        last_err = dir_ok ? 0 : GetLastError();
        LocalFree(pSD);
    } else {
        dir_ok = CreateDirectoryW(path, NULL);
        last_err = dir_ok ? 0 : GetLastError();
    }
    if (dir_ok) {
        if (created_out != NULL) {
            *created_out = TRUE;
        }
    } else if (last_err != ERROR_ALREADY_EXISTS) {
        return FALSE;
    }
    attr = GetFileAttributesW(path);
    if (attr == INVALID_FILE_ATTRIBUTES) {
        return FALSE;
    }
    if ((attr & FILE_ATTRIBUTE_DIRECTORY) == 0) {
        return FALSE;
    }
    if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
        return FALSE;
    }
    return TRUE;
}

static BOOL ensure_dir_no_reparse(const wchar_t *path, BOOL *created_out) {
    return ensure_dir_no_reparse_with_sddl(path, NULL, created_out);
}

static BOOL file_exists_no_reparse(const wchar_t *path) {
    DWORD attr = GetFileAttributesW(path);
    return (attr != INVALID_FILE_ATTRIBUTES) &&
           ((attr & FILE_ATTRIBUTE_DIRECTORY) == 0) &&
           ((attr & FILE_ATTRIBUTE_REPARSE_POINT) == 0);
}

static BOOL dir_exists_no_reparse(const wchar_t *path) {
    DWORD attr = GetFileAttributesW(path);
    return (attr != INVALID_FILE_ATTRIBUTES) &&
           ((attr & FILE_ATTRIBUTE_DIRECTORY) != 0) &&
           ((attr & FILE_ATTRIBUTE_REPARSE_POINT) == 0);
}

static BOOL set_env_required(const wchar_t *name, const wchar_t *value) {
    return SetEnvironmentVariableW(name, value);
}

static void set_env_if_unset(const wchar_t *name, const wchar_t *value) {
    wchar_t probe[2];
    if (GetEnvironmentVariableW(name, probe, 2) == 0 && GetLastError() == ERROR_ENVVAR_NOT_FOUND) {
        (void)SetEnvironmentVariableW(name, value);
    }
}

static BOOL path_join(wchar_t *out, size_t cap, const wchar_t *base, const wchar_t *rel) {
    int n;
    size_t blen;
    if (out == NULL || base == NULL || rel == NULL || cap == 0 || rel[0] == L'\0') {
        return FALSE;
    }
    blen = wcslen(base);
    if (blen > 0 && (base[blen - 1] == L'\\' || base[blen - 1] == L'/')) {
        n = _snwprintf(out, cap, L"%ls%ls", base, rel);
    } else {
        n = _snwprintf(out, cap, L"%ls\\%ls", base, rel);
    }
    out[cap - 1] = L'\0';
    if (n < 0 || (size_t)n >= cap) {
        out[0] = L'\0';
        return FALSE;
    }
    return TRUE;
}

static BOOL append_wchar(wchar_t *buf, size_t cap, size_t *pos, wchar_t ch) {
    if (buf == NULL || pos == NULL || cap == 0 || *pos >= cap - 1) {
        return FALSE;
    }
    buf[*pos] = ch;
    (*pos)++;
    buf[*pos] = L'\0';
    return TRUE;
}

static BOOL append_raw(wchar_t *buf, size_t cap, size_t *pos, const wchar_t *src) {
    size_t i;
    if (src == NULL) {
        return FALSE;
    }
    for (i = 0; src[i] != L'\0'; ++i) {
        if (!append_wchar(buf, cap, pos, src[i])) {
            return FALSE;
        }
    }
    return TRUE;
}

/*
 * Append a Windows CommandLineToArgvW-compliant quoted argument:
 *   - Doubles backslashes immediately preceding an embedded quote and escapes quote as \".
 *   - Doubles trailing backslashes immediately preceding the closing quote.
 */
static BOOL append_quoted_arg(wchar_t *buf, size_t cap, size_t *pos, const wchar_t *arg) {
    size_t i = 0;
    size_t backslashes = 0;

    if (arg == NULL || !append_wchar(buf, cap, pos, L'"')) {
        return FALSE;
    }
    while (arg[i] != L'\0') {
        if (arg[i] == L'\\') {
            backslashes++;
        } else if (arg[i] == L'"') {
            size_t b;
            for (b = 0; b < (backslashes * 2) + 1; ++b) {
                if (!append_wchar(buf, cap, pos, L'\\')) {
                    return FALSE;
                }
            }
            backslashes = 0;
            if (!append_wchar(buf, cap, pos, L'"')) {
                return FALSE;
            }
        } else {
            size_t b;
            for (b = 0; b < backslashes; ++b) {
                if (!append_wchar(buf, cap, pos, L'\\')) {
                    return FALSE;
                }
            }
            backslashes = 0;
            if (!append_wchar(buf, cap, pos, arg[i])) {
                return FALSE;
            }
        }
        i++;
    }
    while (backslashes > 0) {
        if (!append_wchar(buf, cap, pos, L'\\') || !append_wchar(buf, cap, pos, L'\\')) {
            return FALSE;
        }
        backslashes--;
    }
    return append_wchar(buf, cap, pos, L'"');
}

/* Retrieve current process user SID bytes and validated string form. */
static BOOL get_current_user_sid(
    BYTE sid_buf[SECURITY_MAX_SID_SIZE],
    wchar_t *sid_str_out,
    size_t sid_str_cap
) {
    HANDLE hToken = NULL;
    DWORD needed = 0;
    TOKEN_USER *tu = NULL;
    DWORD sid_len;
    LPWSTR conv = NULL;
    BOOL ok = FALSE;

    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &hToken)) {
        return FALSE;
    }
    (void)GetTokenInformation(hToken, TokenUser, NULL, 0, &needed);
    if (needed == 0 || GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        CloseHandle(hToken);
        return FALSE;
    }
    tu = (TOKEN_USER *)malloc(needed);
    if (tu == NULL) {
        CloseHandle(hToken);
        return FALSE;
    }
    if (!GetTokenInformation(hToken, TokenUser, tu, needed, &needed) || tu->User.Sid == NULL) {
        free(tu);
        CloseHandle(hToken);
        return FALSE;
    }
    sid_len = GetLengthSid(tu->User.Sid);
    if (sid_len == 0 || sid_len > SECURITY_MAX_SID_SIZE ||
        !CopySid(SECURITY_MAX_SID_SIZE, (PSID)sid_buf, tu->User.Sid)) {
        free(tu);
        CloseHandle(hToken);
        return FALSE;
    }
    if (ConvertSidToStringSidW((PSID)sid_buf, &conv) && conv != NULL) {
        if (is_valid_sid_string(conv) && wcslen(conv) < sid_str_cap) {
            wcscpy(sid_str_out, conv);
            ok = TRUE;
        }
        LocalFree(conv);
    }
    free(tu);
    CloseHandle(hToken);
    return ok;
}

static BOOL verify_private_dacl(const wchar_t *path, PSID user_sid) {
    PSID pOwner = NULL;
    PACL pDacl = NULL;
    PSECURITY_DESCRIPTOR pSD = NULL;
    BYTE sys_sid[SECURITY_MAX_SID_SIZE];
    BYTE adm_sid[SECURITY_MAX_SID_SIZE];
    DWORD cb_sys = sizeof(sys_sid);
    DWORD cb_adm = sizeof(adm_sid);
    SECURITY_DESCRIPTOR_CONTROL ctrl = 0;
    DWORD rev = 0;
    ACL_SIZE_INFORMATION acl_info;
    DWORD idx;
    BOOL user_has_full = FALSE;
    BOOL ok = FALSE;

    if (is_reparse_point(path)) {
        return FALSE;
    }
    if (!CreateWellKnownSid(WinLocalSystemSid, NULL, (PSID)sys_sid, &cb_sys) ||
        !CreateWellKnownSid(WinBuiltinAdministratorsSid, NULL, (PSID)adm_sid, &cb_adm)) {
        return FALSE;
    }
    if (GetNamedSecurityInfoW(
            path,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &pOwner,
            NULL,
            &pDacl,
            NULL,
            &pSD) != ERROR_SUCCESS) {
        return FALSE;
    }

    if (pOwner == NULL || pDacl == NULL) {
        goto cleanup;
    }
    /* Block peer-user pre-creation squatting attacks on C:\DIBIXData\u_<hash>. */
    if (!EqualSid(pOwner, user_sid) &&
        !EqualSid(pOwner, (PSID)sys_sid) &&
        !EqualSid(pOwner, (PSID)adm_sid)) {
        goto cleanup;
    }
    if (!GetSecurityDescriptorControl(pSD, &ctrl, &rev) ||
        (ctrl & SE_DACL_PROTECTED) == 0) {
        goto cleanup;
    }
    if (!GetAclInformation(pDacl, &acl_info, sizeof(acl_info), AclSizeInformation) ||
        acl_info.AceCount == 0) {
        goto cleanup;
    }

    for (idx = 0; idx < acl_info.AceCount; ++idx) {
        LPVOID pAce = NULL;
        PACE_HEADER hdr;
        PACCESS_ALLOWED_ACE allow;
        PSID trustee;

        if (!GetAce(pDacl, idx, &pAce) || pAce == NULL) {
            goto cleanup;
        }
        hdr = (PACE_HEADER)pAce;
        if (hdr->AceType != ACCESS_ALLOWED_ACE_TYPE ||
            hdr->AceSize < sizeof(ACCESS_ALLOWED_ACE)) {
            goto cleanup;
        }
        allow = (PACCESS_ALLOWED_ACE)pAce;
        trustee = (PSID)(&allow->SidStart);
        if (!IsValidSid(trustee)) {
            goto cleanup;
        }
        if (!EqualSid(trustee, user_sid) &&
            !EqualSid(trustee, (PSID)sys_sid) &&
            !EqualSid(trustee, (PSID)adm_sid)) {
            goto cleanup;
        }
        if (EqualSid(trustee, user_sid) &&
            (((allow->Mask & FILE_ALL_ACCESS) == FILE_ALL_ACCESS) ||
             ((allow->Mask & GENERIC_ALL) == GENERIC_ALL)) &&
            ((hdr->AceFlags & (OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE)) ==
             (OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE)) &&
            ((hdr->AceFlags & INHERIT_ONLY_ACE) == 0)) {
            user_has_full = TRUE;
        }
    }

    ok = user_has_full;

cleanup:
    if (pSD != NULL) {
        LocalFree(pSD);
    }
    return ok;
}

static BOOL verify_shared_data_root_dacl(const wchar_t *path, PSID user_sid) {
    PSID pOwner = NULL;
    PACL pDacl = NULL;
    PSECURITY_DESCRIPTOR pSD = NULL;
    BYTE sys_sid[SECURITY_MAX_SID_SIZE];
    BYTE adm_sid[SECURITY_MAX_SID_SIZE];
    BYTE bu_sid[SECURITY_MAX_SID_SIZE];
    DWORD cb_sys = sizeof(sys_sid);
    DWORD cb_adm = sizeof(adm_sid);
    DWORD cb_bu = sizeof(bu_sid);
    SECURITY_DESCRIPTOR_CONTROL ctrl = 0;
    DWORD rev = 0;
    ACL_SIZE_INFORMATION acl_info;
    DWORD idx;
    const DWORD forbidden_bu_mask =
        FILE_ADD_FILE |
        FILE_DELETE_CHILD |
        FILE_WRITE_EA |
        FILE_WRITE_ATTRIBUTES |
        DELETE |
        WRITE_DAC |
        WRITE_OWNER |
        GENERIC_WRITE |
        GENERIC_ALL;
    BOOL ok = FALSE;

    if (is_reparse_point(path)) {
        return FALSE;
    }
    if (!CreateWellKnownSid(WinLocalSystemSid, NULL, (PSID)sys_sid, &cb_sys) ||
        !CreateWellKnownSid(WinBuiltinAdministratorsSid, NULL, (PSID)adm_sid, &cb_adm) ||
        !CreateWellKnownSid(WinBuiltinUsersSid, NULL, (PSID)bu_sid, &cb_bu)) {
        return FALSE;
    }
    if (GetNamedSecurityInfoW(
            path,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &pOwner,
            NULL,
            &pDacl,
            NULL,
            &pSD) != ERROR_SUCCESS) {
        return FALSE;
    }
    if (pOwner == NULL || pDacl == NULL) {
        goto cleanup;
    }
    if (!EqualSid(pOwner, user_sid) &&
        !EqualSid(pOwner, (PSID)sys_sid) &&
        !EqualSid(pOwner, (PSID)adm_sid)) {
        goto cleanup;
    }
    if (!GetSecurityDescriptorControl(pSD, &ctrl, &rev) ||
        (ctrl & SE_DACL_PROTECTED) == 0) {
        goto cleanup;
    }
    if (!GetAclInformation(pDacl, &acl_info, sizeof(acl_info), AclSizeInformation) ||
        acl_info.AceCount == 0) {
        goto cleanup;
    }
    for (idx = 0; idx < acl_info.AceCount; ++idx) {
        LPVOID pAce = NULL;
        PACE_HEADER hdr;
        PACCESS_ALLOWED_ACE allow;
        PSID trustee;

        if (!GetAce(pDacl, idx, &pAce) || pAce == NULL) {
            goto cleanup;
        }
        hdr = (PACE_HEADER)pAce;
        if (hdr->AceType != ACCESS_ALLOWED_ACE_TYPE ||
            hdr->AceSize < sizeof(ACCESS_ALLOWED_ACE)) {
            goto cleanup;
        }
        allow = (PACCESS_ALLOWED_ACE)pAce;
        trustee = (PSID)(&allow->SidStart);
        if (!IsValidSid(trustee)) {
            goto cleanup;
        }
        if (EqualSid(trustee, (PSID)sys_sid) || EqualSid(trustee, (PSID)adm_sid)) {
            continue;
        }
        if (EqualSid(trustee, (PSID)bu_sid)) {
            if ((hdr->AceFlags & (OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE | INHERIT_ONLY_ACE)) != 0) {
                goto cleanup;
            }
            if ((allow->Mask & forbidden_bu_mask) != 0) {
                goto cleanup;
            }
            continue;
        }
        goto cleanup;
    }
    ok = TRUE;

cleanup:
    if (pSD != NULL) {
        LocalFree(pSD);
    }
    return ok;
}

static BOOL run_icacls_command(const wchar_t *path, const wchar_t *grant_args) {
    wchar_t sys_dir[DIBIX_MAX_PATH_BUF];
    wchar_t icacls_exe[DIBIX_MAX_PATH_BUF];
    wchar_t cmd_line[DIBIX_MAX_PATH_BUF + 512];
    size_t pos = 0;
    UINT sys_len;
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    DWORD wait_rc;
    DWORD exit_code = 1;

    if (!is_ascii_safe_path(path) || grant_args == NULL) {
        return FALSE;
    }
    sys_len = GetSystemDirectoryW(sys_dir, DIBIX_MAX_PATH_BUF);
    if (sys_len == 0 || sys_len >= DIBIX_MAX_PATH_BUF - 1) {
        return FALSE;
    }
    sys_dir[sys_len] = L'\0';
    if (!path_join(icacls_exe, DIBIX_MAX_PATH_BUF, sys_dir, L"icacls.exe") ||
        !file_exists_no_reparse(icacls_exe)) {
        return FALSE;
    }

    cmd_line[0] = L'\0';
    if (!append_quoted_arg(cmd_line, sizeof(cmd_line) / sizeof(cmd_line[0]), &pos, icacls_exe) ||
        !append_raw(cmd_line, sizeof(cmd_line) / sizeof(cmd_line[0]), &pos, L" ") ||
        !append_quoted_arg(cmd_line, sizeof(cmd_line) / sizeof(cmd_line[0]), &pos, path) ||
        !append_raw(cmd_line, sizeof(cmd_line) / sizeof(cmd_line[0]), &pos, L" /inheritance:r /grant:r ") ||
        !append_raw(cmd_line, sizeof(cmd_line) / sizeof(cmd_line[0]), &pos, grant_args)) {
        return FALSE;
    }

    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    ZeroMemory(&pi, sizeof(pi));

    if (!CreateProcessW(
            icacls_exe,
            cmd_line,
            NULL,
            NULL,
            FALSE,
            CREATE_NO_WINDOW,
            NULL,
            sys_dir,
            &si,
            &pi)) {
        return FALSE;
    }
    wait_rc = WaitForSingleObject(pi.hProcess, DIBIX_ICACLS_TIMEOUT);
    if (wait_rc != WAIT_OBJECT_0) {
        (void)TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return FALSE;
    }
    if (!GetExitCodeProcess(pi.hProcess, &exit_code)) {
        exit_code = 1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return exit_code == 0;
}

static BOOL apply_private_dacl_with_icacls(const wchar_t *path, const wchar_t *sid_str) {
    wchar_t grant_args[320];
    int n;

    if (!is_valid_sid_string(sid_str)) {
        return FALSE;
    }
    n = _snwprintf(
        grant_args,
        sizeof(grant_args) / sizeof(grant_args[0]),
        L"\"*%ls\":(OI)(CI)F \"*S-1-5-18\":(OI)(CI)F \"*S-1-5-32-544\":(OI)(CI)F",
        sid_str
    );
    grant_args[(sizeof(grant_args) / sizeof(grant_args[0])) - 1] = L'\0';
    if (n <= 0 || (size_t)n >= (sizeof(grant_args) / sizeof(grant_args[0]))) {
        return FALSE;
    }
    return run_icacls_command(path, grant_args);
}

static BOOL apply_shared_data_root_dacl_with_icacls(const wchar_t *path) {
    return run_icacls_command(
        path,
        L"\"*S-1-5-18\":(OI)(CI)F \"*S-1-5-32-544\":(OI)(CI)F \"*S-1-5-32-545\":(RX,AD)"
    );
}

static BOOL ensure_private_subdir(
    const wchar_t *path,
    PSID user_sid,
    const wchar_t *sid_str,
    const wchar_t *user_sddl
) {
    BOOL created = FALSE;
    if (!ensure_dir_no_reparse_with_sddl(path, user_sddl, &created)) {
        return FALSE;
    }
    if (created || !verify_private_dacl(path, user_sid)) {
        if (!apply_private_dacl_with_icacls(path, sid_str)) {
            return FALSE;
        }
        if (!verify_private_dacl(path, user_sid)) {
            return FALSE;
        }
    }
    return TRUE;
}

static BOOL ensure_non_ascii_data_root(
    wchar_t *out,
    size_t cap,
    BYTE user_sid_out[SECURITY_MAX_SID_SIZE],
    wchar_t *sid_str_out,
    size_t sid_str_cap,
    wchar_t *user_sddl_out,
    size_t user_sddl_cap
) {
    char sid_ascii[200];
    uint8_t digest[32];
    wchar_t user_bucket[32];
    size_t i;
    size_t slen;
    BOOL root_created = FALSE;
    BOOL user_created = FALSE;

    if (!get_current_user_sid(user_sid_out, sid_str_out, sid_str_cap)) {
        return FALSE;
    }
    if (!build_user_sddl(sid_str_out, user_sddl_out, user_sddl_cap)) {
        return FALSE;
    }
    slen = wcslen(sid_str_out);
    if (slen == 0 || slen >= sizeof(sid_ascii)) {
        return FALSE;
    }
    for (i = 0; i < slen; ++i) {
        sid_ascii[i] = (char)sid_str_out[i];
    }
    sid_ascii[slen] = '\0';

    dibix_sha256((const uint8_t *)sid_ascii, slen, digest);
    if (_snwprintf(user_bucket, sizeof(user_bucket) / sizeof(user_bucket[0]),
                   L"u_%02x%02x%02x%02x%02x%02x",
                   (unsigned)digest[0], (unsigned)digest[1], (unsigned)digest[2],
                   (unsigned)digest[3], (unsigned)digest[4], (unsigned)digest[5]) < 0) {
        return FALSE;
    }
    user_bucket[(sizeof(user_bucket) / sizeof(user_bucket[0])) - 1] = L'\0';

    /* Create C:\DIBIXData atomically with protected DACL (no Authenticated Users Modify). */
    if (!ensure_dir_no_reparse_with_sddl(DIBIX_SHARED_DATA_ROOT, kSharedDataRootSddl, &root_created)) {
        return FALSE;
    }
    if (!verify_shared_data_root_dacl(DIBIX_SHARED_DATA_ROOT, (PSID)user_sid_out)) {
        if (!apply_shared_data_root_dacl_with_icacls(DIBIX_SHARED_DATA_ROOT)) {
            return FALSE;
        }
        if (!verify_shared_data_root_dacl(DIBIX_SHARED_DATA_ROOT, (PSID)user_sid_out)) {
            return FALSE;
        }
    }
    (void)root_created;

    if (!path_join(out, cap, DIBIX_SHARED_DATA_ROOT, user_bucket)) {
        return FALSE;
    }
    if (!is_ascii_safe_path(out) ||
        !ensure_dir_no_reparse_with_sddl(out, user_sddl_out, &user_created)) {
        return FALSE;
    }
    /* Keep icacls + GetNamedSecurityInfoW verification as defense-in-depth after atomic SDDL create. */
    if (user_created || !verify_private_dacl(out, (PSID)user_sid_out)) {
        if (!apply_private_dacl_with_icacls(out, sid_str_out)) {
            return FALSE;
        }
        if (!verify_private_dacl(out, (PSID)user_sid_out)) {
            return FALSE;
        }
    }
    return TRUE;
}

static void clear_dir_contents(const wchar_t *dir, int depth) {
    wchar_t pattern[DIBIX_MAX_PATH_BUF];
    WIN32_FIND_DATAW fd;
    HANDLE hFind;

    if (depth > DIBIX_MAX_TMP_DEPTH || !dir_exists_no_reparse(dir)) {
        return;
    }
    if (!path_join(pattern, DIBIX_MAX_PATH_BUF, dir, L"*")) {
        return;
    }
    hFind = FindFirstFileW(pattern, &fd);
    if (hFind == INVALID_HANDLE_VALUE) {
        return;
    }
    do {
        wchar_t child[DIBIX_MAX_PATH_BUF];
        if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) {
            continue;
        }
        /* Never follow or traverse symlinks/junctions inside tmp. */
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            continue;
        }
        if (!path_join(child, DIBIX_MAX_PATH_BUF, dir, fd.cFileName)) {
            continue;
        }
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            clear_dir_contents(child, depth + 1);
            (void)RemoveDirectoryW(child);
        } else {
            if ((fd.dwFileAttributes & FILE_ATTRIBUTE_READONLY) != 0) {
                (void)SetFileAttributesW(child, fd.dwFileAttributes & ~FILE_ATTRIBUTE_READONLY);
            }
            (void)DeleteFileW(child);
        }
    } while (FindNextFileW(hFind, &fd));
    FindClose(hFind);
}

/* Parse per-instance temp folder name "p_<pid>_<ticks>" strictly. */
static BOOL parse_tmp_instance_pid(const wchar_t *name, DWORD *pid_out) {
    size_t i = 2;
    size_t digits = 0;
    uint64_t val = 0;
    size_t tail = 0;

    if (name == NULL || pid_out == NULL || name[0] != L'p' || name[1] != L'_') {
        return FALSE;
    }
    while (name[i] >= L'0' && name[i] <= L'9') {
        val = (val * 10u) + (uint64_t)(name[i] - L'0');
        digits++;
        if (digits > 10 || val > 0xFFFFFFFFULL) {
            return FALSE;
        }
        i++;
    }
    if (digits == 0 || val == 0 || name[i] != L'_') {
        return FALSE;
    }
    i++;
    while (name[i] != L'\0') {
        wchar_t ch = name[i];
        BOOL is_alnum = (ch >= L'0' && ch <= L'9') ||
                        (ch >= L'a' && ch <= L'f') ||
                        (ch >= L'A' && ch <= L'F');
        if (!is_alnum || tail >= 32) {
            return FALSE;
        }
        tail++;
        i++;
    }
    if (tail == 0) {
        return FALSE;
    }
    *pid_out = (DWORD)val;
    return TRUE;
}

/* Fail safe: return TRUE (alive/unknown) whenever process existence cannot be disproved. */
static BOOL is_process_pid_alive(DWORD pid) {
    HANDLE hProc;
    DWORD exit_code = 0;
    DWORD err;
    BOOL ok;

    if (pid == 0 || pid == GetCurrentProcessId()) {
        return TRUE;
    }
    hProc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
    if (hProc == NULL) {
        err = GetLastError();
        if (err == ERROR_INVALID_PARAMETER) {
            return FALSE;
        }
        return TRUE;
    }
    ok = GetExitCodeProcess(hProc, &exit_code);
    CloseHandle(hProc);
    if (!ok) {
        return TRUE;
    }
    return exit_code == STILL_ACTIVE;
}

static void reap_stale_instance_tmp_dirs(const wchar_t *tmp_root, DWORD self_pid) {
    wchar_t pattern[DIBIX_MAX_PATH_BUF];
    WIN32_FIND_DATAW fd;
    HANDLE hFind;

    if (!dir_exists_no_reparse(tmp_root) ||
        !path_join(pattern, DIBIX_MAX_PATH_BUF, tmp_root, L"p_*")) {
        return;
    }
    hFind = FindFirstFileW(pattern, &fd);
    if (hFind == INVALID_HANDLE_VALUE) {
        return;
    }
    do {
        DWORD pid = 0;
        wchar_t child[DIBIX_MAX_PATH_BUF];
        if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) {
            continue;
        }
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0 ||
            (fd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
            continue;
        }
        if (!parse_tmp_instance_pid(fd.cFileName, &pid) || pid == self_pid) {
            continue;
        }
        if (is_process_pid_alive(pid)) {
            continue;
        }
        if (!path_join(child, DIBIX_MAX_PATH_BUF, tmp_root, fd.cFileName) ||
            is_reparse_point(child)) {
            continue;
        }
        clear_dir_contents(child, 0);
        (void)RemoveDirectoryW(child);
    } while (FindNextFileW(hFind, &fd));
    FindClose(hFind);
}

static BOOL create_instance_tmp_dir(
    const wchar_t *tmp_root,
    BOOL is_shared_data_root,
    PSID user_sid,
    const wchar_t *sid_str,
    const wchar_t *user_sddl,
    wchar_t *out,
    size_t cap
) {
    DWORD self_pid = GetCurrentProcessId();
    ULONGLONG base_ticks = GetTickCount64();
    int attempt;

    if (!dir_exists_no_reparse(tmp_root) || out == NULL || cap < 32) {
        return FALSE;
    }
    for (attempt = 0; attempt < DIBIX_MAX_TMP_TRIES; ++attempt) {
        ULONGLONG ticks = base_ticks + (ULONGLONG)attempt;
        unsigned long hi = (unsigned long)(ticks >> 32);
        unsigned long lo = (unsigned long)(ticks & 0xFFFFFFFFUL);
        wchar_t name[96];
        int n;
        BOOL created = FALSE;
        SECURITY_ATTRIBUTES sa;
        PSECURITY_DESCRIPTOR pSD = NULL;
        DWORD last_err = 0;

        n = _snwprintf(name, sizeof(name) / sizeof(name[0]), L"p_%lu_%08lx%08lx", (unsigned long)self_pid, hi, lo);
        name[(sizeof(name) / sizeof(name[0])) - 1] = L'\0';
        if (n <= 0 || (size_t)n >= (sizeof(name) / sizeof(name[0]))) {
            return FALSE;
        }
        if (!path_join(out, cap, tmp_root, name)) {
            return FALSE;
        }
        if (is_shared_data_root) {
            if (!create_security_attrs_from_sddl(user_sddl, &sa, &pSD)) {
                return FALSE;
            }
            created = CreateDirectoryW(out, &sa);
            last_err = created ? 0 : GetLastError();
            LocalFree(pSD);
        } else {
            created = CreateDirectoryW(out, NULL);
            last_err = created ? 0 : GetLastError();
        }
        if (!created) {
            if (last_err == ERROR_ALREADY_EXISTS) {
                continue;
            }
            return FALSE;
        }
        if (!dir_exists_no_reparse(out)) {
            return FALSE;
        }
        if (is_shared_data_root && !verify_private_dacl(out, user_sid)) {
            if (!apply_private_dacl_with_icacls(out, sid_str) ||
                !verify_private_dacl(out, user_sid)) {
                (void)RemoveDirectoryW(out);
                return FALSE;
            }
        }
        return TRUE;
    }
    return FALSE;
}

static void cleanup_instance_tmp(BOOL created, const wchar_t *instance_tmp_dir) {
    if (created && instance_tmp_dir != NULL && dir_exists_no_reparse(instance_tmp_dir)) {
        clear_dir_contents(instance_tmp_dir, 0);
        (void)RemoveDirectoryW(instance_tmp_dir);
    }
}

static int compare_wstr_names(const void *a, const void *b) {
    const wchar_t *const *sa = (const wchar_t *const *)a;
    const wchar_t *const *sb = (const wchar_t *const *)b;
    return wcscmp(*sa, *sb);
}

static void rotate_launch_logs(const wchar_t *logs_dir) {
    wchar_t pattern[DIBIX_MAX_PATH_BUF];
    WIN32_FIND_DATAW fd;
    HANDLE hFind;
    wchar_t **names = NULL;
    size_t count = 0;
    size_t cap = 0;
    size_t i;

    if (!dir_exists_no_reparse(logs_dir) ||
        !path_join(pattern, DIBIX_MAX_PATH_BUF, logs_dir, L"launch_*.log")) {
        return;
    }
    hFind = FindFirstFileW(pattern, &fd);
    if (hFind == INVALID_HANDLE_VALUE) {
        return;
    }
    do {
        if ((fd.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) == 0 &&
            count < DIBIX_MAX_SCAN_LOGS) {
            size_t flen = wcslen(fd.cFileName);
            wchar_t *copy;
            if (count == cap) {
                size_t new_cap = (cap == 0) ? 64 : (cap * 2);
                wchar_t **tmp;
                if (new_cap > DIBIX_MAX_SCAN_LOGS) {
                    new_cap = DIBIX_MAX_SCAN_LOGS;
                }
                tmp = (wchar_t **)realloc(names, new_cap * sizeof(wchar_t *));
                if (tmp == NULL) {
                    break;
                }
                names = tmp;
                cap = new_cap;
            }
            copy = (wchar_t *)malloc((flen + 1) * sizeof(wchar_t));
            if (copy == NULL) {
                break;
            }
            wcscpy(copy, fd.cFileName);
            names[count++] = copy;
        }
    } while (FindNextFileW(hFind, &fd));
    FindClose(hFind);

    if (count >= DIBIX_MAX_LOG_FILES) {
        qsort(names, count, sizeof(names[0]), compare_wstr_names);
        for (i = 0; i + (DIBIX_MAX_LOG_FILES - 1) < count; ++i) {
            wchar_t victim[DIBIX_MAX_PATH_BUF];
            if (path_join(victim, DIBIX_MAX_PATH_BUF, logs_dir, names[i]) &&
                !is_reparse_point(victim)) {
                (void)DeleteFileW(victim);
            }
        }
    }

    for (i = 0; i < count; ++i) {
        free(names[i]);
    }
    free(names);
}

static HANDLE open_launch_log(const wchar_t *logs_dir, wchar_t *log_path_out, size_t cap) {
    SYSTEMTIME st;
    SECURITY_ATTRIBUTES sa;
    int attempt;

    if (!dir_exists_no_reparse(logs_dir)) {
        return INVALID_HANDLE_VALUE;
    }
    GetLocalTime(&st);
    ZeroMemory(&sa, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    for (attempt = 0; attempt < 20; ++attempt) {
        wchar_t fname[96];
        int n;
        HANDLE h;
        if (attempt == 0) {
            n = _snwprintf(fname, sizeof(fname) / sizeof(fname[0]),
                           L"launch_%04u%02u%02u_%02u%02u%02u.log",
                           (unsigned)st.wYear, (unsigned)st.wMonth, (unsigned)st.wDay,
                           (unsigned)st.wHour, (unsigned)st.wMinute, (unsigned)st.wSecond);
        } else {
            n = _snwprintf(fname, sizeof(fname) / sizeof(fname[0]),
                           L"launch_%04u%02u%02u_%02u%02u%02u_%02d.log",
                           (unsigned)st.wYear, (unsigned)st.wMonth, (unsigned)st.wDay,
                           (unsigned)st.wHour, (unsigned)st.wMinute, (unsigned)st.wSecond,
                           attempt);
        }
        fname[(sizeof(fname) / sizeof(fname[0])) - 1] = L'\0';
        if (n < 0 || (size_t)n >= (sizeof(fname) / sizeof(fname[0]))) {
            return INVALID_HANDLE_VALUE;
        }
        if (!path_join(log_path_out, cap, logs_dir, fname)) {
            return INVALID_HANDLE_VALUE;
        }
        h = CreateFileW(
            log_path_out,
            GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            &sa,
            CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL,
            NULL
        );
        if (h != INVALID_HANDLE_VALUE) {
            return h;
        }
        if (GetLastError() != ERROR_FILE_EXISTS) {
            break;
        }
    }
    return INVALID_HANDLE_VALUE;
}

static void write_log_ascii(HANDLE hLog, const char *text) {
    DWORD written = 0;
    if (hLog == NULL || hLog == INVALID_HANDLE_VALUE || text == NULL) {
        return;
    }
    (void)WriteFile(hLog, text, (DWORD)strlen(text), &written, NULL);
}

static void show_error_box(BOOL suppress_ui, const wchar_t *fixed_message) {
    if (!suppress_ui) {
        (void)MessageBoxW(NULL, fixed_message, DIBIX_APP_TITLE, MB_OK | MB_ICONERROR);
    }
}

/* Strictly accept only --mode demo|clinic and --headless-smoke (R-PKG2-9, R-PKG2-13). */
static BOOL parse_strict_cli_args(
    int argc,
    LPWSTR *argv,
    const wchar_t **mode_out,
    BOOL *headless_out,
    BOOL *suppress_ui_io
) {
    int i;
    BOOL mode_seen = FALSE;
    BOOL headless_seen = FALSE;
    BOOL valid = TRUE;

    *mode_out = L"clinic";
    *headless_out = FALSE;

    for (i = 1; i < argc; ++i) {
        if (!is_safe_cli_arg(argv[i])) {
            valid = FALSE;
            continue;
        }
        if (wcscmp(argv[i], L"--headless-smoke") == 0) {
            *suppress_ui_io = TRUE;
            if (headless_seen) {
                valid = FALSE;
            } else {
                headless_seen = TRUE;
                *headless_out = TRUE;
            }
        } else if (wcscmp(argv[i], L"--mode") == 0) {
            if (mode_seen || (i + 1) >= argc) {
                valid = FALSE;
            } else {
                ++i;
                if (!is_safe_cli_arg(argv[i])) {
                    valid = FALSE;
                } else if (wcscmp(argv[i], L"clinic") == 0) {
                    *mode_out = L"clinic";
                    mode_seen = TRUE;
                } else if (wcscmp(argv[i], L"demo") == 0) {
                    *mode_out = L"demo";
                    mode_seen = TRUE;
                } else {
                    valid = FALSE;
                }
            }
        } else {
            valid = FALSE;
        }
    }
    return valid;
}

int WINAPI wWinMain(
    HINSTANCE hInstance,
    HINSTANCE hPrevInstance,
    PWSTR lpCmdLine,
    int nCmdShow
) {
    int argc = 0;
    LPWSTR *argv = NULL;
    BOOL suppress_ui = FALSE;
    BOOL headless_smoke = FALSE;
    const wchar_t *launch_mode = L"clinic";
    BOOL args_valid = TRUE;
    int i;
    wchar_t no_mb_env[8];

    wchar_t app_dir[DIBIX_MAX_PATH_BUF];
    wchar_t local_appdata[DIBIX_MAX_PATH_BUF];
    wchar_t data_root[DIBIX_MAX_PATH_BUF];
    wchar_t logs_dir[DIBIX_MAX_PATH_BUF];
    wchar_t cases_dir[DIBIX_MAX_PATH_BUF];
    wchar_t config_dir[DIBIX_MAX_PATH_BUF];
    wchar_t reports_dir[DIBIX_MAX_PATH_BUF];
    wchar_t seg_dir[DIBIX_MAX_PATH_BUF];
    wchar_t tmp_dir[DIBIX_MAX_PATH_BUF];
    wchar_t cache_dir[DIBIX_MAX_PATH_BUF];
    wchar_t instance_tmp_dir[DIBIX_MAX_PATH_BUF];
    BOOL is_shared_data_root = FALSE;
    BOOL instance_tmp_created = FALSE;
    BYTE user_sid[SECURITY_MAX_SID_SIZE];
    wchar_t sid_str[200];
    wchar_t user_sddl[256];
    wchar_t catalog_file[DIBIX_MAX_PATH_BUF];
    wchar_t unlock_file[DIBIX_MAX_PATH_BUF];
    wchar_t price_file[DIBIX_MAX_PATH_BUF];
    wchar_t slicer_runtime_dir[DIBIX_MAX_PATH_BUF];
    wchar_t slicer_exe[DIBIX_MAX_PATH_BUF];
    wchar_t slicer_base_dir[DIBIX_MAX_PATH_BUF];
    wchar_t module_dir[DIBIX_MAX_PATH_BUF];
    wchar_t scripts_dir[DIBIX_MAX_PATH_BUF];
    wchar_t launch_script[DIBIX_MAX_PATH_BUF];
    wchar_t log_file[DIBIX_MAX_PATH_BUF];

    wchar_t *cmd_line = NULL;
    size_t cmd_pos = 0;
    HANDLE hLog = INVALID_HANDLE_VALUE;
    HANDLE hNullIn = INVALID_HANDLE_VALUE;
    HANDLE inherit_handles[2];
    DWORD inherit_count = 0;
    SECURITY_ATTRIBUTES sa_in;
    STARTUPINFOEXW siex;
    SIZE_T attr_size = 0;
    LPPROC_THREAD_ATTRIBUTE_LIST attr_list = NULL;
    BOOL has_attr_list = FALSE;
    DWORD creation_flags = CREATE_NO_WINDOW;
    PROCESS_INFORMATION pi;
    DWORD exit_code = 1;
    char log_buf[256];

    (void)hInstance;
    (void)hPrevInstance;
    (void)lpCmdLine;
    (void)nCmdShow;

    /* R-PKG2-9: Restrict dynamic DLL search strictly to System32 before any other call. */
    if (!SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32)) {
        return 1;
    }

    set_app_user_model_id();

    if (GetEnvironmentVariableW(L"DIBIX_NO_MESSAGEBOX", no_mb_env, 8) > 0 &&
        wcscmp(no_mb_env, L"1") == 0) {
        suppress_ui = TRUE;
    }

    argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv == NULL) {
        show_error_box(suppress_ui, kErrInvalidArgs);
        return 2;
    }

    args_valid = parse_strict_cli_args(argc, argv, &launch_mode, &headless_smoke, &suppress_ui);

    if (!get_app_dir(app_dir, DIBIX_MAX_PATH_BUF) ||
        !is_ascii_safe_path(app_dir) ||
        !dir_exists_no_reparse(app_dir)) {
        LocalFree(argv);
        show_error_box(suppress_ui, kErrBadInstallPath);
        return 1;
    }

    if (!get_local_appdata_dir(local_appdata, DIBIX_MAX_PATH_BUF)) {
        LocalFree(argv);
        show_error_box(suppress_ui, kErrDataAcl);
        return 5;
    }

    ZeroMemory(user_sid, sizeof(user_sid));
    sid_str[0] = L'\0';
    user_sddl[0] = L'\0';
    instance_tmp_dir[0] = L'\0';

    /* R-PKG2-1/2/3: ASCII %LOCALAPPDATA%\DIBIXStudio OR ACL-locked C:\DIBIXData\u_<12hex>. */
    if (is_ascii_safe_path(local_appdata)) {
        if (!path_join(data_root, DIBIX_MAX_PATH_BUF, local_appdata, DIBIX_DATA_DIR_NAME) ||
            !is_ascii_safe_path(data_root) ||
            !ensure_dir_no_reparse(data_root, NULL)) {
            LocalFree(argv);
            show_error_box(suppress_ui, kErrDataAcl);
            return 5;
        }
    } else {
        is_shared_data_root = TRUE;
        if (!ensure_non_ascii_data_root(
                data_root,
                DIBIX_MAX_PATH_BUF,
                user_sid,
                sid_str,
                sizeof(sid_str) / sizeof(sid_str[0]),
                user_sddl,
                sizeof(user_sddl) / sizeof(user_sddl[0]))) {
            LocalFree(argv);
            show_error_box(suppress_ui, kErrDataAcl);
            return 5;
        }
    }

    if (!path_join(logs_dir, DIBIX_MAX_PATH_BUF, data_root, L"logs") ||
        !path_join(cases_dir, DIBIX_MAX_PATH_BUF, data_root, L"cases") ||
        !path_join(config_dir, DIBIX_MAX_PATH_BUF, data_root, L"config") ||
        !path_join(reports_dir, DIBIX_MAX_PATH_BUF, data_root, L"reports") ||
        !path_join(seg_dir, DIBIX_MAX_PATH_BUF, data_root, L"seg") ||
        !path_join(tmp_dir, DIBIX_MAX_PATH_BUF, data_root, L"tmp") ||
        !path_join(cache_dir, DIBIX_MAX_PATH_BUF, data_root, L"cache") ||
        !path_join(catalog_file, DIBIX_MAX_PATH_BUF, config_dir, L"real_catalog.local.json") ||
        !path_join(unlock_file, DIBIX_MAX_PATH_BUF, config_dir, L"real_case_unlock.local.json") ||
        !path_join(price_file, DIBIX_MAX_PATH_BUF, config_dir, L"real_price_list.local.json")) {
        LocalFree(argv);
        show_error_box(suppress_ui, kErrDataAcl);
        return 5;
    }

    if (is_shared_data_root) {
        /* P2-2: Create and verify owner + SE_DACL_PROTECTED on every data subdir. */
        if (!ensure_private_subdir(logs_dir, (PSID)user_sid, sid_str, user_sddl) ||
            !ensure_private_subdir(cases_dir, (PSID)user_sid, sid_str, user_sddl) ||
            !ensure_private_subdir(config_dir, (PSID)user_sid, sid_str, user_sddl) ||
            !ensure_private_subdir(reports_dir, (PSID)user_sid, sid_str, user_sddl) ||
            !ensure_private_subdir(seg_dir, (PSID)user_sid, sid_str, user_sddl) ||
            !ensure_private_subdir(tmp_dir, (PSID)user_sid, sid_str, user_sddl) ||
            !ensure_private_subdir(cache_dir, (PSID)user_sid, sid_str, user_sddl)) {
            LocalFree(argv);
            show_error_box(suppress_ui, kErrDataAcl);
            return 5;
        }
    } else {
        if (!ensure_dir_no_reparse(logs_dir, NULL) ||
            !ensure_dir_no_reparse(cases_dir, NULL) ||
            !ensure_dir_no_reparse(config_dir, NULL) ||
            !ensure_dir_no_reparse(reports_dir, NULL) ||
            !ensure_dir_no_reparse(seg_dir, NULL) ||
            !ensure_dir_no_reparse(tmp_dir, NULL) ||
            !ensure_dir_no_reparse(cache_dir, NULL)) {
            LocalFree(argv);
            show_error_box(suppress_ui, kErrDataAcl);
            return 5;
        }
    }

    /* R-PKG2-4 / P2-3: Reap only dead-PID p_<pid>_* subdirs and isolate TMP per instance. */
    reap_stale_instance_tmp_dirs(tmp_dir, GetCurrentProcessId());
    instance_tmp_dir[0] = L'\0';
    if (!create_instance_tmp_dir(
            tmp_dir,
            is_shared_data_root,
            (PSID)user_sid,
            sid_str,
            user_sddl,
            instance_tmp_dir,
            DIBIX_MAX_PATH_BUF)) {
        LocalFree(argv);
        show_error_box(suppress_ui, kErrDataAcl);
        return 5;
    }
    instance_tmp_created = TRUE;

    rotate_launch_logs(logs_dir);
    log_file[0] = L'\0';
    hLog = open_launch_log(logs_dir, log_file, DIBIX_MAX_PATH_BUF);
    write_log_ascii(hLog, "[DIBIX Studio] Launcher start (UTF-8=1, offline-locked=1, PHI-safe log)\r\n");

    if (!args_valid) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Rejected invalid CLI arguments (exit=2).\r\n");
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);
        LocalFree(argv);
        show_error_box(suppress_ui, kErrInvalidArgs);
        return 2;
    }

    if (!path_join(slicer_runtime_dir, DIBIX_MAX_PATH_BUF, app_dir, L"slicer-runtime") ||
        !path_join(slicer_exe, DIBIX_MAX_PATH_BUF, slicer_runtime_dir, L"Slicer.exe") ||
        !path_join(slicer_base_dir, DIBIX_MAX_PATH_BUF, app_dir, L"slicer") ||
        !path_join(module_dir, DIBIX_MAX_PATH_BUF, slicer_base_dir, L"ImplantVN") ||
        !path_join(scripts_dir, DIBIX_MAX_PATH_BUF, app_dir, L"scripts") ||
        !path_join(launch_script, DIBIX_MAX_PATH_BUF, scripts_dir, L"launch_implantvn_chairside.py") ||
        !is_ascii_safe_path(slicer_exe)) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Install path exceeded buffer limits (exit=3).\r\n");
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);
        LocalFree(argv);
        show_error_box(suppress_ui, kErrBadInstallPath);
        return 3;
    }

    if (!dir_exists_no_reparse(slicer_runtime_dir) ||
        !file_exists_no_reparse(slicer_exe) ||
        !dir_exists_no_reparse(slicer_base_dir) ||
        !dir_exists_no_reparse(module_dir) ||
        !dir_exists_no_reparse(scripts_dir) ||
        !file_exists_no_reparse(launch_script)) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Missing or reparse bundled runtime component (exit=3).\r\n");
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);
        LocalFree(argv);
        show_error_box(suppress_ui, kErrMissingRuntime);
        return 3;
    }

    /* Strip inherited Python environment variables for deterministic runtime isolation. */
    for (i = 0; i < (int)(sizeof(kStripPythonVars) / sizeof(kStripPythonVars[0])); ++i) {
        (void)SetEnvironmentVariableW(kStripPythonVars[i], NULL);
    }

    /* Set mandatory runtime, per-instance temp redirection, and offline-clinic locks (P3-1). */
    if (!set_env_required(L"PYTHONUTF8", L"1") ||
        !set_env_required(L"IMPLANTVN_NO_AUTOLOAD", L"1") ||
        !set_env_required(L"IMPLANTVN_ROOT", app_dir) ||
        !set_env_required(L"IMPLANTVN_SLICER_EXE", slicer_exe) ||
        !set_env_required(L"DIBIX_DATA_ROOT", data_root) ||
        !set_env_required(L"TMP", instance_tmp_dir) ||
        !set_env_required(L"TEMP", instance_tmp_dir) ||
        !set_env_required(L"TMPDIR", instance_tmp_dir) ||
        !set_env_required(L"PIP_NO_INDEX", L"1") ||
        !set_env_required(L"PIP_DISABLE_PIP_VERSION_CHECK", L"1") ||
        !set_env_required(L"HF_HUB_OFFLINE", L"1") ||
        !set_env_required(L"TRANSFORMERS_OFFLINE", L"1") ||
        !set_env_required(L"NO_ALBUMENTATIONS_UPDATE", L"1")) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Failed to configure isolated environment (exit=4).\r\n");
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);
        LocalFree(argv);
        show_error_box(suppress_ui, kErrSecurity);
        return 4;
    }

    /*
     * P3-6: In the non-ASCII shared-machine branch, unconditionally override all
     * data/PHI env vars so inherited env cannot redirect PHI outside C:\DIBIXData\u_<hash>.
     */
    if (is_shared_data_root) {
        if (!set_env_required(L"DIBIX_LOG_DIR", logs_dir) ||
            !set_env_required(L"DIBIX_REPORTS_DIR", reports_dir) ||
            !set_env_required(L"IVN_CLINIC_CASE_DIR", cases_dir) ||
            !set_env_required(L"IVN_REAL_CATALOG_FILE", catalog_file) ||
            !set_env_required(L"IVN_REAL_UNLOCK_FILE", unlock_file) ||
            !set_env_required(L"IVN_REAL_PRICE_FILE", price_file) ||
            !set_env_required(L"IVN_SEG_HOME", seg_dir)) {
            write_log_ascii(hLog, "[DIBIX Studio] ERROR: Failed to lock shared-machine data env vars (exit=4).\r\n");
            if (hLog != INVALID_HANDLE_VALUE) {
                CloseHandle(hLog);
            }
            cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);
            LocalFree(argv);
            show_error_box(suppress_ui, kErrSecurity);
            return 4;
        }
    } else {
        set_env_if_unset(L"DIBIX_LOG_DIR", logs_dir);
        set_env_if_unset(L"DIBIX_REPORTS_DIR", reports_dir);
        set_env_if_unset(L"IVN_CLINIC_CASE_DIR", cases_dir);
        set_env_if_unset(L"IVN_REAL_CATALOG_FILE", catalog_file);
        set_env_if_unset(L"IVN_REAL_UNLOCK_FILE", unlock_file);
        set_env_if_unset(L"IVN_REAL_PRICE_FILE", price_file);
        set_env_if_unset(L"IVN_SEG_HOME", seg_dir);
    }

    cmd_line = (wchar_t *)calloc(DIBIX_MAX_CMD_BUF, sizeof(wchar_t));
    if (cmd_line == NULL) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Out of memory building launch command (exit=4).\r\n");
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);
        LocalFree(argv);
        show_error_box(suppress_ui, kErrLaunchFailed);
        return 4;
    }

    if (!append_quoted_arg(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, slicer_exe) ||
        !append_raw(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos,
                    L" --no-splash --no-main-window --ignore-slicerrc --disable-settings --additional-module-paths ") ||
        !append_quoted_arg(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, module_dir) ||
        !append_raw(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, L" --python-script ") ||
        !append_quoted_arg(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, launch_script) ||
        !append_raw(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, L" -- --mode ") ||
        !append_raw(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, launch_mode) ||
        (headless_smoke && !append_raw(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, L" --headless-smoke"))) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Command line length overflow (exit=4).\r\n");
        free(cmd_line);
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);
        LocalFree(argv);
        show_error_box(suppress_ui, kErrLaunchFailed);
        return 4;
    }

    LocalFree(argv);
    argv = NULL;

    ZeroMemory(&sa_in, sizeof(sa_in));
    sa_in.nLength = sizeof(sa_in);
    sa_in.bInheritHandle = TRUE;
    hNullIn = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                          &sa_in, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);

    ZeroMemory(&siex, sizeof(siex));
    siex.StartupInfo.cb = sizeof(STARTUPINFOEXW);
    siex.StartupInfo.dwFlags = STARTF_USESHOWWINDOW;
    siex.StartupInfo.wShowWindow = SW_HIDE;

    /* R-PKG2-9: Inherit ONLY explicitly allowlisted handles via PROC_THREAD_ATTRIBUTE_HANDLE_LIST. */
    if (hLog != INVALID_HANDLE_VALUE) {
        (void)SetHandleInformation(hLog, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
        inherit_handles[inherit_count++] = hLog;
        siex.StartupInfo.dwFlags |= STARTF_USESTDHANDLES;
        siex.StartupInfo.hStdOutput = hLog;
        siex.StartupInfo.hStdError = hLog;
        if (hNullIn != INVALID_HANDLE_VALUE) {
            (void)SetHandleInformation(hNullIn, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
            inherit_handles[inherit_count++] = hNullIn;
            siex.StartupInfo.hStdInput = hNullIn;
        } else {
            siex.StartupInfo.hStdInput = NULL;
        }

        (void)InitializeProcThreadAttributeList(NULL, 1, 0, &attr_size);
        if (attr_size > 0) {
            attr_list = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_size);
        }
        if (attr_list == NULL ||
            !InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size) ||
            !UpdateProcThreadAttribute(
                attr_list,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                inherit_handles,
                inherit_count * sizeof(HANDLE),
                NULL,
                NULL)) {
            write_log_ascii(hLog, "[DIBIX Studio] ERROR: Failed to restrict inherited handles (exit=4).\r\n");
            if (attr_list != NULL) {
                free(attr_list);
            }
            free(cmd_line);
            if (hNullIn != INVALID_HANDLE_VALUE) {
                CloseHandle(hNullIn);
            }
            CloseHandle(hLog);
            cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);
            show_error_box(suppress_ui, kErrSecurity);
            return 4;
        }
        siex.lpAttributeList = attr_list;
        has_attr_list = TRUE;
        creation_flags |= EXTENDED_STARTUPINFO_PRESENT;
    }

    ZeroMemory(&pi, sizeof(pi));
    if (!CreateProcessW(
            slicer_exe,
            cmd_line,
            NULL,
            NULL,
            (inherit_count > 0) ? TRUE : FALSE,
            creation_flags,
            NULL,
            app_dir,
            &siex.StartupInfo,
            &pi)) {
        DWORD win_err = GetLastError();
        _snprintf(log_buf, sizeof(log_buf),
                  "[DIBIX Studio] ERROR: CreateProcessW failed (win32_error=%lu).\r\n",
                  (unsigned long)win_err);
        log_buf[sizeof(log_buf) - 1] = '\0';
        write_log_ascii(hLog, log_buf);
        if (has_attr_list) {
            DeleteProcThreadAttributeList(attr_list);
            free(attr_list);
        }
        free(cmd_line);
        if (hNullIn != INVALID_HANDLE_VALUE) {
            CloseHandle(hNullIn);
        }
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);
        show_error_box(suppress_ui, kErrLaunchFailed);
        return 4;
    }

    if (has_attr_list) {
        DeleteProcThreadAttributeList(attr_list);
        free(attr_list);
    }
    free(cmd_line);

    (void)WaitForSingleObject(pi.hProcess, INFINITE);
    if (!GetExitCodeProcess(pi.hProcess, &exit_code)) {
        exit_code = 1;
    }

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (hNullIn != INVALID_HANDLE_VALUE) {
        CloseHandle(hNullIn);
    }

    /* R-PKG2-4 / P2-3: Remove ONLY this instance's temp subdir on exit (reparse-safe). */
    cleanup_instance_tmp(instance_tmp_created, instance_tmp_dir);

    _snprintf(log_buf, sizeof(log_buf),
              "[DIBIX Studio] Process exited with code %lu.\r\n",
              (unsigned long)exit_code);
    log_buf[sizeof(log_buf) - 1] = '\0';
    write_log_ascii(hLog, log_buf);
    if (hLog != INVALID_HANDLE_VALUE) {
        CloseHandle(hLog);
    }

    if (exit_code != 0) {
        show_error_box(suppress_ui, kErrLaunchFailed);
    }

    return (int)exit_code;
}
