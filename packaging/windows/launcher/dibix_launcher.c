/*
 * DIBIX Studio - Standalone Windows GUI Launcher (Path A, DoD #10)
 *
 * Minimal Win32 Unicode GUI-subsystem wrapper (zero console window) that:
 *   1. Resolves <AppDir> via GetModuleFileNameW and enforces an ASCII-safe path.
 *   2. Isolates the Python runtime (strips PYTHONHOME/PYTHONPATH/PYTHONNOUSERSITE/
 *      VIRTUAL_ENV/PYTHONOPTIMIZE/PYTHONSTARTUP) and enforces UTF-8 + offline envs.
 *   3. Configures writable %LOCALAPPDATA%\DIBIX Studio\{logs,cases,config,reports,seg}
 *      environment variables so the app runs cleanly for standard non-admin users.
 *   4. Redirects child stdout/stderr to rotating launch_YYYYMMDD_HHMMSS.log files.
 *   5. Rejects dangerous shell metacharacters in forwarded CLI arguments.
 *   6. Spawns bundled portable Slicer.exe with CREATE_NO_WINDOW and shows a concise,
 *      PHI-free Vietnamese MessageBoxW pointing to the logs folder on non-zero exit.
 *
 * Build with MSVC (x64 Native Tools Command Prompt):
 *   rc.exe /nologo dibix_launcher.rc
 *   cl.exe /nologo /O2 /W4 /DUNICODE /D_UNICODE dibix_launcher.c dibix_launcher.res ^
 *          user32.lib shell32.lib /Fe:DIBIXStudio.exe /link /SUBSYSTEM:WINDOWS
 *
 * Build with MinGW-w64:
 *   x86_64-w64-mingw32-windres dibix_launcher.rc -O coff -o dibix_launcher.res
 *   x86_64-w64-mingw32-gcc -O2 -Wall -Wextra -mwindows -municode -DUNICODE -D_UNICODE ^
 *          dibix_launcher.c dibix_launcher.res -o DIBIXStudio.exe -lshell32 -luser32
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
#define WIN32_LEAN_AND_MEAN

#include <windows.h>
#include <shellapi.h>
#include <shlobj.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

#define DIBIX_APP_TITLE        L"DIBIX Studio"
#define DIBIX_AUMID            L"DITHABI.DIBIXStudio.Implant"
#define DIBIX_MAX_PATH_BUF     4096
#define DIBIX_MAX_CMD_BUF      32768
#define DIBIX_MAX_ARG_LEN      512
#define DIBIX_MAX_LOG_FILES    20
#define DIBIX_MAX_SCAN_LOGS    256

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
};

typedef HRESULT (WINAPI *PFN_SetCurrentProcessExplicitAppUserModelID)(PCWSTR AppID);

static void set_app_user_model_id(void) {
    HMODULE hShell = GetModuleHandleW(L"shell32.dll");
    if (hShell == NULL) {
        hShell = LoadLibraryW(L"shell32.dll");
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
        if (ch < 0x20) {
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
    len = GetEnvironmentVariableW(L"LOCALAPPDATA", out, (DWORD)cap);
    if (len > 0 && len < (DWORD)cap) {
        return TRUE;
    }
    if (SUCCEEDED(SHGetFolderPathW(NULL, CSIDL_LOCAL_APPDATA, NULL, SHGFP_TYPE_CURRENT, out))) {
        return out[0] != L'\0';
    }
    return FALSE;
}

static BOOL ensure_dir(const wchar_t *path) {
    if (CreateDirectoryW(path, NULL)) {
        return TRUE;
    }
    return GetLastError() == ERROR_ALREADY_EXISTS;
}

static BOOL file_exists(const wchar_t *path) {
    DWORD attr = GetFileAttributesW(path);
    return (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) == 0);
}

static BOOL dir_exists(const wchar_t *path) {
    DWORD attr = GetFileAttributesW(path);
    return (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) != 0);
}

static void set_env_if_unset(const wchar_t *name, const wchar_t *value) {
    wchar_t probe[2];
    if (GetEnvironmentVariableW(name, probe, 2) == 0) {
        (void)SetEnvironmentVariableW(name, value);
    }
}

static BOOL path_join(wchar_t *out, size_t cap, const wchar_t *base, const wchar_t *rel) {
    int n;
    size_t blen;
    if (out == NULL || base == NULL || rel == NULL || cap == 0) {
        return FALSE;
    }
    blen = wcslen(base);
    if (blen > 0 && (base[blen - 1] == L'\\' || base[blen - 1] == L'/')) {
        n = _snwprintf(out, cap, L"%ls%ls", base, rel);
    } else {
        n = _snwprintf(out, cap, L"%ls\\%ls", base, rel);
    }
    if (n < 0 || (size_t)n >= cap) {
        out[0] = L'\0';
        return FALSE;
    }
    return TRUE;
}

static int compare_wstr_names(const void *a, const void *b) {
    const wchar_t *sa = (const wchar_t *)a;
    const wchar_t *sb = (const wchar_t *)b;
    return wcscmp(sa, sb);
}

static void rotate_launch_logs(const wchar_t *logs_dir) {
    wchar_t pattern[DIBIX_MAX_PATH_BUF];
    WIN32_FIND_DATAW fd;
    HANDLE hFind;
    wchar_t names[DIBIX_MAX_SCAN_LOGS][MAX_PATH];
    size_t count = 0;
    size_t i;

    if (!path_join(pattern, DIBIX_MAX_PATH_BUF, logs_dir, L"launch_*.log")) {
        return;
    }
    hFind = FindFirstFileW(pattern, &fd);
    if (hFind == INVALID_HANDLE_VALUE) {
        return;
    }
    do {
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0 && count < DIBIX_MAX_SCAN_LOGS) {
            wcsncpy(names[count], fd.cFileName, MAX_PATH - 1);
            names[count][MAX_PATH - 1] = L'\0';
            ++count;
        }
    } while (FindNextFileW(hFind, &fd));
    FindClose(hFind);

    if (count < DIBIX_MAX_LOG_FILES) {
        return;
    }
    qsort(names, count, sizeof(names[0]), compare_wstr_names);
    for (i = 0; i + (DIBIX_MAX_LOG_FILES - 1) < count; ++i) {
        wchar_t victim[DIBIX_MAX_PATH_BUF];
        if (path_join(victim, DIBIX_MAX_PATH_BUF, logs_dir, names[i])) {
            (void)DeleteFileW(victim);
        }
    }
}

static HANDLE open_launch_log(const wchar_t *logs_dir, wchar_t *log_path_out, size_t cap) {
    SYSTEMTIME st;
    SECURITY_ATTRIBUTES sa;
    int attempt;

    GetLocalTime(&st);
    ZeroMemory(&sa, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    for (attempt = 0; attempt < 20; ++attempt) {
        wchar_t fname[96];
        HANDLE h;
        if (attempt == 0) {
            _snwprintf(fname, sizeof(fname) / sizeof(fname[0]),
                       L"launch_%04u%02u%02u_%02u%02u%02u.log",
                       (unsigned)st.wYear, (unsigned)st.wMonth, (unsigned)st.wDay,
                       (unsigned)st.wHour, (unsigned)st.wMinute, (unsigned)st.wSecond);
        } else {
            _snwprintf(fname, sizeof(fname) / sizeof(fname[0]),
                       L"launch_%04u%02u%02u_%02u%02u%02u_%02d.log",
                       (unsigned)st.wYear, (unsigned)st.wMonth, (unsigned)st.wDay,
                       (unsigned)st.wHour, (unsigned)st.wMinute, (unsigned)st.wSecond,
                       attempt);
        }
        fname[(sizeof(fname) / sizeof(fname[0])) - 1] = L'\0';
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
    if (hLog == INVALID_HANDLE_VALUE || text == NULL) {
        return;
    }
    (void)WriteFile(hLog, text, (DWORD)strlen(text), &written, NULL);
}

static BOOL append_wchar(wchar_t *buf, size_t cap, size_t *pos, wchar_t ch) {
    if (*pos + 1 >= cap) {
        return FALSE;
    }
    buf[*pos] = ch;
    (*pos)++;
    buf[*pos] = L'\0';
    return TRUE;
}

static BOOL append_raw(wchar_t *buf, size_t cap, size_t *pos, const wchar_t *src) {
    size_t i;
    for (i = 0; src[i] != L'\0'; ++i) {
        if (!append_wchar(buf, cap, pos, src[i])) {
            return FALSE;
        }
    }
    return TRUE;
}

/* Append a Windows CreateProcessW argument with proper trailing backslash escaping. */
static BOOL append_quoted_arg(wchar_t *buf, size_t cap, size_t *pos, const wchar_t *arg) {
    size_t i = 0;
    size_t backslashes = 0;

    if (!append_wchar(buf, cap, pos, L'"')) {
        return FALSE;
    }
    while (arg[i] != L'\0') {
        if (arg[i] == L'\\') {
            backslashes++;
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
    /* Double trailing backslashes so they cannot escape the closing quote. */
    while (backslashes > 0) {
        if (!append_wchar(buf, cap, pos, L'\\') || !append_wchar(buf, cap, pos, L'\\')) {
            return FALSE;
        }
        backslashes--;
    }
    return append_wchar(buf, cap, pos, L'"');
}

static void show_error_box(BOOL suppress_ui, const wchar_t *message) {
    if (!suppress_ui) {
        (void)MessageBoxW(NULL, message, DIBIX_APP_TITLE, MB_OK | MB_ICONERROR);
    }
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
    BOOL args_valid = TRUE;
    int i;
    wchar_t no_mb_env[8];

    wchar_t app_dir[DIBIX_MAX_PATH_BUF];
    wchar_t local_appdata[DIBIX_MAX_PATH_BUF];
    wchar_t studio_data_dir[DIBIX_MAX_PATH_BUF];
    wchar_t logs_dir[DIBIX_MAX_PATH_BUF];
    wchar_t cases_dir[DIBIX_MAX_PATH_BUF];
    wchar_t config_dir[DIBIX_MAX_PATH_BUF];
    wchar_t reports_dir[DIBIX_MAX_PATH_BUF];
    wchar_t seg_dir[DIBIX_MAX_PATH_BUF];
    wchar_t catalog_file[DIBIX_MAX_PATH_BUF];
    wchar_t unlock_file[DIBIX_MAX_PATH_BUF];
    wchar_t slicer_exe[DIBIX_MAX_PATH_BUF];
    wchar_t module_dir[DIBIX_MAX_PATH_BUF];
    wchar_t launch_script[DIBIX_MAX_PATH_BUF];
    wchar_t log_file[DIBIX_MAX_PATH_BUF];

    wchar_t *cmd_line = NULL;
    size_t cmd_pos = 0;
    HANDLE hLog = INVALID_HANDLE_VALUE;
    HANDLE hNullIn = INVALID_HANDLE_VALUE;
    SECURITY_ATTRIBUTES sa_in;
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    DWORD exit_code = 1;
    char log_buf[256];

    (void)hInstance;
    (void)hPrevInstance;
    (void)lpCmdLine;
    (void)nCmdShow;

    set_app_user_model_id();

    if (GetEnvironmentVariableW(L"DIBIX_NO_MESSAGEBOX", no_mb_env, 8) > 0 &&
        wcscmp(no_mb_env, L"1") == 0) {
        suppress_ui = TRUE;
    }

    argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv == NULL) {
        show_error_box(
            suppress_ui,
            L"DIBIX Studio kh\u00F4ng th\u1EC3 \u0111\u1ECDc tham s\u1ED1 kh\u1EDFi \u0111\u1ED9ng.\n"
            L"Vui l\u00F2ng ki\u1EC3m tra th\u01B0 m\u1EE5c nh\u1EADt k\u00FD t\u1EA1i:\n"
            L"%LOCALAPPDATA%\\DIBIX Studio\\logs\\"
        );
        return 2;
    }

    for (i = 1; i < argc; ++i) {
        if (wcscmp(argv[i], L"--headless-smoke") == 0) {
            suppress_ui = TRUE;
        }
        if (!is_safe_cli_arg(argv[i])) {
            args_valid = FALSE;
        }
    }

    if (!get_app_dir(app_dir, DIBIX_MAX_PATH_BUF) || !is_ascii_safe_path(app_dir)) {
        LocalFree(argv);
        show_error_box(
            suppress_ui,
            L"\u0110\u01B0\u1EDDng d\u1EABn c\u00E0i \u0111\u1EB7t DIBIX Studio ch\u1EE9a k\u00FD t\u1EF1 kh\u00F4ng h\u1EE3p l\u1EC7 (kh\u00F4ng ph\u1EA3i ASCII).\n\n"
            L"Vui l\u00F2ng c\u00E0i \u0111\u1EB7t l\u1EA1i v\u00E0o th\u01B0 m\u1EE5c kh\u00F4ng d\u1EA5u (v\u00ED d\u1EE5: C:\\DIBIXStudio)."
        );
        return 1;
    }

    if (!get_local_appdata_dir(local_appdata, DIBIX_MAX_PATH_BUF) ||
        !path_join(studio_data_dir, DIBIX_MAX_PATH_BUF, local_appdata, L"DIBIX Studio") ||
        !path_join(logs_dir, DIBIX_MAX_PATH_BUF, studio_data_dir, L"logs") ||
        !path_join(cases_dir, DIBIX_MAX_PATH_BUF, studio_data_dir, L"cases") ||
        !path_join(config_dir, DIBIX_MAX_PATH_BUF, studio_data_dir, L"config") ||
        !path_join(reports_dir, DIBIX_MAX_PATH_BUF, studio_data_dir, L"reports") ||
        !path_join(seg_dir, DIBIX_MAX_PATH_BUF, studio_data_dir, L"seg") ||
        !path_join(catalog_file, DIBIX_MAX_PATH_BUF, config_dir, L"real_catalog.local.json") ||
        !path_join(unlock_file, DIBIX_MAX_PATH_BUF, config_dir, L"real_case_unlock.local.json")) {
        LocalFree(argv);
        show_error_box(
            suppress_ui,
            L"DIBIX Studio kh\u00F4ng th\u1EC3 t\u1EA1o th\u01B0 m\u1EE5c d\u1EEF li\u1EC7u ng\u01B0\u1EDDi d\u00F9ng.\n"
            L"Vui l\u00F2ng ki\u1EC3m tra quy\u1EC1n ghi t\u1EA1i %LOCALAPPDATA%\\DIBIX Studio\\."
        );
        return 1;
    }

    (void)ensure_dir(studio_data_dir);
    (void)ensure_dir(logs_dir);
    (void)ensure_dir(cases_dir);
    (void)ensure_dir(config_dir);
    (void)ensure_dir(reports_dir);
    (void)ensure_dir(seg_dir);

    rotate_launch_logs(logs_dir);
    log_file[0] = L'\0';
    hLog = open_launch_log(logs_dir, log_file, DIBIX_MAX_PATH_BUF);
    write_log_ascii(hLog, "[DIBIX Studio] Launcher start (UTF-8=1, offline-locked=1, PHI-safe log)\r\n");

    if (!args_valid) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Rejected CLI argument containing forbidden shell metacharacters (exit=2).\r\n");
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        LocalFree(argv);
        show_error_box(
            suppress_ui,
            L"Tham s\u1ED1 kh\u1EDFi \u0111\u1ED9ng DIBIX Studio kh\u00F4ng h\u1EE3p l\u1EC7 (m\u00E3 l\u1ED7i 2).\n\n"
            L"Vui l\u00F2ng ki\u1EC3m tra th\u01B0 m\u1EE5c nh\u1EADt k\u00FD t\u1EA1i:\n"
            L"%LOCALAPPDATA%\\DIBIX Studio\\logs\\"
        );
        return 2;
    }

    if (!path_join(slicer_exe, DIBIX_MAX_PATH_BUF, app_dir, L"slicer-runtime\\Slicer.exe") ||
        !path_join(module_dir, DIBIX_MAX_PATH_BUF, app_dir, L"slicer\\ImplantVN") ||
        !path_join(launch_script, DIBIX_MAX_PATH_BUF, app_dir, L"scripts\\launch_implantvn_chairside.py")) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Install path exceeded buffer limits (exit=3).\r\n");
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        LocalFree(argv);
        show_error_box(
            suppress_ui,
            L"DIBIX Studio kh\u00F4ng th\u1EC3 kh\u1EDFi \u0111\u1ED9ng (m\u00E3 l\u1ED7i 3).\n\n"
            L"Vui l\u00F2ng ki\u1EC3m tra th\u01B0 m\u1EE5c nh\u1EADt k\u00FD t\u1EA1i:\n"
            L"%LOCALAPPDATA%\\DIBIX Studio\\logs\\"
        );
        return 3;
    }

    if (!file_exists(slicer_exe) || !dir_exists(module_dir) || !file_exists(launch_script)) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Missing bundled runtime component (slicer-runtime/ImplantVN/launch script) (exit=3).\r\n");
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        LocalFree(argv);
        show_error_box(
            suppress_ui,
            L"Thi\u1EBFu th\u00E0nh ph\u1EA7n kh\u1EDFi \u0111\u1ED9ng c\u1EE7a DIBIX Studio (m\u00E3 l\u1ED7i 3).\n\n"
            L"Vui l\u00F2ng c\u00E0i \u0111\u1EB7t l\u1EA1i \u1EE9ng d\u1EE5ng ho\u1EB7c ki\u1EC3m tra th\u01B0 m\u1EE5c nh\u1EADt k\u00FD t\u1EA1i:\n"
            L"%LOCALAPPDATA%\\DIBIX Studio\\logs\\"
        );
        return 3;
    }

    /* Strip inherited Python environment variables for deterministic runtime isolation. */
    for (i = 0; i < (int)(sizeof(kStripPythonVars) / sizeof(kStripPythonVars[0])); ++i) {
        (void)SetEnvironmentVariableW(kStripPythonVars[i], NULL);
    }

    /* Set mandatory runtime and offline-clinic environment locks. */
    (void)SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    (void)SetEnvironmentVariableW(L"IMPLANTVN_NO_AUTOLOAD", L"1");
    (void)SetEnvironmentVariableW(L"IMPLANTVN_ROOT", app_dir);
    (void)SetEnvironmentVariableW(L"IMPLANTVN_SLICER_EXE", slicer_exe);
    (void)SetEnvironmentVariableW(L"HF_HUB_OFFLINE", L"1");
    (void)SetEnvironmentVariableW(L"TRANSFORMERS_OFFLINE", L"1");
    (void)SetEnvironmentVariableW(L"NO_ALBUMENTATIONS_UPDATE", L"1");

    /* Point user-writable clinic directories to %LOCALAPPDATA%\DIBIX Studio unless overridden. */
    set_env_if_unset(L"DIBIX_LOG_DIR", logs_dir);
    set_env_if_unset(L"DIBIX_REPORTS_DIR", reports_dir);
    set_env_if_unset(L"IVN_CLINIC_CASE_DIR", cases_dir);
    set_env_if_unset(L"IVN_REAL_CATALOG_FILE", catalog_file);
    set_env_if_unset(L"IVN_REAL_UNLOCK_FILE", unlock_file);
    set_env_if_unset(L"IVN_SEG_HOME", seg_dir);

    cmd_line = (wchar_t *)calloc(DIBIX_MAX_CMD_BUF, sizeof(wchar_t));
    if (cmd_line == NULL) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Out of memory building launch command (exit=4).\r\n");
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        LocalFree(argv);
        return 4;
    }

    if (!append_quoted_arg(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, slicer_exe) ||
        !append_raw(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos,
                    L" --no-splash --no-main-window --disable-settings --additional-module-paths ") ||
        !append_quoted_arg(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, module_dir) ||
        !append_raw(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, L" --python-script ") ||
        !append_quoted_arg(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, launch_script)) {
        write_log_ascii(hLog, "[DIBIX Studio] ERROR: Command line length overflow (exit=4).\r\n");
        free(cmd_line);
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        LocalFree(argv);
        return 4;
    }

    if (argc > 1) {
        if (!append_raw(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, L" --")) {
            write_log_ascii(hLog, "[DIBIX Studio] ERROR: Command line length overflow (exit=4).\r\n");
            free(cmd_line);
            if (hLog != INVALID_HANDLE_VALUE) {
                CloseHandle(hLog);
            }
            LocalFree(argv);
            return 4;
        }
        for (i = 1; i < argc; ++i) {
            if (!append_raw(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, L" ") ||
                !append_quoted_arg(cmd_line, DIBIX_MAX_CMD_BUF, &cmd_pos, argv[i])) {
                write_log_ascii(hLog, "[DIBIX Studio] ERROR: Forwarded CLI arguments exceeded buffer (exit=4).\r\n");
                free(cmd_line);
                if (hLog != INVALID_HANDLE_VALUE) {
                    CloseHandle(hLog);
                }
                LocalFree(argv);
                return 4;
            }
        }
    }

    ZeroMemory(&sa_in, sizeof(sa_in));
    sa_in.nLength = sizeof(sa_in);
    sa_in.bInheritHandle = TRUE;
    hNullIn = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                          &sa_in, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);

    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    if (hLog != INVALID_HANDLE_VALUE) {
        si.dwFlags |= STARTF_USESTDHANDLES;
        si.hStdInput = (hNullIn != INVALID_HANDLE_VALUE) ? hNullIn : GetStdHandle(STD_INPUT_HANDLE);
        si.hStdOutput = hLog;
        si.hStdError = hLog;
    }

    ZeroMemory(&pi, sizeof(pi));
    if (!CreateProcessW(
            slicer_exe,
            cmd_line,
            NULL,
            NULL,
            (hLog != INVALID_HANDLE_VALUE) ? TRUE : FALSE,
            CREATE_NO_WINDOW,
            NULL,
            app_dir,
            &si,
            &pi)) {
        DWORD win_err = GetLastError();
        _snprintf(log_buf, sizeof(log_buf),
                  "[DIBIX Studio] ERROR: CreateProcessW failed (win32_error=%lu).\r\n",
                  (unsigned long)win_err);
        log_buf[sizeof(log_buf) - 1] = '\0';
        write_log_ascii(hLog, log_buf);
        free(cmd_line);
        if (hNullIn != INVALID_HANDLE_VALUE) {
            CloseHandle(hNullIn);
        }
        if (hLog != INVALID_HANDLE_VALUE) {
            CloseHandle(hLog);
        }
        LocalFree(argv);
        show_error_box(
            suppress_ui,
            L"DIBIX Studio kh\u00F4ng th\u1EC3 kh\u1EDFi ch\u1EA1y ti\u1EBFn tr\u00ECnh \u1EE9ng d\u1EE5ng (m\u00E3 l\u1ED7i 4).\n\n"
            L"Vui l\u00F2ng ki\u1EC3m tra th\u01B0 m\u1EE5c nh\u1EADt k\u00FD t\u1EA1i:\n"
            L"%LOCALAPPDATA%\\DIBIX Studio\\logs\\"
        );
        return 4;
    }

    free(cmd_line);
    LocalFree(argv);

    (void)WaitForSingleObject(pi.hProcess, INFINITE);
    if (!GetExitCodeProcess(pi.hProcess, &exit_code)) {
        exit_code = 1;
    }

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    if (hNullIn != INVALID_HANDLE_VALUE) {
        CloseHandle(hNullIn);
    }

    _snprintf(log_buf, sizeof(log_buf),
              "[DIBIX Studio] Process exited with code %lu.\r\n",
              (unsigned long)exit_code);
    log_buf[sizeof(log_buf) - 1] = '\0';
    write_log_ascii(hLog, log_buf);
    if (hLog != INVALID_HANDLE_VALUE) {
        CloseHandle(hLog);
    }

    if (exit_code != 0) {
        wchar_t err_msg[512];
        _snwprintf(
            err_msg,
            sizeof(err_msg) / sizeof(err_msg[0]),
            L"DIBIX Studio kh\u00F4ng th\u1EC3 kh\u1EDFi \u0111\u1ED9ng ho\u1EB7c \u0111\u00E3 d\u1EEBng v\u1EDBi m\u00E3 l\u1ED7i %lu.\n\n"
            L"Vui l\u00F2ng ki\u1EC3m tra th\u01B0 m\u1EE5c nh\u1EADt k\u00FD t\u1EA1i:\n"
            L"%%LOCALAPPDATA%%\\DIBIX Studio\\logs\\",
            (unsigned long)exit_code
        );
        err_msg[(sizeof(err_msg) / sizeof(err_msg[0])) - 1] = L'\0';
        show_error_box(suppress_ui, err_msg);
    }

    return (int)exit_code;
}
