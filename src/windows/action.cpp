#include "action.h"

#include "log.h"

#include <windows.h>

#include <map>

namespace {

std::wstring widen(const std::string& s)
{
    if (s.empty())
        return { };
    const int size = static_cast<int>(s.size());
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), size, nullptr, 0);
    std::wstring out(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), size, &out[0], n);
    return out;
}

// Windows environment names ignore case.
struct NameLess {
    bool operator()(const std::wstring& a, const std::wstring& b) const
    {
        return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
    }
};

// Our environment plus the extras, as the block CreateProcessW expects.
std::wstring environment_block(const EnvVars& extra)
{
    std::map<std::wstring, std::wstring, NameLess> vars;
    if (wchar_t* env = GetEnvironmentStringsW()) {
        for (const wchar_t* e = env; *e; e += wcslen(e) + 1) {
            const std::wstring entry = e;
            // Start at 1. Hidden entries such as "=C:=C:\dir" begin with '='.
            const size_t eq = entry.find(L'=', 1);
            if (eq != std::wstring::npos)
                vars[entry.substr(0, eq)] = entry.substr(eq + 1);
        }
        FreeEnvironmentStringsW(env);
    }
    for (const auto& [key, value] : extra)
        vars[widen(key)] = widen(value);

    std::wstring block;
    for (const auto& [key, value] : vars) {
        block += key + L"=" + value;
        block += L'\0';
    }
    block += L'\0';
    return block;
}

std::wstring shell_path()
{
    wchar_t buf[MAX_PATH];
    const DWORD n = GetEnvironmentVariableW(L"ComSpec", buf, MAX_PATH);
    return n > 0 && n < MAX_PATH ? std::wstring(buf, n) : L"C:\\Windows\\System32\\cmd.exe";
}

} // namespace

struct CommandRunner::Impl {
    struct Process {
        HANDLE handle;
        DWORD pid;
    };
    std::vector<Process> running;
};

CommandRunner::CommandRunner()
    : m_impl(std::make_unique<Impl>())
{
}

// Closing a handle leaves the command running.
CommandRunner::~CommandRunner()
{
    for (const Impl::Process& p : m_impl->running)
        CloseHandle(p.handle);
}

bool CommandRunner::run(const std::string& cmd, const EnvVars& extra)
{
    const std::wstring shell = shell_path();
    // With /s, cmd strips the outer quotes and keeps the rest as written.
    std::wstring line = L"cmd.exe /d /s /c \"" + widen(cmd) + L"\"";
    std::wstring env = environment_block(extra);

    STARTUPINFOW si { };
    si.cb = sizeof si;
    PROCESS_INFORMATION pi { };
    if (!CreateProcessW(
            shell.c_str(), &line[0], nullptr, nullptr, TRUE, CREATE_UNICODE_ENVIRONMENT, &env[0], nullptr, &si, &pi)) {
        log_line("command failed to start: Windows error " + std::to_string(GetLastError()));
        return false;
    }
    CloseHandle(pi.hThread);
    m_impl->running.push_back({ pi.hProcess, pi.dwProcessId });
    log_line("command started, pid " + std::to_string(pi.dwProcessId));
    return true;
}

void CommandRunner::reap()
{
    auto& running = m_impl->running;
    for (size_t i = 0; i < running.size();) {
        if (WaitForSingleObject(running[i].handle, 0) != WAIT_OBJECT_0) {
            ++i;
            continue;
        }
        const std::string name = "command pid " + std::to_string(running[i].pid);
        DWORD code = 0;
        if (GetExitCodeProcess(running[i].handle, &code))
            log_line(name + " exited with " + std::to_string(code));
        else
            log_line(name + " ended abnormally");
        CloseHandle(running[i].handle);
        running.erase(running.begin() + i);
    }
}
