#include "action.h"

#include "log.h"

#include <spawn.h>
#include <sys/wait.h>

#include <cstring>

extern char** environ;

struct CommandRunner::Impl { };

// waitpid finds our children, so there is nothing to keep.
CommandRunner::CommandRunner() = default;
CommandRunner::~CommandRunner() = default;

bool CommandRunner::run(const std::string& cmd, const EnvVars& extra)
{
    // Inherit our environment, then add the extras.
    std::vector<std::string> env_strings;
    for (char** e = environ; *e; ++e)
        env_strings.emplace_back(*e);
    for (const auto& [key, value] : extra)
        env_strings.push_back(key + "=" + value);

    std::vector<char*> envp;
    for (auto& s : env_strings)
        envp.push_back(s.data());
    envp.push_back(nullptr);

    std::string sh = "/bin/sh", flag = "-c", body = cmd;
    char* argv[] = { sh.data(), flag.data(), body.data(), nullptr };

    pid_t pid = 0;
    int rc = posix_spawn(&pid, "/bin/sh", nullptr, nullptr, argv, envp.data());
    if (rc != 0) {
        log_line("command failed to start: " + std::string(std::strerror(rc)));
        return false;
    }
    log_line("command started, pid " + std::to_string(pid));
    return true;
}

void CommandRunner::reap()
{
    int status = 0;
    pid_t pid;
    while ((pid = waitpid(-1, &status, WNOHANG)) > 0) {
        if (WIFEXITED(status))
            log_line("command pid " + std::to_string(pid) + " exited with " + std::to_string(WEXITSTATUS(status)));
        else
            log_line("command pid " + std::to_string(pid) + " ended abnormally");
    }
}
