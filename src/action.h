#pragma once

#include <memory>
#include <string>
#include <utility>
#include <vector>

using EnvVars = std::vector<std::pair<std::string, std::string>>;

// Runs commands through the system shell in the background.
// Implemented once per platform, in posix/action.cpp and windows/action.cpp.
class CommandRunner {
public:
    CommandRunner();
    ~CommandRunner();

    CommandRunner(const CommandRunner&) = delete;
    CommandRunner& operator=(const CommandRunner&) = delete;

    // Starts cmd with extra environment variables. Returns false if it could not start.
    bool run(const std::string& cmd, const EnvVars& extra);

    // Collects finished commands and logs their exit status. Call it often.
    void reap();

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};
