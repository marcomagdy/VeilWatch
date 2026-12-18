#pragma once

#include <string>
#include <utility>
#include <vector>

using EnvVars = std::vector<std::pair<std::string, std::string>>;

// Runs cmd through /bin/sh in the background, with extra environment variables.
// Returns false if the process could not start.
bool run_command(const std::string& cmd, const EnvVars& extra);

// Collects finished commands and logs their exit status. Call it often.
void reap_commands();
