#pragma once

#include <cstdio>
#include <ctime>
#include <string>

inline std::string local_time_string(std::time_t t, const char* fmt = "%Y-%m-%d %H:%M:%S")
{
    std::tm tm { };
    localtime_r(&t, &tm);
    char buf[64];
    std::strftime(buf, sizeof buf, fmt, &tm);
    return buf;
}

// One timestamped line to stdout. Flushed, so logs survive a crash.
inline void log_line(const std::string& msg)
{
    std::printf("[%s] %s\n", local_time_string(std::time(nullptr)).c_str(), msg.c_str());
    std::fflush(stdout);
}
