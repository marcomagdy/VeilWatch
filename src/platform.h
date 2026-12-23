#pragma once

#include <ctime>

// The few OS calls that differ between platforms.
// Implemented once per platform, in posix/platform.cpp and windows/platform.cpp.
class Platform {
public:
    // Thread-safe conversion to local time.
    static std::tm local_time(std::time_t t);

    // Sets an environment variable unless it is already set.
    static void set_env_default(const char* name, const char* value);
};
