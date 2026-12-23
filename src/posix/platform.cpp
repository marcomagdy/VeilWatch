#include "platform.h"

#include <cstdlib>

std::tm Platform::local_time(std::time_t t)
{
    std::tm tm { };
    localtime_r(&t, &tm);
    return tm;
}

void Platform::set_env_default(const char* name, const char* value)
{
    setenv(name, value, 0);
}
