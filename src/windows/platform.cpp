#include "platform.h"

#include <cstdlib>

std::tm Platform::local_time(std::time_t t)
{
    std::tm tm { };
    localtime_s(&tm, &t);
    return tm;
}

void Platform::set_env_default(const char* name, const char* value)
{
    if (!std::getenv(name))
        _putenv_s(name, value);
}
