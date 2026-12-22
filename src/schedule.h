#pragma once

#include "config.h"

#include <ctime>
#include <string>

// Decides if an "opened" event should fire. Remembers the last firing day on disk,
// so a restart mid-service does not fire twice.
class Schedule {
public:
    Schedule(const TriggerConfig& cfg, bool ignore_window);

    // why explains a refusal.
    bool should_fire(std::time_t now, std::string& why) const;
    void mark_fired(std::time_t now);

private:
    // Calendar date of the service day. The day rolls over at day_start.
    std::string day_key(std::time_t now) const;

    TriggerConfig m_cfg;
    bool m_ignore_window;
    std::string m_last_fired_day;
};
