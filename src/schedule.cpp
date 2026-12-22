#include "schedule.h"

#include <cstdio>
#include <fstream>

Schedule::Schedule(const TriggerConfig& cfg, bool ignore_window)
    : m_cfg(cfg)
    , m_ignore_window(ignore_window)
{
    std::ifstream in(m_cfg.state_file);
    if (in)
        std::getline(in, m_last_fired_day);
}

std::string Schedule::day_key(std::time_t now) const
{
    std::time_t shifted = now - static_cast<std::time_t>(m_cfg.day_start_min) * 60;
    std::tm tm { };
    localtime_r(&shifted, &tm);
    char buf[16];
    std::strftime(buf, sizeof buf, "%Y-%m-%d", &tm);
    return buf;
}

bool Schedule::should_fire(std::time_t now, std::string& why) const
{
    if (!m_ignore_window) {
        std::time_t shifted = now - static_cast<std::time_t>(m_cfg.day_start_min) * 60;
        std::tm day { };
        localtime_r(&shifted, &day);
        if (!(m_cfg.days_mask & (1u << day.tm_wday))) {
            why = "not an active day";
            return false;
        }

        std::tm local { };
        localtime_r(&now, &local);
        int m = local.tm_hour * 60 + local.tm_min;
        int from = m_cfg.active_from_min, until = m_cfg.active_until_min;
        // A window like 22:00-02:00 wraps past midnight.
        bool inside = from <= until ? (m >= from && m <= until) : (m >= from || m <= until);
        if (!inside) {
            why = "outside active hours";
            return false;
        }
    }

    if (m_cfg.mode == TriggerMode::FirstOfDay && m_last_fired_day == day_key(now)) {
        why = "already fired today";
        return false;
    }
    return true;
}

void Schedule::mark_fired(std::time_t now)
{
    m_last_fired_day = day_key(now);
    if (m_cfg.state_file.empty())
        return;

    // Write then rename. A crash never leaves half a file.
    std::string tmp = m_cfg.state_file + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        out << m_last_fired_day << "\n";
    }
    std::rename(tmp.c_str(), m_cfg.state_file.c_str());
}
