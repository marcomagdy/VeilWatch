#include "schedule.h"

#include <cstdio>
#include <fstream>

Schedule::Schedule(const TriggerConfig& cfg, bool ignore_window)
    : cfg_(cfg), ignore_window_(ignore_window) {
    std::ifstream in(cfg_.state_file);
    if (in) std::getline(in, last_fired_day_);
}

std::string Schedule::day_key(std::time_t now) const {
    std::time_t shifted = now - static_cast<std::time_t>(cfg_.day_start_min) * 60;
    std::tm tm{};
    localtime_r(&shifted, &tm);
    char buf[16];
    std::strftime(buf, sizeof buf, "%Y-%m-%d", &tm);
    return buf;
}

bool Schedule::should_fire(std::time_t now, std::string& why) const {
    if (!ignore_window_) {
        std::time_t shifted = now - static_cast<std::time_t>(cfg_.day_start_min) * 60;
        std::tm day{};
        localtime_r(&shifted, &day);
        if (!(cfg_.days_mask & (1u << day.tm_wday))) {
            why = "not an active day";
            return false;
        }

        std::tm local{};
        localtime_r(&now, &local);
        int m = local.tm_hour * 60 + local.tm_min;
        int from = cfg_.active_from_min, until = cfg_.active_until_min;
        // A window like 22:00-02:00 wraps past midnight.
        bool inside = from <= until ? (m >= from && m <= until) : (m >= from || m <= until);
        if (!inside) {
            why = "outside active hours";
            return false;
        }
    }

    if (cfg_.mode == TriggerMode::FirstOfDay && last_fired_day_ == day_key(now)) {
        why = "already fired today";
        return false;
    }
    return true;
}

void Schedule::mark_fired(std::time_t now) {
    last_fired_day_ = day_key(now);
    if (cfg_.state_file.empty()) return;

    // Write then rename. A crash never leaves half a file.
    std::string tmp = cfg_.state_file + ".tmp";
    {
        std::ofstream out(tmp, std::ios::trunc);
        out << last_fired_day_ << "\n";
    }
    std::rename(tmp.c_str(), cfg_.state_file.c_str());
}
