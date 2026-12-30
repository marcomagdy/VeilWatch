#include "config.h"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

namespace {

std::string trim(const std::string& s)
{
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b])))
        ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
        --e;
    return s.substr(b, e - b);
}

std::string lower(std::string s)
{
    for (char& c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool to_double(const std::string& s, double& out)
{
    if (s.empty())
        return false;
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return *end == '\0';
}

bool to_int(const std::string& s, int& out)
{
    if (s.empty())
        return false;
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (*end != '\0')
        return false;
    out = static_cast<int>(v);
    return true;
}

// "HH:MM" to minutes after midnight.
bool to_minutes(const std::string& s, int& out)
{
    size_t colon = s.find(':');
    if (colon == std::string::npos)
        return false;
    int h = 0, m = 0;
    if (!to_int(s.substr(0, colon), h) || !to_int(s.substr(colon + 1), m))
        return false;
    if (h < 0 || h > 23 || m < 0 || m > 59)
        return false;
    out = h * 60 + m;
    return true;
}

// "all" or a list like "sun,sat".
bool to_days(const std::string& s, unsigned& mask)
{
    std::string v = lower(s);
    if (v == "all") {
        mask = 0x7f;
        return true;
    }
    static const char* names[] = { "sun", "mon", "tue", "wed", "thu", "fri", "sat" };
    mask = 0;
    std::stringstream ss(v);
    std::string part;
    while (std::getline(ss, part, ',')) {
        part = trim(part);
        bool found = false;
        for (unsigned i = 0; i < 7; ++i) {
            if (part == names[i]) {
                mask |= 1u << i;
                found = true;
            }
        }
        if (!found)
            return false;
    }
    return mask != 0;
}

} // namespace

bool parse_roi(const std::string& text, cv::Rect& roi)
{
    std::vector<int> v;
    std::stringstream ss(text);
    std::string part;
    while (std::getline(ss, part, ',')) {
        int n = 0;
        if (!to_int(trim(part), n))
            return false;
        v.push_back(n);
    }
    if (v.size() != 4)
        return false;
    roi = cv::Rect(v[0], v[1], v[2], v[3]);
    return true;
}

bool load_config(const std::string& path, Config& cfg, std::string& err)
{
    std::ifstream in(path);
    if (!in) {
        err = "cannot open " + path;
        return false;
    }

    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        std::string t = trim(line);
        if (t.empty() || t[0] == '#')
            continue;

        size_t eq = t.find('=');
        if (eq == std::string::npos) {
            err = path + ":" + std::to_string(lineno) + ": expected key = value";
            return false;
        }
        std::string key = trim(t.substr(0, eq));
        std::string val = trim(t.substr(eq + 1));
        bool ok = true;

        if (key == "source")
            cfg.source = val;
        else if (key == "sample_fps")
            ok = to_double(val, cfg.sample_fps) && cfg.sample_fps > 0;
        else if (key == "detector") {
            std::string d = lower(val);
            if (d == "votes")
                cfg.detector = DetectorKind::Votes;
            else if (d == "model")
                cfg.detector = DetectorKind::Model;
            else
                ok = false;
        }
        else if (key == "model_file")
            cfg.model_file = val;
        else if (key == "roi") {
            cv::Rect r;
            ok = parse_roi(val, r) && r.width >= 0 && r.height >= 0;
            // All zeros is the unset placeholder.
            if (ok && r.area() > 0)
                cfg.squares.push_back(r);
        }
        else if (key == "frame_size") {
            cv::Rect r;
            ok = parse_roi(val + ",0,0", r);
            cfg.frame_size = cv::Size(r.x, r.y);
        }
        else if (key == "hue_low_max")
            ok = to_int(val, cfg.color.hue_low_max);
        else if (key == "hue_high_min")
            ok = to_int(val, cfg.color.hue_high_min);
        else if (key == "sat_min")
            ok = to_int(val, cfg.color.sat_min);
        else if (key == "val_min")
            ok = to_int(val, cfg.color.val_min);
        else if (key == "val_max")
            ok = to_int(val, cfg.color.val_max);
        else if (key == "closed_threshold")
            ok = to_double(val, cfg.detect.closed_threshold);
        else if (key == "open_threshold")
            ok = to_double(val, cfg.detect.open_threshold);
        else if (key == "closed_votes")
            ok = to_int(val, cfg.detect.closed_votes) && cfg.detect.closed_votes >= 0;
        else if (key == "open_votes")
            ok = to_int(val, cfg.detect.open_votes) && cfg.detect.open_votes >= 0;
        else if (key == "closed_hold_sec")
            ok = to_double(val, cfg.detect.closed_hold_sec);
        else if (key == "open_hold_sec")
            ok = to_double(val, cfg.detect.open_hold_sec);
        else if (key == "trigger_mode") {
            std::string m = lower(val);
            if (m == "first_of_day")
                cfg.trigger.mode = TriggerMode::FirstOfDay;
            else if (m == "every")
                cfg.trigger.mode = TriggerMode::Every;
            else
                ok = false;
        }
        else if (key == "day_start")
            ok = to_minutes(val, cfg.trigger.day_start_min);
        else if (key == "active_days")
            ok = to_days(val, cfg.trigger.days_mask);
        else if (key == "active_from")
            ok = to_minutes(val, cfg.trigger.active_from_min);
        else if (key == "active_until")
            ok = to_minutes(val, cfg.trigger.active_until_min);
        else if (key == "state_file")
            cfg.trigger.state_file = val;
        else if (key == "on_open_command")
            cfg.on_open_command = val;
        else if (key == "snapshot_dir")
            cfg.snapshot_dir = val;
        else {
            err = path + ":" + std::to_string(lineno) + ": unknown key '" + key + "'";
            return false;
        }

        if (!ok) {
            err = path + ":" + std::to_string(lineno) + ": bad value for '" + key + "'";
            return false;
        }
    }

    if (cfg.detect.open_threshold >= cfg.detect.closed_threshold) {
        err = "open_threshold must be below closed_threshold";
        return false;
    }
    if (cfg.detector == DetectorKind::Model && cfg.model_file.empty()) {
        err = "detector = model needs model_file";
        return false;
    }
    return true;
}

bool resolve_votes(Config& cfg, std::string& err)
{
    const int n = static_cast<int>(cfg.squares.size());
    if (n == 0) {
        err = "no roi set. Run calibrate first.";
        return false;
    }
    int& closed = cfg.detect.closed_votes;
    int& open = cfg.detect.open_votes;
    // A person hides some red. Only an opening hides nearly all of it.
    // So closed takes a majority, and open takes four in five, rounded up.
    if (closed == 0)
        closed = n / 2 + 1;
    if (open == 0)
        open = (4 * n + 4) / 5;

    const std::string have = " (there are " + std::to_string(n) + " squares)";
    if (closed > n || open > n) {
        err = "closed_votes and open_votes cannot exceed the number of squares" + have;
        return false;
    }
    if (closed + open <= n) {
        err = "closed_votes + open_votes must exceed the number of squares" + have + ", or both could win at once";
        return false;
    }
    return true;
}

namespace {

// True if line sets key, as in "key = ...".
bool sets_key(const std::string& line, const std::string& key)
{
    std::string t = trim(line);
    return t.rfind(key, 0) == 0 && trim(t.substr(key.size())).rfind('=', 0) == 0;
}

} // namespace

bool save_squares(
    const std::string& path,
    const std::vector<cv::Rect>& squares,
    const cv::Size& frame,
    std::string& err)
{
    std::ifstream in(path);
    if (!in) {
        err = "cannot open " + path;
        return false;
    }
    std::string block;
    for (const cv::Rect& r : squares)
        block += "roi = " + std::to_string(r.x) + ", " + std::to_string(r.y) + ", " + std::to_string(r.width) + ", " +
                 std::to_string(r.height) + "\n";
    block += "frame_size = " + std::to_string(frame.width) + ", " + std::to_string(frame.height) + "\n";

    // The new block takes the place of the first roi line. Old lines go.
    std::string out, line;
    bool written = false;
    while (std::getline(in, line)) {
        if (sets_key(line, "frame_size"))
            continue;
        if (sets_key(line, "roi")) {
            if (!written)
                out += block;
            written = true;
            continue;
        }
        out += line + "\n";
    }
    in.close();
    if (!written)
        out += block;

    std::ofstream o(path, std::ios::trunc);
    if (!(o << out)) {
        err = "cannot write " + path;
        return false;
    }
    return true;
}
