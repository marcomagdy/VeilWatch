// veilwatch: watch a fixed region of a video feed and act when a crimson veil opens.

#include "action.h"
#include "config.h"
#include "detector.h"
#include "log.h"
#include "schedule.h"
#include "source.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

namespace {

volatile std::sig_atomic_t g_stop = 0;
void on_signal(int) { g_stop = 1; }

void usage() {
    std::puts(
        "usage:\n"
        "  veilwatch calibrate -c CONFIG [--source SRC] [--image FILE] [--at SEC]\n"
        "                      [--roi X,Y,W,H] [--save-frame FILE]\n"
        "  veilwatch check -c CONFIG IMAGE_OR_VIDEO [--at SEC] [--save-frame FILE]\n"
        "  veilwatch run -c CONFIG [--source SRC] [--preview] [--verbose]\n"
        "                [--trace FILE.csv] [--ignore-schedule] [--dry-run]\n"
        "\n"
        "calibrate  Pick the veil rectangle and save it to the config.\n"
        "           Drag a box and press ENTER, or pass --roi on a headless machine.\n"
        "           --image uses a screenshot. --at picks a time in a video file.\n"
        "           --save-frame alone saves the frame and exits.\n"
        "check      Test the saved rectangle and colors. Changes nothing.\n"
        "           An image, or a video frame with --at: says CLOSED, OPEN or NEITHER.\n"
        "           A whole video: lists every change and where it would fire.\n"
        "           --save-frame writes the frame with counted pixels painted green.\n"
        "run        Watch the source and run on_open_command when the veil opens.\n"
        "           --preview shows the frame, --verbose logs every sample,\n"
        "           --trace writes every sample to CSV for tuning,\n"
        "           --ignore-schedule skips days and hours (for testing),\n"
        "           --dry-run logs the trigger but runs no command.");
}

struct Args {
    std::string command, config, source, image, roi, save_frame, trace, input;
    double at = -1;
    bool preview = false, verbose = false, ignore_schedule = false, dry_run = false;
};

bool parse_args(int argc, char** argv, Args& a) {
    if (argc < 2) return false;
    a.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](std::string& out) {
            if (i + 1 >= argc) return false;
            out = argv[++i];
            return true;
        };
        std::string tmp;
        bool ok = true;
        if (k == "-c" || k == "--config") ok = next(a.config);
        else if (k == "--source") ok = next(a.source);
        else if (k == "--image") ok = next(a.image);
        else if (k == "--roi") ok = next(a.roi);
        else if (k == "--save-frame") ok = next(a.save_frame);
        else if (k == "--trace") ok = next(a.trace);
        else if (k == "--at") { ok = next(tmp); a.at = std::atof(tmp.c_str()); }
        else if (k == "--preview") a.preview = true;
        else if (k == "--verbose") a.verbose = true;
        else if (k == "--ignore-schedule") a.ignore_schedule = true;
        else if (k == "--dry-run") a.dry_run = true;
        else if (k[0] != '-' && a.input.empty()) a.input = k;
        else ok = false;
        if (!ok) {
            std::fprintf(stderr, "bad argument: %s\n", k.c_str());
            return false;
        }
    }
    return !a.config.empty();
}

std::string fmt(double v, const char* f = "%.3f") {
    char buf[32];
    std::snprintf(buf, sizeof buf, f, v);
    return buf;
}

// Seconds as H:MM:SS.
std::string clock_time(double sec) {
    int s = static_cast<int>(sec);
    char buf[32];
    std::snprintf(buf, sizeof buf, "%d:%02d:%02d", s / 3600, s / 60 % 60, s % 60);
    return buf;
}

bool is_image_file(const std::string& path) {
    std::string ext = std::filesystem::path(path).extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".webp" ||
           ext == ".tif" || ext == ".tiff";
}

// Warns when a frame differs in size from the one the roi was drawn on.
// A crop or another resolution puts the rectangle over the wrong spot.
bool frame_matches(const cv::Mat& frame, const Config& cfg) {
    if (cfg.frame_size.empty() || frame.size() == cfg.frame_size) return true;
    std::fprintf(stderr,
                 "WARNING: this frame is %dx%d, but the rectangle was drawn on a %dx%d frame.\n"
                 "         The rectangle is over the wrong spot. Use a full, uncropped frame\n"
                 "         from the same stream, or recalibrate.\n",
                 frame.cols, frame.rows, cfg.frame_size.width, cfg.frame_size.height);
    return false;
}

// Draws the roi and the reading on a copy of the frame.
cv::Mat annotate(const cv::Mat& frame, const cv::Rect& roi, double fraction, VeilState state,
                 const char* label = nullptr) {
    cv::Mat view = frame.clone();
    cv::Scalar color = state == VeilState::Open     ? cv::Scalar(0, 255, 0)
                       : state == VeilState::Closed ? cv::Scalar(0, 0, 255)
                                                    : cv::Scalar(0, 255, 255);
    cv::rectangle(view, roi, color, 2);
    std::string text = "red " + fmt(fraction, "%.2f") + "  " + (label ? label : to_string(state));
    cv::Point at(roi.x, std::max(20, roi.y - 8));
    cv::putText(view, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 4);
    cv::putText(view, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
    return view;
}

// Like annotate, but paints every pixel counted as red bright green.
// Shows at a glance what the colors catch and what they miss.
bool save_counted(const std::string& path, const cv::Mat& frame, const Config& cfg) {
    cv::Mat mask;
    double f = crimson_fraction(frame, cfg.roi, cfg.color, &mask);
    if (f < 0) return false;
    cv::Mat view = frame.clone();
    view(cfg.roi).setTo(cv::Scalar(0, 255, 0), mask);
    VeilState s = f >= cfg.detect.closed_threshold ? VeilState::Closed
                  : f <= cfg.detect.open_threshold ? VeilState::Open
                                                   : VeilState::Unknown;
    view = annotate(view, cfg.roi, f, s, s == VeilState::Unknown ? "NEITHER" : nullptr);
    if (!cv::imwrite(path, view)) return false;
    std::printf("saved %s (green = counted as red)\n", path.c_str());
    return true;
}

// Gets one frame from an image, a file at a time, or a live source.
bool grab_one_frame(const Args& a, const std::string& source, cv::Mat& frame) {
    if (!a.image.empty()) {
        frame = cv::imread(a.image);
        return !frame.empty();
    }
    FrameSource src(source);
    if (!src.start()) return false;
    if (src.is_file()) {
        double t = 0;
        return src.frame_at(std::max(0.0, a.at), frame, t);
    }
    std::uint64_t seq = 0;
    for (int i = 0; i < 300 && !g_stop; ++i) {  // up to 30 s
        if (src.latest(frame, seq)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

// Says in plain words what one red share means under the config.
void print_verdict(double f, const DetectConfig& d) {
    std::printf("red share: %.3f  (%.0f%% of the rectangle counts as red)\n", f, f * 100);
    if (f >= d.closed_threshold) {
        std::printf("verdict:   CLOSED. At or above closed_threshold (%.2f).\n", d.closed_threshold);
    } else if (f <= d.open_threshold) {
        std::printf("verdict:   OPEN. At or below open_threshold (%.2f).\n", d.open_threshold);
    } else {
        std::printf("verdict:   NEITHER. Between open_threshold (%.2f) and closed_threshold (%.2f).\n"
                    "           If the veil is closed in this frame, it would never register\n"
                    "           as closed, so nothing would fire. Move the rectangle onto plain\n"
                    "           red, away from embroidery and lettering, or adjust the colors.\n",
                    d.open_threshold, d.closed_threshold);
    }
}

// Prints the colors in the roi next to the config's limits, to guide tuning.
void print_color_stats(const cv::Mat& frame, const cv::Rect& roi, const ColorConfig& c) {
    cv::Mat hsv;
    cv::cvtColor(frame(roi), hsv, cv::COLOR_BGR2HSV);
    int hist[180] = {};
    double sat_sum = 0, val_sum = 0;
    int n = 0;
    for (int y = 0; y < hsv.rows; ++y) {
        for (int x = 0; x < hsv.cols; ++x) {
            cv::Vec3b p = hsv.at<cv::Vec3b>(y, x);
            if (p[1] < 50 || p[2] < 15) continue;  // skip grey and black
            ++hist[p[0]];
            sat_sum += p[1];
            val_sum += p[2];
            ++n;
        }
    }
    std::puts("\ncolors in the rectangle (grey and black left out):");
    if (n == 0) {
        std::puts("  almost no color at all");
        return;
    }
    int mode = 0;
    for (int h = 1; h < 180; ++h)
        if (hist[h] > hist[mode]) mode = h;
    std::printf("  most common hue:    %3d   counts as red if <= %d or >= %d\n", mode,
                c.hue_low_max, c.hue_high_min);
    std::printf("  average saturation: %3.0f   counts as red if >= %d\n", sat_sum / n, c.sat_min);
    std::printf("  average brightness: %3.0f   counts as red if %d to %d\n", val_sum / n, c.val_min,
                c.val_max);
    std::puts("  These are averages over every colored pixel, gold included.");
}

int cmd_calibrate(const Args& a, Config& cfg) {
    std::string source = a.source.empty() ? cfg.source : a.source;
    cv::Mat frame;
    if (!grab_one_frame(a, source, frame)) {
        std::fprintf(stderr, "could not get a frame\n");
        return 1;
    }
    std::printf("frame size: %dx%d\n", frame.cols, frame.rows);

    // Headless: save the raw frame, so coordinates can be read in an image editor.
    if (!a.save_frame.empty() && a.roi.empty()) {
        if (!cv::imwrite(a.save_frame, frame)) return 1;
        std::printf("saved %s. Read the veil's x,y,w,h from it and pass --roi.\n", a.save_frame.c_str());
        return 0;
    }

    cv::Rect roi;
    if (!a.roi.empty()) {
        if (!parse_roi(a.roi, roi)) {
            std::fprintf(stderr, "bad --roi, expected X,Y,W,H\n");
            return 1;
        }
    } else {
        roi = cv::selectROI("veilwatch: drag over the veil, then ENTER", frame, true, false);
        cv::destroyAllWindows();
    }
    if (roi.area() == 0 || (roi & cv::Rect(0, 0, frame.cols, frame.rows)) != roi) {
        std::fprintf(stderr, "no valid rectangle chosen\n");
        return 1;
    }

    std::string err;
    if (!save_roi(a.config, roi, frame.size(), err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    cfg.roi = roi;
    std::printf("roi = %d, %d, %d, %d  (saved to %s)\n\n", roi.x, roi.y, roi.width, roi.height,
                a.config.c_str());

    print_verdict(crimson_fraction(frame, roi, cfg.color), cfg.detect);
    print_color_stats(frame, roi, cfg.color);
    if (!a.save_frame.empty()) save_counted(a.save_frame, frame, cfg);

    std::printf("\nThis frame should be CLOSED. Next, test an open frame:\n"
                "  veilwatch check -c %s OPEN_IMAGE_OR_VIDEO\n", a.config.c_str());
    return 0;
}

// Runs a whole video through the tracker and reports every change.
int check_video(const Args& a, const Config& cfg, FrameSource& src) {
    const double period = 1.0 / cfg.sample_fps;
    bool first_only = cfg.trigger.mode == TriggerMode::FirstOfDay;
    VeilTracker tracker(cfg.detect);
    cv::Mat frame;
    double t = 0, frame_t = 0, lo = 1, hi = 0;
    int samples = 0, between = 0, fires = 0;
    bool ever_closed = false, size_checked = false;

    std::printf("scanning %s at %g samples per second...\n\n", a.input.c_str(), cfg.sample_fps);
    while (!g_stop && src.frame_at(t, frame, frame_t)) {
        t = frame_t + period;
        if (!size_checked) {
            frame_matches(frame, cfg);
            size_checked = true;
        }
        double f = crimson_fraction(frame, cfg.roi, cfg.color);
        if (f < 0) {
            std::fprintf(stderr, "rectangle is outside the %dx%d frame. Recalibrate.\n", frame.cols,
                         frame.rows);
            return 1;
        }
        ++samples;
        lo = std::min(lo, f);
        hi = std::max(hi, f);
        if (f > cfg.detect.open_threshold && f < cfg.detect.closed_threshold) ++between;

        if (!tracker.update(frame_t, f)) continue;
        std::string note;
        bool save_now = false;
        if (tracker.state() == VeilState::Closed) ever_closed = true;
        if (tracker.state() == VeilState::Open && tracker.previous() == VeilState::Closed) {
            if (fires == 0 || !first_only) {
                note = "  <- would fire";
                save_now = fires == 0 && !a.save_frame.empty();
            } else {
                note = "  (not first of the day, ignored)";
            }
            ++fires;
        } else if (tracker.state() == VeilState::Open) {
            note = "  (never seen closed first, ignored)";
        }
        std::printf("  %s  %-6s  red %.3f%s\n", clock_time(frame_t).c_str(), to_string(tracker.state()),
                    f, note.c_str());
        if (save_now) save_counted(a.save_frame, frame, cfg);
    }

    if (samples == 0) {
        std::fprintf(stderr, "no frames read\n");
        return 1;
    }
    std::printf("\n%d samples. red share ranged %.3f to %.3f.\n", samples, lo, hi);
    std::printf("%.0f%% of samples were NEITHER (between %.2f and %.2f).\n", 100.0 * between / samples,
                cfg.detect.open_threshold, cfg.detect.closed_threshold);
    if (!ever_closed)
        std::puts("The veil never registered as CLOSED, so nothing would fire. "
                  "Check a closed frame with --at.");
    else if (fires == 0)
        std::puts("The veil never registered as OPEN after being closed, so nothing would fire.");
    std::puts("Days, hours and the state file are ignored here.");
    return 0;
}

int cmd_check(const Args& a, Config& cfg) {
    if (a.input.empty()) {
        std::fprintf(stderr, "check needs an image or video file\n");
        return 2;
    }
    if (cfg.roi.area() == 0) {
        std::fprintf(stderr, "no roi set. Run calibrate first.\n");
        return 1;
    }

    cv::Mat frame;
    FrameSource src(a.input);
    if (is_image_file(a.input)) {
        frame = cv::imread(a.input);
        if (frame.empty()) {
            std::fprintf(stderr, "cannot read %s\n", a.input.c_str());
            return 1;
        }
    } else {
        if (!src.is_file() || !src.start()) {
            std::fprintf(stderr, "cannot open video %s\n", a.input.c_str());
            return 1;
        }
        if (a.at < 0) return check_video(a, cfg, src);
        double t = 0;
        if (!src.frame_at(a.at, frame, t)) {
            std::fprintf(stderr, "no frame at %.1f s\n", a.at);
            return 1;
        }
        std::printf("frame at %s\n", clock_time(t).c_str());
    }

    std::printf("frame size: %dx%d\n", frame.cols, frame.rows);
    std::printf("roi = %d, %d, %d, %d\n\n", cfg.roi.x, cfg.roi.y, cfg.roi.width, cfg.roi.height);
    frame_matches(frame, cfg);
    double f = crimson_fraction(frame, cfg.roi, cfg.color);
    if (f < 0) {
        std::fprintf(stderr, "the rectangle does not fit this frame. Use a full frame from the "
                             "same stream, not a crop.\n");
        return 1;
    }
    print_verdict(f, cfg.detect);
    print_color_stats(frame, cfg.roi, cfg.color);
    if (!a.save_frame.empty()) save_counted(a.save_frame, frame, cfg);
    return 0;
}

int cmd_run(const Args& a, Config& cfg) {
    if (!a.source.empty()) cfg.source = a.source;
    if (cfg.source.empty()) {
        std::fprintf(stderr, "no source set\n");
        return 1;
    }
    if (cfg.roi.area() == 0) {
        std::fprintf(stderr, "no roi set. Run calibrate first.\n");
        return 1;
    }

    FrameSource src(cfg.source);
    if (!src.start()) {
        std::fprintf(stderr, "cannot open %s\n", cfg.source.c_str());
        return 1;
    }

    VeilTracker tracker(cfg.detect);
    Schedule schedule(cfg.trigger, a.ignore_schedule);

    std::ofstream trace;
    if (!a.trace.empty()) {
        trace.open(a.trace, std::ios::trunc);
        trace << "wall_time,t_sec,red_share,state\n";
    }

    log_line("watching " + cfg.source + (src.is_file() ? " (file)" : " (live)"));
    bool roi_warned = false, size_warned = false;

    // One sample: measure, update state, maybe fire.
    auto process = [&](const cv::Mat& frame, double t) {
        cv::Mat mask;
        double f = crimson_fraction(frame, cfg.roi, cfg.color, a.preview ? &mask : nullptr);
        if (f < 0) {
            if (!roi_warned)
                log_line("roi is outside the " + std::to_string(frame.cols) + "x" +
                         std::to_string(frame.rows) + " frame. Recalibrate.");
            roi_warned = true;
            return;
        }
        roi_warned = false;
        if (!size_warned) {
            frame_matches(frame, cfg);
            size_warned = true;
        }

        bool changed = tracker.update(t, f);
        std::time_t now = std::time(nullptr);

        if (trace.is_open())
            trace << local_time_string(now) << "," << fmt(t) << "," << fmt(f) << ","
                  << to_string(tracker.state()) << "\n";
        if (a.verbose)
            log_line("t=" + fmt(t, "%.1f") + " red=" + fmt(f) + " " + to_string(tracker.state()));

        if (changed) {
            log_line(std::string("veil ") + to_string(tracker.state()) + " (red share " + fmt(f) +
                     ", t=" + fmt(t, "%.1f") + ")");

            // Fire only on a seen CLOSED -> OPEN change. Starting up with the
            // veil already open fires nothing.
            if (tracker.state() == VeilState::Open && tracker.previous() == VeilState::Closed) {
                std::string why;
                if (!schedule.should_fire(now, why)) {
                    log_line("opening ignored: " + why);
                } else {
                    std::string snap;
                    if (!cfg.snapshot_dir.empty()) {
                        std::error_code ec;
                        std::filesystem::create_directories(cfg.snapshot_dir, ec);
                        snap = cfg.snapshot_dir + "/opened-" +
                               local_time_string(now, "%Y%m%d-%H%M%S") + ".jpg";
                        if (!cv::imwrite(snap, annotate(frame, cfg.roi, f, tracker.state()))) snap.clear();
                    }
                    log_line("TRIGGER: veil opened" + (snap.empty() ? "" : ", snapshot " + snap));
                    if (a.dry_run || cfg.on_open_command.empty()) {
                        log_line("no command run" + std::string(a.dry_run ? " (dry run)" : ""));
                    } else {
                        run_command(cfg.on_open_command, {{"VEILWATCH_EVENT", "opened"},
                                                          {"VEILWATCH_TIME", local_time_string(now)},
                                                          {"VEILWATCH_RED_SHARE", fmt(f)},
                                                          {"VEILWATCH_SNAPSHOT", snap}});
                    }
                    schedule.mark_fired(now);
                }
            }
        }

        if (a.preview) {
            cv::imshow("veilwatch", annotate(frame, cfg.roi, f, tracker.state()));
            cv::imshow("veilwatch: red mask", mask);
            int key = cv::waitKey(1);
            if (key == 'q' || key == 27) g_stop = 1;
        }
    };

    const double period = 1.0 / cfg.sample_fps;
    cv::Mat frame;

    if (src.is_file()) {
        // Sample by media time, as fast as the machine allows.
        double t = 0, frame_t = 0;
        while (!g_stop && src.frame_at(t, frame, frame_t)) {
            process(frame, frame_t);
            t = frame_t + period;
        }
        log_line("end of file");
    } else {
        using clock = std::chrono::steady_clock;
        const auto start = clock::now();
        const auto step = std::chrono::duration_cast<clock::duration>(std::chrono::duration<double>(period));
        auto next = start;
        std::uint64_t seq = 0;
        bool stale_warned = false;

        while (!g_stop) {
            next += step;
            std::this_thread::sleep_until(next);
            reap_commands();

            if (!src.latest(frame, seq)) {
                if (src.seconds_since_frame() > 15 && !stale_warned) {
                    log_line("no new frames for 15 s");
                    stale_warned = true;
                }
                continue;
            }
            stale_warned = false;
            double t = std::chrono::duration<double>(clock::now() - start).count();
            process(frame, t);
        }
    }

    reap_commands();
    log_line("stopped");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    bool parsed = parse_args(argc, argv, args);
    bool known = args.command == "calibrate" || args.command == "check" || args.command == "run";
    if (!parsed || !known) {
        usage();
        return 2;
    }

    Config cfg;
    std::string err;
    if (!load_config(args.config, cfg, err)) {
        std::fprintf(stderr, "config error: %s\n", err.c_str());
        return 1;
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    if (args.command == "calibrate") return cmd_calibrate(args, cfg);
    if (args.command == "check") return cmd_check(args, cfg);
    return cmd_run(args, cfg);
}
