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
        "  veilwatch run -c CONFIG [--source SRC] [--preview] [--verbose]\n"
        "                [--trace FILE.csv] [--ignore-schedule] [--dry-run]\n"
        "\n"
        "calibrate  Pick the veil rectangle and save it to the config.\n"
        "           Drag a box and press ENTER, or pass --roi on a headless machine.\n"
        "           --image uses a screenshot. --at picks a time in a video file.\n"
        "           --save-frame alone saves the frame and exits.\n"
        "run        Watch the source and run on_open_command when the veil opens.\n"
        "           --preview shows the frame, --verbose logs every sample,\n"
        "           --trace writes every sample to CSV for tuning,\n"
        "           --ignore-schedule skips days and hours (for testing),\n"
        "           --dry-run logs the trigger but runs no command.");
}

struct Args {
    std::string command, config, source, image, roi, save_frame, trace;
    double at = 0;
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

// Draws the roi and the reading on a copy of the frame.
cv::Mat annotate(const cv::Mat& frame, const cv::Rect& roi, double fraction, VeilState state) {
    cv::Mat view = frame.clone();
    cv::Scalar color = state == VeilState::Open     ? cv::Scalar(0, 255, 0)
                       : state == VeilState::Closed ? cv::Scalar(0, 0, 255)
                                                    : cv::Scalar(0, 255, 255);
    cv::rectangle(view, roi, color, 2);
    std::string text = "red " + fmt(fraction, "%.2f") + "  " + to_string(state);
    cv::Point at(roi.x, std::max(20, roi.y - 8));
    cv::putText(view, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 4);
    cv::putText(view, text, at, cv::FONT_HERSHEY_SIMPLEX, 0.7, color, 2);
    return view;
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
        return src.frame_at(a.at, frame, t);
    }
    std::uint64_t seq = 0;
    for (int i = 0; i < 300 && !g_stop; ++i) {  // up to 30 s
        if (src.latest(frame, seq)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

// Prints what the colors in the roi look like, to guide tuning.
void print_roi_stats(const cv::Mat& frame, const cv::Rect& roi, const ColorConfig& c) {
    double f = crimson_fraction(frame, roi, c);
    std::printf("red share with current settings: %.3f\n", f);

    cv::Mat hsv;
    cv::cvtColor(frame(roi), hsv, cv::COLOR_BGR2HSV);
    int hist[180] = {};
    double sat_sum = 0, val_sum = 0;
    int n = 0;
    for (int y = 0; y < hsv.rows; ++y) {
        for (int x = 0; x < hsv.cols; ++x) {
            cv::Vec3b p = hsv.at<cv::Vec3b>(y, x);
            if (p[1] < 50 || p[2] < 30) continue;  // skip grey and black
            ++hist[p[0]];
            sat_sum += p[1];
            val_sum += p[2];
            ++n;
        }
    }
    if (n == 0) {
        std::puts("roi has almost no saturated color. Is the veil closed in this frame?");
        return;
    }
    int mode = 0;
    for (int h = 1; h < 180; ++h)
        if (hist[h] > hist[mode]) mode = h;
    std::printf("colored pixels: %d of %d\n", n, roi.area());
    std::printf("most common hue: %d (red is near 0 or 179)\n", mode);
    std::printf("average saturation: %.0f   average value: %.0f\n", sat_sum / n, val_sum / n);
    std::puts("Tip: calibrate on a frame with the veil CLOSED. Aim for a red share well above "
              "closed_threshold. Then check an OPEN frame with --image or --at.");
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

    std::printf("roi = %d, %d, %d, %d\n", roi.x, roi.y, roi.width, roi.height);
    print_roi_stats(frame, roi, cfg.color);

    if (!a.save_frame.empty()) {
        double f = crimson_fraction(frame, roi, cfg.color);
        cv::imwrite(a.save_frame, annotate(frame, roi, f, VeilState::Unknown));
        std::printf("saved %s\n", a.save_frame.c_str());
    }

    std::string err;
    if (!save_roi(a.config, roi, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("saved roi to %s\n", a.config.c_str());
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
    bool roi_warned = false;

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
    if (!parse_args(argc, argv, args) || (args.command != "calibrate" && args.command != "run")) {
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

    return args.command == "calibrate" ? cmd_calibrate(args, cfg) : cmd_run(args, cfg);
}
