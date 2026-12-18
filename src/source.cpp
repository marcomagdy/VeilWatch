#include "source.h"

#include "log.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>

namespace {

std::int64_t now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

bool all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

}  // namespace

FrameSource::FrameSource(std::string spec) : spec_(std::move(spec)) {
    std::error_code ec;
    is_file_ = std::filesystem::is_regular_file(spec_, ec);
}

FrameSource::~FrameSource() {
    running_ = false;
    if (reader_.joinable()) reader_.join();
}

bool FrameSource::open() {
    if (all_digits(spec_)) return cap_.open(std::atoi(spec_.c_str()));
    if (is_file_) return cap_.open(spec_);

    // RTSP over UDP drops packets on busy networks. TCP is steadier.
    // Users can still override this from the environment.
    if (spec_.rfind("rtsp://", 0) == 0) setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp", 0);

    // Timeouts keep a dead stream from hanging the reader.
    return cap_.open(spec_, cv::CAP_FFMPEG,
                     {cv::CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv::CAP_PROP_READ_TIMEOUT_MSEC, 10000});
}

bool FrameSource::start() {
    if (is_file_) return open();
    running_ = true;
    last_frame_ms_ = now_ms();
    reader_ = std::thread(&FrameSource::reader_loop, this);
    return true;
}

void FrameSource::reader_loop() {
    int backoff_sec = 1;
    cv::Mat frame;
    while (running_) {
        if (!cap_.isOpened()) {
            if (!open()) {
                log_line("cannot open source, retrying in " + std::to_string(backoff_sec) + "s");
                for (int i = 0; i < backoff_sec * 10 && running_; ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                backoff_sec = std::min(backoff_sec * 2, 30);
                continue;
            }
            log_line("source opened");
            backoff_sec = 1;
        }

        if (!cap_.read(frame) || frame.empty()) {
            log_line("stream lost, reconnecting");
            cap_.release();
            continue;
        }

        std::lock_guard<std::mutex> lock(mu_);
        cv::swap(frame, newest_);
        ++newest_seq_;
        last_frame_ms_ = now_ms();
    }
    cap_.release();
}

bool FrameSource::latest(cv::Mat& out, std::uint64_t& seq) {
    std::lock_guard<std::mutex> lock(mu_);
    if (newest_seq_ == seq || newest_.empty()) return false;
    newest_.copyTo(out);
    seq = newest_seq_;
    return true;
}

double FrameSource::seconds_since_frame() const {
    return (now_ms() - last_frame_ms_) / 1000.0;
}

bool FrameSource::frame_at(double t, cv::Mat& out, double& frame_t) {
    // Grab is cheap. Decode only the frame we keep.
    while (cap_.grab()) {
        double ms = cap_.get(cv::CAP_PROP_POS_MSEC);
        if (ms / 1000.0 + 1e-6 >= t) {
            frame_t = ms / 1000.0;
            return cap_.retrieve(out) && !out.empty();
        }
    }
    return false;
}
