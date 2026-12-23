#include "source.h"

#include "log.h"
#include "platform.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>

namespace {

std::int64_t now_ms()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

bool all_digits(const std::string& s)
{
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

} // namespace

FrameSource::FrameSource(std::string spec)
    : m_spec(std::move(spec))
{
    std::error_code ec;
    m_is_file = std::filesystem::is_regular_file(m_spec, ec);
}

FrameSource::~FrameSource()
{
    m_running = false;
    if (m_reader.joinable())
        m_reader.join();
}

bool FrameSource::open()
{
    if (all_digits(m_spec))
        return m_cap.open(std::atoi(m_spec.c_str()));
    if (m_is_file)
        return m_cap.open(m_spec);

    // RTSP over UDP drops packets on busy networks. TCP is steadier.
    // Users can still override this from the environment.
    if (m_spec.rfind("rtsp://", 0) == 0)
        Platform::set_env_default("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp");

    // Timeouts keep a dead stream from hanging the reader.
    return m_cap.open(
        m_spec, cv::CAP_FFMPEG, { cv::CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv::CAP_PROP_READ_TIMEOUT_MSEC, 10000 });
}

bool FrameSource::start()
{
    if (m_is_file)
        return open();
    m_running = true;
    m_last_frame_ms = now_ms();
    m_reader = std::thread(&FrameSource::reader_loop, this);
    return true;
}

void FrameSource::reader_loop()
{
    int backoff_sec = 1;
    cv::Mat frame;
    while (m_running) {
        if (!m_cap.isOpened()) {
            if (!open()) {
                log_line("cannot open source, retrying in " + std::to_string(backoff_sec) + "s");
                for (int i = 0; i < backoff_sec * 10 && m_running; ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                backoff_sec = std::min(backoff_sec * 2, 30);
                continue;
            }
            log_line("source opened");
            backoff_sec = 1;
        }

        if (!m_cap.read(frame) || frame.empty()) {
            log_line("stream lost, reconnecting");
            m_cap.release();
            continue;
        }

        std::lock_guard<std::mutex> lock(m_mu);
        cv::swap(frame, m_newest);
        ++m_newest_seq;
        m_last_frame_ms = now_ms();
    }
    m_cap.release();
}

bool FrameSource::latest(cv::Mat& out, std::uint64_t& seq)
{
    std::lock_guard<std::mutex> lock(m_mu);
    if (m_newest_seq == seq || m_newest.empty())
        return false;
    m_newest.copyTo(out);
    seq = m_newest_seq;
    return true;
}

double FrameSource::seconds_since_frame() const
{
    return (now_ms() - m_last_frame_ms) / 1000.0;
}

bool FrameSource::frame_at(double t, cv::Mat& out, double& frame_t)
{
    // Grab is cheap. Decode only the frame we keep.
    while (m_cap.grab()) {
        double ms = m_cap.get(cv::CAP_PROP_POS_MSEC);
        if (ms / 1000.0 + 1e-6 >= t) {
            frame_t = ms / 1000.0;
            return m_cap.retrieve(out) && !out.empty();
        }
    }
    return false;
}
