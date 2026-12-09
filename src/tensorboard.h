#pragma once
// Writes TensorBoard event files (scalars and histograms), with no protobuf or TensorFlow dependency:
//
//   SummaryWriter tb("runs/exp1");
//   tb.add_scalar("loss/train", loss->item(), step);
//   tb.add_histogram("weights/fc1", model.fc1.W, step);
//   // then: tensorboard --logdir runs
//
// Each record is the protobuf encoding of an Event, framed and checksummed (CRC-32C) the way TensorFlow's
// record writer does it, so TensorBoard reads the file while training is still writing it.

#include "tensor.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace tensorboard_detail {

inline uint32_t crc32c(const char* data, size_t n) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? (c >> 1) ^ 0x82f63b78u : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) crc = table[(crc ^ (uint8_t)data[i]) & 0xff] ^ (crc >> 8);
    return crc ^ 0xffffffffu;
}
inline uint32_t masked_crc(const char* data, size_t n) {
    uint32_t c = crc32c(data, n);
    return ((c >> 15) | (c << 17)) + 0xa282ead8u;
}

// Minimal protobuf encoding
struct Proto {
    std::string bytes;
    void varint(uint64_t v) {
        while (v >= 0x80) {
            bytes.push_back((char)((v & 0x7f) | 0x80));
            v >>= 7;
        }
        bytes.push_back((char)v);
    }
    void key(int field, int wire) { varint((uint64_t)((field << 3) | wire)); }
    void int64_field(int field, int64_t v) {
        key(field, 0);
        varint((uint64_t)v);
    }
    void double_field(int field, double v) {
        key(field, 1);
        char b[8];
        std::memcpy(b, &v, 8);
        bytes.append(b, 8);
    }
    void float_field(int field, float v) {
        key(field, 5);
        char b[4];
        std::memcpy(b, &v, 4);
        bytes.append(b, 4);
    }
    void bytes_field(int field, const std::string& v) {
        key(field, 2);
        varint(v.size());
        bytes += v;
    }
    void packed_doubles(int field, const std::vector<double>& v) {
        std::string b(v.size() * 8, '\0');
        if (!v.empty()) std::memcpy(&b[0], v.data(), b.size());
        bytes_field(field, b);
    }
};

}  // namespace tensorboard_detail

class SummaryWriter {
public:
    explicit SummaryWriter(const std::string& log_dir) : dir_(log_dir) {
        make_dirs(log_dir);
        auto now = std::chrono::system_clock::now().time_since_epoch();
        auto secs = std::chrono::duration_cast<std::chrono::seconds>(now).count();
        path_ = log_dir + "/events.out.tfevents." + std::to_string(secs) + ".dummygrad";
        out_.open(path_, std::ios::binary | std::ios::app);
        if (!out_) throw std::runtime_error("SummaryWriter: cannot open " + path_);
        tensorboard_detail::Proto e;
        e.double_field(1, wall_time());
        e.bytes_field(3, "brain.Event:2");
        write_record(e.bytes);
    }
    ~SummaryWriter() { flush(); }
    SummaryWriter(const SummaryWriter&) = delete;
    SummaryWriter& operator=(const SummaryWriter&) = delete;

    void add_scalar(const std::string& tag, float value, int64_t step) {
        tensorboard_detail::Proto v;
        v.bytes_field(1, tag);
        v.float_field(2, value);
        write_summary(v.bytes, step);
    }
    // Several curves in one chart: tag/name for each
    void add_scalars(const std::string& tag, const std::vector<std::pair<std::string, float>>& values, int64_t step) {
        for (const auto& [name, value] : values) add_scalar(tag + "/" + name, value, step);
    }
    // Distribution of a tensor's values in equal-width bins
    void add_histogram(const std::string& tag, const std::shared_ptr<Tensor>& t, int64_t step, int bins = 30) {
        auto v = t->to_vector();
        if (v.empty()) return;
        double lo = std::numeric_limits<double>::infinity(), hi = -lo, sum = 0, sq = 0;
        size_t finite = 0;
        for (float x : v) {
            if (!std::isfinite(x)) continue;
            lo = std::min(lo, (double)x);
            hi = std::max(hi, (double)x);
            sum += x;
            sq += (double)x * x;
            ++finite;
        }
        if (finite == 0) return;
        if (hi <= lo) hi = lo + 1e-6;
        std::vector<double> limits((size_t)bins), counts((size_t)bins, 0.0);
        double width = (hi - lo) / bins;
        for (int i = 0; i < bins; ++i) limits[(size_t)i] = lo + width * (i + 1);
        limits.back() = std::max(limits.back(), hi);
        for (float x : v) {
            if (!std::isfinite(x)) continue;
            int b = (int)((x - lo) / width);
            counts[(size_t)std::min(std::max(b, 0), bins - 1)] += 1.0;
        }
        tensorboard_detail::Proto h;
        h.double_field(1, lo);
        h.double_field(2, hi);
        h.double_field(3, (double)finite);
        h.double_field(4, sum);
        h.double_field(5, sq);
        h.packed_doubles(6, limits);
        h.packed_doubles(7, counts);
        tensorboard_detail::Proto val;
        val.bytes_field(1, tag);
        val.bytes_field(5, h.bytes);
        write_summary(val.bytes, step);
    }
    // Text shown in TensorBoard's text tab (markdown)
    void add_text(const std::string& tag, const std::string& text, int64_t step) {
        // TensorProto {dtype: DT_STRING = 7, tensor_shape: {}, string_val: text} with the text plugin's metadata
        tensorboard_detail::Proto tensor;
        tensor.int64_field(1, 7);
        tensor.bytes_field(2, "");
        tensor.bytes_field(8, text);
        tensorboard_detail::Proto plugin;
        plugin.bytes_field(1, "text");
        tensorboard_detail::Proto meta;
        meta.bytes_field(1, plugin.bytes);
        tensorboard_detail::Proto val;
        val.bytes_field(1, tag);
        val.bytes_field(9, meta.bytes);
        val.bytes_field(8, tensor.bytes);
        write_summary(val.bytes, step);
    }
    void flush() {
        if (out_) out_.flush();
    }
    const std::string& path() const { return path_; }

private:
    static double wall_time() {
        auto now = std::chrono::system_clock::now().time_since_epoch();
        return (double)std::chrono::duration_cast<std::chrono::microseconds>(now).count() * 1e-6;
    }
    static void make_dirs(const std::string& path) {
        std::string partial;
        for (size_t i = 0; i < path.size(); ++i) {
            partial.push_back(path[i]);
            if (path[i] == '/' || i + 1 == path.size()) mkdir(partial.c_str(), 0755);
        }
    }
    void write_summary(const std::string& value, int64_t step) {
        tensorboard_detail::Proto summary;
        summary.bytes_field(1, value);
        tensorboard_detail::Proto e;
        e.double_field(1, wall_time());
        e.int64_field(2, step);
        e.bytes_field(5, summary.bytes);
        write_record(e.bytes);
    }
    void write_record(const std::string& data) {
        uint64_t len = data.size();
        char header[8];
        std::memcpy(header, &len, 8);
        uint32_t len_crc = tensorboard_detail::masked_crc(header, 8);
        uint32_t data_crc = tensorboard_detail::masked_crc(data.data(), data.size());
        out_.write(header, 8);
        out_.write(reinterpret_cast<const char*>(&len_crc), 4);
        out_.write(data.data(), (std::streamsize)data.size());
        out_.write(reinterpret_cast<const char*>(&data_crc), 4);
        out_.flush();
    }

    std::string dir_, path_;
    std::ofstream out_;
};
