#pragma once

/// Direct rosbag2-sqlite3 reader.
///
/// Why not rosbag2_cpp: on Foxy/Galactic BaseReaderInterface has no seek(), so
/// opening an anchor late in a bag meant scanning every byte before it (measured
/// 120 GB / ~184 s on a 127 GB sensor bag). The sqlite files rosbag2 writes carry
/// `CREATE INDEX timestamp_idx ON messages (timestamp ASC)`, so a range query is
/// an indexed search. Building a per-file (min,max) index costs ~3 s for 127
/// files and lets us open only the files a window actually touches.
///
/// The public surface mirrors what the tuner used from rosbag2_cpp
/// (has_next / read_next / seek / message_count) so the GUI code is unchanged.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <sqlite3.h>
#include <yaml-cpp/yaml.h>
#include <rcutils/types/uint8_array.h>
#include <spdlog/spdlog.h>

namespace camcal {

namespace fs_detail {
inline std::string join(const std::string& dir, const std::string& name) {
  if (dir.empty()) return name;
  return dir.back() == '/' ? dir + name : dir + "/" + name;
}
}  // namespace fs_detail

/// Same shape as rosbag2_storage::SerializedBagMessage for the fields the tuner
/// touches, so `msg->topic_name`, `msg->time_stamp` and `*msg->serialized_data`
/// keep working (get_msg_recv_timestamp() picks time_stamp by SFINAE).
struct BagMessage {
  std::string topic_name;
  int64_t time_stamp = 0;  ///< storage (receive) time, ns
  std::shared_ptr<rcutils_uint8_array_t> serialized_data;
};

/// One split file plus the time span it covers.
struct BagFileSpan {
  std::string path;
  int64_t begin_ns = 0;
  int64_t end_ns = 0;
};

/// Parsed metadata.yaml. Kept minimal on purpose: rosbag2's own struct drags in
/// the whole rosbag2_storage dependency for four fields.
struct BagMetadata {
  std::string dir;
  std::vector<std::string> relative_file_paths;
  std::unordered_map<std::string, std::string> topic_types;
  std::unordered_map<std::string, size_t> topic_counts;
  std::string compression_format;
};

inline BagMetadata load_bag_metadata(const std::string& bag_dir) {
  const std::string path = fs_detail::join(bag_dir, "metadata.yaml");
  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const std::exception& e) {
    throw std::runtime_error("failed to read " + path + ": " + e.what());
  }
  const YAML::Node info = root["rosbag2_bagfile_information"];
  if (!info) throw std::runtime_error("missing rosbag2_bagfile_information in " + path);

  BagMetadata m;
  m.dir = bag_dir;
  for (const auto& f : info["relative_file_paths"]) m.relative_file_paths.push_back(f.as<std::string>());
  if (info["compression_format"]) m.compression_format = info["compression_format"].as<std::string>();
  for (const auto& t : info["topics_with_message_count"]) {
    const auto meta = t["topic_metadata"];
    const std::string name = meta["name"].as<std::string>();
    m.topic_types[name] = meta["type"].as<std::string>();
    m.topic_counts[name] = t["message_count"].as<size_t>();
  }
  if (m.relative_file_paths.empty()) throw std::runtime_error("no split files listed in " + path);
  return m;
}

namespace detail {

/// RAII sqlite handle. sqlite3_close on a busy handle is a leak, not a crash,
/// so finalize statements before letting this go.
struct Db {
  sqlite3* h = nullptr;
  explicit Db(const std::string& path) {
    // Read-only + immutable: the bag is never written while we read, and
    // immutable skips locking, which matters on exfat/USB.
    const std::string uri = "file:" + path + "?mode=ro&immutable=1";
    if (sqlite3_open_v2(uri.c_str(), &h, SQLITE_OPEN_READONLY | SQLITE_OPEN_URI, nullptr) != SQLITE_OK) {
      const std::string msg = h ? sqlite3_errmsg(h) : "open failed";
      if (h) sqlite3_close(h);
      h = nullptr;
      throw std::runtime_error("sqlite open " + path + ": " + msg);
    }
  }
  ~Db() { if (h) sqlite3_close(h); }
  Db(const Db&) = delete;
  Db& operator=(const Db&) = delete;
};

/// (min,max) timestamp per split file. Cached per bag directory for the process:
/// the tuner opens a bag several times (sync probe, navigator, tuning cache) and
/// re-probing 127 files each time would undo the win.
inline const std::vector<BagFileSpan>& file_spans(const BagMetadata& meta) {
  static std::mutex mtx;
  static std::map<std::string, std::vector<BagFileSpan>> cache;
  std::lock_guard<std::mutex> lock(mtx);
  auto it = cache.find(meta.dir);
  if (it != cache.end()) return it->second;

  std::vector<BagFileSpan> spans;
  spans.reserve(meta.relative_file_paths.size());
  size_t skipped = 0;
  for (const auto& rel : meta.relative_file_paths) {
    const std::string path = fs_detail::join(meta.dir, rel);
    try {
      Db db(path);
      sqlite3_stmt* st = nullptr;
      if (sqlite3_prepare_v2(db.h, "SELECT MIN(timestamp), MAX(timestamp) FROM messages", -1, &st, nullptr) != SQLITE_OK) {
        sqlite3_finalize(st);
        ++skipped;
        continue;
      }
      if (sqlite3_step(st) == SQLITE_ROW && sqlite3_column_type(st, 0) != SQLITE_NULL) {
        spans.push_back({path, sqlite3_column_int64(st, 0), sqlite3_column_int64(st, 1)});
      } else {
        ++skipped;
      }
      sqlite3_finalize(st);
    } catch (const std::exception& e) {
      // A truncated split (seen on interrupted copies) must not sink the run.
      spdlog::warn("skipping unreadable split {}: {}", rel, e.what());
      ++skipped;
    }
  }
  if (spans.empty()) throw std::runtime_error("no readable split files under " + meta.dir);
  std::sort(spans.begin(), spans.end(),
            [](const BagFileSpan& a, const BagFileSpan& b) { return a.begin_ns < b.begin_ns; });
  if (skipped) spdlog::warn("{}: {} of {} splits unreadable, continuing with {}",
                            meta.dir, skipped, meta.relative_file_paths.size(), spans.size());
  return cache.emplace(meta.dir, std::move(spans)).first->second;
}

}  // namespace detail

/// Sequential reader over the topics you ask for, in storage-time order.
class BagReader {
public:
  BagReader(const std::string& bag_dir, const std::vector<std::string>& topics)
  : meta_(load_bag_metadata(bag_dir)), spans_(detail::file_spans(meta_)), topics_(topics) {
    if (!meta_.compression_format.empty()) {
      throw std::runtime_error(
        "compressed bags are not supported by the direct sqlite reader (format=" +
        meta_.compression_format + ")");
    }
    for (const auto& t : topics_) {
      if (!meta_.topic_types.count(t)) {
        throw std::runtime_error("topic " + t + " not found in " + bag_dir);
      }
    }
  }

  ~BagReader() { close_current(); }
  BagReader(const BagReader&) = delete;
  BagReader& operator=(const BagReader&) = delete;

  const BagMetadata& metadata() const { return meta_; }
  size_t message_count(const std::string& topic) const {
    const auto it = meta_.topic_counts.find(topic);
    return it == meta_.topic_counts.end() ? 0 : it->second;
  }

  /// Skip everything before \p timestamp_ns. Jumps straight to the split that
  /// covers it -- this is the whole point of the class.
  void seek(int64_t timestamp_ns) {
    close_current();
    from_ns_ = timestamp_ns;
    file_idx_ = 0;
    while (file_idx_ < spans_.size() && spans_[file_idx_].end_ns < timestamp_ns) ++file_idx_;
    pending_.reset();
  }

  bool has_next() {
    if (pending_) return true;
    pending_ = fetch();
    return static_cast<bool>(pending_);
  }

  std::shared_ptr<BagMessage> read_next() {
    if (!pending_) pending_ = fetch();
    auto out = pending_;
    pending_.reset();
    return out;
  }

private:
  void close_current() {
    if (stmt_) { sqlite3_finalize(stmt_); stmt_ = nullptr; }
    db_.reset();
  }

  /// Open split \p i and prepare a cursor over the requested topics.
  /// Returns false when the split has none of them (skip it entirely).
  bool open_file(size_t i) {
    close_current();
    db_ = std::make_unique<detail::Db>(spans_[i].path);

    // topic ids are per-file in rosbag2, so resolve them every time.
    std::unordered_map<int64_t, std::string> ids;
    sqlite3_stmt* ts = nullptr;
    if (sqlite3_prepare_v2(db_->h, "SELECT id, name FROM topics", -1, &ts, nullptr) != SQLITE_OK) {
      sqlite3_finalize(ts);
      return false;
    }
    while (sqlite3_step(ts) == SQLITE_ROW) {
      const std::string name = reinterpret_cast<const char*>(sqlite3_column_text(ts, 1));
      if (std::find(topics_.begin(), topics_.end(), name) != topics_.end()) {
        ids.emplace(sqlite3_column_int64(ts, 0), name);
      }
    }
    sqlite3_finalize(ts);
    if (ids.empty()) return false;

    id_names_ = std::move(ids);
    std::string in_list;
    for (const auto& kv : id_names_) {
      if (!in_list.empty()) in_list += ",";
      in_list += std::to_string(kv.first);
    }
    // timestamp_idx turns the range predicate into a seek; ORDER BY rides the
    // same index so no sort buffer is built for a multi-GB split.
    const std::string sql =
      "SELECT topic_id, timestamp, data FROM messages "
      "WHERE timestamp >= ? AND topic_id IN (" + in_list + ") ORDER BY timestamp ASC";
    if (sqlite3_prepare_v2(db_->h, sql.c_str(), -1, &stmt_, nullptr) != SQLITE_OK) {
      const std::string msg = sqlite3_errmsg(db_->h);
      sqlite3_finalize(stmt_);
      stmt_ = nullptr;
      throw std::runtime_error("sqlite prepare on " + spans_[i].path + ": " + msg);
    }
    sqlite3_bind_int64(stmt_, 1, from_ns_);
    return true;
  }

  std::shared_ptr<BagMessage> fetch() {
    for (;;) {
      if (!stmt_) {
        if (file_idx_ >= spans_.size()) return nullptr;
        const size_t i = file_idx_++;
        try {
          if (!open_file(i)) continue;
        } catch (const std::exception& e) {
          spdlog::warn("skipping split {}: {}", spans_[i].path, e.what());
          close_current();
          continue;
        }
      }
      const int rc = sqlite3_step(stmt_);
      if (rc == SQLITE_ROW) return make_message();
      close_current();          // SQLITE_DONE or an error: move to the next split
      if (rc != SQLITE_DONE) spdlog::warn("sqlite step returned {}", rc);
    }
  }

  std::shared_ptr<BagMessage> make_message() {
    auto msg = std::make_shared<BagMessage>();
    msg->topic_name = id_names_.at(sqlite3_column_int64(stmt_, 0));
    msg->time_stamp = sqlite3_column_int64(stmt_, 1);

    const void* blob = sqlite3_column_blob(stmt_, 2);
    const int n = sqlite3_column_bytes(stmt_, 2);
    auto* arr = new rcutils_uint8_array_t;
    *arr = rcutils_get_zero_initialized_uint8_array();
    const auto alloc = rcutils_get_default_allocator();
    if (rcutils_uint8_array_init(arr, static_cast<size_t>(n), &alloc) != RCUTILS_RET_OK) {
      delete arr;
      throw std::runtime_error("rcutils_uint8_array_init failed");
    }
    if (n > 0) std::memcpy(arr->buffer, blob, static_cast<size_t>(n));
    arr->buffer_length = static_cast<size_t>(n);
    msg->serialized_data = std::shared_ptr<rcutils_uint8_array_t>(arr, [](rcutils_uint8_array_t* p) {
      // 해제 실패해도 할 수 있는 게 없다. (void) 로는 warn_unused_result 가 안 눌린다.
      if (rcutils_uint8_array_fini(p) != RCUTILS_RET_OK) { /* ignored */ }
      delete p;
    });
    return msg;
  }

  BagMetadata meta_;
  const std::vector<BagFileSpan>& spans_;
  std::vector<std::string> topics_;

  std::unique_ptr<detail::Db> db_;
  sqlite3_stmt* stmt_ = nullptr;
  std::unordered_map<int64_t, std::string> id_names_;
  size_t file_idx_ = 0;
  int64_t from_ns_ = 0;
  std::shared_ptr<BagMessage> pending_;
};

}  // namespace camcal
