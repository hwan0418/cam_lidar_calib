#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <boost/program_options.hpp>
#include <nlohmann/json.hpp>

#include <rclcpp/rclcpp.hpp>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>

#include <nif_cam_extrinsic_tuner/image_stamp_sync.hpp>
#include <nif_cam_extrinsic_tuner/ros_compatibility.hpp>

#include <spdlog/sinks/ringbuffer_sink.h>

// get_ringbuffer_sink() 은 순수 spdlog 타입을 돌려줬을 뿐이라, 그것만 대체하면
// glim(과 그 뒤의 GTSAM/gtsam_points) 링크가 통째로 필요 없어진다.
namespace {
std::shared_ptr<spdlog::sinks::ringbuffer_sink_mt> get_ringbuffer_sink(int buffer_size = 128) {
  static auto sink = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(buffer_size);
  (void)buffer_size;
  return sink;
}
}  // namespace

#include <glk/texture.hpp>
#include <glk/texture_opencv.hpp>
#include <glk/pointcloud_buffer.hpp>
#include <glk/thin_lines.hpp>
#include <glk/primitives/primitives.hpp>
#include <guik/spdlog_sink.hpp>
#include <guik/viewer/light_viewer.hpp>
#include <imgui.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

struct ToolOptions {
  std::string image_bag_path;
  std::string sensor_bag_path;
  std::string image_topic;  // empty = camera_topics[0]
  // inputs.yaml camera_topics: list position + 1 is the camera index (cam<n> keys, --camera n, key n).
  std::vector<std::string> camera_topics;
  int camera = 0;  // --camera n (1-based) picks camera_topics[n-1]
  // Raw per-sensor lidar in front,left,right order (merged into base_link internally),
  // or a single topic already published in base_link (e.g. /rear_radar/filtered_points).
  std::vector<std::string> point_topics;
  std::string output_dir;
  std::string inputs_yaml_path;
  // What inputs.yaml itself says. CLI flags change what this run uses; the write-back
  // emits these, so overriding a topic for one run never rewrites the file's defaults.
  struct YamlDefaults {
    std::string image_bag_path;
    std::string sensor_bag_path;
    std::string output_dir;
    std::string image_topic;
    std::vector<std::string> point_topics;
  } yaml;
  // Calibration block suffix. Empty = derive from image_topic (camera_topics index). Set to a
  // variant like "3_radar" to keep a second, point-source-specific solution for
  // the same camera in the same inputs.yaml.
  std::string calib_suffix;
  double sample_hz = 1.0;
  double max_pair_dt = 0.05;
};

struct PointXYZI {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float intensity = 0.0f;
};

struct ProjectionTuningState {
  double tx = 0.0;
  double ty = 0.0;
  double tz = 0.0;
  double roll_deg = 0.0;
  double pitch_deg = 0.0;
  double yaw_deg = 0.0;
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  std::array<double, 4> distortion{{0.0, 0.0, 0.0, 0.0}};
  int distortion_model_index = 1;
};

struct CameraCalib {
  std::array<double, 7> T_base_camera{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0}};
  std::array<double, 4> intrinsics{};
  std::string distortion_model = "equidistant";
  std::array<double, 4> distortion_coeffs{};
};

struct BaseSensorConfig {
  ProjectionTuningState base_state;
  std::array<int, 2> image_size{{2064, 572}};
  Eigen::Isometry3d T_base_imu = Eigen::Isometry3d::Identity();
  std::string camera_suffix;                                 // current camera (from image_topic)
  std::vector<std::pair<std::string, CameraCalib>> cameras;  // all loaded camera blocks (preserved on save)
};

struct FrameMeta {
  int index = -1;
  double corrected_image_stamp = std::numeric_limits<double>::quiet_NaN();
  double raw_image_header_stamp = std::numeric_limits<double>::quiet_NaN();
  double image_storage_stamp = std::numeric_limits<double>::quiet_NaN();
  double lidar_stamp = std::numeric_limits<double>::quiet_NaN();
  double lidar_storage_stamp = std::numeric_limits<double>::quiet_NaN();
  double signed_dt = std::numeric_limits<double>::quiet_NaN();
  std::string image_file;
  std::string cloud_file;
};

struct FrameCacheManifest {
  std::string cache_kind;
  std::string image_bag_path;
  std::string lidar_bag_path;
  std::string image_topic;
  std::string point_frame;
  double sample_hz = 1.0;
  double max_pair_dt = 0.05;
  double start_stamp = std::numeric_limits<double>::quiet_NaN();
  double anchor_stamp = std::numeric_limits<double>::quiet_NaN();
  double fixed_offset = 0.0;
  double first_matched_image_header_stamp = std::numeric_limits<double>::quiet_NaN();
  double first_matched_lidar_header_stamp = std::numeric_limits<double>::quiet_NaN();
  double first_matched_image_storage_stamp = std::numeric_limits<double>::quiet_NaN();
  double first_matched_lidar_storage_stamp = std::numeric_limits<double>::quiet_NaN();
  std::vector<std::string> lidar_topics;  // merge topics (cache key)
  std::vector<FrameMeta> frames;
};

struct LoadedFrame {
  cv::Mat image;
  std::vector<PointXYZI> points;
};

struct RenderArtifacts {
  cv::Mat overlay;
  double projected_ratio = 0.0;
  size_t projected_points = 0;
  size_t total_points = 0;
};

std::string now_stamp_string() {
  const auto now = std::chrono::system_clock::now();
  const auto time = std::chrono::system_clock::to_time_t(now);
  std::tm tm_buf{};
  localtime_r(&time, &tm_buf);
  std::ostringstream oss;
  oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
  return oss.str();
}

std::string zero_pad(const int value, const int width = 6) {
  std::ostringstream oss;
  oss << std::setw(width) << std::setfill('0') << value;
  return oss.str();
}

std::string anchor_stamp_key(const double stamp) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(6) << stamp;
  std::string key = oss.str();
  std::replace(key.begin(), key.end(), '.', '_');
  return key;
}

std::string distortion_model_name(const int index) {
  static const std::array<const char*, 3> names{{"none", "equidistant", "plumb_bob"}};
  return names[std::clamp(index, 0, static_cast<int>(names.size() - 1))];
}

int distortion_model_index(const std::string& name) {
  std::string lowered = name;
  std::transform(lowered.begin(), lowered.end(), lowered.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lowered == "none") {
    return 0;
  }
  if (lowered == "plumb_bob" || lowered == "radtan") {
    return 2;
  }
  return 1;
}

double rad2deg(const double rad) {
  return rad * 180.0 / M_PI;
}

double deg2rad(const double deg) {
  return deg * M_PI / 180.0;
}

Eigen::Quaterniond tum_quaternion(const std::array<double, 7>& tum) {
  Eigen::Quaterniond q(tum[6], tum[3], tum[4], tum[5]);
  return q.normalized();
}

Eigen::Isometry3d tum_array_to_isometry(const std::array<double, 7>& tum) {
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = tum_quaternion(tum).toRotationMatrix();
  T.translation() = Eigen::Vector3d(tum[0], tum[1], tum[2]);
  return T;
}

std::array<double, 7> isometry_to_tum_array(const Eigen::Isometry3d& T) {
  const Eigen::Quaterniond q(T.linear());
  return {
    T.translation().x(),
    T.translation().y(),
    T.translation().z(),
    q.x(),
    q.y(),
    q.z(),
    q.w(),
  };
}

Eigen::Isometry3d tuning_state_to_transform(const ProjectionTuningState& state) {
  const Eigen::Quaterniond q =
    Eigen::AngleAxisd(deg2rad(state.yaw_deg), Eigen::Vector3d::UnitZ()) *
    Eigen::AngleAxisd(deg2rad(state.pitch_deg), Eigen::Vector3d::UnitY()) *
    Eigen::AngleAxisd(deg2rad(state.roll_deg), Eigen::Vector3d::UnitX());

  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.linear() = q.normalized().toRotationMatrix();
  T.translation() = Eigen::Vector3d(state.tx, state.ty, state.tz);
  return T;
}

void set_tuning_extrinsic_from_transform(const Eigen::Isometry3d& T, ProjectionTuningState& state) {
  const Eigen::Vector3d euler_zyx = T.linear().eulerAngles(2, 1, 0);
  state.tx = T.translation().x();
  state.ty = T.translation().y();
  state.tz = T.translation().z();
  state.roll_deg = rad2deg(euler_zyx[2]);
  state.pitch_deg = rad2deg(euler_zyx[1]);
  state.yaw_deg = rad2deg(euler_zyx[0]);
}

std::vector<PointXYZI> transform_points(const std::vector<PointXYZI>& input, const Eigen::Isometry3d& T_target_source) {
  std::vector<PointXYZI> output;
  output.reserve(input.size());
  for (const auto& point : input) {
    const Eigen::Vector3d p_source(point.x, point.y, point.z);
    const Eigen::Vector3d p_target = T_target_source * p_source;
    PointXYZI transformed = point;
    transformed.x = static_cast<float>(p_target.x());
    transformed.y = static_cast<float>(p_target.y());
    transformed.z = static_cast<float>(p_target.z());
    output.push_back(transformed);
  }
  return output;
}

// AV21 per-lidar extrinsics (sensor frame -> base_link/CoG). Hardcoded copy of
// nif_points_preprocessor_nodes/tools.h get_av21_lidar_transform_list() ("For LS" values).
// SoT = tools.h; RE-SYNC these if tools.h changes. TODO: replace with a shared header include.
// Mirrors tools.h composition T = T_to_center_of_gravity * T_sensor (T_lidar_rotate = identity):
//   base rotation    = R_sensor(rpy)
//   base translation = t_cog + t_sensor   (R_cog = identity)
// Index order: 0=front, 1=left, 2=right (matches inputs.yaml lidar_topics order).
std::array<Eigen::Isometry3d, 3> av21_merge_lidar_transforms() {
  const Eigen::Vector3d t_cog(-1.3206, 0.030188, -0.23598);
  const auto make = [&](double ox, double oy, double oz, double r, double p, double y) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = (Eigen::AngleAxisd(y, Eigen::Vector3d::UnitZ()) *
                  Eigen::AngleAxisd(p, Eigen::Vector3d::UnitY()) *
                  Eigen::AngleAxisd(r, Eigen::Vector3d::UnitX())).toRotationMatrix();
    T.translation() = t_cog + Eigen::Vector3d(ox, oy, oz);
    return T;
  };
  return {
    make(2.222, 0.005, 0.448, 0.0, 0.012, -0.0331613),       // 0 = front
    make(1.564, 0.149, 0.535, 0.0128, 0.0197, 1.9353387),    // 1 = left
    make(1.574, -0.153, 0.535, -0.0069, 0.0125, -1.9806613)  // 2 = right
  };
}

// Camera name in a topic: /camera/<name>/image/compressed -> <name>, else the first token.
std::string camera_name_from_topic(const std::string& image_topic) {
  std::vector<std::string> toks;
  std::string cur;
  for (const char c : image_topic) {
    if (c == '/') {
      if (!cur.empty()) { toks.push_back(cur); cur.clear(); }
    } else {
      cur.push_back(c);
    }
  }
  if (!cur.empty()) { toks.push_back(cur); }
  std::string name = toks.empty() ? std::string("cam") : toks.front();
  for (size_t i = 0; i + 1 < toks.size(); ++i) {
    if (toks[i] == "camera") { name = toks[i + 1]; break; }
  }
  return name;
}

// Per-camera key suffix: 1-based position of image_topic in inputs.yaml camera_topics,
// e.g. 3rd entry -> "3". A topic not in the list falls back to its camera name.
std::string camera_suffix_from_topic(const std::string& image_topic, const std::vector<std::string>& camera_topics) {
  const auto it = std::find(camera_topics.begin(), camera_topics.end(), image_topic);
  return it != camera_topics.end() ? std::to_string(it - camera_topics.begin() + 1)
                                   : camera_name_from_topic(image_topic);
}

// Reverse: suffix -> camera name (for yaml comments). "" if unknown.
// Variant suffixes ("3_radar") resolve to camera 3: same camera, different point source.
std::string camera_name_for_suffix(const std::string& sfx, const std::vector<std::string>& camera_topics) {
  const std::string head = sfx.substr(0, sfx.find('_'));
  for (size_t i = 0; i < camera_topics.size(); ++i) {
    if (head == std::to_string(i + 1)) { return camera_name_from_topic(camera_topics[i]); }
  }
  return "";
}

cv::Scalar height_to_bgr(const float z, const float z_min, const float z_max) {
  const float denom = std::max(1e-3f, z_max - z_min);
  const float t = std::clamp((z - z_min) / denom, 0.0f, 1.0f);

  if (t < 0.25f) {
    const float a = t / 0.25f;
    return cv::Scalar(255.0f, 255.0f * a, 0.0f);
  }
  if (t < 0.5f) {
    const float a = (t - 0.25f) / 0.25f;
    return cv::Scalar(255.0f * (1.0f - a), 255.0f, 0.0f);
  }
  if (t < 0.75f) {
    const float a = (t - 0.5f) / 0.25f;
    return cv::Scalar(0.0f, 255.0f, 255.0f * a);
  }
  const float a = (t - 0.75f) / 0.25f;
  return cv::Scalar(0.0f, 255.0f * (1.0f - a), 255.0f);
}

cv::Mat resize_preserving_aspect(const cv::Mat& image, const int target_width) {
  if (image.empty() || image.cols <= target_width) {
    return image.clone();
  }

  const double scale = static_cast<double>(target_width) / static_cast<double>(image.cols);
  cv::Mat resized;
  cv::resize(image, resized, cv::Size(target_width, std::max(1, static_cast<int>(std::round(image.rows * scale)))), 0.0, 0.0, cv::INTER_AREA);
  return resized;
}

size_t topic_message_count(const camcal::BagMetadata& metadata, const std::string& topic_name) {
  const auto it = metadata.topic_counts.find(topic_name);
  return it == metadata.topic_counts.end() ? 0 : it->second;
}

fs::path default_inputs_yaml_path() {
  const fs::path path = fs::path(TUNER_CONFIG_DIR) / "default.yaml";
  return fs::exists(path) ? fs::weakly_canonical(path) : path;
}

fs::path resolve_path_with_base(const fs::path& raw_path, const fs::path& base_dir) {
  if (raw_path.empty()) {
    return raw_path;
  }
  if (raw_path.is_absolute()) {
    return raw_path.lexically_normal();
  }
  return (base_dir / raw_path).lexically_normal();
}

bool decode_compressed_to_bgr(const sensor_msgs::msg::CompressedImage& msg, cv::Mat& image) {
  if (msg.data.empty()) {
    return false;
  }

  cv::Mat encoded(1, static_cast<int>(msg.data.size()), CV_8UC1, const_cast<unsigned char*>(msg.data.data()));
  cv::Mat decoded = cv::imdecode(encoded, cv::IMREAD_UNCHANGED);
  if (decoded.empty()) {
    return false;
  }

  if (decoded.type() == CV_8UC3) {
    image = decoded;
    return true;
  }
  if (decoded.type() == CV_8UC4) {
    cv::cvtColor(decoded, image, cv::COLOR_BGRA2BGR);
    return true;
  }
  if (decoded.type() == CV_8UC1) {
    cv::cvtColor(decoded, image, cv::COLOR_GRAY2BGR);
    return true;
  }

  return false;
}

bool deserialize_compressed_image(
  const std::shared_ptr<camcal::BagMessage>& msg,
  sensor_msgs::msg::CompressedImage& image_msg,
  cv::Mat& image) {
  rclcpp::Serialization<sensor_msgs::msg::CompressedImage> serialization;
  const rclcpp::SerializedMessage serialized_msg(*msg->serialized_data);
  serialization.deserialize_message(&serialized_msg, &image_msg);
  return decode_compressed_to_bgr(image_msg, image);
}

bool deserialize_point_cloud(
  const std::shared_ptr<camcal::BagMessage>& msg,
  sensor_msgs::msg::PointCloud2& cloud_msg) {
  rclcpp::Serialization<sensor_msgs::msg::PointCloud2> serialization;
  const rclcpp::SerializedMessage serialized_msg(*msg->serialized_data);
  serialization.deserialize_message(&serialized_msg, &cloud_msg);
  return true;
}

std::vector<PointXYZI> pointcloud2_to_xyzi(const sensor_msgs::msg::PointCloud2& cloud_msg) {
  std::vector<PointXYZI> points;
  if (cloud_msg.width == 0 || cloud_msg.height == 0) {
    return points;
  }

  bool has_intensity = false;
  for (const auto& field : cloud_msg.fields) {
    if (field.name == "intensity" || field.name == "reflectance") {
      has_intensity = true;
      break;
    }
  }

  sensor_msgs::PointCloud2ConstIterator<float> iter_x(cloud_msg, "x");
  sensor_msgs::PointCloud2ConstIterator<float> iter_y(cloud_msg, "y");
  sensor_msgs::PointCloud2ConstIterator<float> iter_z(cloud_msg, "z");

  std::optional<sensor_msgs::PointCloud2ConstIterator<float>> iter_intensity;
  if (has_intensity) {
    const std::string field_name = [&]() {
      for (const auto& field : cloud_msg.fields) {
        if (field.name == "intensity") {
          return std::string("intensity");
        }
      }
      return std::string("reflectance");
    }();
    iter_intensity.emplace(cloud_msg, field_name);
  }

  points.reserve(static_cast<size_t>(cloud_msg.width) * static_cast<size_t>(cloud_msg.height));
  for (; iter_x != iter_x.end(); ++iter_x, ++iter_y, ++iter_z) {
    PointXYZI point;
    point.x = *iter_x;
    point.y = *iter_y;
    point.z = *iter_z;
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z)) {
      if (iter_intensity) {
        ++(*iter_intensity);
      }
      continue;
    }
    if (iter_intensity) {
      point.intensity = **iter_intensity;
      ++(*iter_intensity);
    }
    points.push_back(point);
  }

  return points;
}

void write_cloud_bin(const fs::path& path, const std::vector<PointXYZI>& points) {
  std::ofstream ofs(path, std::ios::binary);
  const std::uint32_t count = static_cast<std::uint32_t>(points.size());
  ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));
  if (!points.empty()) {
    ofs.write(reinterpret_cast<const char*>(points.data()), static_cast<std::streamsize>(points.size() * sizeof(PointXYZI)));
  }
}

std::vector<PointXYZI> read_cloud_bin(const fs::path& path) {
  std::ifstream ifs(path, std::ios::binary);
  std::uint32_t count = 0;
  ifs.read(reinterpret_cast<char*>(&count), sizeof(count));
  std::vector<PointXYZI> points(count);
  if (count) {
    ifs.read(reinterpret_cast<char*>(points.data()), static_cast<std::streamsize>(points.size() * sizeof(PointXYZI)));
  }
  return points;
}

bool manifest_matches(
  const FrameCacheManifest& manifest,
  const ToolOptions& options,
  const std::string& cache_kind,
  const double sample_hz,
  const double start_stamp,
  const double max_pair_dt,
  const double fixed_offset,
  const double anchor_stamp,
  const std::string& point_frame = "",
  const std::vector<std::string>& lidar_topics = {}) {
  const auto almost_equal = [](const double a, const double b) { return std::fabs(a - b) < 1e-9 || (!std::isfinite(a) && !std::isfinite(b)); };

  return manifest.cache_kind == cache_kind &&
         manifest.image_bag_path == options.image_bag_path &&
         manifest.lidar_bag_path == options.sensor_bag_path &&
         manifest.image_topic == options.image_topic &&
         almost_equal(manifest.sample_hz, sample_hz) &&
         almost_equal(manifest.max_pair_dt, max_pair_dt) &&
         almost_equal(manifest.fixed_offset, fixed_offset) &&
         almost_equal(manifest.start_stamp, start_stamp) &&
         almost_equal(manifest.anchor_stamp, anchor_stamp) &&
         (point_frame.empty() || manifest.point_frame == point_frame) &&
         manifest.lidar_topics == lidar_topics;
}

FrameCacheManifest load_manifest(const fs::path& path) {
  std::ifstream ifs(path);
  json j;
  ifs >> j;

  const auto read_nullable_double = [](const json& node, const char* key) {
    if (!node.contains(key) || node.at(key).is_null()) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    return node.at(key).get<double>();
  };

  FrameCacheManifest manifest;
  manifest.cache_kind = j.value("cache_kind", "");
  manifest.image_bag_path = j.value("image_bag_path", "");
  manifest.lidar_bag_path = j.value("lidar_bag_path", "");
  manifest.image_topic = j.value("image_topic", "");
  manifest.point_frame = j.value("point_frame", "");
  manifest.sample_hz = j.value("sample_hz", 1.0);
  manifest.max_pair_dt = j.value("max_pair_dt", 0.05);
  manifest.start_stamp = read_nullable_double(j, "start_stamp");
  manifest.anchor_stamp = read_nullable_double(j, "anchor_stamp");
  manifest.fixed_offset = j.value("fixed_offset", 0.0);
  manifest.first_matched_image_header_stamp = read_nullable_double(j, "first_matched_image_header_stamp");
  manifest.first_matched_lidar_header_stamp = read_nullable_double(j, "first_matched_lidar_header_stamp");
  manifest.first_matched_image_storage_stamp = read_nullable_double(j, "first_matched_image_storage_stamp");
  manifest.first_matched_lidar_storage_stamp = read_nullable_double(j, "first_matched_lidar_storage_stamp");
  if (j.contains("lidar_topics") && j.at("lidar_topics").is_array()) {
    for (const auto& t : j.at("lidar_topics")) {
      manifest.lidar_topics.push_back(t.get<std::string>());
    }
  }

  for (const auto& item : j.at("frames")) {
    FrameMeta frame;
    frame.index = item.at("index").get<int>();
    frame.corrected_image_stamp = read_nullable_double(item, "corrected_image_stamp");
    frame.raw_image_header_stamp = read_nullable_double(item, "raw_image_header_stamp");
    frame.image_storage_stamp = read_nullable_double(item, "image_storage_stamp");
    frame.lidar_stamp = read_nullable_double(item, "lidar_stamp");
    frame.lidar_storage_stamp = read_nullable_double(item, "lidar_storage_stamp");
    frame.signed_dt = read_nullable_double(item, "signed_dt");
    frame.image_file = item.value("image_file", "");
    frame.cloud_file = item.value("cloud_file", "");
    manifest.frames.push_back(frame);
  }

  return manifest;
}

void save_manifest(const fs::path& path, const FrameCacheManifest& manifest) {
  json j;
  j["cache_kind"] = manifest.cache_kind;
  j["image_bag_path"] = manifest.image_bag_path;
  j["lidar_bag_path"] = manifest.lidar_bag_path;
  j["image_topic"] = manifest.image_topic;
  j["point_frame"] = manifest.point_frame;
  j["sample_hz"] = manifest.sample_hz;
  j["max_pair_dt"] = manifest.max_pair_dt;
  j["start_stamp"] = manifest.start_stamp;
  j["anchor_stamp"] = manifest.anchor_stamp;
  j["fixed_offset"] = manifest.fixed_offset;
  j["first_matched_image_header_stamp"] = manifest.first_matched_image_header_stamp;
  j["first_matched_lidar_header_stamp"] = manifest.first_matched_lidar_header_stamp;
  j["first_matched_image_storage_stamp"] = manifest.first_matched_image_storage_stamp;
  j["first_matched_lidar_storage_stamp"] = manifest.first_matched_lidar_storage_stamp;
  j["lidar_topics"] = manifest.lidar_topics;
  j["frames"] = json::array();

  for (const auto& frame : manifest.frames) {
    j["frames"].push_back({
      {"index", frame.index},
      {"corrected_image_stamp", frame.corrected_image_stamp},
      {"raw_image_header_stamp", frame.raw_image_header_stamp},
      {"image_storage_stamp", frame.image_storage_stamp},
      {"lidar_stamp", frame.lidar_stamp},
      {"lidar_storage_stamp", frame.lidar_storage_stamp},
      {"signed_dt", frame.signed_dt},
      {"image_file", frame.image_file},
      {"cloud_file", frame.cloud_file},
    });
  }

  std::ofstream ofs(path);
  ofs << std::setw(2) << j << std::endl;
}

template <size_t N>
bool read_yaml_double_array(const YAML::Node& root, const std::string& key, std::array<double, N>& values) {
  if (!root[key] || !root[key].IsSequence() || root[key].size() < N) {
    return false;
  }

  for (size_t i = 0; i < N; ++i) {
    values[i] = root[key][i].as<double>();
  }
  return true;
}

YAML::Node load_inputs_yaml_input_node(const fs::path& inputs_yaml_path) {
  if (inputs_yaml_path.empty() || !fs::exists(inputs_yaml_path)) {
    throw std::runtime_error("inputs.yaml not found: " + inputs_yaml_path.string());
  }
  YAML::Node yaml = YAML::LoadFile(inputs_yaml_path.string());
  const YAML::Node root = yaml["camera_fine_tuning"];
  if (!root || !root.IsMap()) {
    throw std::runtime_error("inputs.yaml missing camera_fine_tuning section");
  }
  const YAML::Node input = root["input"];
  if (!input || !input.IsMap()) {
    throw std::runtime_error("inputs.yaml missing camera_fine_tuning.input section");
  }
  return input;
}

BaseSensorConfig load_base_config_from_inputs_yaml(
    const fs::path& inputs_yaml_path,
    const std::string& camera_suffix,
    const std::string& seed_suffix = "") {
  const YAML::Node input = load_inputs_yaml_input_node(inputs_yaml_path);
  BaseSensorConfig config;
  config.camera_suffix = camera_suffix;

  if (!input["image_size"] || !input["image_size"].IsSequence() || input["image_size"].size() < 2) {
    throw std::runtime_error("inputs.yaml missing input.image_size");
  }
  config.image_size = {input["image_size"][0].as<int>(), input["image_size"][1].as<int>()};

  // T_base_imu: optional (unused by projection; defaults to identity).
  std::array<double, 7> T_base_imu{};
  if (read_yaml_double_array<7>(input, "T_base_imu", T_base_imu)) {
    config.T_base_imu = tum_array_to_isometry(T_base_imu);
  }

  if (input["T_lidar_camera"]) {
    throw std::runtime_error("legacy input.T_lidar_camera is no longer supported; use input.T_base_camera");
  }
  // Per-camera calibration blocks. Keys are suffixed by camera name (from image_topic),
  // e.g. T_base_camera_fisheye_rear / intrinsics_fisheye_rear / distortion_*_fisheye_rear.
  const auto suffixed = [&](const std::string& base) {
    return camera_suffix.empty() ? base : (base + "_" + camera_suffix);
  };
  // A variant block (e.g. T_base_camera_3_radar) does not exist on its first run;
  // seed it from the plain camera block so tuning starts at the existing solution.
  const auto key_for = [&](const std::string& base) -> std::string {
    const std::string key = suffixed(base);
    if (input[key] || seed_suffix.empty() || seed_suffix == camera_suffix) {
      return key;
    }
    return base + "_" + seed_suffix;
  };

  // Load every complete suffixed camera block, so the writer can preserve other cameras.
  const char* kCamPrefixes[] = {"T_base_camera_", "intrinsics_", "distortion_model_", "distortion_coeffs_"};
  std::vector<std::string> seen_suffixes;
  for (const auto& kv : input) {
    const std::string key = kv.first.as<std::string>();
    for (const char* pfx : kCamPrefixes) {
      const std::string p = pfx;
      if (key.size() > p.size() && key.compare(0, p.size(), p) == 0) {
        const std::string sfx = key.substr(p.size());
        if (std::find(seen_suffixes.begin(), seen_suffixes.end(), sfx) == seen_suffixes.end()) {
          seen_suffixes.push_back(sfx);
        }
        break;
      }
    }
  }
  for (const std::string& sfx : seen_suffixes) {
    CameraCalib cc;
    const YAML::Node dm = input["distortion_model_" + sfx];
    if (read_yaml_double_array<7>(input, "T_base_camera_" + sfx, cc.T_base_camera) &&
        read_yaml_double_array<4>(input, "intrinsics_" + sfx, cc.intrinsics) &&
        read_yaml_double_array<4>(input, "distortion_coeffs_" + sfx, cc.distortion_coeffs) &&
        dm && dm.IsScalar()) {
      cc.distortion_model = dm.as<std::string>();
      config.cameras.push_back({sfx, cc});
    }
  }

  // Current camera -> tuning base_state (T_base_camera_<cam> or bare, or translation_xyz + rpy_deg).
  std::array<double, 3> translation{};
  std::array<double, 3> rpy_deg{};
  const bool has_translation = read_yaml_double_array<3>(input, "translation_xyz", translation);
  const bool has_rpy = read_yaml_double_array<3>(input, "rpy_deg", rpy_deg);
  if (has_translation != has_rpy) {
    throw std::runtime_error("inputs.yaml must provide both input.translation_xyz and input.rpy_deg together");
  }

  std::array<double, 7> T_base_camera{};
  if (read_yaml_double_array<7>(input, key_for("T_base_camera"), T_base_camera)) {
    set_tuning_extrinsic_from_transform(tum_array_to_isometry(T_base_camera), config.base_state);
  } else if (has_translation && has_rpy) {
    config.base_state.tx = translation[0];
    config.base_state.ty = translation[1];
    config.base_state.tz = translation[2];
    config.base_state.roll_deg = rpy_deg[0];
    config.base_state.pitch_deg = rpy_deg[1];
    config.base_state.yaw_deg = rpy_deg[2];
  } else {
    throw std::runtime_error(
      "inputs.yaml must provide input." + suffixed("T_base_camera") + " (or translation_xyz + rpy_deg)");
  }

  std::array<double, 4> intrinsics{};
  if (!read_yaml_double_array<4>(input, key_for("intrinsics"), intrinsics)) {
    throw std::runtime_error("inputs.yaml missing input." + suffixed("intrinsics"));
  }
  config.base_state.fx = intrinsics[0];
  config.base_state.fy = intrinsics[1];
  config.base_state.cx = intrinsics[2];
  config.base_state.cy = intrinsics[3];

  std::array<double, 4> distortion{};
  if (!read_yaml_double_array<4>(input, key_for("distortion_coeffs"), distortion)) {
    throw std::runtime_error("inputs.yaml missing input." + suffixed("distortion_coeffs"));
  }
  config.base_state.distortion = distortion;
  const YAML::Node dmodel = input[key_for("distortion_model")];
  if (dmodel && dmodel.IsScalar()) {
    config.base_state.distortion_model_index = distortion_model_index(dmodel.as<std::string>());
  } else {
    throw std::runtime_error("inputs.yaml missing input." + suffixed("distortion_model"));
  }

  return config;
}

void write_inputs_yaml(
  const fs::path& path,
  const ToolOptions& options,
  const BaseSensorConfig& base_config,
  const ProjectionTuningState& tuning,
  const camcal::FixedImageStampOffsetInfo& sync_info,
  const double tuning_sample_hz,
  const double max_pair_dt,
  const std::optional<FrameMeta>& current_frame_meta) {
  const Eigen::Isometry3d T_base_camera = tuning_state_to_transform(tuning);
  const auto T_base_camera_tum = isometry_to_tum_array(T_base_camera);
  // The loader owns the active block suffix (it may be a variant like "3_radar");
  // re-deriving it from image_topic here would write the tuned values into "3".
  const std::string cam = base_config.camera_suffix.empty()
    ? camera_suffix_from_topic(options.image_topic, options.camera_topics)
    : base_config.camera_suffix;

  fs::create_directories(path.parent_path());
  std::ofstream ofs(path);
  ofs << std::fixed << std::setprecision(9);
  ofs << "camera_fine_tuning:\n";
  ofs << "  input:\n";
  // Emit the yaml's own values, not this run's CLI overrides, so one file per bag keeps
  // serving every camera/sensor combination.
  const auto kept = [](const std::string& from_yaml, const std::string& used) {
    return from_yaml.empty() ? used : from_yaml;
  };
  ofs << "    image_bag_path: " << kept(options.yaml.image_bag_path, options.image_bag_path) << "\n";
  ofs << "    sensor_bag_path: " << kept(options.yaml.sensor_bag_path, options.sensor_bag_path) << "\n";
  ofs << "    output_dir: " << kept(options.yaml.output_dir, options.output_dir) << "\n";
  ofs << "    image_topic: " << kept(options.yaml.image_topic, options.image_topic) << "\n";
  if (!options.camera_topics.empty()) {
    ofs << "    # n-th entry = camera n (T_base_camera_<n>, ./niftune <config> n, GUI key n)\n";
    ofs << "    camera_topics:\n";
    for (const auto& t : options.camera_topics) { ofs << "      - " << t << "\n"; }
  }
  ofs << "    # Raw per-sensor lidar (front,left,right) is merged into base_link via the hardcoded\n";
  ofs << "    # AV21 tools.h extrinsics; topics already in base_link are used as-is, list them alone.\n";
  ofs << "    point_topics:\n";
  for (const auto& t : options.yaml.point_topics.empty() ? options.point_topics : options.yaml.point_topics) {
    ofs << "      - " << t << "\n";
  }
  ofs << "    tuning_sample_hz: " << tuning_sample_hz << "\n";
  ofs << "    max_pair_dt: " << max_pair_dt << "\n";
  ofs << "    image_size: [" << base_config.image_size[0] << ", " << base_config.image_size[1] << "]\n";

  // Per-camera calibration (suffix = camera_topics index). Current camera uses tuned values;
  // other cameras are preserved from the loaded config. Sorted by suffix, one blank line between.
  struct CamOut {
    std::string sfx;
    std::array<double, 7> T;
    std::array<double, 4> intr;
    std::string model;
    std::array<double, 4> dist;
  };
  std::vector<CamOut> cams;
  cams.push_back({cam, T_base_camera_tum,
                  {tuning.fx, tuning.fy, tuning.cx, tuning.cy},
                  distortion_model_name(tuning.distortion_model_index), tuning.distortion});
  for (const auto& kv : base_config.cameras) {
    if (kv.first == cam) { continue; }  // current camera already added with tuned values
    cams.push_back({kv.first, kv.second.T_base_camera, kv.second.intrinsics,
                    kv.second.distortion_model, kv.second.distortion_coeffs});
  }
  std::sort(cams.begin(), cams.end(),
            [](const CamOut& a, const CamOut& b) { return a.sfx < b.sfx; });

  ofs << "    # Per-camera calibration: p_base = T_base_camera_<n> * p_camera\n";
  for (const auto& c : cams) {
    const std::string cname = camera_name_for_suffix(c.sfx, options.camera_topics);
    ofs << "\n    # cam" << c.sfx;
    if (!cname.empty()) { ofs << " (" << cname << ")"; }
    ofs << "\n";
    ofs << "    T_base_camera_" << c.sfx << ": [" << c.T[0] << ", " << c.T[1] << ", " << c.T[2] << ", "
        << c.T[3] << ", " << c.T[4] << ", " << c.T[5] << ", " << c.T[6] << "]\n";
    ofs << "    intrinsics_" << c.sfx << ": [" << c.intr[0] << ", " << c.intr[1] << ", "
        << c.intr[2] << ", " << c.intr[3] << "]\n";
    ofs << "    distortion_model_" << c.sfx << ": " << c.model << "\n";
    ofs << "    distortion_coeffs_" << c.sfx << ": [" << c.dist[0] << ", " << c.dist[1] << ", "
        << c.dist[2] << ", " << c.dist[3] << "]\n";
  }
  (void)sync_info;
  (void)current_frame_meta;
}

bool project_point_to_image(
  const Eigen::Vector3d& p_camera,
  const ProjectionTuningState& state,
  const int image_width,
  const int image_height,
  const int border,
  double& u,
  double& v) {
  if (p_camera.z() <= 1e-6) {
    return false;
  }

  const double x = p_camera.x() / p_camera.z();
  const double y = p_camera.y() / p_camera.z();
  double xd = x;
  double yd = y;

  if (state.distortion_model_index == 2) {
    const double k1 = state.distortion[0];
    const double k2 = state.distortion[1];
    const double p1 = state.distortion[2];
    const double p2 = state.distortion[3];
    const double r2 = x * x + y * y;
    const double r4 = r2 * r2;
    const double radial = 1.0 + k1 * r2 + k2 * r4;
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
  } else if (state.distortion_model_index == 1) {
    const double k1 = state.distortion[0];
    const double k2 = state.distortion[1];
    const double k3 = state.distortion[2];
    const double k4 = state.distortion[3];
    const double r = std::sqrt(x * x + y * y);
    if (r > 1e-12) {
      const double theta = std::atan(r);
      const double theta2 = theta * theta;
      const double theta4 = theta2 * theta2;
      const double theta6 = theta4 * theta2;
      const double theta8 = theta4 * theta4;
      const double theta_d = theta * (1.0 + k1 * theta2 + k2 * theta4 + k3 * theta6 + k4 * theta8);
      const double scale = theta_d / r;
      xd = x * scale;
      yd = y * scale;
    }
  }

  const double pu = state.fx * xd + state.cx;
  const double pv = state.fy * yd + state.cy;
  const double u_min = static_cast<double>(border);
  const double v_min = static_cast<double>(border);
  const double u_max = static_cast<double>(image_width - 1 - border);
  const double v_max = static_cast<double>(image_height - 1 - border);
  if (pu < u_min || pu >= u_max || pv < v_min || pv >= v_max) {
    return false;
  }

  u = pu;
  v = pv;
  return true;
}

RenderArtifacts render_projection_views(
  const LoadedFrame& frame,
  const ProjectionTuningState& tuning,
  const int image_width,
  const int image_height,
  const int render_stride,
  const int point_size,
  const double overlay_alpha) {
  RenderArtifacts result;
  result.total_points = frame.points.size();

  cv::Mat camera;
  if (frame.image.size() != cv::Size(image_width, image_height)) {
    cv::resize(frame.image, camera, cv::Size(image_width, image_height), 0.0, 0.0, cv::INTER_LINEAR);
  } else {
    camera = frame.image;
  }

  cv::Mat overlay = camera.clone();

  float z_min = std::numeric_limits<float>::max();
  float z_max = -std::numeric_limits<float>::max();
  for (const auto& point : frame.points) {
    z_min = std::min(z_min, point.z);
    z_max = std::max(z_max, point.z);
  }
  if (!std::isfinite(z_min) || !std::isfinite(z_max) || z_min >= z_max) {
    z_min = -2.0f;
    z_max = 4.0f;
  }

  const Eigen::Isometry3d T_base_camera = tuning_state_to_transform(tuning);

  cv::Mat overlay_layer(camera.rows, camera.cols, CV_8UC3, cv::Scalar::all(0));
  cv::Mat pmask(camera.rows, camera.cols, CV_8UC1, cv::Scalar(0));  // 점 그려진 픽셀 마스크
  size_t projected = 0;

  for (size_t i = 0; i < frame.points.size(); i += std::max(1, render_stride)) {
    const auto& point = frame.points[i];
    const Eigen::Vector3d p_base(point.x, point.y, point.z);
    const Eigen::Vector3d p_camera = T_base_camera.inverse() * p_base;
    double u = 0.0;
    double v = 0.0;
    if (!project_point_to_image(p_camera, tuning, camera.cols, camera.rows, 0, u, v)) {
      continue;
    }

    const cv::Scalar color = height_to_bgr(point.z, z_min, z_max);
    const cv::Point center(static_cast<int>(std::round(u)), static_cast<int>(std::round(v)));
    cv::circle(overlay_layer, center, point_size, color, -1, cv::LINE_AA);
    cv::circle(pmask, center, point_size, cv::Scalar(255), -1, cv::LINE_AA);
    projected++;
  }

  // 마스크 합성: 점 픽셀만 (카메라*(1-a) + 점*a), alpha=1 이면 완전 불투명. 비점 영역은 카메라 그대로.
  const double a = std::min(std::max(overlay_alpha, 0.0), 1.0);
  cv::Mat blended;
  cv::addWeighted(overlay_layer, a, camera, 1.0 - a, 0.0, blended);
  blended.copyTo(overlay, pmask);
  result.projected_points = projected;
  result.projected_ratio = frame.points.empty() ? 0.0 : static_cast<double>(projected) / static_cast<double>(frame.points.size());
  result.overlay = overlay;
  return result;
}

class CameraFineTuningApp {
public:
  explicit CameraFineTuningApp(ToolOptions options)
  : options_(std::move(options)),
    tuning_sample_hz_(options_.sample_hz) {
    if (options_.inputs_yaml_path.empty()) {
      options_.inputs_yaml_path = default_inputs_yaml_path().string();
    }
    if (options_.output_dir.empty()) {
      throw std::runtime_error(
        "output_dir is required. Set --output_dir or camera_fine_tuning.input.output_dir in inputs.yaml");
    }

    output_root_ = options_.output_dir;
    tuning_root_base_ = output_root_ / "tuning_cache";
    saved_root_ = output_root_ / "saved";
  }

  void prepare() {
    set_loading_status("Opening rosbags", "Loading camera fine tuning configuration...", 0.02f);
    fs::create_directories(output_root_);
    fs::create_directories(saved_root_);
    fs::create_directories(tuning_root_base_);

    const std::string cam_suffix = camera_suffix_from_topic(options_.image_topic, options_.camera_topics);
    base_config_ = load_base_config_from_inputs_yaml(
      options_.inputs_yaml_path,
      options_.calib_suffix.empty() ? cam_suffix : options_.calib_suffix,
      cam_suffix);
    tuning_ = base_config_.base_state;
    set_loading_status("Opening rosbags", "Computing fixed image-lidar timestamp offset...", 0.10f);
    prepare_fixed_sync_info();

    // bag 전체를 한 벌 캐싱하고 첫 프레임부터 연다. 시작 위치를 고르는 옵션은 없앴다.
    set_loading_status("Opening rosbags", "Caching base_link/image pairs over the whole bag...", 0.18f);
    prepare_tuning_cache();

    dirty_ = true;
  }

  int run() {
    auto viewer = guik::LightViewer::instance(Eigen::Vector2i(2560, 1440));
    viewer->enable_vsync();
    // guik 기본 근평면이 1.0 m 라, 차 한 대 거리까지 줌인하면 점이 전부 잘려 사라진다.
    // 1 cm 로 낮춘다 (원평면은 그대로 1 km).
    viewer->use_perspective_projection_control(30.0f, 0.01f, 1000.0f);
    viewer->register_ui_callback("camera_fine_tuning", [this] { draw_ui(); });

    start_background_job(
      "Opening rosbags",
      "Loading camera fine tuning data from split rosbags...",
      LoadingOperation::StartupPrepare,
      [this]() { prepare(); });

    const auto start = std::chrono::steady_clock::now();
    bool first_render = true;
    while (true) {
      if (!viewer->spin_once()) {
        break;
      }

      poll_background_job();
      if (request_close_) {
        break;
      }


      if (prepared_ && !loading_active_) {
        if (!post_prepare_actions_done_) {
          spdlog::info(
            "starting camera fine tuning UI (mode={} fixed_offset={:.6f}s output={})",
            sync_info_.offset_seconds(),
            output_root_.string());
          post_prepare_actions_done_ = true;
        }
        update_playback();
      }
      if (prepared_ && !loading_active_ && (first_render || dirty_)) {
        publish_rendered_images();
        first_render = false;
      }
    }

    if (background_task_.valid()) {
      background_task_.wait();
    }

    guik::LightViewer::destroy();
    return 0;
  }

private:
  enum class LoadingOperation { None, StartupPrepare, LoadTuningCache };

  struct LoadingSnapshot {
    std::string title;
    std::string message;
    float fraction = -1.0f;
  };

  struct PendingImage {
    int frame_index = -1;
    double corrected_stamp = std::numeric_limits<double>::quiet_NaN();
    double raw_header_stamp = std::numeric_limits<double>::quiet_NaN();
    double image_storage_stamp = std::numeric_limits<double>::quiet_NaN();
    cv::Mat image;
    std::shared_ptr<camcal::BagMessage> best_lidar_msg;
    double best_lidar_stamp = std::numeric_limits<double>::quiet_NaN();
    double best_lidar_storage_stamp = std::numeric_limits<double>::quiet_NaN();
    double best_dt = std::numeric_limits<double>::infinity();
  };

  struct LidarCandidate {
    std::shared_ptr<camcal::BagMessage> msg;
    double stamp = std::numeric_limits<double>::quiet_NaN();
    double storage_stamp = std::numeric_limits<double>::quiet_NaN();
    int source_index = 0;  // merge mode: 0=front,1=left,2=right (single mode: unused)
  };

  void set_loading_status(const std::string& title, const std::string& message, const float fraction = -1.0f) {
    std::lock_guard<std::mutex> lock(loading_mutex_);
    loading_title_ = title;
    loading_message_ = message;
    loading_fraction_ = fraction;
  }

  LoadingSnapshot get_loading_snapshot() const {
    std::lock_guard<std::mutex> lock(loading_mutex_);
    return LoadingSnapshot{loading_title_, loading_message_, loading_fraction_};
  }

  template <typename Func>
  void start_background_job(
    const std::string& title,
    const std::string& message,
    const LoadingOperation operation,
    Func&& func) {
    if (loading_active_) {
      return;
    }

    set_loading_status(title, message, -1.0f);
    loading_operation_ = operation;
    background_error_.clear();
    loading_active_ = true;
    background_task_ = std::async(std::launch::async, [this, task = std::forward<Func>(func)]() { task(); });
    spdlog::info("{}: {}", title, message);
  }

  void poll_background_job() {
    if (!background_task_.valid()) {
      return;
    }

    if (background_task_.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
      return;
    }

    try {
      background_task_.get();
      if (loading_operation_ == LoadingOperation::StartupPrepare) {
        prepared_ = true;
        post_prepare_actions_done_ = false;
      }
      dirty_ = true;
      spdlog::info("background load finished");
    } catch (const std::exception& e) {
      background_error_ = e.what();
      spdlog::error("background load failed: {}", background_error_);
    }

    loading_active_ = false;
    loading_operation_ = LoadingOperation::None;
  }

  void prepare_fixed_sync_info() {
    if (sync_info_ready_) {
      return;
    }

    set_loading_status("Opening rosbags", "Finding the first image/lidar pair for fixed timestamp sync...", 0.08f);
    if (!camcal::compute_fixed_image_stamp_offset_from_split_bags(
          options_.image_bag_path,
          options_.image_topic,
          options_.sensor_bag_path,
          options_.point_topics.front(),
          sync_info_)) {
      throw std::runtime_error("failed to compute fixed image stamp offset from split bags");
    }
    sync_info_ready_ = true;
    std::ostringstream oss;
    oss << "Fixed image-lidar offset ready: " << std::fixed << std::setprecision(6) << sync_info_.offset_seconds() << "s";
    set_loading_status("Opening rosbags", oss.str(), 0.15f);
  }

  // 네비게이터가 없어져 앵커의 저장시각을 미리 알 방법이 없다. NaN 을 돌려주면
  // build_tuning_cache 가 sync_info 로 seek 위치를 계산한다.
  double lookup_anchor_image_storage_stamp(const double) const {
    return std::numeric_limits<double>::quiet_NaN();
  }

  void prepare_tuning_cache() {
    constexpr double anchor_stamp = std::numeric_limits<double>::quiet_NaN();
    // 클라우드는 카메라와 무관하므로 앵커 밑에 한 벌만 두고 라이다 스탬프로 이름 붙인다.
    // 이미지와 매니페스트만 카메라별로 갈라, cam2/cam3 를 열 때 클라우드를 다시 안 만든다.
    // 창이 없어져 캐시는 bag 전체 한 벌이다. 앵커별로 디렉터리를 나누면 같은 내용을
    // 여러 벌 만들게 되므로 고정 이름을 쓰고, 앵커는 시작 프레임 선택에만 쓴다.
    active_tuning_root_ = tuning_root_base_ / "full";
    const std::string cam_dir = "cam" + camera_suffix_from_topic(options_.image_topic, options_.camera_topics);
    active_tuning_images_root_ = active_tuning_root_ / cam_dir / "images";
    active_tuning_clouds_root_ = active_tuning_root_ / "clouds";
    active_tuning_manifest_path_ = active_tuning_root_ / cam_dir / "manifest.json";
    fs::create_directories(active_tuning_images_root_);
    fs::create_directories(active_tuning_clouds_root_);

    if (fs::exists(active_tuning_manifest_path_)) {
      FrameCacheManifest cached = load_manifest(active_tuning_manifest_path_);
      if (manifest_matches(
            cached,
            options_,
            "tuning",
            tuning_sample_hz_,
            std::numeric_limits<double>::quiet_NaN(),
            options_.max_pair_dt,
            sync_info_.offset_seconds(),
            anchor_stamp,
            "base_link",
            options_.point_topics)) {
        spdlog::info("reusing tuning cache: {}", active_tuning_manifest_path_.string());
        tuning_manifest_ = std::move(cached);
        seek_tuning_frame_to(anchor_stamp);
      } else {
        spdlog::warn("tuning cache manifest mismatch; rebuilding");
        tuning_manifest_ = build_tuning_cache(anchor_stamp, lookup_anchor_image_storage_stamp(anchor_stamp));
        save_manifest(active_tuning_manifest_path_, tuning_manifest_);
      }
    } else {
      tuning_manifest_ = build_tuning_cache(anchor_stamp, lookup_anchor_image_storage_stamp(anchor_stamp));
      save_manifest(active_tuning_manifest_path_, tuning_manifest_);
    }

    if (tuning_manifest_.frames.empty()) {
      throw std::runtime_error("tuning cache is empty for selected anchor");
    }

    clear_tuning_memory_cache();
    current_tuning_frame_index_ = nearest_frame_index(tuning_manifest_, anchor_stamp);
    playing_ = false;
    last_playback_tick_ = {};
    dirty_ = true;
  }

  FrameCacheManifest build_tuning_cache(
    const double anchor_stamp,
    const double anchor_image_storage_stamp = std::numeric_limits<double>::quiet_NaN()) {
    spdlog::info("building tuning cache over the whole bag (anchor={:.6f}s sample_hz={:.2f})",
                 anchor_stamp, tuning_sample_hz_);

    // 이 카메라의 이미지만 비운다. 클라우드는 공유라 남겨두고, 없는 것만 새로 쓴다.
    if (fs::exists(active_tuning_images_root_)) {
      for (const auto& entry : fs::directory_iterator(active_tuning_images_root_)) {
        fs::remove_all(entry.path());
      }
    }

    FrameCacheManifest manifest;
    manifest.cache_kind = "tuning";
    manifest.image_bag_path = options_.image_bag_path;
    manifest.lidar_bag_path = options_.sensor_bag_path;
    manifest.image_topic = options_.image_topic;
    manifest.point_frame = "base_link";
    manifest.sample_hz = tuning_sample_hz_;
    manifest.max_pair_dt = options_.max_pair_dt;
    manifest.start_stamp = std::numeric_limits<double>::quiet_NaN();
    manifest.anchor_stamp = anchor_stamp;
    manifest.fixed_offset = sync_info_.offset_seconds();
    manifest.first_matched_image_header_stamp = sync_info_.image_header_stamp;
    manifest.first_matched_lidar_header_stamp = sync_info_.lidar_header_stamp;
    manifest.first_matched_image_storage_stamp = sync_info_.image_storage_stamp;
    manifest.first_matched_lidar_storage_stamp = sync_info_.lidar_storage_stamp;
    manifest.lidar_topics = options_.point_topics;

    // 창 개념을 없앴다: bag 전체를 sample_hz 로 캐싱한다. anchor 는 캐시 범위가 아니라
    // 열었을 때 어느 프레임에서 시작할지에만 쓴다.
    constexpr double window_start = -std::numeric_limits<double>::infinity();
    constexpr double window_end = std::numeric_limits<double>::infinity();

    std::unordered_map<std::string, std::string> image_topic_type_map;
    auto image_reader = camcal::open_bag_reader(options_.image_bag_path, image_topic_type_map, {options_.image_topic});
    if (!image_topic_type_map.count(options_.image_topic)) {
      throw std::runtime_error("image topic not found in image bag");
    }
    if (image_topic_type_map.at(options_.image_topic) != "sensor_msgs/msg/CompressedImage") {
      throw std::runtime_error("camera_fine_tuning currently supports CompressedImage only");
    }

    const std::array<Eigen::Isometry3d, 3> merge_transforms = av21_merge_lidar_transforms();
    std::unordered_map<std::string, std::string> lidar_topic_type_map;
    auto lidar_reader = camcal::open_bag_reader(options_.sensor_bag_path, lidar_topic_type_map, options_.point_topics);
    for (const auto& t : options_.point_topics) {
      if (!lidar_topic_type_map.count(t)) {
        throw std::runtime_error("lidar topic not found in lidar bag: " + t);
      }
    }

    std::shared_ptr<camcal::BagMessage> staged_image_after_seek;
    if (std::isfinite(anchor_image_storage_stamp)) {
      constexpr double kStorageSeekMarginSec = 2.0;
      const double seek_stamp = 0.0;   // bag 전체를 읽으므로 처음부터
      spdlog::info(
        "seeking image bag reader near selected landmark (anchor_storage={:.6f}s seek_storage={:.6f}s)",
        anchor_image_storage_stamp,
        seek_stamp);
      camcal::bag_reader_seek_by_storage_time(
        *image_reader, static_cast<int64_t>(std::llround(seek_stamp * 1e9)), &staged_image_after_seek);
    } else if (std::isfinite(sync_info_.image_storage_stamp) && std::isfinite(sync_info_.image_header_stamp)) {
      // No navigator cache (e.g. --start_stamp given directly). Derive the storage
      // time the same way the lidar branch below does: window_start is a corrected
      // image stamp, so undo fixed_offset to get a raw header stamp, then add the
      // camera's own storage-minus-header latency.
      constexpr double kStorageSeekMarginSec = 2.0;
      const double image_storage_header_offset = sync_info_.image_storage_stamp - sync_info_.image_header_stamp;
      const double seek_stamp = std::max(
        0.0, window_start - sync_info_.offset_seconds() + image_storage_header_offset - kStorageSeekMarginSec);
      spdlog::info("seeking image bag reader from sync info (seek_storage={:.6f}s)", seek_stamp);
      camcal::bag_reader_seek_by_storage_time(
        *image_reader, static_cast<int64_t>(std::llround(seek_stamp * 1e9)), &staged_image_after_seek);
    } else {
      spdlog::warn("anchor image storage stamp unavailable; tuning cache will scan image bag from the beginning");
    }

    constexpr double kStorageSeekMarginSec = 2.0;
    double lidar_seek_stamp = std::max(0.0, window_start - options_.max_pair_dt - kStorageSeekMarginSec);
    if (std::isfinite(sync_info_.lidar_storage_stamp) && std::isfinite(sync_info_.lidar_header_stamp)) {
      const double lidar_storage_header_offset = sync_info_.lidar_storage_stamp - sync_info_.lidar_header_stamp;
      lidar_seek_stamp = std::max(0.0, window_start - options_.max_pair_dt + lidar_storage_header_offset - kStorageSeekMarginSec);
    }
    spdlog::info("seeking lidar bag reader near tuning window (seek_storage={:.6f}s)", lidar_seek_stamp);
    std::shared_ptr<camcal::BagMessage> staged_lidar_after_seek;
    camcal::bag_reader_seek_by_storage_time(
      *lidar_reader, static_cast<int64_t>(std::llround(lidar_seek_stamp * 1e9)), &staged_lidar_after_seek);

    const auto read_next_lidar_candidate = [&]() -> std::optional<LidarCandidate> {
      while (staged_lidar_after_seek || lidar_reader->has_next()) {
        std::shared_ptr<camcal::BagMessage> msg;
        if (staged_lidar_after_seek) {
          msg = std::move(staged_lidar_after_seek);
          staged_lidar_after_seek.reset();
        } else {
          msg = lidar_reader->read_next();
        }
        if (!msg) {
          continue;
        }
        int source_index = -1;
        for (size_t i = 0; i < options_.point_topics.size(); ++i) {
          if (options_.point_topics[i] == msg->topic_name) {
            source_index = static_cast<int>(i);
            break;
          }
        }
        if (source_index < 0) {
          continue;
        }

        double lidar_stamp = std::numeric_limits<double>::quiet_NaN();
        if (!camcal::extract_lidar_header_stamp(msg, lidar_topic_type_map.at(msg->topic_name), points_serialization_, lidar_stamp)) {
          continue;
        }

        return LidarCandidate{
          msg,
          lidar_stamp,
          static_cast<double>(get_msg_recv_timestamp(*msg)) * 1e-9,
          source_index,
        };
      }

      return std::nullopt;
    };

    const double sample_period = 1.0 / std::max(1e-6, tuning_sample_hz_);
    double next_sample_stamp = std::numeric_limits<double>::quiet_NaN();
    int sampled_images = 0;
    size_t seen_window_images = 0;

    std::deque<LidarCandidate> lidar_buffer;
    std::optional<LidarCandidate> lidar_lookahead = read_next_lidar_candidate();

    // Pick the nearest cloud per sensor within max_pair_dt (loose, like the live
    // clustering merge), transform each by its hardcoded AV21 tools.h extrinsic, concat to base_link.
    const auto best_merged_for_stamp =
      [&](const double corrected_stamp) -> std::array<std::optional<LidarCandidate>, 3> {
      const double min_stamp = corrected_stamp - options_.max_pair_dt;
      const double max_stamp = corrected_stamp + options_.max_pair_dt;

      while (lidar_lookahead && lidar_lookahead->stamp <= max_stamp) {
        lidar_buffer.push_back(*lidar_lookahead);
        lidar_lookahead = read_next_lidar_candidate();
      }
      while (!lidar_buffer.empty() && lidar_buffer.front().stamp < min_stamp) {
        lidar_buffer.pop_front();
      }

      std::array<std::optional<LidarCandidate>, 3> best;
      std::array<double, 3> best_dt{std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::infinity()};
      for (const auto& lidar : lidar_buffer) {
        const int s = lidar.source_index;
        if (s < 0 || s >= 3) {
          continue;
        }
        const double dt = std::fabs(lidar.stamp - corrected_stamp);
        if (dt <= options_.max_pair_dt && dt < best_dt[s]) {
          best[s] = lidar;
          best_dt[s] = dt;
        }
      }
      return best;
    };

    const auto write_merged_paired_frame =
      [&](const int frame_index,
          const double corrected_stamp,
          const double raw_header_stamp,
          const double image_storage_stamp,
          const cv::Mat& image,
          const std::array<std::optional<LidarCandidate>, 3>& per_source) {
      std::vector<PointXYZI> merged;
      double ref_stamp = std::numeric_limits<double>::quiet_NaN();
      double ref_storage_stamp = std::numeric_limits<double>::quiet_NaN();
      for (size_t i = 0; i < per_source.size(); ++i) {
        if (!per_source[i]) {
          continue;
        }
        sensor_msgs::msg::PointCloud2 cloud_msg;
        deserialize_point_cloud(per_source[i]->msg, cloud_msg);
        const std::vector<PointXYZI> raw_points = pointcloud2_to_xyzi(cloud_msg);
        // /rear_radar/filtered_points is already in base_link (the preprocess node applied the
        // ZF rear extrinsics); re-transforming it would bake in the front-lidar pose.
        const std::vector<PointXYZI> points = cloud_msg.header.frame_id == "base_link"
          ? raw_points
          : transform_points(raw_points, merge_transforms[i]);
        merged.insert(merged.end(), points.begin(), points.end());
        if (!std::isfinite(ref_stamp)) {
          ref_stamp = per_source[i]->stamp;
          ref_storage_stamp = per_source[i]->storage_stamp;
        }
      }

      const std::string stem = zero_pad(frame_index);
      const fs::path image_path = active_tuning_images_root_ / (stem + ".jpg");
      // 라이다 스탬프로 이름 붙여 카메라 간 공유. 이미 있으면 내용이 같으므로 건너뛴다.
      const fs::path cloud_path = active_tuning_clouds_root_ / (anchor_stamp_key(ref_stamp) + ".bin");
      cv::imwrite(image_path.string(), image);
      if (!fs::exists(cloud_path)) {
        write_cloud_bin(cloud_path, merged);
      }

      FrameMeta meta;
      meta.index = frame_index;
      meta.corrected_image_stamp = corrected_stamp;
      meta.raw_image_header_stamp = raw_header_stamp;
      meta.image_storage_stamp = image_storage_stamp;
      meta.lidar_stamp = ref_stamp;
      meta.lidar_storage_stamp = ref_storage_stamp;
      meta.signed_dt = ref_stamp - corrected_stamp;
      meta.image_file = fs::relative(image_path, active_tuning_root_).string();
      meta.cloud_file = fs::relative(cloud_path, active_tuning_root_).string();
      manifest.frames.push_back(meta);

      const double fraction = -1.0;
      std::ostringstream oss;
      oss << "Loading local tuning window... paired " << manifest.frames.size() << " frames around the selected landmark";
      set_loading_status("Loading tuning window", oss.str(), static_cast<float>(fraction));
    };

    while (staged_image_after_seek || image_reader->has_next()) {
      std::shared_ptr<camcal::BagMessage> msg;
      if (staged_image_after_seek) {
        msg = std::move(staged_image_after_seek);
        staged_image_after_seek.reset();
      } else {
        msg = image_reader->read_next();
      }
      if (!msg) {
        continue;
      }
      if (msg->topic_name != options_.image_topic) {
        continue;
      }

      sensor_msgs::msg::CompressedImage image_msg;
      cv::Mat image;
      if (!deserialize_compressed_image(msg, image_msg, image)) {
        continue;
      }
      const double raw_stamp = camcal::time_to_seconds(image_msg.header.stamp);
      const double corrected_stamp = raw_stamp + manifest.fixed_offset;
      if (corrected_stamp < window_start) {
        continue;
      }
      if (corrected_stamp > window_end) {
        break;
      }
      seen_window_images++;

      if (!std::isfinite(next_sample_stamp)) {
        next_sample_stamp = corrected_stamp;
      }
      if (corrected_stamp + 1e-9 < next_sample_stamp) {
        continue;
      }
      while (corrected_stamp >= next_sample_stamp + sample_period) {
        next_sample_stamp += sample_period;
      }
      next_sample_stamp += sample_period;

      const int frame_index = sampled_images++;
      const double image_storage_stamp = static_cast<double>(get_msg_recv_timestamp(*msg)) * 1e-9;
      const auto per_source = best_merged_for_stamp(corrected_stamp);
      if (per_source[0] || per_source[1] || per_source[2]) {
        write_merged_paired_frame(frame_index, corrected_stamp, raw_stamp, image_storage_stamp, image, per_source);
      }

      if (seen_window_images == 1 || seen_window_images % 10 == 0) {
        const float fraction = -1.0f;   // bag 전체라 남은 양을 알 수 없다
        std::ostringstream oss;
        oss << "Scanning the selected landmark window... " << manifest.frames.size() << " paired frames ready";
        set_loading_status("Loading tuning window", oss.str(), fraction);
      }
    }

    set_loading_status("Loading tuning window", "Selected landmark window is ready for tuning.", 1.0f);
    spdlog::info("tuning cache built: {} paired base_link/image frames around anchor {:.6f}s", manifest.frames.size(), anchor_stamp);
    return manifest;
  }

  int nearest_frame_index(const FrameCacheManifest& manifest, const double stamp) const {
    if (manifest.frames.empty()) {
      return 0;
    }

    int best_index = 0;
    double best_dt = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < manifest.frames.size(); ++i) {
      const double dt = std::fabs(manifest.frames[i].corrected_image_stamp - stamp);
      if (dt < best_dt) {
        best_dt = dt;
        best_index = static_cast<int>(i);
      }
    }
    return best_index;
  }

  void clear_tuning_memory_cache() {
    loaded_tuning_frames_.clear();
    loaded_tuning_frame_order_.clear();
  }

  LoadedFrame& get_tuning_frame(const int index) {
    const auto found = loaded_tuning_frames_.find(index);
    if (found != loaded_tuning_frames_.end()) {
      touch_tuning_frame(index);
      return *found->second;
    }

    const FrameMeta& meta = tuning_manifest_.frames.at(index);
    auto frame = std::make_shared<LoadedFrame>();
    frame->image = cv::imread((active_tuning_root_ / meta.image_file).string(), cv::IMREAD_COLOR);
    frame->points = read_cloud_bin(active_tuning_root_ / meta.cloud_file);
    loaded_tuning_frames_[index] = frame;
    loaded_tuning_frame_order_.push_back(index);
    evict_tuning_frames();
    return *frame;
  }

  void touch_tuning_frame(const int index) {
    loaded_tuning_frame_order_.erase(std::remove(loaded_tuning_frame_order_.begin(), loaded_tuning_frame_order_.end(), index), loaded_tuning_frame_order_.end());
    loaded_tuning_frame_order_.push_back(index);
  }

  void evict_tuning_frames() {
    constexpr size_t kMaxLoadedFrames = 6;
    while (loaded_tuning_frame_order_.size() > kMaxLoadedFrames) {
      const int oldest = loaded_tuning_frame_order_.front();
      loaded_tuning_frame_order_.pop_front();
      loaded_tuning_frames_.erase(oldest);
    }
  }

  RenderArtifacts render_current_tuning_frame() {
    LoadedFrame& frame = get_tuning_frame(current_tuning_frame_index_);
    last_render_ = render_projection_views(frame, tuning_, base_config_.image_size[0], base_config_.image_size[1], render_stride_, point_size_, overlay_alpha_);
    draw_picked_crosshair(last_render_);
    dirty_ = false;
    return last_render_;
  }

  // Project the picked base_link landmark into the tuned image and draw a
  // crosshair, so a 3D point picked in the 3D view is visually located in 2D.
  void draw_picked_crosshair(RenderArtifacts& artifacts) {
    if (!has_picked_point_ || artifacts.overlay.empty()) {
      return;
    }
    const Eigen::Vector3d p_camera = tuning_state_to_transform(tuning_).inverse() * picked_point_base_;
    double u = 0.0;
    double v = 0.0;
    if (!project_point_to_image(p_camera, tuning_, artifacts.overlay.cols, artifacts.overlay.rows, 0, u, v)) {
      return;
    }
    const auto draw = [&](cv::Mat& mat, const double cx, const double cy) {
      const cv::Point c(static_cast<int>(std::round(cx)), static_cast<int>(std::round(cy)));
      const int len = 14;
      const cv::Scalar color(0, 0, 255);
      cv::line(mat, cv::Point(c.x - len, c.y), cv::Point(c.x + len, c.y), color, 2, cv::LINE_AA);
      cv::line(mat, cv::Point(c.x, c.y - len), cv::Point(c.x, c.y + len), color, 2, cv::LINE_AA);
      cv::circle(mat, c, 4, color, 1, cv::LINE_AA);
    };
    draw(artifacts.overlay, u, v);
  }

  void publish_rendered_images() {
    auto viewer = guik::LightViewer::instance();
    publish_3d_views();
    const auto artifacts = render_current_tuning_frame();
    tex_main_ = glk::create_texture(artifacts.overlay);
  }

  // guik 은 update_image 로 넘긴 텍스처를 크기 고정 창에 그린다. 예전 창이 남아 있으면
  // 우리 창 옆에 같이 뜨므로 한 번 지운다.
  void drop_legacy_image_windows() {
    if (legacy_image_windows_dropped_) return;
    auto viewer = guik::LightViewer::instance();
    viewer->remove_image("camera_fine_tuning_main");
    viewer->remove_image("camera_fine_tuning_overlay");
    legacy_image_windows_dropped_ = true;
  }

  // 일반 ImGui 창 + 종횡비 유지 피팅. 사용자가 모서리를 끌어 크기를 바꿀 수 있다.
  void draw_image_window(const char* title, const std::shared_ptr<glk::Texture>& tex) {
    if (!tex) return;
    constexpr double initial = 1.0;   // 이후 모서리 드래그로 조절한다
    ImGui::SetNextWindowSize(
      ImVec2(static_cast<float>(kImageFitWidth * initial), static_cast<float>(kImageFitHeight * initial)),
      ImGuiCond_FirstUseEver);
    if (!ImGui::Begin(title, nullptr, ImGuiWindowFlags_NoCollapse)) {
      ImGui::End();
      return;
    }
    const Eigen::Vector2i ts = tex->size();
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    if (ts.x() > 0 && ts.y() > 0 && avail.x > 1.0f && avail.y > 1.0f) {
      const float fit = std::min(avail.x / static_cast<float>(ts.x()), avail.y / static_cast<float>(ts.y()));
      ImGui::Image(reinterpret_cast<void*>(tex->id()), ImVec2(ts.x() * fit, ts.y() * fit));
    }
    ImGui::End();
  }

  void clear_3d_views() {
    auto viewer = guik::LightViewer::instance();
    viewer->remove_drawable("ft_cloud");
    viewer->remove_drawable("ft_base_axis");
    viewer->remove_drawable("ft_camera_axis");
    viewer->remove_drawable("ft_frustum");
    viewer->remove_drawable("ft_picked");
    cloud_buffer_frame_index_ = -1;
  }

  // Render the base_link LiDAR cloud + camera pose in the 3D viewport so the
  // user can rotate the scene and tie image dots to real 3D structure.
  void publish_3d_views() {
    auto viewer = guik::LightViewer::instance();
    if (!show_3d_view_) {
      clear_3d_views();
      return;
    }

    // The base_link cloud only changes when the frame index changes (tuning the
    // extrinsics does not move base_link points), so rebuild the GPU buffer only
    // then; tuning sliders just move the camera axis/frustum below.
    if (cloud_buffer_frame_index_ != current_tuning_frame_index_) {
      const LoadedFrame& frame = get_tuning_frame(current_tuning_frame_index_);
      if (!frame.points.empty()) {
        // Color the 3D cloud with the same height_to_bgr + z range as the 2D overlay (render())
        // so the two views match. z range is over all frame points, identical to the 2D path.
        float z_min = std::numeric_limits<float>::max();
        float z_max = -std::numeric_limits<float>::max();
        for (const auto& p : frame.points) {
          z_min = std::min(z_min, p.z);
          z_max = std::max(z_max, p.z);
        }
        if (!std::isfinite(z_min) || !std::isfinite(z_max) || z_min >= z_max) {
          z_min = -2.0f;
          z_max = 4.0f;
        }
        std::vector<Eigen::Vector4f> xyz;
        std::vector<Eigen::Vector4f> colors;
        xyz.reserve(frame.points.size());
        colors.reserve(frame.points.size());
        for (const auto& p : frame.points) {
          xyz.emplace_back(p.x, p.y, p.z, 1.0f);
          const cv::Scalar bgr = height_to_bgr(p.z, z_min, z_max);  // BGR in [0,255]
          colors.emplace_back(static_cast<float>(bgr[2] / 255.0),
                              static_cast<float>(bgr[1] / 255.0),
                              static_cast<float>(bgr[0] / 255.0), 1.0f);  // -> RGBA [0,1]
        }
        auto cloud = std::make_shared<glk::PointCloudBuffer>(xyz.data(), xyz.size());
        cloud->add_color(colors.data(), static_cast<int>(colors.size()));
        // Screenspace, not metric: metric-sized points vanish at radar's 70 m range.
        viewer->update_drawable(
          "ft_cloud",
          cloud,
          guik::VertexColor(Eigen::Isometry3f::Identity()).set_point_shape(cloud_point_size_, false, true));
      } else {
        viewer->remove_drawable("ft_cloud");
      }
      cloud_buffer_frame_index_ = current_tuning_frame_index_;
    }

    const Eigen::Isometry3d T_base_camera = tuning_state_to_transform(tuning_);
    viewer->update_drawable("ft_base_axis", glk::Primitives::coordinate_system(), guik::VertexColor());
    viewer->update_drawable(
      "ft_camera_axis",
      glk::Primitives::coordinate_system(),
      guik::VertexColor(T_base_camera.cast<float>() * Eigen::UniformScaling<float>(0.5f)));

    if (show_camera_frustum_) {
      viewer->update_drawable(
        "ft_frustum",
        make_camera_frustum(T_base_camera),
        guik::FlatColor(1.0f, 0.7f, 0.1f, 1.0f, Eigen::Isometry3f::Identity()));
    } else {
      viewer->remove_drawable("ft_frustum");
    }

    if (has_picked_point_) {
      viewer->update_sphere("ft_picked", guik::FlatRed().translate(picked_point_base_).scale(0.15));
    } else {
      viewer->remove_drawable("ft_picked");
    }
  }

  // Build frustum edge lines from the tuned intrinsics (pinhole approximation,
  // distortion ignored — this is a pose/FOV visualization aid, not a measurement).
  std::shared_ptr<glk::ThinLines> make_camera_frustum(const Eigen::Isometry3d& T_base_camera, const double depth = 5.0) {
    const double w = static_cast<double>(base_config_.image_size[0]);
    const double h = static_cast<double>(base_config_.image_size[1]);
    const std::array<std::array<double, 2>, 4> corners{{{0.0, 0.0}, {w, 0.0}, {w, h}, {0.0, h}}};

    std::array<Eigen::Vector3f, 4> far_pts;
    for (size_t i = 0; i < corners.size(); ++i) {
      const double xn = (corners[i][0] - tuning_.cx) / std::max(1e-6, tuning_.fx);
      const double yn = (corners[i][1] - tuning_.cy) / std::max(1e-6, tuning_.fy);
      const Eigen::Vector3d ray_camera(xn * depth, yn * depth, depth);
      far_pts[i] = (T_base_camera * ray_camera).cast<float>();
    }
    const Eigen::Vector3f origin = T_base_camera.translation().cast<float>();

    std::vector<Eigen::Vector3f> vertices;
    const auto add = [&](const Eigen::Vector3f& a, const Eigen::Vector3f& b) {
      vertices.push_back(a);
      vertices.push_back(b);
    };
    for (size_t i = 0; i < 4; ++i) {
      add(origin, far_pts[i]);                  // origin -> each corner
      add(far_pts[i], far_pts[(i + 1) % 4]);    // far rectangle edges
    }
    // Per-vertex colors are required by the ThinLines(vertices, colors) ctor;
    // the FlatColor shader applied at draw time overrides them uniformly.
    const std::vector<Eigen::Vector4f> colors(vertices.size(), Eigen::Vector4f(1.0f, 0.7f, 0.1f, 1.0f));
    return std::make_shared<glk::ThinLines>(vertices, colors);
  }

  void update_playback() {
    const size_t frame_count = tuning_manifest_.frames.size();
    if (!playing_ || frame_count == 0) {
      return;
    }

    const auto now = std::chrono::steady_clock::now();
    if (!last_playback_tick_.time_since_epoch().count()) {
      last_playback_tick_ = now;
      return;
    }

    const double elapsed = std::chrono::duration<double>(now - last_playback_tick_).count();
    if (elapsed < (1.0 / std::max(0.1, static_cast<double>(playback_fps_)))) {
      return;
    }
    last_playback_tick_ = now;

    int& frame_index = current_tuning_frame_index_;
    if (frame_index + 1 < static_cast<int>(frame_count)) {
      frame_index++;
      dirty_ = true;
    } else {
      playing_ = false;
    }
  }

  bool edit_double_with_slider(const char* label, double& value, const double min_value, const double max_value, const char* format = "%.6f") {
    bool changed = false;
    float slider_value = static_cast<float>(value);
    const float slider_min = static_cast<float>(min_value);
    const float slider_max = static_cast<float>(max_value);
    ImGui::PushID(label);
    changed |= ImGui::SliderFloat("##slider", &slider_value, slider_min, slider_max, format);
    if (changed) {
      value = slider_value;
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(120.0f);
    changed |= ImGui::InputDouble(label, &value, 0.0, 0.0, format);
    ImGui::PopID();
    return changed;
  }

  void draw_ui() {
    ImGui::GetIO().FontGlobalScale = ui_font_scale_;
    if (!loading_active_) {
      handle_hotkeys();
      handle_3d_picking();
    }
    drop_legacy_image_windows();
    draw_image_window("overlay", tex_main_);
    draw_control_window();
    draw_loading_popup();
  }

  // Right-click a point in the 3D view to pick a base_link landmark; it gets a
  // red marker in 3D and a crosshair at its projected pixel in the image views.
  void handle_3d_picking() {
    if (!prepared_ || !show_3d_view_) {
      return;
    }
    auto viewer = guik::LightViewer::instance();
    const auto picked = viewer->pick_point(1, 3);
    if (picked) {
      picked_point_base_ = picked->cast<double>();
      has_picked_point_ = true;
      dirty_ = true;
    }
  }

  void handle_hotkeys() {
    if (loading_active_) {
      return;
    }

    ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput) {
      return;
    }

    if (ImGui::IsKeyPressed(ImGuiKey_Space)) {
      playing_ = !playing_;
      last_playback_tick_ = {};
    }

    int* frame_index = &current_tuning_frame_index_;
    const size_t frame_count = tuning_manifest_.frames.size();
    if (ImGui::IsKeyPressed(ImGuiKey_RightArrow) && *frame_index + 1 < static_cast<int>(frame_count)) {
      (*frame_index)++;
      dirty_ = true;
      playing_ = false;
    }
    if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow) && *frame_index > 0) {
      (*frame_index)--;
      dirty_ = true;
      playing_ = false;
    }

    // 숫자키 n 으로 camera_topics 의 n 번째 카메라로 전환 (튜닝 모드 전용).
    for (size_t i = 0; i < std::min<size_t>(options_.camera_topics.size(), 9); ++i) {
      if (ImGui::IsKeyPressed(static_cast<ImGuiKey>(ImGuiKey_1 + i))) { switch_camera(options_.camera_topics[i]); break; }
    }
    if (io.KeyCtrl && ImGui::IsKeyPressed(ImGuiKey_S)) {
      save_current_tuning();
    }
  }

  void draw_control_window() {
    ImGui::SetNextWindowSize(ImVec2(560.0f, 980.0f), ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("Camera Fine Tuning", nullptr, ImGuiWindowFlags_NoCollapse)) {
      ImGui::End();
      return;
    }

    ImGui::Text("Image Bag: %s", options_.image_bag_path.c_str());
    ImGui::Text("Sensor Bag: %s", options_.sensor_bag_path.c_str());
    ImGui::TextWrapped("Output: %s", options_.output_dir.c_str());
    ImGui::TextUnformatted("Calibration target: T_base_camera");
    ImGui::TextUnformatted(
      "Raw per-sensor LiDAR is merged into base_link via the AV21 tools.h extrinsics; "
      "topics already in base_link (radar) are used as-is.");
    if (sync_info_ready_) {
      ImGui::Text("Fixed offset: %.6fs", sync_info_.offset_seconds());
    } else {
      ImGui::TextUnformatted("Fixed offset: loading...");
    }
    ImGui::TextWrapped("inputs.yaml: %s", options_.inputs_yaml_path.c_str());
    ImGui::SliderFloat("ui_font_scale", &ui_font_scale_, 1.0f, 3.0f, "%.1f");
    ImGui::Separator();

    if (!prepared_) {
      ImGui::TextWrapped("Rosbag data is loading. A popup will show the current stage and progress.");
    } else {
      const bool disable_controls = loading_active_;
      if (disable_controls) {
        ImGui::BeginDisabled();
      }
      draw_tuning_controls();
      if (disable_controls) {
        ImGui::EndDisabled();
      }
    }

    if (!last_saved_dir_.empty()) {
      ImGui::Separator();
      ImGui::TextWrapped("Last saved: %s", last_saved_dir_.c_str());
    }

    ImGui::End();
  }

  void draw_tuning_controls() {
    ImGui::Text("Tuning frames: %zu", tuning_manifest_.frames.size());

    ImGui::SameLine();
    if (ImGui::Button(playing_ ? "Pause" : "Play")) {
      playing_ = !playing_;
      last_playback_tick_ = {};
    }
    ImGui::SameLine();
    if (ImGui::Button("Prev") && current_tuning_frame_index_ > 0) {
      current_tuning_frame_index_--;
      playing_ = false;
      dirty_ = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Next") && current_tuning_frame_index_ + 1 < static_cast<int>(tuning_manifest_.frames.size())) {
      current_tuning_frame_index_++;
      playing_ = false;
      dirty_ = true;
    }

    if (ImGui::Button("Reset All")) {
      tuning_ = base_config_.base_state;
      dirty_ = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("Save Current")) {
      save_current_tuning();
    }

    int frame_index = current_tuning_frame_index_;
    if (!tuning_manifest_.frames.empty() &&
        ImGui::SliderInt("Tuning Frame", &frame_index, 0, static_cast<int>(tuning_manifest_.frames.size() - 1))) {
      current_tuning_frame_index_ = frame_index;
      playing_ = false;
      dirty_ = true;
    }
    ImGui::DragFloat("Playback FPS", &playback_fps_, 0.1f, 0.5f, 30.0f, "%.1f");

    if (ImGui::CollapsingHeader("BaseLink-Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
      if (ImGui::Button("Reset BaseLink-Camera")) {
        tuning_.tx = base_config_.base_state.tx;
        tuning_.ty = base_config_.base_state.ty;
        tuning_.tz = base_config_.base_state.tz;
        tuning_.roll_deg = base_config_.base_state.roll_deg;
        tuning_.pitch_deg = base_config_.base_state.pitch_deg;
        tuning_.yaw_deg = base_config_.base_state.yaw_deg;
        dirty_ = true;
      }
      dirty_ |= edit_double_with_slider("base_tx", tuning_.tx, base_config_.base_state.tx - 2.0, base_config_.base_state.tx + 2.0);
      dirty_ |= edit_double_with_slider("base_ty", tuning_.ty, base_config_.base_state.ty - 2.0, base_config_.base_state.ty + 2.0);
      dirty_ |= edit_double_with_slider("base_tz", tuning_.tz, base_config_.base_state.tz - 2.0, base_config_.base_state.tz + 2.0);
      dirty_ |= edit_double_with_slider("base_roll_deg", tuning_.roll_deg, base_config_.base_state.roll_deg - 20.0, base_config_.base_state.roll_deg + 20.0, "%.3f");
      dirty_ |= edit_double_with_slider("base_pitch_deg", tuning_.pitch_deg, base_config_.base_state.pitch_deg - 20.0, base_config_.base_state.pitch_deg + 20.0, "%.3f");
      dirty_ |= edit_double_with_slider("base_yaw_deg", tuning_.yaw_deg, base_config_.base_state.yaw_deg - 20.0, base_config_.base_state.yaw_deg + 20.0, "%.3f");
    }

    if (ImGui::CollapsingHeader("Intrinsics", ImGuiTreeNodeFlags_DefaultOpen)) {
      if (ImGui::Button("Reset Intrinsics")) {
        tuning_.fx = base_config_.base_state.fx;
        tuning_.fy = base_config_.base_state.fy;
        tuning_.cx = base_config_.base_state.cx;
        tuning_.cy = base_config_.base_state.cy;
        dirty_ = true;
      }
      dirty_ |= edit_double_with_slider("fx", tuning_.fx, base_config_.base_state.fx - 400.0, base_config_.base_state.fx + 400.0, "%.3f");
      dirty_ |= edit_double_with_slider("fy", tuning_.fy, base_config_.base_state.fy - 400.0, base_config_.base_state.fy + 400.0, "%.3f");
      dirty_ |= edit_double_with_slider("cx", tuning_.cx, base_config_.base_state.cx - 400.0, base_config_.base_state.cx + 400.0, "%.3f");
      dirty_ |= edit_double_with_slider("cy", tuning_.cy, base_config_.base_state.cy - 200.0, base_config_.base_state.cy + 200.0, "%.3f");
    }

    if (ImGui::CollapsingHeader("Distortion", ImGuiTreeNodeFlags_DefaultOpen)) {
      if (ImGui::Button("Reset Distortion")) {
        tuning_.distortion_model_index = base_config_.base_state.distortion_model_index;
        tuning_.distortion = base_config_.base_state.distortion;
        dirty_ = true;
      }
      static const char* models[] = {"none", "equidistant", "plumb_bob"};
      dirty_ |= ImGui::Combo("distortion_model", &tuning_.distortion_model_index, models, IM_ARRAYSIZE(models));
      dirty_ |= edit_double_with_slider("k1", tuning_.distortion[0], base_config_.base_state.distortion[0] - 0.5, base_config_.base_state.distortion[0] + 0.5, "%.6f");
      dirty_ |= edit_double_with_slider("k2", tuning_.distortion[1], base_config_.base_state.distortion[1] - 0.5, base_config_.base_state.distortion[1] + 0.5, "%.6f");
      dirty_ |= edit_double_with_slider("k3", tuning_.distortion[2], base_config_.base_state.distortion[2] - 0.5, base_config_.base_state.distortion[2] + 0.5, "%.6f");
      dirty_ |= edit_double_with_slider("k4", tuning_.distortion[3], base_config_.base_state.distortion[3] - 0.5, base_config_.base_state.distortion[3] + 0.5, "%.6f");
    }

    if (ImGui::CollapsingHeader("Rendering", ImGuiTreeNodeFlags_DefaultOpen)) {
      dirty_ |= ImGui::SliderInt("point_size", &point_size_, 0, 6);   // 0 = 1픽셀 점
      dirty_ |= ImGui::SliderInt("render_stride", &render_stride_, 1, 16);
      dirty_ |= ImGui::SliderFloat("overlay_alpha", &overlay_alpha_, 0.05f, 1.0f, "%.2f");
    }

    if (ImGui::CollapsingHeader("3D View", ImGuiTreeNodeFlags_DefaultOpen)) {
      dirty_ |= ImGui::Checkbox("show 3D cloud", &show_3d_view_);
      dirty_ |= ImGui::Checkbox("show camera frustum", &show_camera_frustum_);
      // Log scale: the useful range is sub-pixel. The cloud drawable is cached per
      // frame index, so invalidate it to re-upload with the new point shape.
      if (ImGui::SliderFloat("cloud_point_size", &cloud_point_size_, 0.01f, 20.0f, "%.3f", ImGuiSliderFlags_Logarithmic)) {
        cloud_buffer_frame_index_ = -1;
        dirty_ = true;
      }
      ImGui::TextWrapped("Right-click a 3D point to mark it; a crosshair shows where it projects in the image.");
      if (has_picked_point_) {
        ImGui::Text("Picked (base): %.2f, %.2f, %.2f", picked_point_base_.x(), picked_point_base_.y(), picked_point_base_.z());
        if (ImGui::Button("Clear picked point")) {
          has_picked_point_ = false;
          dirty_ = true;
        }
      }
    }
  }

  void draw_loading_popup() {
    if (!loading_active_ && background_error_.empty()) {
      return;
    }

    const auto loading = get_loading_snapshot();
    ImGui::OpenPopup("Rosbag Loading");
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (!ImGui::BeginPopupModal("Rosbag Loading", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
      return;
    }

    if (!background_error_.empty()) {
      ImGui::TextWrapped("camera_fine_tuning failed while loading rosbag data.");
      ImGui::Separator();
      ImGui::TextWrapped("%s", background_error_.c_str());
      if (ImGui::Button("Close")) {
        request_close_ = true;
      }
      ImGui::EndPopup();
      return;
    }

    ImGui::Text("%s", loading.title.c_str());
    ImGui::Separator();
    ImGui::TextWrapped("%s", loading.message.c_str());
    if (loading.fraction >= 0.0f) {
      ImGui::ProgressBar(std::clamp(loading.fraction, 0.0f, 1.0f), ImVec2(420.0f, 0.0f));
    } else {
      const float animated = static_cast<float>(std::fmod(ImGui::GetTime() * 0.25, 1.0));
      ImGui::ProgressBar(animated, ImVec2(420.0f, 0.0f), "loading...");
    }
    ImGui::TextWrapped("This popup stays open while rosbag data is loading so the app does not look frozen.");
    ImGui::EndPopup();
  }

  // 같은 앵커에서 카메라만 바꾼다. 클라우드는 앵커 밑에 공유돼 있어 이미지 캐시만 새로
  // 만들면 되고, 이미 만든 카메라로 돌아오면 매니페스트를 그대로 재사용한다.
  // bag 전체를 캐싱하므로, 열었을 때 관심 시각으로 데려다 준다.
  void seek_tuning_frame_to(const double stamp) {
    if (tuning_manifest_.frames.empty() || !std::isfinite(stamp)) return;
    int best = 0;
    double best_d = std::numeric_limits<double>::max();
    for (size_t i = 0; i < tuning_manifest_.frames.size(); ++i) {
      const double d = std::fabs(tuning_manifest_.frames[i].corrected_image_stamp - stamp);
      if (d < best_d) { best_d = d; best = static_cast<int>(i); }
    }
    current_tuning_frame_index_ = best;
  }

  void switch_camera(const std::string& topic) {
    if (loading_active_ || topic == options_.image_topic) return;
    edited_states_[base_config_.camera_suffix] = tuning_;   // 편집값 보존 (저장 전까지 메모리)
    options_.image_topic = topic;
    start_background_job(
      "Switching camera", topic, LoadingOperation::LoadTuningCache,
      [this]() {
        const std::string sfx = camera_suffix_from_topic(options_.image_topic, options_.camera_topics);
        base_config_ = load_base_config_from_inputs_yaml(
          options_.inputs_yaml_path,
          options_.calib_suffix.empty() ? sfx : options_.calib_suffix,
          sfx);
        const auto it = edited_states_.find(sfx);
        tuning_ = (it != edited_states_.end()) ? it->second : base_config_.base_state;
        sync_info_ready_ = false;
        prepare_fixed_sync_info();
        prepare_tuning_cache();
        current_tuning_frame_index_ = 0;
      });
  }

  // 다른 카메라에서 만졌던 값을 base_config_.cameras 에 되돌려 놓는다. 이걸 안 하면
  // cam1 을 고치고 cam2 로 넘어가 저장할 때 cam1 편집이 yaml 원본으로 덮인다.
  void merge_edited_states_into_base_config() {
    for (const auto& kv : edited_states_) {
      if (kv.first == base_config_.camera_suffix) continue;   // 현재 카메라는 tuning_ 이 쓴다
      const Eigen::Isometry3d T = tuning_state_to_transform(kv.second);
      CameraCalib calib;
      calib.T_base_camera = isometry_to_tum_array(T);
      calib.intrinsics = {kv.second.fx, kv.second.fy, kv.second.cx, kv.second.cy};
      calib.distortion_model = distortion_model_name(kv.second.distortion_model_index);
      calib.distortion_coeffs = kv.second.distortion;
      auto it = std::find_if(base_config_.cameras.begin(), base_config_.cameras.end(),
                             [&](const auto& e) { return e.first == kv.first; });
      if (it != base_config_.cameras.end()) { it->second = calib; }
      else { base_config_.cameras.emplace_back(kv.first, calib); }
    }
  }

  void save_current_tuning() {
    merge_edited_states_into_base_config();
    if (tuning_manifest_.frames.empty()) {
      return;
    }

    const std::string stamp = now_stamp_string();
    const fs::path save_dir = saved_root_ / ("camera_tuning_" + stamp);
    fs::create_directories(save_dir);

    json summary;
    summary["image_bag_path"] = options_.image_bag_path;
    summary["sensor_bag_path"] = options_.sensor_bag_path;
    summary["image_topic"] = options_.image_topic;
    summary["inputs_yaml_path"] = options_.inputs_yaml_path;
    summary["fixed_offset"] = sync_info_.offset_seconds();
    summary["current_frame_index"] = current_tuning_frame_index_;
    summary["frame"] = {
      {"corrected_image_stamp", tuning_manifest_.frames[current_tuning_frame_index_].corrected_image_stamp},
      {"raw_image_header_stamp", tuning_manifest_.frames[current_tuning_frame_index_].raw_image_header_stamp},
      {"lidar_stamp", tuning_manifest_.frames[current_tuning_frame_index_].lidar_stamp},
      {"signed_dt", tuning_manifest_.frames[current_tuning_frame_index_].signed_dt},
    };
    summary["saved_state"] = {
      {"tx", tuning_.tx},
      {"ty", tuning_.ty},
      {"tz", tuning_.tz},
      {"roll_deg", tuning_.roll_deg},
      {"pitch_deg", tuning_.pitch_deg},
      {"yaw_deg", tuning_.yaw_deg},
      {"fx", tuning_.fx},
      {"fy", tuning_.fy},
      {"cx", tuning_.cx},
      {"cy", tuning_.cy},
      {"distortion_model", distortion_model_name(tuning_.distortion_model_index)},
      {"distortion_coeffs", tuning_.distortion},
    };
    summary["saved_state"]["frame_convention"] = "canonical T_base_camera_<cam>; points merged to base_link";
    summary["saved_state"]["T_base_imu"] = isometry_to_tum_array(base_config_.T_base_imu);
    summary["saved_state"]["T_base_camera"] = isometry_to_tum_array(tuning_state_to_transform(tuning_));
    {
      std::ofstream ofs(save_dir / "camera_tuning_state.json");
      ofs << std::setw(2) << summary << std::endl;
    }

    const FrameMeta current_frame_meta = tuning_manifest_.frames[current_tuning_frame_index_];
    const auto write_yaml_to = [&](const fs::path& path) {
      write_inputs_yaml(
        path,
        options_,
        base_config_,
        tuning_,
        sync_info_,
        tuning_sample_hz_,
        options_.max_pair_dt,
        current_frame_meta);
    };
    // 원본 yaml 과 타임스탬프 스냅샷 양쪽에 쓴다.
    write_yaml_to(options_.inputs_yaml_path);
    write_yaml_to(save_dir / "inputs.yaml");

    const auto artifacts = render_current_tuning_frame();
    cv::imwrite((save_dir / "projection_overlay.png").string(), artifacts.overlay);

    last_saved_dir_ = save_dir.string();
    spdlog::info("saved tuned base_link-camera parameters to {} (updated {})",
                 last_saved_dir_, options_.inputs_yaml_path);
  }

private:
  ToolOptions options_;
  fs::path output_root_;
  fs::path tuning_root_base_;
  fs::path active_tuning_root_;
  fs::path active_tuning_images_root_;
  fs::path active_tuning_clouds_root_;
  fs::path active_tuning_manifest_path_;
  fs::path saved_root_;

  BaseSensorConfig base_config_;
  FrameCacheManifest tuning_manifest_;
  ProjectionTuningState tuning_;

  camcal::FixedImageStampOffsetInfo sync_info_;
  bool sync_info_ready_ = false;

  std::unordered_map<int, std::shared_ptr<LoadedFrame>> loaded_tuning_frames_;
  std::deque<int> loaded_tuning_frame_order_;

  rclcpp::Serialization<sensor_msgs::msg::PointCloud2> points_serialization_;

  int current_tuning_frame_index_ = 0;
  double tuning_sample_hz_ = 1.0;
  bool playing_ = false;
  bool dirty_ = true;
  float playback_fps_ = 8.0f;
  int point_size_ = 2;
  int render_stride_ = 1;
  float overlay_alpha_ = 0.75f;
  // guik 의 update_image 는 창 크기가 고정이라, 텍스처를 직접 들고 우리 ImGui 창에 그린다.
  static constexpr double kImageFitWidth = 1280.0;
  static constexpr double kImageFitHeight = 720.0;
  std::shared_ptr<glk::Texture> tex_main_;
  bool legacy_image_windows_dropped_ = false;
  float cloud_point_size_ = 0.5f;
  float ui_font_scale_ = 1.8f;
  bool show_3d_view_ = true;
  bool show_camera_frustum_ = true;
  bool has_picked_point_ = false;
  int cloud_buffer_frame_index_ = -1;
  Eigen::Vector3d picked_point_base_ = Eigen::Vector3d::Zero();
  std::chrono::steady_clock::time_point last_playback_tick_{};
  RenderArtifacts last_render_;
  std::string last_saved_dir_;
  // 카메라를 오갈 때 편집값을 잃지 않도록 보관한다 (저장 시 다른 카메라 블록과 합쳐진다).
  std::map<std::string, ProjectionTuningState> edited_states_;
  std::future<void> background_task_;
  mutable std::mutex loading_mutex_;
  LoadingOperation loading_operation_ = LoadingOperation::None;
  bool loading_active_ = false;
  bool prepared_ = false;
  bool post_prepare_actions_done_ = false;
  bool request_close_ = false;
  std::string loading_title_ = "Opening rosbags";
  std::string loading_message_ = "Loading camera fine tuning data...";
  float loading_fraction_ = -1.0f;
  std::string background_error_;
};

ToolOptions parse_options(int argc, char** argv) {
  namespace po = boost::program_options;
  ToolOptions options;

  po::options_description desc("GLIM camera fine tuning");
  desc.add_options()
    ("help", "show help")
    ("image_bag_path", po::value<std::string>(&options.image_bag_path)->default_value(options.image_bag_path), "rosbag path containing the compressed image topic")
    ("sensor_bag_path", po::value<std::string>(&options.sensor_bag_path)->default_value(options.sensor_bag_path), "rosbag containing the point topics (lidar and/or radar)")
    ("image_topic", po::value<std::string>(&options.image_topic)->default_value(options.image_topic), "compressed image topic")
    ("camera", po::value<int>(&options.camera), "camera index n: the n-th entry of inputs.yaml camera_topics")
    ("point_topics", po::value<std::vector<std::string>>(&options.point_topics)->multitoken(), "point topics (1-3); overrides inputs.yaml so one yaml can serve lidar and radar")
    ("calib_suffix", po::value<std::string>(&options.calib_suffix), "calibration block suffix, e.g. 3_radar; defaults to the camera index from image_topic")
    ("output_dir", po::value<std::string>(&options.output_dir), "output root for cache and saved configs; required unless set in inputs.yaml")
    ("inputs_yaml_path", po::value<std::string>(&options.inputs_yaml_path), "inputs.yaml canonical path")
    ("sample_hz", po::value<double>(&options.sample_hz)->default_value(options.sample_hz), "tuning cache sample rate around selected anchor")
    ("max_pair_dt", po::value<double>(&options.max_pair_dt)->default_value(options.max_pair_dt), "max image-lidar pairing dt");

  const std::vector<std::string> cleaned_args = rclcpp::remove_ros_arguments(argc, argv);
  std::vector<const char*> argv_filtered;
  argv_filtered.reserve(cleaned_args.size());
  for (const auto& arg : cleaned_args) {
    argv_filtered.push_back(arg.c_str());
  }

  po::variables_map vm;
  po::store(po::parse_command_line(static_cast<int>(argv_filtered.size()), argv_filtered.data(), desc), vm);
  po::notify(vm);

  if (vm.count("help")) {
    std::cout << desc << std::endl;
    std::exit(0);
  }

  if (options.inputs_yaml_path.empty()) {
    options.inputs_yaml_path = default_inputs_yaml_path().string();
  }
  options.inputs_yaml_path = resolve_path_with_base(options.inputs_yaml_path, fs::current_path()).string();

  const auto cli_overrode = [&](const char* key) {
    return vm.count(key) && !vm[key].defaulted();
  };

  const fs::path inputs_yaml_path(options.inputs_yaml_path);
  if (fs::exists(inputs_yaml_path)) {
    try {
      const YAML::Node yaml = YAML::LoadFile(inputs_yaml_path.string());
      const YAML::Node root = yaml["camera_fine_tuning"];
      const YAML::Node input = root ? root["input"] : YAML::Node();
      if (!input || !input.IsMap()) {
        throw std::runtime_error("inputs.yaml missing camera_fine_tuning.input section");
      }
      {
        const fs::path inputs_base_dir = inputs_yaml_path.parent_path();
        const auto apply_double = [&](const char* option_name, const char* yaml_key, double& target) {
          if (!cli_overrode(option_name) && input[yaml_key] && input[yaml_key].IsScalar()) {
            target = input[yaml_key].as<double>();
          }
        };
        // sensor_bag_path/point_topics were named lidar_* before radar became an input;
        // the old spelling still loads.
        const auto scalar = [&](std::initializer_list<const char*> keys) -> std::string {
          for (const char* k : keys) {
            if (input[k] && input[k].IsScalar()) { return input[k].as<std::string>(); }
          }
          return "";
        };
        // Resolve for use, but keep options.yaml.* as written: a relative output_dir
        // stays relative on write-back, so one config works on every machine.
        const auto resolve = [&](const std::string& v) -> std::string {
          return v.empty() ? v : resolve_path_with_base(v, inputs_base_dir).string();
        };
        const auto use_yaml = [&](const char* option_name, const std::string& from_yaml, std::string& target) {
          if (!cli_overrode(option_name) && !from_yaml.empty()) { target = from_yaml; }
        };

        options.yaml.image_bag_path = scalar({"image_bag_path"});
        options.yaml.sensor_bag_path = scalar({"sensor_bag_path", "lidar_bag_path"});
        options.yaml.output_dir = scalar({"output_dir"});
        options.yaml.image_topic = scalar({"image_topic"});
        if (input["camera_topics"] && input["camera_topics"].IsSequence()) {
          for (const auto& t : input["camera_topics"]) { options.camera_topics.push_back(t.as<std::string>()); }
        }
        for (const char* key : {"point_topics", "lidar_topics"}) {
          if (input[key] && input[key].IsSequence()) {
            for (const auto& t : input[key]) { options.yaml.point_topics.push_back(t.as<std::string>()); }
            break;
          }
        }

        use_yaml("image_bag_path", resolve(options.yaml.image_bag_path), options.image_bag_path);
        use_yaml("sensor_bag_path", resolve(options.yaml.sensor_bag_path), options.sensor_bag_path);
        use_yaml("output_dir", resolve(options.yaml.output_dir), options.output_dir);
        use_yaml("image_topic", options.yaml.image_topic, options.image_topic);
        if (!cli_overrode("point_topics") && !options.yaml.point_topics.empty()) {
          options.point_topics = options.yaml.point_topics;
        }
        if (options.point_topics.empty() || options.point_topics.size() > 3) {
          throw std::runtime_error("inputs.yaml input.point_topics must list 1-3 topics (front, left, right order)");
        }
        apply_double("sample_hz", "tuning_sample_hz", options.sample_hz);
        apply_double("max_pair_dt", "max_pair_dt", options.max_pair_dt);

      }
    } catch (const std::exception& e) {
      throw std::runtime_error("failed to parse inputs.yaml: " + inputs_yaml_path.string() + " (" + e.what() + ")");
    }
  }


  if (options.camera > 0) {
    if (options.camera > static_cast<int>(options.camera_topics.size())) {
      throw std::runtime_error("--camera " + std::to_string(options.camera) + " but inputs.yaml camera_topics has " +
                               std::to_string(options.camera_topics.size()) + " entries");
    }
    options.image_topic = options.camera_topics[options.camera - 1];
  }
  if (options.image_topic.empty() && !options.camera_topics.empty()) {
    options.image_topic = options.camera_topics.front();
  }
  if (options.image_topic.empty()) {
    throw std::runtime_error("no image topic: set camera_topics (or image_topic) in inputs.yaml, or --image_topic");
  }
  if (options.image_bag_path.empty()) {
    throw std::runtime_error("image_bag_path is required for camera_fine_tuning_dualbag");
  }
  if (options.sensor_bag_path.empty()) {
    throw std::runtime_error("lidar_bag_path is required for camera_fine_tuning_dualbag");
  }

  options.image_bag_path = resolve_path_with_base(options.image_bag_path, fs::current_path()).string();
  options.sensor_bag_path = resolve_path_with_base(options.sensor_bag_path, fs::current_path()).string();
  if (!options.output_dir.empty()) {
    options.output_dir = resolve_path_with_base(options.output_dir, fs::current_path()).string();
  }

  return options;
}

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);

  auto logger = spdlog::stdout_color_mt("cam_tuner");
  logger->sinks().push_back(get_ringbuffer_sink());
  spdlog::set_default_logger(logger);
  logger->set_level(spdlog::level::info);

  try {
    ToolOptions options = parse_options(argc, argv);
    CameraFineTuningApp app(std::move(options));
    const int result = app.run();
    rclcpp::shutdown();
    return result;
  } catch (const std::exception& e) {
    spdlog::error("camera_fine_tuning failed: {}", e.what());
    rclcpp::shutdown();
    return 1;
  }
}
