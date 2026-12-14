#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <builtin_interfaces/msg/time.hpp>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <nif_cam_extrinsic_tuner/bag_reader.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <spdlog/spdlog.h>

#include <nif_cam_extrinsic_tuner/ros_compatibility.hpp>

namespace camcal {

inline double time_to_seconds(const builtin_interfaces::msg::Time& stamp) {
  return static_cast<double>(stamp.sec) + static_cast<double>(stamp.nanosec) * 1e-9;
}

struct FixedImageStampOffsetInfo {
  bool valid = false;
  std::string bag_path;
  std::string camera_bag_path;
  std::string sensor_bag_path;
  std::string image_topic;
  std::string lidar_topic;
  double image_header_stamp = std::numeric_limits<double>::quiet_NaN();
  double lidar_header_stamp = std::numeric_limits<double>::quiet_NaN();
  double image_storage_stamp = std::numeric_limits<double>::quiet_NaN();
  double lidar_storage_stamp = std::numeric_limits<double>::quiet_NaN();

  double offset_seconds() const { return lidar_header_stamp - image_header_stamp; }
};

inline std::unique_ptr<BagReader> open_bag_reader(
  const std::string& bag_path,
  std::unordered_map<std::string, std::string>& topic_type_map,
  const std::vector<std::string>& filtered_topics = {}) {
  const BagMetadata meta = load_bag_metadata(bag_path);
  topic_type_map = meta.topic_types;
  std::vector<std::string> topics = filtered_topics;
  if (topics.empty()) {
    for (const auto& kv : meta.topic_types) topics.push_back(kv.first);
  }
  return std::make_unique<BagReader>(bag_path, topics);
}

/// Move the read cursor to the first message whose storage timestamp is >= \p timestamp_ns.
/// The sqlite reader has a real seek, so \p staged_first (a leftover of the
/// scan-based Foxy/Galactic fallback) is always cleared; call sites that still
/// check it keep working.
inline void bag_reader_seek_by_storage_time(
  BagReader& reader,
  int64_t timestamp_ns,
  std::shared_ptr<BagMessage>* staged_first = nullptr) {
  if (staged_first) *staged_first = nullptr;
  reader.seek(timestamp_ns);
}

inline bool extract_image_header_stamp(
  const std::shared_ptr<BagMessage>& msg,
  const std::string& topic_type,
  rclcpp::Serialization<sensor_msgs::msg::Image>& image_serialization,
  rclcpp::Serialization<sensor_msgs::msg::CompressedImage>& compressed_serialization,
  double& out_stamp) {
  const rclcpp::SerializedMessage serialized_msg(*msg->serialized_data);
  if (topic_type == "sensor_msgs/msg/Image") {
    auto image_msg = std::make_shared<sensor_msgs::msg::Image>();
    image_serialization.deserialize_message(&serialized_msg, image_msg.get());
    out_stamp = time_to_seconds(image_msg->header.stamp);
    return std::isfinite(out_stamp);
  }

  if (topic_type == "sensor_msgs/msg/CompressedImage") {
    auto image_msg = std::make_shared<sensor_msgs::msg::CompressedImage>();
    compressed_serialization.deserialize_message(&serialized_msg, image_msg.get());
    out_stamp = time_to_seconds(image_msg->header.stamp);
    return std::isfinite(out_stamp);
  }

  return false;
}

inline bool extract_lidar_header_stamp(
  const std::shared_ptr<BagMessage>& msg,
  const std::string& topic_type,
  rclcpp::Serialization<sensor_msgs::msg::PointCloud2>& points_serialization,
  double& out_stamp) {
  if (topic_type != "sensor_msgs/msg/PointCloud2") {
    return false;
  }

  const rclcpp::SerializedMessage serialized_msg(*msg->serialized_data);
  auto points_msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
  points_serialization.deserialize_message(&serialized_msg, points_msg.get());
  out_stamp = time_to_seconds(points_msg->header.stamp);
  return std::isfinite(out_stamp);
}

inline bool extract_first_image_stamp_from_bag(
  const std::string& camera_bag_path,
  const std::string& image_topic,
  FixedImageStampOffsetInfo& out_info,
  const double target_storage_stamp = std::numeric_limits<double>::quiet_NaN()) {
  std::unordered_map<std::string, std::string> topic_type_map;
  auto reader = open_bag_reader(camera_bag_path, topic_type_map, {image_topic});

  if (!topic_type_map.count(image_topic)) {
    spdlog::error("image topic {} not found in camera bag {}", image_topic, camera_bag_path);
    return false;
  }

  rclcpp::Serialization<sensor_msgs::msg::Image> image_serialization;
  rclcpp::Serialization<sensor_msgs::msg::CompressedImage> compressed_serialization;

  bool found = false;
  double best_gap = std::numeric_limits<double>::max();

  while (reader->has_next()) {
    auto msg = reader->read_next();
    if (!msg || msg->topic_name != image_topic) {
      continue;
    }

    double stamp = std::numeric_limits<double>::quiet_NaN();
    if (!extract_image_header_stamp(
          msg,
          topic_type_map.at(image_topic),
          image_serialization,
          compressed_serialization,
          stamp)) {
      continue;
    }

    const double storage_stamp = static_cast<double>(get_msg_recv_timestamp(*msg)) * 1e-9;
    const double gap = std::abs(storage_stamp - target_storage_stamp);
    if (!found || gap < best_gap) {
      found = true;
      best_gap = gap;
      out_info.image_header_stamp = stamp;
      out_info.image_storage_stamp = storage_stamp;
    }
    // Messages arrive in storage order, so past the target everything else is farther away.
    // An unset target keeps the historical behaviour of taking the very first message.
    if (!std::isfinite(target_storage_stamp) || storage_stamp >= target_storage_stamp) {
      break;
    }
  }

  if (found) {
    return true;
  }

  spdlog::error("failed to find image header stamp in camera bag {} (image_topic={})", camera_bag_path, image_topic);
  return false;
}

inline bool extract_first_lidar_stamp_from_bag(
  const std::string& sensor_bag_path,
  const std::string& lidar_topic,
  FixedImageStampOffsetInfo& out_info,
  const double target_storage_stamp = std::numeric_limits<double>::quiet_NaN()) {
  std::unordered_map<std::string, std::string> topic_type_map;
  auto reader = open_bag_reader(sensor_bag_path, topic_type_map, {lidar_topic});

  if (!topic_type_map.count(lidar_topic)) {
    spdlog::error("lidar topic {} not found in sensor bag {}", lidar_topic, sensor_bag_path);
    return false;
  }

  rclcpp::Serialization<sensor_msgs::msg::PointCloud2> points_serialization;

  bool found = false;
  double best_gap = std::numeric_limits<double>::max();

  while (reader->has_next()) {
    auto msg = reader->read_next();
    if (!msg || msg->topic_name != lidar_topic) {
      continue;
    }

    double stamp = std::numeric_limits<double>::quiet_NaN();
    if (!extract_lidar_header_stamp(msg, topic_type_map.at(lidar_topic), points_serialization, stamp)) {
      continue;
    }

    const double storage_stamp = static_cast<double>(get_msg_recv_timestamp(*msg)) * 1e-9;
    const double gap = std::abs(storage_stamp - target_storage_stamp);
    if (!found || gap < best_gap) {
      found = true;
      best_gap = gap;
      out_info.lidar_header_stamp = stamp;
      out_info.lidar_storage_stamp = storage_stamp;
    }
    // Messages arrive in storage order, so past the target everything else is farther away.
    // An unset target keeps the historical behaviour of taking the very first message.
    if (!std::isfinite(target_storage_stamp) || storage_stamp >= target_storage_stamp) {
      break;
    }
  }

  if (found) {
    return true;
  }

  spdlog::error("failed to find lidar header stamp in sensor bag {} (lidar_topic={})", sensor_bag_path, lidar_topic);
  return false;
}

inline bool compute_fixed_image_stamp_offset_from_split_bags(
  const std::string& camera_bag_path,
  const std::string& image_topic,
  const std::string& sensor_bag_path,
  const std::string& lidar_topic,
  FixedImageStampOffsetInfo& out_info) {
  out_info = FixedImageStampOffsetInfo{};
  out_info.camera_bag_path = camera_bag_path;
  out_info.sensor_bag_path = sensor_bag_path;
  out_info.image_topic = image_topic;
  out_info.lidar_topic = lidar_topic;

  if (!extract_first_image_stamp_from_bag(camera_bag_path, image_topic, out_info)) {
    return false;
  }
  if (!extract_first_lidar_stamp_from_bag(sensor_bag_path, lidar_topic, out_info)) {
    return false;
  }

  // The two recordings rarely begin on the same frame. Re-anchor on whichever stream started
  // later so the offset measures the real header-clock difference instead of the start skew,
  // which at a fixed sensor rate aliases into a near-zero residual while shifting the pairing
  // by whole frames.
  if (out_info.lidar_storage_stamp > out_info.image_storage_stamp) {
    if (!extract_first_image_stamp_from_bag(camera_bag_path, image_topic, out_info, out_info.lidar_storage_stamp)) {
      return false;
    }
  } else if (!extract_first_lidar_stamp_from_bag(sensor_bag_path, lidar_topic, out_info, out_info.image_storage_stamp)) {
    return false;
  }

  out_info.valid = true;
  return true;
}

}  // namespace camcal
