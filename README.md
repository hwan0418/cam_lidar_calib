# cam_lidar_calib

LiDAR 점을 카메라 이미지에 투영해 겹쳐 보면서, 카메라 **extrinsic**(`T_base_camera`)과
**intrinsic**(fx, fy, cx, cy, distortion)을 GUI 슬라이더로 맞추는 도구.
rosbag2(sqlite3)를 직접 읽으므로 ROS 노드나 bag 재생은 필요 없다.

## 요구 사항

- Ubuntu 20.04 + ROS 2 Galactic (`/opt/ros/galactic`). 다른 distro 는 `ROS_DISTRO=humble ./niftune ...`
- Iridescence v1.0.3 (`deps_install.sh` 가 `./.deps` 에 빌드)

## 설치 · 빌드

```bash
./deps_install.sh      # 처음 한 번: apt 의존(sudo) + Iridescence v1.0.3 → ./.deps
./niftune --build      # → ./build/cam_extrinsic_tuner
```

## 실행

```bash
./niftune --list               # config 목록과 bag 경로 (! = bag 이 지금 없음)
./niftune <config>             # cam1 = camera_topics 1번째
./niftune <config> 5           # cam5 = camera_topics 5번째
./niftune my.yaml /some/topic/compressed   # yaml 경로 · 토픽 직접 지정
```

처음 열 때 bag 전체를 `tuning_sample_hz` 로 캐싱한다(`runtime_output/<run>/tuning_cache`, git 에 안 올라감).

## 튜닝

| 패널 | 항목 |
|---|---|
| BaseLink-Camera (extrinsic) | `base_tx/ty/tz` (±2 m), `base_roll/pitch/yaw_deg` (±20°) |
| Intrinsics | `fx`, `fy`, `cx`, `cy` |
| Distortion | 모델 `none` / `equidistant` / `plumb_bob`, `k1`–`k4` |

- `Tuning Frame` 슬라이더, `Play` / `Prev` / `Next` 로 프레임 이동. 숫자키 `1`–`9` 로 카메라 전환 (camera_topics 순번)
- `Reset ...` 은 config 에 적힌 값으로 되돌림

## 저장 (`Save Current` 또는 Ctrl+S)

- 실행한 config yaml 을 튜닝 값으로 **덮어쓴다**
- 스냅샷: `runtime_output/<run>/saved/camera_tuning_<시각>/` 에 `inputs.yaml`, `camera_tuning_state.json`, `projection_overlay.png`

## config 만들기

레포에는 자리표시 값만 든 `config/example.yaml` 만 있다. 복사해서 bag 경로와 카메라 초기값을 채운다.

```bash
cp config/example.yaml config/my_run.yaml   # example.yaml 외의 config/*.yaml 은 .gitignore 대상
./niftune my_run
```

카메라는 `camera_topics` 목록으로 정한다(1–9 개). n 번째 토픽이 cam n 이고, 그 카메라의 캘리브레이션 키는 `_<n>` 접미사를 쓴다. 실행하는 카메라의 블록은 반드시 있어야 한다.

| 키 | 의미 |
|---|---|
| `image_bag_path`, `sensor_bag_path` | 카메라 bag, LiDAR bag (rosbag2 폴더) |
| `output_dir` | 캐시·스냅샷 위치. 상대 경로는 yaml 기준 |
| `camera_topics` | 카메라 이미지 토픽(CompressedImage) 목록, 순번 = 카메라 번호 |
| `point_topics` | 1–3 개, front, left, right 순. raw 센서 토픽은 코드에 박힌 AV21 LiDAR extrinsic 으로 base_link 에 병합. 이미 base_link 인 토픽은 하나만 적는다 |
| `tuning_sample_hz` | 캐싱 주기 |
| `max_pair_dt` | 이미지-LiDAR 짝짓기 허용 시간차 (s) |
| `image_size` | `[w, h]` |
| `T_base_camera_<n>` | `[x, y, z, qx, qy, qz, qw]`, `p_base = T * p_camera` |
| `intrinsics_<n>` | `[fx, fy, cx, cy]` |
| `distortion_model_<n>`, `distortion_coeffs_<n>` | 모델 이름, `[k1, k2, k3, k4]` |
