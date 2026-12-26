/**
 * @class CenterPoint
 * @brief
 * @Author Yan Haixu
 */

#include "./centerpoint_ros.h"
#include <limits.h>
#include <unistd.h>

int main(int argc, char **argv) {
  ros::init(argc, argv, "centerpoint");
  // Both engines use ../model. Resolve it relative to this executable on Linux.
  char exe[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe));
  if (n > 0 && n < static_cast<ssize_t>(sizeof(exe))) {
    const std::string path(exe, n);
    const auto dir = path.substr(0, path.rfind('/'));
    if (access((dir + "/../model/short_range.pfn").c_str(), R_OK) == 0 &&
        chdir(dir.c_str()) != 0) {
      ROS_FATAL("Cannot enter Short Range executable directory");
      return 1;
    }
  }
  try {
    // Keep CUDA wake-ups local to this process on the embedded board.
    const auto init = cudaSetDeviceFlags(cudaDeviceScheduleSpin);
    if (init != cudaSuccess && init != cudaErrorSetOnActiveProcess)
      throw std::runtime_error(cudaGetErrorString(init));
    if (init != cudaSuccess)
      cudaGetLastError();
    CenterPointRos app;
    app.CreateRosPubSub();
    ros::spin();
  } catch (const std::exception &e) {
    ROS_FATAL("CenterPoint cannot start: %s", e.what());
    return 2;
  }
  return 0;
}
