// Lesson 4: take off, fly a square and land with PX4 in offboard mode.
// Waypoints are defined in ROS's ENU convention and converted to PX4's NED frame.
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <cstdint>
#include <type_traits>
#include <rclcpp/rclcpp.hpp>
#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_local_position.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>

using namespace std::chrono_literals;
using px4_msgs::msg::OffboardControlMode;
using px4_msgs::msg::TrajectorySetpoint;
using px4_msgs::msg::VehicleCommand;
using px4_msgs::msg::VehicleLocalPosition;
using px4_msgs::msg::VehicleStatus;

using Vec3 = std::array<double, 3>;

// PX4 adds "_v<N>" to a ROS topic name when the message definition has version N > 0.
// Messages that were never versioned have no MESSAGE_VERSION constant, so detect it.
template<typename T, typename = void>
struct msg_version { static constexpr uint32_t value = 0; };
template<typename T>
struct msg_version<T, std::void_t<decltype(T::MESSAGE_VERSION)>>
{ static constexpr uint32_t value = T::MESSAGE_VERSION; };

template<typename T>
std::string versioned(const std::string & topic)
{
  constexpr uint32_t v = msg_version<T>::value;
  return v == 0 ? topic : topic + "_v" + std::to_string(v);
}

// Lesson 1, B6: ENU (x East, y North, z Up) -> NED (x North, y East, z Down).
Vec3 enu_to_ned(const Vec3 & p_enu)
{
  // TODO(lesson4): convert an ENU position to NED. Same as enu_to_ned_position in Lesson 1.
  return Vec3{p_enu[1],p_enu[0],-p_enu[2]};
  
}

double distance(const Vec3 & a, const Vec3 & b)
{
  return std::sqrt(
    (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}

class OffboardSquare : public rclcpp::Node
{
public:
  OffboardSquare()
  : Node("offboard_square")
  {
    const double alt = declare_parameter<double>("altitude", 2.5);   // m above start
    const double side = declare_parameter<double>("side", 4.0);      // m
    tolerance_ = declare_parameter<double>("tolerance", 0.3);         // m, waypoint reached radius
    hold_s_ = declare_parameter<double>("hold_time", 1.0);            // s to hold each corner
    const std::string log_path = declare_parameter<std::string>("log_path", "/tmp/px4_square.csv");

    // Square in ENU: start above home, go East, then North, then West, then back.
    const std::vector<Vec3> square_enu = {
      {0.0, 0.0, alt}, {side, 0.0, alt}, {side, side, alt}, {0.0, side, alt}, {0.0, 0.0, alt}};
    for (const auto & p : square_enu) {
      waypoints_ned_.push_back(enu_to_ned(p));
    }

    // PX4 publishes best effort; SensorDataQoS (best effort) is compatible (Lesson 2, D1).
    const auto qos = rclcpp::SensorDataQoS();
    pos_sub_ = create_subscription<VehicleLocalPosition>(
      versioned<VehicleLocalPosition>("/fmu/out/vehicle_local_position"), qos,
      [this](VehicleLocalPosition::ConstSharedPtr m) {
        pos_ = {m->x, m->y, m->z};
        have_pos_ = m->xy_valid && m->z_valid;
      });
    status_sub_ = create_subscription<VehicleStatus>(
      versioned<VehicleStatus>("/fmu/out/vehicle_status"), qos,
      [this](VehicleStatus::ConstSharedPtr m) {
        armed_ = m->arming_state == VehicleStatus::ARMING_STATE_ARMED;
        offboard_ = m->nav_state == VehicleStatus::NAVIGATION_STATE_OFFBOARD;
      });

    mode_pub_ = create_publisher<OffboardControlMode>(
      versioned<OffboardControlMode>("/fmu/in/offboard_control_mode"), 10);
    sp_pub_ = create_publisher<TrajectorySetpoint>(
      versioned<TrajectorySetpoint>("/fmu/in/trajectory_setpoint"), 10);
    cmd_pub_ = create_publisher<VehicleCommand>(
      versioned<VehicleCommand>("/fmu/in/vehicle_command"), 10);

    log_.open(log_path);
    log_ << "t,sp_n,sp_e,sp_d,n,e,d\n";
    t0_ = now();

    // PX4 leaves offboard mode if setpoints arrive slower than about 2 Hz; we stream at 10 Hz.
    timer_ = create_wall_timer(100ms, [this]() {tick();});
    RCLCPP_INFO(get_logger(), "Square: %.1f m sides at %.1f m, %zu waypoints",
      side, alt, waypoints_ned_.size());
  }

private:
  enum class Phase { kStreaming, kFlying, kLanding, kDone };

  void tick()
  {
    const Vec3 & target = waypoints_ned_[std::min(wp_, waypoints_ned_.size() - 1)];
    // Direction of the current leg: from the previous waypoint to this one (NED).
    if (wp_ > 0 && wp_ < waypoints_ned_.size()) {
      const Vec3 & prev = waypoints_ned_[wp_ - 1];
      const double dN = target[0] - prev[0];
      const double dE = target[1] - prev[1];
      if (std::hypot(dN, dE) > 0.1) {          // skip pure climbs, keep the last yaw
        yaw_ = static_cast<float>(std::atan2(dE, dN));
      }
    }
    if (phase_ != Phase::kLanding && phase_ != Phase::kDone) {
      publish_offboard_mode();
      publish_setpoint(target);
    }

    switch (phase_) {
      case Phase::kStreaming:
        // Offboard needs a setpoint stream before the switch; send 10 first (1 s).
        if (++stream_count_ == 10) {
          
          send_command(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f);
          send_command(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
          RCLCPP_INFO(get_logger(), "Requested offboard mode and arming");

        }
        if (armed_ && offboard_ && have_pos_) {
          phase_ = Phase::kFlying;
          RCLCPP_INFO(get_logger(), "Armed in offboard. Taking off.");
        }
        break;

      case Phase::kFlying:
        if (distance(pos_, target) < tolerance_) {
          if (hold_start_.nanoseconds() == 0) {
            hold_start_ = now();
          } else if ((now() - hold_start_).seconds() > hold_s_) {
            RCLCPP_INFO(get_logger(), "Reached waypoint %zu (NED %.1f, %.1f, %.1f)",
              wp_, target[0], target[1], target[2]);
            hold_start_ = rclcpp::Time(0, 0, get_clock()->get_clock_type());
            if (++wp_ >= waypoints_ned_.size()) {
              send_command(VehicleCommand::VEHICLE_CMD_NAV_LAND);
              phase_ = Phase::kLanding;
              RCLCPP_INFO(get_logger(), "Square done. Landing.");
            }
          }
        } else {
          hold_start_ = rclcpp::Time(0, 0, get_clock()->get_clock_type());
        }
        break;

      case Phase::kLanding:
        if (!armed_) {
          phase_ = Phase::kDone;
          RCLCPP_INFO(get_logger(), "Landed and disarmed. Log written.");
          log_.close();
        }
        break;

      case Phase::kDone:
        return;
    }

    if (log_.is_open()) {
      log_ << (now() - t0_).seconds() << ',' << target[0] << ',' << target[1] << ',' << target[2]
           << ',' << pos_[0] << ',' << pos_[1] << ',' << pos_[2] << '\n';
    }
  }

  void publish_offboard_mode()
  {
    OffboardControlMode msg{};
    msg.position = true;
    msg.timestamp = now().nanoseconds() / 1000;
    mode_pub_->publish(msg);
  }

  void publish_setpoint(const Vec3 & p_ned)
  {
    TrajectorySetpoint msg{};
    msg.position = {static_cast<float>(p_ned[0]), static_cast<float>(p_ned[1]),
      static_cast<float>(p_ned[2])};
    // Leave velocity and acceleration as NaN so PX4 only tracks the position.
    const float nan = std::nanf("");
    msg.velocity = {nan, nan, nan};
    msg.acceleration = {nan, nan, nan};
    msg.yaw = yaw_;  // NED yaw: 0 = facing North
    msg.timestamp = now().nanoseconds() / 1000;
    sp_pub_->publish(msg);
  }

  void send_command(uint16_t command, float param1 = 0.0f, float param2 = 0.0f)
  {
    VehicleCommand msg{};
    msg.command = command;
    msg.param1 = param1;
    msg.param2 = param2;
    msg.target_system = 1;
    msg.target_component = 1;
    msg.source_system = 1;
    msg.source_component = 1;
    msg.from_external = true;
    msg.timestamp = now().nanoseconds() / 1000;
    cmd_pub_->publish(msg);
  }

  rclcpp::Subscription<VehicleLocalPosition>::SharedPtr pos_sub_;
  rclcpp::Subscription<VehicleStatus>::SharedPtr status_sub_;
  rclcpp::Publisher<OffboardControlMode>::SharedPtr mode_pub_;
  rclcpp::Publisher<TrajectorySetpoint>::SharedPtr sp_pub_;
  rclcpp::Publisher<VehicleCommand>::SharedPtr cmd_pub_;
  rclcpp::TimerBase::SharedPtr timer_;

  std::vector<Vec3> waypoints_ned_;
  Vec3 pos_{0.0, 0.0, 0.0};
  bool have_pos_{false};
  bool armed_{false};
  bool offboard_{false};
  Phase phase_{Phase::kStreaming};
  size_t wp_{0};
  int stream_count_{0};
  double tolerance_{0.3};
  double hold_s_{1.0};
  rclcpp::Time t0_;
  rclcpp::Time hold_start_{0, 0, RCL_ROS_TIME};
  std::ofstream log_;
  float yaw_ = 0.0f;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<OffboardSquare>());
  rclcpp::shutdown();
  return 0;
}
