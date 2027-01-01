// Copyright (c) 2027 -T.K.-
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "mujoco_ros2_control/mujoco_system.hpp"

using hardware_interface::ComponentInfo;
using hardware_interface::HardwareInfo;
using hardware_interface::InterfaceInfo;

namespace
{
constexpr char kUrdf[] = R"(
  <robot name="robot">
    <link name="base"/>
    <link name="arm"/>
    <joint name="shoulder" type="revolute">
      <parent link="base"/>
      <child link="arm"/>
      <axis xyz="0 1 0"/>
      <limit lower="-3" upper="3" effort="17" velocity="10"/>
    </joint>
  </robot>)";

constexpr char kModel[] = R"(
  <mujoco>
    <worldbody>
      <body>
        <joint name="shoulder" axis="0 1 0"/>
        <geom size="0.1" mass="1"/>
        <site name="tip"/>
      </body>
    </worldbody>
    <actuator><position name="shoulder" joint="shoulder" forcerange="-17 17"/></actuator>
    <sensor>
      <force name="hand_force" site="tip"/>
      <torque name="hand_torque" site="tip"/>
      <framequat name="a_quat" objtype="site" objname="tip"/>
      <gyro name="a_gyro" site="tip"/>
      <accelerometer name="a_accel" site="tip"/>
      <framequat name="b_quat" objtype="site" objname="tip"/>
      <gyro name="b_gyro" site="tip"/>
      <accelerometer name="b_accel" site="tip"/>
    </sensor>
  </mujoco>)";

mjModel *compile()
{
  const std::unique_ptr<mjSpec, decltype(&mj_deleteSpec)> spec(
    mj_parseXMLString(kModel, nullptr, nullptr, 0), mj_deleteSpec);
  return mj_compile(spec.get(), nullptr);
}

class MujocoSystemTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite() { rclcpp::init(0, nullptr); }
  static void TearDownTestSuite() { rclcpp::shutdown(); }

  ~MujocoSystemTest() override
  {
    mj_deleteData(data_);
    mj_deleteModel(model_);
  }

  void init(const HardwareInfo &info)
  {
    urdf::Model urdf_model;
    ASSERT_TRUE(urdf_model.initString(kUrdf));
    ASSERT_TRUE(system_.init_sim(node_, model_, data_, urdf_model, info));
  }

  rclcpp::Node::SharedPtr node_ = std::make_shared<rclcpp::Node>("test");
  const rclcpp::Duration period_{0, 1000000};
  mjModel *model_ = compile();
  mjData *data_ = mj_makeData(model_);
  mujoco_ros2_control::MujocoSystem system_;
};
}  // namespace

TEST_F(MujocoSystemTest, LimitsTheSumOfFeedbackAndFeedforward)
{
  HardwareInfo info;
  info.joints.resize(1);
  info.joints[0].name = "shoulder";
  init(info);
  auto commands = system_.export_command_interfaces();

  // In the order of export: position, velocity, effort, stiffness, damping.
  const auto torque = [&](const std::vector<double> &values)
  {
    for (size_t i = 0; i < values.size(); i++)
    {
      EXPECT_TRUE(commands.at(i).set_value(values[i]));
    }
    system_.write(rclcpp::Time(), period_);
    mj_forward(model_, data_);
    return data_->qfrc_actuator[0] + data_->qfrc_applied[0];
  };
  EXPECT_NEAR(torque({0.1, 0.0, 5.0, 100.0, 0.0}), 15.0, 1e-9);
  EXPECT_NEAR(torque({0.3, 0.0, 20.0, 100.0, 0.0}), 17.0, 1e-9);
  EXPECT_NEAR(torque({-0.3, 0.0, 10.0, 100.0, 0.0}), -17.0, 1e-9);
  EXPECT_NEAR(torque({0.0, 2.0, 1.0, 0.0, 3.0}), 7.0, 1e-9);
}

TEST_F(MujocoSystemTest, ReadsSeveralSensorsOfBothKinds)
{
  HardwareInfo info;
  for (const std::string name : {"hand_fts", "a_imu", "b_imu"})
  {
    ComponentInfo sensor;
    sensor.name = name;
    InterfaceInfo interface;
    interface.name = name == "hand_fts" ? "force.z" : "orientation.w";
    sensor.state_interfaces.push_back(interface);
    info.sensors.push_back(sensor);
  }
  init(info);
  const auto states = system_.export_state_interfaces();
  ASSERT_EQ(states.size(), 3u);

  mj_forward(model_, data_);
  system_.read(rclcpp::Time(), period_);
  EXPECT_NEAR(states[0].get_optional().value(), -data_->sensordata[2], 1e-9);
  EXPECT_NEAR(states[1].get_optional().value(), 1.0, 1e-9);
  EXPECT_NEAR(states[2].get_optional().value(), 1.0, 1e-9);
}
