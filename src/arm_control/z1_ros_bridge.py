"""ROS 2 bridge connecting Z1SafeController to Gazebo ros2_control topics."""
from typing import Optional
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from .z1_safety import Z1Limits, Z1SafeController, Z1_JOINT_NAMES


class Z1RosBridge(Node):
    """Publishes safe 6-DOF arm + 1-DOF gripper commands to separate ros2_control topics."""

    def __init__(self, config_path: Optional[str] = None):
        super().__init__('z1_safe_ros_bridge')
        limits = Z1Limits.from_yaml(config_path) if config_path else Z1Limits.default()
        self.controller = Z1SafeController(limits)

        self.cur_q = np.zeros(7, dtype=np.float64)
        self.cur_dq = np.zeros(7, dtype=np.float64)
        self.has_state = False

        self.create_subscription(JointState, '/joint_states', self._on_js, 10)
        self.pub_arm = self.create_publisher(Float64MultiArray, '/z1_arm_position_controller/commands', 10)
        self.pub_grp = self.create_publisher(Float64MultiArray, '/z1_gripper_position_controller/commands', 10)

    def _on_js(self, msg: JointState):
        found = 0
        for i, name in enumerate(Z1_JOINT_NAMES):
            if name in msg.name:
                idx = msg.name.index(name)
                self.cur_q[i] = msg.position[idx]
                if len(msg.velocity) > idx:
                    self.cur_dq[i] = msg.velocity[idx]
                found += 1
        if found == 7 and not self.has_state:
            self.controller.reset(self.cur_q)
            self.has_state = True

    def send_delta(self, normalized_action) -> Optional[np.ndarray]:
        if not self.has_state:
            return None
        target = self.controller.step_delta(self.cur_q, normalized_action)
        self._publish(target)
        return target

    def send_target(self, desired_q) -> Optional[np.ndarray]:
        if not self.has_state:
            return None
        target = self.controller.step_target(self.cur_q, desired_q)
        self._publish(target)
        return target

    def estop(self) -> Optional[np.ndarray]:
        if not self.has_state:
            return None
        target = self.controller.trigger_estop(self.cur_q)
        self._publish(target)
        return target

    def _publish(self, target_7: np.ndarray):
        self.pub_arm.publish(Float64MultiArray(data=[float(v) for v in target_7[:6]]))
        self.pub_grp.publish(Float64MultiArray(data=[float(target_7[6])]))
