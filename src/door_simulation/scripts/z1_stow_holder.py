#!/usr/bin/env python3
"""
One-shot startup stow initializer for the Unitree Z1 arm and gripper.

Waits until z1_arm_position_controller and z1_gripper_position_controller are
subscribed, publishes the safe stowed pose (all zeros) briefly so the arm does
not droop under gravity, and then exits so downstream arm controllers/tests
have exclusive command authority without conflicts.
"""
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray


class Z1StowInitializer(Node):
    def __init__(self):
        super().__init__('z1_stow_initializer')
        self.declare_parameter('arm_stow', [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.declare_parameter('gripper_stow', [0.0])
        self.arm_stow = [float(v) for v in self.get_parameter('arm_stow').value]
        self.gripper_stow = [float(v) for v in self.get_parameter('gripper_stow').value]

        self.pub_arm = self.create_publisher(Float64MultiArray, '/z1_arm_position_controller/commands', 10)
        self.pub_grp = self.create_publisher(Float64MultiArray, '/z1_gripper_position_controller/commands', 10)

    def run(self):
        t0 = time.monotonic()
        while rclpy.ok() and (time.monotonic() - t0) < 25.0:
            if self.pub_arm.get_subscription_count() > 0 and self.pub_grp.get_subscription_count() > 0:
                break
            rclpy.spin_once(self, timeout_sec=0.1)

        arm_msg = Float64MultiArray(data=self.arm_stow)
        grp_msg = Float64MultiArray(data=self.gripper_stow)
        for _ in range(10):
            if not rclpy.ok():
                break
            self.pub_arm.publish(arm_msg)
            self.pub_grp.publish(grp_msg)
            rclpy.spin_once(self, timeout_sec=0.05)
            time.sleep(0.05)
        self.get_logger().info(f'Published Z1 initial stow pose: arm={self.arm_stow}, gripper={self.gripper_stow}')


def main():
    rclpy.init()
    node = Z1StowInitializer()
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
