"""ROS2 integration stubs for DALMATIAN.

Not a full ROS2 package — just the Python adapter that the anima-ros2-bridge
instantiates inside its own workspace. The bridge imports ``DalmatianNode``
and drives it with the bridge's rclpy context.
"""

from .node import DalmatianNode

__all__ = ["DalmatianNode"]
