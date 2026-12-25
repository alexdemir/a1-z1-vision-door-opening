import os
import re
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def _prepend_env(var_name: str, paths):
    existing = os.environ.get(var_name, '').split(':') if os.environ.get(var_name) else []
    merged = []
    for p in list(paths) + existing:
        if p and p not in merged:
            merged.append(p)
    os.environ[var_name] = ':'.join(merged)


# RGB-D camera above the wrist (on the arm's centre plane, so left and right handles look like mirror images).
# 100 g with bracket; body collides like the real thing. Topics: /wrist_cam/image_raw, /wrist_cam/depth/image_raw
WRIST_CAMERA = """
<link name="wrist_cam">
  <inertial><mass value="0.1"/><origin xyz="0 0 0"/><inertia ixx="8e-5" ixy="0" ixz="0" iyy="2e-5" iyz="0" izz="8e-5"/></inertial>
  <visual><origin xyz="-0.0135 0 0"/><geometry><box size="0.025 0.09 0.025"/></geometry></visual>
  <visual><origin xyz="-0.0135 0 -0.05"/><geometry><box size="0.01 0.02 0.08"/></geometry></visual>
  <collision><origin xyz="-0.0135 0 0"/><geometry><box size="0.025 0.09 0.025"/></geometry></collision>
</link>
<joint name="wrist_cam_joint" type="fixed"><parent link="link06"/><child link="wrist_cam"/><origin xyz="-0.03 0 0.12" rpy="0 0.2 0"/></joint>
<gazebo reference="wrist_cam_joint"><preserveFixedJoint>true</preserveFixedJoint></gazebo>
<gazebo reference="wrist_cam">
  <sensor name="wrist_cam" type="depth"><always_on>true</always_on><update_rate>10</update_rate>
    <camera><horizontal_fov>1.52</horizontal_fov><image><width>320</width><height>240</height><format>R8G8B8</format></image>
      <clip><near>0.05</near><far>5.0</far></clip></camera>
    <plugin name="wrist_cam_plugin" filename="libgazebo_ros_camera.so">
      <ros><namespace>/</namespace></ros><camera_name>wrist_cam</camera_name><frame_name>wrist_cam</frame_name>
      <min_depth>0.07</min_depth><max_depth>4.0</max_depth></plugin>
  </sensor>
</gazebo>
<gazebo>
  <plugin name="wrist_cam_pose" filename="libgazebo_ros_p3d.so"><ros><remapping>odom:=/wrist_cam/true_pose</remapping></ros>
    <body_name>wrist_cam</body_name><frame_name>world</frame_name><update_rate>100</update_rate></plugin>
</gazebo>
"""

# Depth camera fixed to the front of the trunk, tilted 35 deg up, 110 deg wide: sees how far the door is open while the arm looks elsewhere.
# Topic: /body_cam/depth/image_raw
BODY_CAMERA = """
<link name="body_cam">
  <inertial><mass value="0.06"/><origin xyz="0 0 0"/><inertia ixx="5e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="5e-5"/></inertial>
  <visual><origin xyz="-0.0135 0 0"/><geometry><box size="0.025 0.09 0.025"/></geometry></visual>
  <collision><origin xyz="-0.0135 0 0"/><geometry><box size="0.025 0.09 0.025"/></geometry></collision>
</link>
<joint name="body_cam_joint" type="fixed"><parent link="trunk"/><child link="body_cam"/><origin xyz="0.28 0 0.03" rpy="0 -0.611 0"/></joint>
<gazebo reference="body_cam_joint"><preserveFixedJoint>true</preserveFixedJoint></gazebo>
<gazebo reference="body_cam">
  <sensor name="body_cam" type="depth"><always_on>true</always_on><update_rate>10</update_rate>
    <camera><horizontal_fov>1.92</horizontal_fov><image><width>320</width><height>240</height><format>R8G8B8</format></image>
      <clip><near>0.05</near><far>5.0</far></clip></camera>
    <plugin name="body_cam_plugin" filename="libgazebo_ros_camera.so">
      <ros><namespace>/</namespace></ros><camera_name>body_cam</camera_name><frame_name>body_cam</frame_name>
      <min_depth>0.07</min_depth><max_depth>4.0</max_depth></plugin>
  </sensor>
</gazebo>
<gazebo>
  <plugin name="body_cam_pose" filename="libgazebo_ros_p3d.so"><ros><remapping>odom:=/body_cam/true_pose</remapping></ros>
    <body_name>body_cam</body_name><frame_name>world</frame_name><update_rate>100</update_rate></plugin>
</gazebo>
"""


# ARM_COLOR=1: colours for watching. The meshes hold no material, so copies with one are written; shapes and physics are unchanged.
# link06 and the gripper keep their look: the wrist camera sees them and the handle network was trained with that look.
ARM_COLORS = {'01': '0.12 0.12 0.14 1', '02': '1 0.42 0.03 1', '03': '1 0.42 0.03 1', '04': '0.12 0.12 0.14 1', '05': '0.08 0.3 0.9 1'}


def color_arm(urdf_xml, z1_pkg):
    out = '/tmp/a1_door_colored_arm'
    os.makedirs(out, exist_ok=True)
    for k, rgba in ARM_COLORS.items():
        dae = open(os.path.join(z1_pkg, 'meshes/visual', f'z1_Link{k}.dae')).read()
        effect = ('<library_effects><effect id="paint_fx"><profile_COMMON><technique sid="common"><phong>'
                  f'<ambient><color>{rgba}</color></ambient><diffuse><color>{rgba}</color></diffuse><specular><color>0.2 0.2 0.2 1</color></specular>'
                  '<shininess><float>20</float></shininess></phong></technique></profile_COMMON></effect></library_effects>'
                  '<library_materials><material id="paint"><instance_effect url="#paint_fx"/></material></library_materials>')
        dae = dae.replace('<library_geometries>', effect + '<library_geometries>', 1).replace('<triangles count', '<triangles material="paint" count')
        dae = re.sub(r'<instance_geometry ([^>]*)/>', r'<instance_geometry \1><bind_material><technique_common>'
                     r'<instance_material symbol="paint" target="#paint"/></technique_common></bind_material></instance_geometry>', dae)
        with open(f'{out}/z1_Link{k}.dae', 'w') as f:
            f.write(dae)
        urdf_xml = urdf_xml.replace(f'package://z1_description/meshes/visual/z1_Link{k}.dae', f'file://{out}/z1_Link{k}.dae')
    return urdf_xml


def generate_launch_description():
    a1_pkg = get_package_share_directory('a1_description')
    z1_pkg = get_package_share_directory('z1_description')
    door_pkg = get_package_share_directory('door_simulation')

    # Ensure Gazebo resolves package://a1_description, package://z1_description, and model://push_door
    _prepend_env('GAZEBO_MODEL_PATH', [
        os.path.dirname(a1_pkg),
        os.path.dirname(z1_pkg),
        os.path.join(door_pkg, 'models'),
    ])

    default_world = os.path.join(door_pkg, 'worlds', 'door_arena.world')
    xacro_file = os.path.join(a1_pkg, 'urdf', 'a1_z1_composite.xacro')

    gui_arg = DeclareLaunchArgument('gui', default_value='false', description='Open Gazebo GUI')
    world_arg = DeclareLaunchArgument('world', default_value=default_world, description='Gazebo world file')
    policy_arg = DeclareLaunchArgument('policy_file', default_value='a1_policy_e18.npz')
    elev_arg = DeclareLaunchArgument('use_elevation_map', default_value='false')
    x_arg = DeclareLaunchArgument('x_pose', default_value='0.0', description='Initial robot X position (m)')
    y_arg = DeclareLaunchArgument('y_pose', default_value='0.0', description='Initial robot Y position (m)')

    gui = LaunchConfiguration('gui')
    world = LaunchConfiguration('world')
    policy_file = LaunchConfiguration('policy_file')
    use_elevation_map = LaunchConfiguration('use_elevation_map')
    x_pose = LaunchConfiguration('x_pose')
    y_pose = LaunchConfiguration('y_pose')

    doc = xacro.process_file(xacro_file)
    # Strip XML comments so ROS 2 Humble gazebo_ros2_control's rcl argument parser never chokes on colons/quotes
    urdf_xml = re.sub(r'<!--.*?-->', '', doc.toxml(), flags=re.DOTALL)
    if os.environ.get('DOOR_NO_SENSORS') == '1':
        # The door task uses neither lidar nor camera; simulating them slows Gazebo down
        urdf_xml = re.sub(r'<sensor\b[^>]*type="(?:ray|depth)".*?</sensor>', '', urdf_xml, flags=re.DOTALL)
    if os.environ.get('WRIST_CAM') == '1':
        urdf_xml = urdf_xml.replace('</robot>', WRIST_CAMERA + '</robot>')
    if os.environ.get('BODY_CAM') == '1':
        urdf_xml = urdf_xml.replace('</robot>', BODY_CAMERA + '</robot>')
    if os.environ.get('ARM_COLOR') == '1':
        urdf_xml = color_arm(urdf_xml, z1_pkg)
    robot_description = {'robot_description': urdf_xml}

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            os.path.join(get_package_share_directory('gazebo_ros'), 'launch', 'gazebo.launch.py')
        ]),
        launch_arguments={'world': world, 'gui': gui}.items()
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[robot_description, {'use_sim_time': True}]
    )

    spawn_entity = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-topic', 'robot_description', '-entity', 'a1_quadruped', '-x', x_pose, '-y', y_pose, '-z', '0.42'],
        output='screen'
    )
    delayed_spawn = TimerAction(period=3.0, actions=[spawn_entity])

    # One spawner, legs right after the state broadcaster. Four parallel spawners raced each other, and when the
    # leg controller came up last (>0.4 s after spawn) the robot hit the ground limp and sometimes rolled over.
    spawn_controllers = Node(
        package='controller_manager',
        executable='spawner',
        arguments=[
            'joint_state_broadcaster',
            'joint_group_position_controller',
            'z1_arm_position_controller',
            'z1_gripper_position_controller',
        ],
        output='screen',
    )

    rl_controller = Node(
        package='a1_description',
        executable='rl_locomotion_controller.py',
        name='rl_locomotion_controller',
        parameters=[{
            'use_sim_time': True,
            'policy_file': policy_file,
            'use_elevation_map': use_elevation_map,
            'enable_slope_assist': False,
        }],
        output='screen'
    )

    z1_stow = Node(
        package='door_simulation',
        executable='z1_stow_holder.py',
        name='z1_stow_initializer',
        parameters=[{'use_sim_time': True}],
        output='screen'
    )

    return LaunchDescription([
        gui_arg,
        world_arg,
        policy_arg,
        elev_arg,
        x_arg,
        y_arg,
        gazebo,
        robot_state_publisher,
        delayed_spawn,
        spawn_controllers,
        rl_controller,
        z1_stow,
    ])
