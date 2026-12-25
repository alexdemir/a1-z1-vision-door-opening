# Vision-Based Door Opening with a Legged Manipulator

[![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-blue)](https://docs.ros.org/en/humble/)
[![Gazebo Classic](https://img.shields.io/badge/Simulator-Gazebo%20Classic-orange)](https://classic.gazebosim.org/)
[![Isaac Gym](https://img.shields.io/badge/Training-Isaac%20Gym%20PPO-purple)](https://developer.nvidia.com/isaac-gym)
[![OpenCV](https://img.shields.io/badge/Perception-RGB--D%20keypoints-green)](https://opencv.org/)

A simulated **Unitree A1** quadruped with a **Unitree Z1** arm finds a door handle with its own cameras, opens the door and walks through. It is not told whether the door is push or pull, or on which side the handle is.

The motion comes from **reinforcement learning policies trained in stages** (Isaac Gym, PPO) and transferred to Gazebo. The door state comes from **two onboard cameras**.

![Pull door](docs/images/pull_door.gif)

![Push door](docs/images/push_door.gif)

*Left: Gazebo. Top right: wrist camera with the detected lever (red = root, green = free tip). Bottom right: body depth camera with the measured door angle. Real-time speed; the Gazebo view is brightened.*

---

## Results in Gazebo

| Test | Doors passed | On the first try |
|---|---|---|
| **Random courses, door state from the cameras, current version** | **82 / 82** | **81 / 82** |
| Two 10-door courses, current legs, before the jaw fix | 20 / 20 | 18 / 20 |
| Single doors, current legs, before the jaw fix | 4 / 4 | 3 / 4 |
| Courses, door state from the cameras, previous legs | 72 / 74 | 71 / 74 |
| Single doors, door state from the cameras, previous legs | 38 / 38 | 36 / 38 |
| Courses, door state from the simulator, previous legs (12 courses) | 72 / 72 | 67 / 72 |

The current version ran seven random 10-door courses and three 4-door courses with pull doors only: 47 pull and 35 push doors, left and right handles. It never mistook a push door for a pull door or the other way round. In the one second grasp, the open jaw pressed on the lever instead of closing around it.

The previous legs missed two doors because the robot stopped on the way to them, 1.7 m to the side. The current legs finished that same course. Some of the earlier courses were stopped early, and several runs used the same course.

Before the jaw fix, the hand slid off the lever on 5 of 39 push doors. The cause was a difference between the two simulators, see [What Went Wrong](#what-went-wrong-and-why). With the fix it did not happen on the 82 doors above, nor on 40 more push doors.

"First try" means no second grasp and no restart. The robot did not fall in these tests.

![Course](docs/images/course_overview.jpg)

*The course: door type, handle side, handle height (55–70 cm), sideways offset (up to ±1 m) and colours are random.*

---

## How It Works

```mermaid
flowchart LR
    W[Wrist RGB-D camera] --> K[Keypoint network] --> H[3D handle pose]
    B[Body depth camera] --> P[Plane fit] --> A[Door angle]
    H --> HL[Push / pull policy<br/>25 Hz]
    A --> HL
    H --> ARM[Arm policy<br/>25 Hz]
    A --> ARM
    A --> R[State machine:<br/>push or pull, release, retry]
    R --> HL
    HL -->|base velocity| LEG[Leg policy<br/>50 Hz]
    HL -->|arm correction| ARM
    LEG --> J[Joint targets]
    ARM --> J
```

![Pull sequence](docs/images/pull_sequence.jpg)

### 1. Policies

| Policy | Input → output | Job |
|---|---|---|
| **Legs** `a1_policy_e18` | proprioception, velocity command → 12 joint targets | Trot and balance while the arm pulls and pushes |
| **Arm** `z1_arm_path` | 40 → 7 | Reach, grasp, turn the handle, start opening |
| **Push** `e2_push` / **Pull** `e2_pull_arm` | 31 → 9 (3 base velocities, 6 arm corrections) | Move the base with the door and walk through |

Everything was trained with the handle on the robot's right. For a handle on the left, observations and actions are **mirrored**, so no second set of policies is needed.

### 2. Training in stages

Opening a door only pays off after the handle is grasped and turned, which random exploration almost never finds. So each stage starts from the previous one:

| Stage | Task | Result in Isaac Gym |
|---|---|---|
| A – Reach | Bring the gripper to a pose | 100% success, 1.3 cm |
| B – Grasp | Close on the lever | 99.98% |
| C – Handle | Hold and turn it at least 24° | 95–99% |
| D – Door | Unlatch and open, handle 50–70 cm high | 84% at best (push and pull together) |
| E.1 – Balance | Walk with arm load and external forces | 96.3% survive (before the trot fine-tuning) |
| E.2 – Push | Open and walk through | 98.8–98.9% |
| E.2 – Pull | Open, sweep with the open arm, walk through | 87% passed, 78% without touching the door |

- The arm was then fine-tuned **on the walking robot** instead of a fixed base, with a reward for the path to the handle.
- The legs were fine-tuned with trot-timing and foot-slip rewards, then once more to follow the commanded speed: a stricter speed reward (`exp(-error² / 0.13)` instead of `0.25`), and trot rewards scaled by the share of the commanded speed the robot really reaches. Sideways walking at 0.35 m/s went from about 60% to 99% of the command in Isaac Gym.
- The arm, push and pull policies were trained on the legs before that last step (`a1_policy_e17`) and were not retrained.
- The push and pull policies use 80 ms command delay, velocity noise and velocity scaling to narrow the gap between Isaac Gym and Gazebo.
- [`config/`](config) holds one file per final model, with the exact reward values it was trained with. PPO settings of push and pull are in the same files; those of the arm are in `scripts/train_stage_*.py`. Leg rewards are in `scripts/finetune_a1_*.py`.

### 3. Perception

![Robot views](docs/images/robot_views.jpg)

*Wrist RGB, wrist depth and body depth: while grasping (top) and while the pull door opens (bottom). The wrist camera loses the door, the body camera still measures its angle.*

- **Handle:** a small convolutional network finds the root and tip of the lever in the RGB-D image. It was trained on 20,000 simulated images of 200 random doors and runs in OpenCV.
- **Door angle:** a plane fitted to the depth points of the door, no learning. Worst error 0.4° over 8 test runs, whenever it gave an answer.
- **Consistency check:** once the door is open, a detected handle more than 15 cm from where the door angle puts it is rejected.

### 4. State machine

Hand-written rules decide what learning does not:
- **Push or pull:** pull for 0.8 s, then push for 0.6 s, then alternate until the door moves about 1°.
- **Release:** let go of a pull door at about 26° and sweep it open with the arm.
- **Recovery:** back off and grasp again after a miss; close a stalled pull door and start over.

### 5. Where the data comes from

The robot finds the **door** by itself, but it does not yet estimate **its own position**.

| Data | Source now | On a real robot |
|---|---|---|
| Handle position and lever angle | ✅ Wrist RGB-D camera, keypoint network | Same |
| Door position and hinge line | ✅ Computed from the handle and the known door size | Same |
| Door angle | ✅ Body depth camera, plane fit | Same |
| Push or pull, handle side | ✅ Found by pulling and pushing; side from the camera | Same |
| Joint angles | ✅ Simulated joint sensors | Motor encoders |
| Body tilt and rotation rate | ✅ Simulated IMU | IMU |
| **Robot position and heading in the world** | ❌ Gazebo ground truth | LiDAR-inertial or legged odometry |
| **Robot linear velocity** (also a leg policy input) | ❌ Gazebo ground truth | The same state estimator |
| **Body camera pose** | ❌ Gazebo ground truth | Robot pose and the fixed camera mount |
| **Rough route between doors** | ❌ Taken from the generated course, up to 15 cm off per axis | A map and a navigation planner |

The cameras measure the handle relative to the robot. The robot's own pose is then needed to place it in the world frame, so an error in the robot pose would also move the handle estimate. The perception programs read the true door pose as well, but only to log their error.

---

## What Went Wrong, and Why

| Problem | Cause | Fix |
|---|---|---|
| Handle detector accurate offline, **39 cm off** in Gazebo | Every training image had the same depth noise and the network relied on it | Vary the noise per image, and test on clean images too: 0.4 cm |
| **3–14 cm** handle error while moving | Images were paired with the newest joint angles, not those of the image time | Interpolate poses at the image time stamp |
| Hand slid along the lever on pull doors | Pushing first shoved the robot 11–15 cm back | Pull first, then push |
| Hand slid off the lever on 5 of 39 push doors in Gazebo, never in training | Isaac Gym's `armature = 0.01` adds inertia to every link and made the small gripper jaw 38 times heavier to turn. In Gazebo the light jaw shook by 5° per 40 ms step and was pulled open | Add 0.0005 kg·m² to the jaw, standing in for its geared motor: shaking down to 0.7°, no slip on 122 doors. No retraining |
| Robot stopped on the way to a door far to the side | Small sideways commands made the legs stand still in Gazebo; even in training they reached only about 60% of the sideways speed, because the speed reward was too tolerant | Stricter speed reward, trot rewards only for real progress |
| Robot got stuck in the doorway | Handle detections up to 80 cm off after letting go | Consistency check with the door angle |

---

## Run It

**Requirements:** Ubuntu 22.04, ROS 2 Humble, Gazebo Classic 11, `gazebo_ros2_control`, `ros2_controllers`, `xacro`, Python with NumPy, PyYAML and OpenCV. The trained models are included.

```bash
sudo apt install ros-humble-gazebo-ros-pkgs ros-humble-gazebo-ros2-control ros-humble-ros2-controllers ros-humble-xacro ros-humble-rviz2
git clone https://github.com/alexdemir/a1-z1-vision-door-opening.git
cd a1-z1-vision-door-opening
source /opt/ros/humble/setup.bash
colcon build --symlink-install
```

```bash
scripts/watch_course.sh 10             # course of 10 random doors
scripts/watch_course.sh 10 2150        # the course shown above
scripts/watch_camera_door.sh random 4  # 4 random doors, one at a time
scripts/watch_camera_door.sh pull_left # pull | pull_left | push | push_left
```

Gazebo and RViz open and the robot starts by itself. `GUI=false RVIZ=false` runs without windows.

![RViz](docs/images/rviz.png)

*RViz shows what the robot sees and what it reads from it.*

### Training

Needs Isaac Gym Preview 4, PyTorch, `legged_gym` and `rsl_rl`. Set `RL_ENV` to the Python environment and `LEGGED_GYM_ROOT` to the folder holding `legged_gym/` and `rsl_rl/`.

```bash
scripts/train.sh stage_a train_stage_a_reach.py --cfg config/arm.yaml
scripts/train.sh stage_b train_stage_b_grasp.py --cfg config/arm.yaml --warm_start <stage_a.pt>
scripts/train.sh stage_c train_stage_c_handle.py --cfg config/arm.yaml --warm_start <stage_b.pt>
scripts/train.sh stage_d train_stage_d_door.py --cfg config/arm.yaml --warm_start <stage_c.pt>
scripts/train.sh legs finetune_a1_tracking.py --max_iterations 300 --checkpoint <legs_e17.pt>
scripts/train.sh push train_stage_e2_traversal.py --cfg config/push.yaml --a1_ckpt <legs.pt> --arm_ckpt <arm.pt>
scripts/train.sh pull train_stage_e2_traversal.py --cfg config/pull.yaml --a1_ckpt <legs.pt> --arm_ckpt <arm.pt>
scripts/train.sh arm train_stage_d_door.py --cfg config/arm_on_robot.yaml --on_robot --resume <stage_d.pt>
```

PyTorch checkpoints and the image dataset are not in this repository, so later stages need the checkpoint of the stage before them. Default checkpoint paths in the scripts and in `config/arm_on_robot.yaml` point to my own runs; replace them with yours. The leg policy was fine-tuned from a rough-terrain A1 policy of an earlier project.

---

## Repository Structure

```text
├── config/                    # one reward file per model, RViz layout
├── models/                    # trained arm, push, pull and handle-detector models
├── scripts/
│   ├── watch_course.sh        # start here: random course
│   ├── watch_camera_door.sh   # single doors
│   ├── verify_v2_gazebo.py    # main control loop: policies + state machine
│   ├── run_course.py          # door after door
│   ├── train_stage_*.py       # arm, push and pull training
│   └── finetune_a1_*.py       # leg training
├── tests/                     # rewards and arm safety checks
└── src/
    ├── perception/            # handle detector, door angle, camera views
    ├── manipulation_rl/       # Isaac Gym environments and rewards
    ├── arm_control/           # gripper state machine, joint limits, ROS bridge
    ├── door_simulation/       # doors, worlds, launch file
    ├── a1_description/        # A1 + Z1 model, leg policy node
    └── z1_description/        # Z1 model
```

---

## Limitations

- Simulation only. Nothing was tested on a real robot, and the simulated camera images carry no noise.
- The robot's **own pose and velocity**, and the rough route between doors, **come from Gazebo**, see [Where the data comes from](#5-where-the-data-comes-from).
- Door size and weight are fixed, handles are 55–70 cm high, and all doors face the same way.
- The added jaw inertia is an assumption, not a value measured on a real Z1.
- On push doors the hand still slides along the lever, by 3 cm in the median and 7 cm at worst. The door still opens.
- A push door is only recognised after about 1.2 s, while the robot steps back about 17 cm.
- While other jaw values were being tested, the robot got stuck three times (once in a doorway, twice on the way to a door). The cause is unknown; it did not happen in the 118 doors after that.

---

## Future Work

- **State estimation:** replace the robot pose and velocity from Gazebo with LiDAR-inertial or legged odometry, and measure how much drift the door opening tolerates.
- **Finding the door:** search for doors and plan the way to them instead of following a given route.
- **Camera realism:** add noise, delay and lighting changes to the simulated images.
- **More kinds of doors:** random weight, width, hinge resistance and handle shape.
- **Learned push/pull test:** a small policy instead of the fixed pull and push times, to recognise push doors sooner and step back less.
- **Real robot:** measure the inertia of the Z1's jaw and test on hardware.

---

## License

My code is released under the [MIT License](LICENSE). The Unitree robot models keep their own license, see below.

---

## Credits

- Robot models: Unitree Robotics ([`unitree_ros`](https://github.com/unitreerobotics/unitree_ros)). The Z1 description is under the BSD 3-Clause license in [`src/z1_description/LICENSE`](src/z1_description/LICENSE).
- Leg training builds on [`legged_gym`](https://github.com/leggedrobotics/legged_gym) and [`rsl_rl`](https://github.com/leggedrobotics/rsl_rl).
- Built with AI-assisted coding.
