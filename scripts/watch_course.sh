#!/usr/bin/env bash
# Watch the robot walk a course of random doors; everything it knows about the doors comes from its own cameras. Ctrl+C stops everything.
# usage: scripts/watch_course.sh [doors, default 10] [seed, default random]      GUI=false RVIZ=false: no windows, SLOT=n: separate run
N=${1:-10}; SEED=${2:-$RANDOM}; SLOT=${SLOT:-0}
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; L=$P/runs/course/camera_$SLOT; rm -rf $L/models $L/cameras; mkdir -p $L
export ROS_DOMAIN_ID=$((84+SLOT)) ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:$((11440+SLOT)) PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export DOOR_NO_SENSORS=1 WRIST_CAM=1 BODY_CAM=1 ARM_COLOR=1 COURSE_WORLD=$L/course.world
source /opt/ros/humble/setup.bash; source $P/install/setup.bash
export PYTHONPATH=$P/src:$PYTHONPATH GAZEBO_MODEL_PATH=$L/models:$P/src/door_simulation/models:$GAZEBO_MODEL_PATH
PIDS=()
stop_all() { trap - EXIT INT TERM; for p in "${PIDS[@]}"; do kill -INT -- -$p 2>/dev/null; done; sleep 3; for p in "${PIDS[@]}"; do kill -KILL -- -$p 2>/dev/null; done; }
trap stop_all EXIT; trap 'exit 130' INT TERM
echo "Course seed $SEED (the robot does not get this list):"; python3 $P/scripts/make_random_course.py $N $SEED $L || exit 1
setsid ros2 launch door_simulation a1_z1_door.launch.py gui:=${GUI:-true} world:=$L/course.world policy_file:=a1_policy_e17.npz > $L/launch.log 2>&1 & PIDS+=($!)
for s in $(seq 120); do grep -q "Published Z1 initial stow" $L/launch.log && break; sleep 0.5; done
grep -q "Published Z1 initial stow" $L/launch.log || { echo "Gazebo did not start, see $L/launch.log"; exit 1; }
[ "${GUI:-true}" = true ] && timeout 10 gz camera -c user_camera -f a1_quadruped      # the view follows the robot
setsid python3 $P/src/perception/camera_view.py > $L/view.log 2>&1 & PIDS+=($!)
[ "${RVIZ:-true}" = true ] && { setsid rviz2 -d $P/config/camera_view.rviz > $L/rviz.log 2>&1 & PIDS+=($!); }
sleep 2
python3 $P/scripts/run_course.py 2>&1 | tee $L/run.log
[ -t 0 ] && { echo "Press Enter to close the windows."; read -r; }
