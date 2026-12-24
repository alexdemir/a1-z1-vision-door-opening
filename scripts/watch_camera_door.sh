#!/usr/bin/env bash
# Watch the robot open doors using only its own cameras for the door. Opens Gazebo and RViz (live camera views). Ctrl+C stops everything.
# usage: scripts/watch_camera_door.sh random [doors] [seed]                    random type and colours, default 4 doors
#        scripts/watch_camera_door.sh pull|pull_left|push|push_left            one standard door
T=${1:-random}; N=${2:-4}; SEED=${3:-$RANDOM}
case $T in random) ;; pull|pull_left|push|push_left) N=1;; *) sed -n 3,4p "$0"; exit 1;; esac
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; L=$P/runs/watch; mkdir -p $L
export ROS_DOMAIN_ID=80 ROS_LOCALHOST_ONLY=1 GAZEBO_MASTER_URI=http://127.0.0.1:11400 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DOOR_NO_SENSORS=1 WRIST_CAM=1 BODY_CAM=1 ARM_COLOR=1
source /opt/ros/humble/setup.bash; source $P/install/setup.bash
export PYTHONPATH=$P/src:$PYTHONPATH GAZEBO_MODEL_PATH=$L/models:$P/src/door_simulation/models:$GAZEBO_MODEL_PATH
PIDS=(); VIEW=()
stop_sim() { for p in "${PIDS[@]}"; do kill -INT -- -$p 2>/dev/null; done; sleep 3; for p in "${PIDS[@]}"; do kill -KILL -- -$p 2>/dev/null; done; PIDS=(); }
stop_all() { trap - EXIT INT TERM; for p in "${VIEW[@]}"; do kill -TERM -- -$p 2>/dev/null; done; stop_sim; }
trap stop_all EXIT; trap 'exit 130' INT TERM
setsid python3 $P/src/perception/camera_view.py > $L/view.log 2>&1 & VIEW+=($!)
[ "${RVIZ:-true}" = true ] && { setsid rviz2 -d $P/config/camera_view.rviz > $L/rviz.log 2>&1 & VIEW+=($!); }
OK=0; RES=()
for i in $(seq 0 $((N-1))); do
  rm -rf $L/models $L/random.world
  if [ $T = random ]; then K=$(python3 $P/scripts/make_random_door.py $SEED $i $L) || exit 1; W=$L/random.world
  else K=$T; W=$P/install/door_simulation/share/door_simulation/worlds/door_arena.world; case $T in pull*) W=${W/door_arena/pull_door_arena};; esac
    case $T in *_left) sed 's#model://\(pu[a-z]*_door\)<#model://\1_left<#; s#<name>\(pu[a-z]*_door\)</name>#<name>\1_left</name>#' $W > $L/$T.world; W=$L/$T.world;; esac; fi
  # start view of the Gazebo window: from behind the robot, to its right
  sed 's#</world>#<gui><camera name="user_camera"><pose>-1.3 -2.6 1.7 0 0.33 0.80</pose></camera></gui></world>#' $W > $L/view.world; W=$L/view.world
  echo; echo "=== Door $((i+1))/$N: $K (seed $SEED). The robot is not told the type. Starting Gazebo..."
  setsid ros2 launch door_simulation a1_z1_door.launch.py gui:=${GUI:-true} world:=$W policy_file:=a1_policy_e17.npz > $L/launch.log 2>&1 & PIDS+=($!)
  for s in $(seq 90); do grep -q "Published Z1 initial stow" $L/launch.log && break; sleep 0.5; done
  grep -q "Published Z1 initial stow" $L/launch.log || { echo "Gazebo did not start, see $L/launch.log"; exit 1; }
  sleep 2
  setsid python3 $P/src/perception/shadow.py $L/handle.npz > $L/handle.log 2>&1 & PIDS+=($!)
  setsid python3 $P/src/perception/angle_node.py $L/angle.npz > $L/angle.log 2>&1 & PIDS+=($!)
  python3 $P/scripts/verify_v2_gazebo.py --door_source camera --door_type auto --duration 45 --walk_out 2>&1 | tee $L/run.log
  if grep -q "\[SUCCESS\]" $L/run.log; then OK=$((OK+1)); R=passed; else R="NOT passed"; fi
  RES+=("door $((i+1)) $K: $R, retries $(grep -o 'grasp_retries=[0-9]*' $L/run.log | tail -1 | cut -d= -f2)"); sleep 2
  [ $i -lt $((N-1)) ] && stop_sim
done
echo; printf '%s\n' "${RES[@]}"; echo "Passed $OK of $N (seed $SEED)."
[ -t 0 ] && { echo "Press Enter to close the windows."; read -r; }
