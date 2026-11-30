#!/bin/bash
# Extra seeds for A/B/C plus the A30 control (clean data, same 30 episodes as C).
# Two waves of 4 runs so 16 CPU threads are not oversubscribed.
cd ~/robot-data-quality
EPS='[0,1,3,4,5,7,9,10,11,12,14,15,17,20,21,23,27,28,33,34,36,38,39,40,41,42,43,46,47,49]'
run() {  # name data seed [episodes]
  local extra=""; [ -n "$4" ] && extra="--dataset.episodes=$4"
  podman rm -f "$1" >/dev/null 2>&1
  podman run -d --name "$1" --device nvidia.com/gpu=all --shm-size=16g -e HF_HOME=/work/impact/hf \
    -v ~/robot-data-quality:/work localhost/lerobot-train:latest \
    lerobot-train --policy.type=act --dataset.repo_id=local/$2 --dataset.root=/work/impact/data/$2 $extra \
      --dataset.video_backend=pyav --env.type=aloha --env.task=AlohaTransferCube-v0 --steps=100000 \
      --batch_size=8 --num_workers=3 --seed=$3 --env_eval_freq=25000 --eval.n_episodes=50 --eval.batch_size=10 \
      --save_freq=25000 --log_freq=1000 --output_dir=/work/impact/runs/$1 --policy.push_to_hub=false --policy.device=cuda
}
wave() { while [ "$(podman ps --filter name=act_ -q | wc -l)" != 0 ]; do sleep 60; done; }
run act_A_s1001 A_clean 1001; run act_B_s1001 B_faulty 1001; run act_C_s1001 B_faulty 1001 "$EPS"; run act_A30_s1000 A_clean 1000 "$EPS"
sleep 120; wave
run act_A_s1002 A_clean 1002; run act_B_s1002 B_faulty 1002; run act_C_s1002 B_faulty 1002 "$EPS"; run act_A30_s1001 A_clean 1001 "$EPS"
sleep 120; wave
echo ALL_DONE > ~/robot-data-quality/impact/seeds_done
