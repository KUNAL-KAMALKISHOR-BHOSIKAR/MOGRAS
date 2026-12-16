STAMP=$1
ACTION=$2

python evaluate/eval_traj_pose.py --pretrained_scene_model ./outputs/POINTTRANS_C_32768/model.pth --log_dir ./my_outputs/trajPose_bs16_lr0.0001_L1Traj1.0_KlTraj0.3_L1PoseSmplx1.0_L1PoseBverts1.0_KlPose0.3_removed_lastpelvis_bug --npoints 32768 --use_color --batch_size 1 --z_size 256 --stamp ${STAMP} --action "${ACTION}"