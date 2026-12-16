ACTION=$1

python trainer/train_traj_pose.py --exp_name TrajPoseModel_v0 --log_dir ./my_outputs --batch_size 2 --num_epoch 150 --use_same_scene_model --pretrained_scene_model ./outputs/POINTTRANS_C_32768/model.pth --use_color --npoints 32768 --num_workers 4 --z_size 256 --action "${ACTION}"