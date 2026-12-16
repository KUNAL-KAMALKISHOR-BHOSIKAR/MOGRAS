ACTION=$1

python trainer/train_traj.py --exp_name TrajModel_v0 --log_dir ./my_outputs/ --batch_size 8 --num_epoch 150 --pretrained_scene_model ./outputs/POINTTRANS_C_32768/model.pth --use_color --npoints 32768 --num_workers 4 --z_size 256 --weight_loss_kl 0.1 --action "${ACTION}"