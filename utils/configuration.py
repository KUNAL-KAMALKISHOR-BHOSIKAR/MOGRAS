import argparse
import os
import time

# Paths are resolved from the repository root, so scripts work whether they are run from the
# root (dataset/, trainer/) or from goal/. Put the data in <repo>/data as described in README.md.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, 'data')

smplx_folder = f'{DATA_DIR}/models_smplx_v1_1/'
scan2cad_anno = f'{DATA_DIR}/scan2cad/full_annotations.json'
scannet_folder = f'{DATA_DIR}/scannetv2/scans/'
refined_scannet_folder = f'{DATA_DIR}/scannetv2/scannet_refined_scenes'
scannetPP_folder = f'{DATA_DIR}/scannetpp/'
referit3d_sr3d = f'{DATA_DIR}/referit3d/sr3d.csv'

pure_motion_folder = f'{DATA_DIR}/motion/pure_motion_my/'
align_data_folder = f'{DATA_DIR}/motion/align_walk_grasp_scene/'
preprocess_scene_folder = f'{DATA_DIR}/scannetv2/preprocessing/scannet_scenes'
preprocess_refined_scene_folder = f'{DATA_DIR}/scannetv2/refined_preprocessing/scannet_scenes'

sbj_dir = f'{DATA_DIR}/sbj/'

obj_meshes_dir = f'{DATA_DIR}/obj/contact_meshes/'
obj_verts_num = 2048

edit_roothorizontal_mdm_model_path = f'{DATA_DIR}/mdm/model_save/root_horizontal_finetuned/model000280000.pt'
vposer_expr_dir_for_infill = f'{ROOT_DIR}/dataset/flex/pretrained_models/ckpts/vposer_amass'
smplx_dir_for_infill = f'{DATA_DIR}/models_smplx_v1_1'  # must contain smplx/SMPLX_NEUTRAL.npz

## train & test
batch_size = 16
learning_rate = 1e-4
num_epoch = 500
device = 'cuda'
resume_model = ''
num_workers = 0
action = 'walk'

## model setting
pretrained_scene_model = ''
scene_feat_size = 512
scene_group_size = 16 # pointnet++ final output size
max_motion_len = 120
model_hidden_size = 512
model_condition_size = 512
model_z_latent_size = 32
npoints = 8192

## smplx
num_pca_comps = 12
num_betas = 10
gender = 'neutral'

## losses
traj_l1 = "True"
traj_kl = "True"
traj_weight_loss_rec = 1.0
traj_weight_loss_kl = 0.3

pose_smplx_l1 = "True"
pose_bverts_l1 = "True"
pose_kl = "True"
pose_weight_loss_rec = 1.0
pose_weight_loss_rec_vertex = 1.0
pose_weight_loss_kl = 0.3


def parse_args(argv=None):
    parser = argparse.ArgumentParser()

    ## wandb names
    parser.add_argument('--proj_name', 
                        type=str, 
                        default='HOI',  
                        help='Name of the project')
    parser.add_argument('--exp_name', 
                        type=str, 
                        default='TrajModel_v0',  
                        help='Name of the experiment')
    ## path setting
    parser.add_argument('--log_dir', 
                        type=str, 
                        default=os.path.join(os.getcwd(), 'logs/'),
                        help='dir for saving checkpoints and logs')
    parser.add_argument('--stamp', 
                        type=str, 
                        default=time.strftime('%Y%m%d_%H%M%S', time.localtime()),
                        help='timestamp')
    ## train & test setting
    parser.add_argument('--batch_size', 
                        type=int, 
                        default=batch_size,
                        help='batch size to train')
    parser.add_argument('--lr', 
                        type=float, 
                        default=learning_rate,
                        help='initial learing rate')
    parser.add_argument('--num_epoch', 
                        type=int, 
                        default=num_epoch,
                        help='#epochs to train')
    parser.add_argument('--device', 
                        type=str, 
                        default=device,
                        help='set device for training')
    parser.add_argument('--resume_model',
                        type=str,
                        default=resume_model,
                        help='resume model path')
    parser.add_argument('--num_workers',
                        type=int,
                        default=num_workers,
                        help='number of dataloader worker processer')
    parser.add_argument('--action',
                        type=str,
                        default=action,
                        help='action type')
    ## model setting
    parser.add_argument('--use_same_scene_model',
                        action='store_true',
                        help='do you want to you same scene model?')
    parser.add_argument('--pretrained_scene_model',
                        type=str,
                        default=pretrained_scene_model,
                        help='pre-trained scene model')
    parser.add_argument('--scene_feat_size',
                        type=int,
                        default=scene_feat_size,
                        help='scene feature size')
    parser.add_argument('--scene_group_size',
                        type=int,
                        default=scene_group_size,
                        help='scene group size')
    parser.add_argument('--use_color',
                        action="store_true",
                        help='use point rgb color')
    parser.add_argument('--use_normal',
                        action="store_true",
                        help='use point normal')
    parser.add_argument('--max_motion_len',
                        type=int,
                        default=max_motion_len,
                        help='max length of motion sequence')
    parser.add_argument('--hidden_size',
                        type=int,
                        default=model_hidden_size,
                        help='the size the hidden state in CVAE model')
    parser.add_argument('--condition_latent_size',
                        type=int,
                        default=model_condition_size,
                        help='the size the condition latent')
    parser.add_argument('--z_size',
                        type=int,
                        default=model_z_latent_size,
                        help='the size the z latent')
    parser.add_argument('--npoints',
                        type=int,
                        default=npoints,
                        help='sample points number of pointcloud')
    ## smplx setting
    parser.add_argument('--num_pca_comps', 
                        type=int, 
                        default=num_pca_comps,
                        help='number of pca component of hand pose')
    parser.add_argument('--num_betas', 
                        type=int, 
                        default=num_betas,
                        help='number of pca component of body shape beta')
    
    ## losses settings
    parser.add_argument('--traj_l1', 
                        type=str, 
                        default=traj_l1,
                        help='reconstruction l1 loss on trajectory')
    parser.add_argument('--traj_kl', 
                        type=str, 
                        default=traj_kl,
                        help='kl div loss on trajectory')
    parser.add_argument('--traj_weight_loss_rec',
                        type=float,
                        default=traj_weight_loss_rec,
                        help='loss weight of rec loss')
    parser.add_argument('--traj_weight_loss_kl',
                        type=float,
                        default=traj_weight_loss_kl,
                        help='loss weight of kl loss')
                        
    parser.add_argument('--pose_smplx_l1', 
                        type=str, 
                        default=pose_smplx_l1,
                        help='reconstruction l1 loss on smplx parameters for pose')
    parser.add_argument('--pose_bverts_l1', 
                        type=str, 
                        default=pose_bverts_l1,
                        help='reconstruction l1 loss on body vertices for pose')
    parser.add_argument('--pose_kl', 
                        type=str, 
                        default=pose_kl,
                        help='kl div loss on pose')
    
    parser.add_argument('--pose_weight_loss_rec',
                        type=float,
                        default=pose_weight_loss_rec,
                        help='loss weight of pose rec loss')
    parser.add_argument('--pose_weight_loss_rec_vertex',
                        type=float,
                        default=pose_weight_loss_rec_vertex,
                        help='loss weight of rec vertex loss')
    parser.add_argument('--pose_weight_loss_kl',
                        type=float,
                        default=pose_weight_loss_kl,
                        help='loss weight of kl loss')
    parser.add_argument('--all_body_vertices',
                        action="store_true",
                        help='use all body vertices to regress')

    args = parser.parse_args(argv)

    return args
