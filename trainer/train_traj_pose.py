import os
import sys
from typing import Any
sys.path.append(os.path.abspath('./'))
from loguru import logger
import torch
import numpy as np
from torch.utils.data import DataLoader
from utils.configuration import parse_args
from utils.utilities import Console
from model.traj_pose_solver import TrajectoryAndPoseSolver
from dataloader.dataloader import MotionDataset, collate_random_motion


def get_dataloader(args: Any, phase: str):
    shuffle = True if phase == 'train' else False
    dataset = MotionDataset(phase, npoints=args.npoints, use_color=args.use_color, use_normal=args.use_normal, max_motion_len=args.max_motion_len, action=args.action, num_betas=args.num_betas, num_pca_comps=args.num_pca_comps)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate_random_motion, num_workers=args.num_workers, drop_last=True)
    return dataloader


def train(args):
    """ training portal

    Args:
        args: config arguments
    """

    args.scene_group_size = args.npoints // 256 # need change if scene model changes
    args.input_size = 3 # pelvis
    args.pose_input_size = 3 + 6 + 63 + 90 # trans + orient + body pose + hand pose

    train_dataloader= get_dataloader(args, 'train')
    val_dataloader = get_dataloader(args, 'val')

    dataloader = {
        'train': train_dataloader,
        'val': val_dataloader,
    }

    Console.log('-' * 30)
    Console.log('\n[Info]')
    Console.log("Train examples: {}".format(len(train_dataloader)))
    Console.log("Eval examples: {}".format(len(val_dataloader)))

    solver = TrajectoryAndPoseSolver(args, dataloader)
    # solver.check_data()
    Console.log('Start training...\n')
    solver()


if __name__ == '__main__':
    # torch.multiprocessing.set_start_method('spawn')
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    ## Reproducible
    torch.backends.cudnn.benchmark = False     
    torch.backends.cudnn.deterministic = True
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    ## parse input arguments
    args = parse_args()

    ## set logger path
    comment = "_removed_lastpelvis_bug"
    adding = f"trajPose_bs{args.batch_size}_lr{args.lr}"
    if args.traj_l1 == "True":
        adding += "_L1Traj"+str(args.traj_weight_loss_rec)
    if args.traj_kl == "True":
        adding += "_KlTraj"+str(args.traj_weight_loss_kl)
    if args.pose_smplx_l1 == "True":
        adding += "_L1PoseSmplx"+str(args.pose_weight_loss_rec)
    if args.pose_bverts_l1 == "True":
        adding += "_L1PoseBverts"+str(args.pose_weight_loss_rec_vertex)
    if args.pose_kl == "True":
        adding += "_KlPose"+str(args.pose_weight_loss_kl)
    if len(comment)>0:
        adding = adding + comment
    args.log_dir = os.path.join(args.log_dir, adding)
    args.log_dir = os.path.join(args.log_dir, args.stamp)
    os.makedirs(args.log_dir, exist_ok=True)
    ## set tensorboard and text logger
    logger.add(os.path.join(args.log_dir, 'runtime.log'), format='{time:YYYY-MM-DD HH:mm:ss.SSS} {level} {message}')

    Console.setPrinter(printer=logger.info, debug=False)
    
    Console.log('Init logger...')
    Console.log('[************ Global Configuration ************] \n' + str(args) + '\n')

    ## set cuda
    if args.device == 'cuda':
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    args.device = torch.device("cuda:0" if args.device == 'cuda' else "cpu")

    train(args)