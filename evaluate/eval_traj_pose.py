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
    shuffle = True if phase == 'train' else False   # False
    dataset = MotionDataset(phase, npoints=args.npoints, use_color=args.use_color, use_normal=args.use_normal, max_motion_len=args.max_motion_len, action=args.action, num_betas=args.num_betas, num_pca_comps=args.num_pca_comps)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate_random_motion, num_workers=args.num_workers, drop_last=True)
    return dataloader


def test(args):
    """ training portal

    Args:
        args: config arguments
    """

    args.scene_group_size = args.npoints // 256 # need change if scene model changes, args.scene_group_size = 32(16), args.npoints = 8192
    args.input_size = 3 # pelvis
    args.pose_input_size = 3 + 6 + 63 + 90 # trans + orient + body pose + hand pose

    test_dataloader = get_dataloader(args, 'val')

    dataloader = {
        'test': test_dataloader
    }

    Console.log('-' * 30)
    Console.log("Test examples: {}".format(len(test_dataloader)))

    solver = TrajectoryAndPoseSolver(args, dataloader)

    torch.manual_seed(0) # fix sample data order

    solver.save_k_sample(k=3)
    # solver.save_rec()
    # solver.save_k_sample_given_T(T=60)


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
    args.log_dir = os.path.join(args.log_dir, args.stamp)
    if not os.path.isdir(args.log_dir):
        raise Exception('Unexpected log folder')

    ## set cuda
    if args.device == 'cuda':
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    args.device = torch.device("cuda:0" if args.device == 'cuda' else "cpu")
    args.batch_size = 1

    test(args)