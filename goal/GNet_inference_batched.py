import os
import shutil
import sys
sys.path.append('.')
sys.path.append('..')
import json
import numpy as np
from typing import Any
import torch
import random
import kaolin

import smplx
from smplx import SMPLXLayer

from datetime import datetime
# from tools.train_tools import EarlyStopping

from torch import nn, optim
from torch.utils.data import DataLoader
import utils.configuration as config
from utils.configuration import parse_args

from pytorch3d.structures import Meshes

from psbody.mesh import MeshViewers, Mesh
from psbody.mesh.lines import Lines

from psbody.mesh.colors import name_to_rgb
from tools.objectmodel import ObjectModel

from tools.utils import makepath, aa2rotmat, rotmat2aa, rotmul, rotate, to_cpu, to_tensor
from tools.utils import smplx_loc2glob, pointclouds_to_voxelgrids
from tools.gnet_optim import GNetOptim

from models.model_utils import parms_6D2full

from loguru import logger
from tools.utils import LOGGER_DEFAULT_FORMAT

from bps_torch.bps import bps_torch

from omegaconf import OmegaConf

from models.cvae import gnet_model

from data.gnet_dataloader import LoadData, build_dataloader
from dataloader.dataloader import MotionDataset, collate_random_motion


import glob, time
from tqdm import tqdm




class Trainer:

    def __init__(self, cfg, args, inference=False):

        
        self.dtype = torch.float32
        self.cfg = cfg
        self.is_inference = inference

        torch.manual_seed(cfg.seed)

        starttime = datetime.now().replace(microsecond=0)
        makepath(cfg.work_dir, isfile=False)
        logger_path = makepath(os.path.join(cfg.work_dir, '%s_%s.log' % (cfg.expr_ID, 'train' if not inference else 'test')), isfile=True)

        logger.add(logger_path,  backtrace=True, diagnose=True)
        logger.add(lambda x:x,
                   level=cfg.logger_level.upper(),
                   colorize=True,
                   format=LOGGER_DEFAULT_FORMAT
                   )
        self.logger = logger.info

        summary_logdir = os.path.join(cfg.work_dir, 'summaries')
        self.logger('[%s] - Started training XXX, experiment code %s' % (cfg.expr_ID, starttime))
        self.logger('tensorboard --logdir=%s' % summary_logdir)
        self.logger('Torch Version: %s\n' % torch.__version__)

        stime = datetime.now().replace(microsecond=0)
        shutil.copy2(sys.argv[0], os.path.join(cfg.work_dir, os.path.basename(sys.argv[0]).replace('.py', '_%s.py' % datetime.strftime(stime, '%Y%m%d_%H%M'))))

        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.empty_cache()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        gpu_brand = torch.cuda.get_device_name(cfg.cuda_id) if use_cuda else None
        gpu_count = cfg.num_gpus
        if use_cuda:
            self.logger('Using %d CUDA cores [%s] for training!' % (gpu_count, gpu_brand))

        self.data_info = {}
        self.load_data(cfg, args, inference)


        self.body_model_cfg = cfg.body_model

        self.predict_offsets = cfg.get('predict_offsets', False)
        self.logger(f'Predict offsets: {self.predict_offsets}')

        self.use_exp = cfg.get('use_exp', 0)
        self.logger(f'Use exp function on distances: {self.use_exp}')

        model_path = os.path.join(self.body_model_cfg.get('model_path', 'data/models'), 'smplx')
        self.verts_ids = to_tensor(np.load(self.cfg.datasets.verts_sampled), dtype=torch.long)
        self.rhand_idx = torch.from_numpy(np.load(self.cfg.losses.rh2smplx_idx))
        self.rh_ids_sampled = torch.tensor(np.where([id in self.rhand_idx for id in self.verts_ids])[0]).to(torch.long)

        # self.body_model = smplx.create(config.smplx_folder, model_type='smplx',
        #     gender='neutral', ext='npz',
        #     num_pca_comps=45,
        #     num_betas=config.num_betas,
        #     use_pca=False,
        #     create_global_orient=True,
        #     create_body_pose=True,
        #     create_betas=True,
        #     create_left_hand_pose=True,
        #     create_right_hand_pose=True,
        #     create_expression=True,
        #     create_jaw_pose=True,
        #     create_leye_pose=True,
        #     create_reye_pose=True,
        #     create_transl=True,
        #     flat_hand_mean=True,
        #     # batch_size=args.batch_size,
        # ).to(self.device)

        self.body_model = SMPLXLayer(
            model_path=os.path.join(config.smplx_folder, 'smplx'),
            gender='neutral',
            # num_pca_comps=45,
            flat_hand_mean=True,
        ).to(self.device)

        self.object_model = ObjectModel().to(self.device)

        # Create the network
        self.network = gnet_model(use_scene=self.cfg.datasets.use_scene, **cfg.network.gnet_model).to(self.device)
        if self.cfg.datasets.use_scene == 'True':
            self.logger("Conditioning on the scene also...!")

        if cfg.num_gpus > 1:
            self.network = nn.DataParallel(self.network)
            self.logger("Training on Multiple GPU's")

        vars_network = [var[1] for var in self.network.named_parameters()]
        n_params = sum(p.numel() for p in vars_network if p.requires_grad)
        self.logger('Total Trainable Parameters for network is %2.2f M.' % ((n_params) * 1e-6))

        self.cfg = cfg
        self.network.cfg = cfg

        if inference and cfg.best_model is None:
            cfg.best_model = sorted(glob.glob(os.path.join(cfg.work_dir, 'snapshots', '*[0-9][0-9][0-9]_model.pt')))[-1]
        if cfg.best_model is not None:
            self._get_network().load_state_dict(torch.load(cfg.best_model, map_location=self.device), strict=False)
            self.logger('Restored trained model from %s' % cfg.best_model)

        self.bps_torch = bps_torch()


    def load_data(self, cfg, args, inference):

        self.logger('Base dataset_dir is %s' % self.cfg.datasets.dataset_dir)

        ds_name = 'test'        
        self.data_info[ds_name] = {}
        ds_test = LoadData(self.cfg.datasets, split_name=ds_name)   # yaha pe goal ke paper wale jaisa hi dataset load ho raha hai
        # self.data_info[ds_name]['frame_names'] = ds_test.frame_names
        # self.data_info[ds_name]['frame_sbjs'] = ds_test.frame_sbjs
        self.data_info[ds_name]['frame_objs'] = ds_test.frame_objs
        # self.data_info['body_vtmp'] = ds_test.sbj_vtemp
        self.data_info['body_betas'] = ds_test.sbj_betas
        self.data_info['obj_verts'] = ds_test.obj_verts
        self.data_info['obj_info'] = ds_test.obj_info
        # self.data_info['sbj_info'] = ds_test.sbj_info
        self.ds_test = build_dataloader(ds_test, split='test', cfg=self.cfg.datasets)

        self.bps = ds_test.bps
        self.bps_torch = bps_torch()

        # shuffle = True if ds_name == 'train' else False
        # ds_test = MotionDataset(phase=ds_name, npoints=args.npoints, use_color=args.use_color, use_normal=args.use_normal, max_motion_len=args.max_motion_len, action=args.action, num_betas=args.num_betas, num_pca_comps=args.num_pca_comps)
        
        # self.ds_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=shuffle, collate_fn=collate_random_motion, num_workers=args.num_workers)
        
        # self.bps = ds_test.bps
        # self.bps_torch = bps_torch()


    def _get_network(self):
        return self.network.module if isinstance(self.network, torch.nn.DataParallel) else self.network


    def forward(self, x, num_samples):

        if self.is_inference:
            return self.infer(x, num_samples)
    

    def prepare_rnet(self, batch, pose, trans, num_samples):

        d62rot = pose.shape[-1] == 330
        bparams = parms_6D2full(pose, trans, d62rot=d62rot)

        # B, _ = batch['transl_obj'].shape

        refnet_params = {}
        cnet_output = {}
        refnet_in = {}


        R_rh_glob = smplx_loc2glob(bparams['fullpose_rotmat'])[:, 21]
        rh_bps = rotate(self.bps['rh'].to(self.device), R_rh_glob)

        
        bparams['betas'] = torch.repeat_interleave(batch['betas'], num_samples, dim=0)   # added betas here!!

        output = self.body_model(**bparams)
        verts = output.vertices

        cnet_output['verts_full'] = verts
        cnet_output['params'] = bparams

        return cnet_output



    def infer(self, x, num_samples):
        ##############################################
        bs = x['transl'].shape[0]
        dec_x = {}

        dec_x['betas'] = x['betas']
        dec_x['transl_obj'] = x['transl_obj']
        dec_x['bps_obj'] = x['bps_obj_glob'].norm(dim=-1)

        # scene condition
        if self.cfg.datasets.use_scene == 'True':
            dec_x_scene = {}
            dec_x_scene['bps_scene'] = x['vit_scene_glob'].norm(dim=-1)
            for k, v in dec_x_scene.items():
                dec_x_scene[k] = torch.repeat_interleave(v, num_samples, dim=0)
            dec_x_scene = torch.cat([v.reshape(bs*num_samples, -1).to(self.device) for v in dec_x_scene.values()], dim=1)
        #####################################################
        z_enc = torch.distributions.normal.Normal(
            loc=torch.zeros([bs*num_samples, self.cfg.network.gnet_model.latentD], requires_grad=False).to(self.device).type(self.dtype),
            scale=torch.ones([bs*num_samples, self.cfg.network.gnet_model.latentD], requires_grad=False).to(self.device).type(self.dtype))

        z_enc_s = z_enc.rsample()

        # repeat values
        for k, v in dec_x.items():
            dec_x[k] = torch.repeat_interleave(v, num_samples, dim=0)
        dec_x['z'] = z_enc_s

        dec_x = torch.cat([v.reshape(bs*num_samples, -1).to(self.device) for v in dec_x.values()], dim=1)

        if self.cfg.datasets.use_scene == 'True':
            net_output = self.network.decode(dec_x, dec_x_scene)
        else:
            net_output = self.network.decode(dec_x)

        pose, trans = net_output['pose'], net_output['trans']

        cnet_output = self.prepare_rnet(x, pose, trans, num_samples)

        results = {}
        results['z_enc'] = {'mean': z_enc.mean, 'std': z_enc.scale}

        cnet_output.update(net_output)
        results['cnet'] = cnet_output
        return results
        #####################################################


    def inference_generate(self, gen_samples):

        # torch.set_grad_enabled(False)
        self.network.eval()
        device = self.device

        ds_name = 'test'
        data = self.ds_test

        base_movie_path = os.path.join(self.cfg.results_base_dir, self.cfg.expr_ID)

        visualize = False
        save_meshes = True
        # num_samples = self.cfg.n_inf_sample
        num_samples = gen_samples

        if visualize:
            mvs = MeshViewers()
        else:
            mvs = None

        # create body model
        sbj_m = self.body_model

        self.refined_scannet_scene = config.refined_scannet_folder  # iss folder mein scenes ke obj files hai


        for batch_id, batch in enumerate(tqdm(data)):

            batch_obj_names = batch['obj_name']
            batch_scene_names = batch['scene_id']
            batch_motion_names = batch['motion_id']
            batch.pop('obj_name')
            batch.pop('scene_id')
            batch.pop('motion_id')

            batch = {k:v.to(self.device) for k,v in batch.items()}

            obj_verts = torch.from_numpy(np.array([self.data_info['obj_info'][name]['verts_sample'] for name in batch_obj_names], dtype=np.float32)) # 128, 2048, 3
            obj_verts = torch.repeat_interleave(obj_verts, num_samples, dim=0)   # batchsize*num_samples, 2048, 3
            
            obj_m = ObjectModel(v_template=obj_verts).to(device)

            fit_smplx = GNetOptim(sbj_model=sbj_m,
                                 obj_model=obj_m,
                                 cfg=self.cfg,
                                 verbose=True)

            

            # for i in range(num_samples):
            # print(f'{movie_name} -- {i}/{num_samples-1} frames')
            
            # verts_obj = batch['verts_obj']
            verts = batch['verts']
            point_set = batch['point_set']

            net_output = self.forward(batch, num_samples)

            optim_output = fit_smplx.fitting(batch, net_output, num_samples)
            
            if save_meshes:

                for en_ind, jj in enumerate(range(0, optim_output['cnet_verts'].shape[0], num_samples)):
                    sc_n = batch_scene_names[en_ind]
                    mo_n = batch_motion_names[en_ind]
                    obj_name = batch_obj_names[en_ind]
                    grasp_meshes_path = os.path.join(self.cfg.results_base_dir, f'{sc_n}_{mo_n}_{obj_name}_grasp_{en_ind}')
                    
                    cors = optim_output['cnet_verts'][jj:jj+num_samples+1]
                    refs = optim_output['opt_verts'][jj:jj+num_samples+1]

                    obj_path = self.data_info['obj_info'][obj_name]['obj_mesh_file']
                    # print(obj_path)
                    obj_mesh = Mesh(filename=obj_path)
                    obj_m_ = ObjectModel(v_template=self.data_info['obj_info'][obj_name]['verts'][None]).to(device)
                    obj_params_gt = {'transl': batch['transl_obj'][jj][None],
                         'global_orient': batch['global_orient_obj'][jj][None]}
                    obj_output = obj_m_(**obj_params_gt)
                    obj_i = Mesh(to_cpu(obj_output.vertices[0]), f = obj_mesh.f, vc=name_to_rgb['yellow'])
                    obj_i.write_obj(grasp_meshes_path + f'/grasp_obj.obj')

                    scene_mesh = Mesh(filename=os.path.join(self.refined_scannet_scene, f"full_refined_scene_{int(sc_n[5:-3])}.obj"))
                    vvs = torch.from_numpy(scene_mesh.v).to(self.device)
                    vvs += batch['scene_translation'][en_ind]
                    R_v2s = torch.tensor([[1., 0., 0.],
                              [0., 0., -1.],
                              [0., 1., 0.]]).reshape(1,3,3).transpose(1,2).to(self.device)
                    scene_mesh.v = to_cpu(rotate(vvs.unsqueeze(0), R_v2s)[0])
                    scene_mesh.write_obj(grasp_meshes_path + f'/scene.obj')

                    for ind in range(len(cors)):
                        
                        sbj_cnet = Mesh(v=to_cpu(cors[ind]), f=sbj_m.faces, vc=name_to_rgb['pink'])
                        sbj_opt = Mesh(v=to_cpu(refs[ind]), f=sbj_m.faces, vc=name_to_rgb['green'])

                        sbj_cnet.write_obj(grasp_meshes_path + f'/{ind:04d}_sbj_coarse.obj')
                        sbj_opt.write_obj(grasp_meshes_path + f'/{ind:04d}_sbj_refine.obj')

                # import open3d as o3d
                # # rot_graspob = o3d.geometry.TriangleMesh()
                # # rot_graspob.vertices = o3d.utility.Vector3dVector(verts_obj[0].cpu().detach().numpy().astype(np.float32))
                # # o3d.io.write_triangle_mesh("./rot_graspob.obj", rot_graspob, write_ascii=True)

                # gt_verts = o3d.geometry.TriangleMesh()
                # gt_verts.vertices = o3d.utility.Vector3dVector(verts[0].cpu().detach().numpy().astype(np.float32))
                # o3d.io.write_triangle_mesh(os.path.join(grasp_meshes_path, "gt_verts.obj"), gt_verts, write_ascii=True)

                # scene = o3d.geometry.TriangleMesh()
                # scene.vertices = o3d.utility.Vector3dVector(point_set[0, :, :3].cpu().detach().numpy().astype(np.float32))
                # scene.vertex_normals = o3d.utility.Vector3dVector(point_set[0, :, 6:].cpu().detach().numpy().astype(np.float32))
                # o3d.io.write_triangle_mesh(os.path.join(grasp_meshes_path, f'{i:04d}_scene.obj'), scene, write_ascii=True)


def inference():
    instructions = ''' 
                Please do the following steps before starting the GNet training:
                1. Download GRAB dataset and process GNet dataset using the /data/process_gnet_data.py.
                2. Set the grab_dir and work_dir.
                3. Set the model-path to the folder containing SMPL-X body mdels.
                4. Change the GNet configuration file directly if you want to change the training configs (lr, batch_size, etc).  
                    '''
    print(instructions)

    import argparse

    parser = argparse.ArgumentParser(description='GNet-Inference')

    parser.add_argument('--work-dir',
                        # required=True,
                        default="../goal_results",
                        type=str,
                        help='The path to the folder to save results')

    parser.add_argument('--grab-path',
                        # required=True,
                        default="../data/motion/align_walk_grasp_scene",
                        type=str,
                        help='The path to the folder that contains GRAB data')
    
    parser.add_argument('--smplx-path',
                        # required=True,
                        default="../data/models_smplx_v1_1",
                        type=str,
                        help='The path to the folder containing SMPL-X model downloaded from the website')

    parser.add_argument('--gnet-model-path',
                        # required=True,
                        default="../goal_with_orient_loss_new/GNet_finetune_wscene_tuneonlylast_scinterw15.0_voxres25_lr0.0001/snapshots/E014_model.pt",
                        # default="../goal/GNet_testing/snapshots/E001_model.pt",
                        # default="../goal/E072_model.pt",
                        type=str,
                        help='The path to GNet model')

    parser.add_argument('--expr-id', default=None, type=str,
                        help='Training ID')


    cmd_args = parser.parse_args()

    if cmd_args.expr_id is None:
        cfg_path = './configs/GNet_orig.yaml'
        cfg = OmegaConf.load(cfg_path)
        cfg.best_model = cmd_args.gnet_model_path
    else:
        expr_ID = cmd_args.expr_id
        work_dir = cmd_args.work_dir
        cfg_path = os.path.join(work_dir,f'{expr_ID}/{expr_ID}.yaml')
        cfg = OmegaConf.load(cfg_path)

    cfg.datasets.dataset_dir = cmd_args.grab_path
    cfg.datasets.grab_path = cmd_args.grab_path
    cfg.body_model.model_path = config.smplx_folder
    cfg.output_folder = cmd_args.work_dir
    cfg.work_dir = os.path.join(cfg.output_folder, cfg.expr_ID)

    cfg.batch_size = 1

    # my knobs
    cfg.datasets.use_scene = 'True'
    cfg.losses.pen_voxel_resolution = 25

    gen_samples = 5
    cfg.datasets.batch_size = 128

    results_name = 'goal_epoch1'

    if len(results_name)>0:
        cfg.results_base_dir = os.path.join(cfg.output_folder, results_name)
    else:
        cfg.results_base_dir = os.path.join(cfg.output_folder, 'results')


    ## parse input arguments
    args = parse_args([])  # shared defaults only; this script's own flags are parsed above

    tester = Trainer(cfg=cfg, args=args, inference=True)
    tester.inference_generate(gen_samples)
    # tester.inference_in_scene()



if __name__ == '__main__':

    inference()