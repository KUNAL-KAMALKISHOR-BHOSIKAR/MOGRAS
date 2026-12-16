# -*- coding: utf-8 -*-
#
# Copyright (C) 2022 Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG),
# acting on behalf of its Max Planck Institute for Intelligent Systems and the
# Max Planck Institute for Biological Cybernetics. All rights reserved.
#
# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is holder of all proprietary rights
# on this computer program. You can only use this computer program if you have closed a license agreement
# with MPG or you get the right to use the computer program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and liable to prosecution.
# Contact: ps-license@tuebingen.mpg.de
#



import os
import shutil
import sys
sys.path.append('.')
sys.path.append('..')
import json
import numpy as np
import torch

from smplx import SMPLXLayer


from datetime import datetime
from tools.train_tools import EarlyStopping

import utils.configuration as config


from torch import nn, optim

from pytorch3d.structures import Meshes
# from tensorboardX import SummaryWriter
import wandb

import glob, time

from dataset.flex.tools.o3d_wrapper import Mesho3d
from psbody.mesh import MeshViewers, Mesh
from psbody.mesh.lines import Lines

from psbody.mesh.colors import name_to_rgb
from tools.objectmodel import ObjectModel

from tools.utils import makepath, makelogger, to_cpu, to_np, to_tensor, create_video
from loguru import logger

from tools.utils import aa2rotmat, rotmat2aa, rotmul, rotate

from tools.utils import smplx_loc2glob, pointclouds_to_voxelgrids

from bps_torch.bps import bps_torch

from utils.configuration import parse_args

from omegaconf import OmegaConf

from models.cvae import gnet_model, PosOriNet_model
from losses.losses import build_loss
from optimizers import build_optimizer
from data.posori_dataloader import LoadData, build_dataloader

from tools.utils import aa2rotmat, rotmat2aa, d62rotmat
from models.model_utils import full2bone, full2bone_aa, parms_6D2full
from tools.train_tools import v2v
from tqdm import tqdm

# from tools.vis_tools import sp_animation, get_ground
from tools.utils import LOGGER_DEFAULT_FORMAT
cdir = os.path.dirname(sys.argv[0])


class Trainer:

    def __init__(self,cfg, inference=False):

        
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
        # self.swriter = SummaryWriter(log_dir=summary_logdir)
        # wandb.init(project="HOI", name=cfg.expr_ID)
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
        self.load_data(cfg, inference)


        # self.body_model_cfg = cfg.body_model

        # self.predict_offsets = cfg.get('predict_offsets', False)
        # self.logger(f'Predict offsets: {self.predict_offsets}')

        # self.use_exp = cfg.get('use_exp', 0)
        # self.logger(f'Use exp function on distances: {self.use_exp}')

        # model_path = os.path.join(self.body_model_cfg.get('model_path', 'data/models'), 'smplx')

        ##### don't need body model 
        
        # self.body_model = SMPLXLayer(
        #     model_path=os.path.join(config.smplx_folder, 'smplx'),
        #     gender='neutral',
        #     # num_pca_comps=45,
        #     flat_hand_mean=True,
        # ).to(self.device)
        
        ##### commenting out

        self.object_model = ObjectModel().to(self.device)

        # Create the network
        self.network = PosOriNet_model(use_scene=self.cfg.datasets.use_scene, **cfg.network.ponet_model).to(self.device)
        if self.cfg.datasets.use_scene == 'True':
            self.logger("Conditioning on the scene also...!")

        # Setup the training losses
        # self.loss_setup()


        if cfg.num_gpus > 1:
            self.network = nn.DataParallel(self.network)
            self.logger("Training on Multiple GPU's")

        # if cfg.optim.finetune_last == 'True':
        #     # names = ['enc_bn1', 'enc_rb1', 'enc_rb2.fc2', 'enc_rb2.bn2',
        #     #          'dec_bn1', 'dec_rb1', 'dec_rb2.fc2', 'dec_rb2.bn2', 'dec_dist', 'dec_gaze']
        #     names = ['enc_bn1', 'enc_rb1', 'enc_rb2.fc2', 'enc_rb2.bn2',
        #              'dec_bn1', 'dec_rb1', 'dec_rb2.fc2', 'dec_rb2.bn2']
                        
        #     for var in self.network.named_parameters():
        #         for nnn in names:
        #             if nnn in var[0]:
        #                 var[1].requires_grad = False
        #                 break

        vars_network = [var[1] for var in self.network.named_parameters()]
        n_params = sum(p.numel() for p in vars_network if p.requires_grad)
        self.logger('Total Trainable Parameters for network is %2.2f M.' % ((n_params) * 1e-6))

        self.best_loss = np.inf

        self.epochs_completed = 0
        self.cfg = cfg
        self.network.cfg = cfg

        if inference and cfg.best_model is None:
            cfg.best_model = sorted(glob.glob(os.path.join(cfg.work_dir, 'snapshots', '*[0-9][0-9][0-9]_model.pt')))[-1]
        if cfg.best_model is not None:
            self._get_network().load_state_dict(torch.load(cfg.best_model, map_location=self.device), strict=False)
            self.logger('Restored trained model from %s' % cfg.best_model)

        self.bps_torch = bps_torch()


    def load_data(self,cfg, inference):

        self.logger('Base dataset_dir is %s' % self.cfg.datasets.dataset_dir)

        ds_name = 'test'
        self.data_info[ds_name] = {}
        ds_test = LoadData(self.cfg.datasets, split_name=ds_name)
        # self.data_info[ds_name]['frame_names'] = ds_test.frame_names
        # self.data_info[ds_name]['frame_sbjs'] = ds_test.frame_sbjs
        self.data_info[ds_name]['frame_objs'] = ds_test.frame_objs
        # self.data_info['body_vtmp'] = ds_test.sbj_vtemp
        # self.data_info['body_betas'] = ds_test.sbj_betas
        self.data_info['obj_verts'] = ds_test.obj_verts
        self.data_info['obj_info'] = ds_test.obj_info
        # self.data_info['sbj_info'] = ds_test.sbj_info
        self.ds_test = build_dataloader(ds_test, split='test', cfg=self.cfg.datasets)

        if not inference:

            ds_name = 'train'
            self.data_info[ds_name] = {}
            ds_train = LoadData(self.cfg.datasets, split_name=ds_name)
            # self.data_info[ds_name]['frame_names'] = ds_train.frame_names
            # self.data_info[ds_name]['frame_sbjs'] = ds_train.frame_sbjs
            self.data_info[ds_name]['frame_objs'] = ds_train.frame_objs
            # self.data_info['body_vtmp'] = ds_train.sbj_vtemp
            # self.data_info['body_betas'] = ds_train.sbj_betas
            self.data_info['obj_verts'] = ds_train.obj_verts
            self.ds_train = build_dataloader(ds_train, split=ds_name, cfg=self.cfg.datasets)

            ds_name = 'val'
            self.data_info[ds_name] = {}
            ds_val = LoadData(self.cfg.datasets, split_name=ds_name)
            # self.data_info[ds_name]['frame_names'] = ds_val.frame_names
            # self.data_info[ds_name]['frame_sbjs'] = ds_val.frame_sbjs
            self.data_info[ds_name]['frame_objs'] = ds_val.frame_objs
            self.ds_val = build_dataloader(ds_val, split=ds_name, cfg=self.cfg.datasets)

        # self.bps = ds_test.bps
        # self.bps_torch = bps_torch()
        if not inference:
            self.logger('Dataset Train, Vald, Test size respectively: %.2f, %.2f, %.2f' %
                        (len(self.ds_train.dataset), len(self.ds_val.dataset), len(self.ds_test.dataset)))
            # self.logger('Dataset Train, Vald, Test size respectively: %.2f' % (len(self.ds_train.dataset)))

    def edges_for(self, x, vpe):
        return (x[:, vpe[:, 0]] - x[:, vpe[:, 1]])

    def _get_network(self):
        return self.network.module if isinstance(self.network, torch.nn.DataParallel) else self.network

    def save_network(self):
        torch.save(self.network.module.state_dict()
                   if isinstance(self.network, torch.nn.DataParallel)
                   else self.network.state_dict(), self.cfg.best_model)

    def forward(self, x):

        if self.is_inference:
            return self.infer(x)

    def infer(self, x):
        ##############################################
        bs = x['sampled_transls'].shape[0]
        dec_x = {}

        # dec_x['betas'] = x['betas']
        dec_x['transl_obj'] = x['transl_obj']
        # dec_x['bps_obj'] = x['bps_obj_glob'].norm(dim=-1)

        # scene condition
        if self.cfg.datasets.use_scene == 'True':
            dec_x_scene = {}
            dec_x_scene['bps_scene'] = x['bps_scene_glob'].norm(dim=-1)
            for k, v in dec_x_scene.items():
                dec_x_scene[k] = torch.repeat_interleave(v, self.cfg.n_inf_sample, dim=0)
            # dec_x_scene = torch.cat([v.reshape(bs, -1).to(self.device) for v in dec_x_scene.values()], dim=1)
            dec_x_scene = torch.cat([v.reshape(bs*self.cfg.n_inf_sample, -1).to(self.device) for v in dec_x_scene.values()], dim=1)
        #####################################################
        z_enc = torch.distributions.normal.Normal(
            loc=torch.zeros([bs*self.cfg.n_inf_sample, self.cfg.network.ponet_model.latentD], requires_grad=False).to(self.device).type(self.dtype),
            scale=torch.ones([bs*self.cfg.n_inf_sample, self.cfg.network.ponet_model.latentD], requires_grad=False).to(self.device).type(self.dtype))

        z_enc_s = z_enc.rsample()

        # repeat values
        for k, v in dec_x.items():
            dec_x[k] = torch.repeat_interleave(v, self.cfg.n_inf_sample, dim=0)
        dec_x['z'] = z_enc_s

        dec_x = torch.cat([v.reshape(bs*self.cfg.n_inf_sample, -1).to(self.device) for v in dec_x.values()], dim=1)
        # dec_x = torch.cat([v.reshape(bs, -1).to(self.device) for v in dec_x.values()], dim=1)

        if self.cfg.datasets.use_scene == 'True':
            net_output = self.network.decode(dec_x, dec_x_scene)
        else:
            net_output = self.network.decode(dec_x)

        # pose, trans = net_output['pose'], net_output['trans']
        trans, orient = net_output['trans'], net_output['orient']

        # rnet_in, cnet_output, m_refnet_params, f_refnet_params = self.prepare_rnet(x, pose, trans)
        # rnet_in, cnet_output, refnet_params = self.prepare_rnet(x, pose, trans)

        results = {}
        results['z_enc'] = {'mean': z_enc.mean, 'std': z_enc.scale}

        ponet_output = net_output


        # cnet_output.update(net_output)
        results['ponet'] = ponet_output
        # results['cnet_f'] = f_refnet_params
        # results['cnet_m'] = m_refnet_params
        # results['cnet_p'] = refnet_params # not using this anywhere


        return results
        #####################################################


    def inference_generate(self):

        # torch.set_grad_enabled(False)
        self.network.eval()
        device = self.device

        ds_name = 'test'
        data = self.ds_test

        base_movie_path = os.path.join(self.cfg.results_base_dir, self.cfg.expr_ID)
        num_samples = self.cfg.n_inf_sample

        # mvs = MeshViewers(shape=[1,5])
        previous_movie_name = ''
        for batch_id, batch in enumerate(tqdm(data)):

            batch_obj_names = batch['obj_name']
            batch_scene_names = batch['scene_id']
            batch_motion_names = batch['motion_id']
            batch.pop('obj_name')
            batch.pop('scene_id')
            batch.pop('motion_id')
            bs = len(batch_obj_names)

            # movie_name = 's' + self.data_info[ds_name]['frame_names'][batch['idx'].to(torch.long)].split('/s')[-1].replace('/', '_')
            # movie_name = movie_name[:np.where([not i.isdigit() for i in movie_name])[0][-1]]
            # # if batch_id%100 !=0 :
            # if previous_movie_name == movie_name :
            #     continue
            # previous_movie_name = movie_name
            ####

            batch = {k:v.to(self.device) for k,v in batch.items()}

            # gender = batch['gender'].data
            # if gender == 2:
            #     sbj_m = self.female_model
            # else:
            #     sbj_m = self.male_model

            # sbj_m.v_template = batch['sbj_vtemp'].to(sbj_m.v_template.device)
            # continue

            ### object model

            # obj_name = self.data_info[ds_name]['frame_names'][batch['idx'].to(torch.long)].split('/')[-1].split('_')[0]
            # obj_name = batch_obj_names
            # obj_path = os.path.join(self.cfg.datasets.objects_dir, f'{obj_name}.ply')
            # obj_path = self.data_info['obj_info'][obj_name]['obj_mesh_file']
            # obj_mesh = Mesh(filename=obj_path)
            # obj_verts = torch.from_numpy(obj_mesh.v)

            # obj_m = ObjectModel(v_template=obj_verts).to(device)

            # from tools.gnet_optim import GNetOptim

            # fit_smplx = GNetOptim(sbj_model=sbj_m,
            #                      obj_model=obj_m,
            #                      cfg=self.cfg,
            #                      verbose=True)

            # sp_anim = sp_animation()


            # mov_count = 1 #
            # movie_path = os.path.join(base_movie_path, str(mov_count), movie_name+'.html')

            

            # while os.path.exists(movie_path):
            #     mov_count += 1
            #     movie_path = os.path.join(base_movie_path, str(mov_count), movie_name+'.html')
            # makepath(movie_path, isfile=True)

            # grnd_mesh, cage, axis_l = get_ground()
            # for i in range(num_samples):
            # print(f'{movie_name} -- {i}/{num_samples-1} frames')
            net_output = self.forward(batch)

            translation = net_output['ponet']['trans'].reshape(bs, -1, 3)
            orientation = net_output['ponet']['orient'].reshape(bs, -1, 3)

            for en_ind, ii in enumerate(range(translation.shape[0])):
                sc_n = batch_scene_names[ii]
                mo_n = batch_motion_names[ii]
                obj_name = batch_obj_names[ii]
                grasp_position_path = os.path.join(self.cfg.results_base_dir, f'{sc_n}_{mo_n}_{obj_name}_grasp_{en_ind}')

                obj_pos = batch['transl_obj'][ii][None]
                scene_points = batch['point_set'][ii][:, :3]
                obj_verts = batch['verts_obj'][ii]
                augmented_pos = batch['augmented_positions'][ii]
                generated_pos = translation[ii]
                generated_ori = orientation[ii]

                save_path = os.path.join(self.cfg.results_base_dir, grasp_position_path)
                os.makedirs(save_path, exist_ok=True)
                obj_pos_obj = Mesh(v=obj_pos.detach().cpu().numpy(), f=None)
                obj_pos_obj.write_obj(f"{save_path}/obj_pos.obj")
                scene_obj = Mesh(v=scene_points.detach().cpu().numpy(), f=None)
                scene_obj.write_obj(f"{save_path}/scene.obj")
                graspobj = Mesh(v=obj_verts.detach().cpu().numpy(), f=None)
                graspobj.write_obj(f"{save_path}/graspobj.obj")
                augmented_pos_obj = Mesh(v=augmented_pos.detach().cpu().numpy(), f=None)
                augmented_pos_obj.write_obj(f"{save_path}/augmented_pos.obj")
                generated_pos_obj = Mesh(v=generated_pos.detach().cpu().numpy(), f=None)
                generated_pos_obj.write_obj(f"{save_path}/generated_pos.obj")
                generated_ori_obj = Mesh(v=generated_ori.detach().cpu().numpy(), f=None)
                generated_ori_obj.write_obj(f"{save_path}/generated_ori.obj")

            # sp_anim.add_frame([sbj_cnet, sbj_opt, obj_i, grnd_mesh], ['course_grasp', 'refined_grasp', 'object', 'ground_mesh'])
            # ############################
            # sp_anim.save_animation(movie_path)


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
    # from configs.PONet_config import conf as cfg

    parser = argparse.ArgumentParser(description='PONet-Inference')

    parser.add_argument('--work-dir',
                        # required=True,
                        default="../goal/PosOri/",
                        type=str,
                        help='The path to the folder to save results')

    parser.add_argument('--grab-path',
                        # required=True,
                        default="../data/motion/align_walk_grasp_scene",
                        type=str,
                        help='The path to the folder that contains Pos and Ori data')

    parser.add_argument('--smplx-path',
                        # required=True,
                        default="../data/models_smplx_v1_1",
                        type=str,
                        help='The path to the folder containing SMPL-X model downloaded from the website')

    parser.add_argument('--ponet-model-path',
                        # required=True,
                        default="../goal/PosOri/test_PosNet__wscene_lr0.001/snapshots/E018_model.pt",
                        type=str,
                        help='The path to GNet model')

    parser.add_argument('--save_dir',
                        # required=True,
                        default="../goal/PosOri/test_PosNet__wscene_lr0.001",
                        type=str,
                        help='results save dir')

    parser.add_argument('--expr-id', default=None, type=str,
                        help='Training ID')

    cmd_args = parser.parse_args()

    if cmd_args.expr_id is None:
        cfg_path = './configs/PONet_orig.yaml'
        cfg = OmegaConf.load(cfg_path)
        cfg.best_model = cmd_args.ponet_model_path
    else:
        expr_ID = cmd_args.expr_id
        work_dir = cmd_args.work_dir
        cfg_path = os.path.join(work_dir,f'{expr_ID}/{expr_ID}.yaml')
        cfg = OmegaConf.load(cfg_path)

    cfg.datasets.dataset_dir = cmd_args.grab_path
    cfg.datasets.grab_path = cmd_args.grab_path
    cfg.body_model.model_path = cmd_args.smplx_path
    cfg.output_folder = cmd_args.work_dir
    cfg.save_dir = cmd_args.save_dir
    cfg.results_base_dir = os.path.join(cfg.save_dir, 'results')
    cfg.work_dir = os.path.join(cfg.output_folder, cfg.expr_ID)
    
    # cfg.datasets.batch_size = 1

    ### my knobs
    cfg.datasets.use_scene = 'True'
    cfg.optim.lr = 0.001

    trainer = Trainer(cfg=cfg, inference=True)
    trainer.inference_generate()



if __name__ == '__main__':

    inference()
