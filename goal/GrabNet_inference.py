import sys
sys.path.append('.')
sys.path.append('..')
from bps_torch.bps import bps_torch
from data.grab_dataloader import build_dataloader, LoadData
from datetime import datetime
from loguru import logger
from models.cvae import gnet_model, PosOriNet_model
from models.model_utils import parms_6D2full
from omegaconf import OmegaConf
from psbody.mesh import Mesh
from psbody.mesh.colors import name_to_rgb
from smplx import SMPLXLayer
from tools.gnet_optim import GNetOptim
from tools.objectmodel import ObjectModel
from tools.utils import LOGGER_DEFAULT_FORMAT, makepath, rotate, to_cpu, to_tensor
from torch import nn
from tqdm import tqdm
from utils.configuration import parse_args
import argparse
import numpy as np
import os
import shutil
import torch
import utils.configuration as config
import wandb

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

        self.body_model = SMPLXLayer(
            model_path=os.path.join(config.smplx_folder, 'smplx'),
            gender='neutral',
            flat_hand_mean=True,
        ).to(self.device)

        self.object_model = ObjectModel().to(self.device)

        # Create the network
        self.network_gnet = gnet_model(use_scene=self.cfg.datasets.use_scene, **cfg.gnet_network.gnet_model).to(self.device)
        self.network_ponet = PosOriNet_model(use_scene=self.cfg.datasets.use_scene, **cfg.ponet_network.ponet_model).to(self.device)
        if self.cfg.datasets.use_scene == 'True':
            self.logger("Conditioning on the scene also...!")

        if cfg.num_gpus > 1:
            self.network_gnet = nn.DataParallel(self.network_gnet)
            self.network_ponet = nn.DataParallel(self.network_ponet)
            self.logger("Training on Multiple GPU's")

        vars_network_gnet = [var[1] for var in self.network_gnet.named_parameters()]
        n_params_gnet = sum(p.numel() for p in vars_network_gnet if p.requires_grad)
        self.logger('Total Trainable Parameters for network is %2.2f M.' % ((n_params_gnet) * 1e-6))
        vars_network_ponet = [var[1] for var in self.network_ponet.named_parameters()]
        n_params_ponet = sum(p.numel() for p in vars_network_ponet if p.requires_grad)
        self.logger('Total Trainable Parameters for network is %2.2f M.' % ((n_params_ponet) * 1e-6))

        self.best_loss = np.inf

        self.epochs_completed = 0
        self.cfg = cfg
        self.network_gnet.cfg = cfg
        self.network_ponet.cfg = cfg

        if cfg.best_model_gnet is not None:
            self._get_network_gnet().load_state_dict(torch.load(cfg.best_model_gnet, map_location=self.device), strict=False)
            self.logger('Restored trained model from %s' % cfg.best_model_gnet)
        if cfg.best_model_ponet is not None:
            self._get_network_ponet().load_state_dict(torch.load(cfg.best_model_ponet, map_location=self.device), strict=False)
            self.logger('Restored trained model from %s' % cfg.best_model_ponet)

        self.bps_torch = bps_torch()

    def load_data(self, cfg, args, inference):

        self.logger('Base dataset_dir is %s' % self.cfg.datasets.dataset_dir)

        ds_name = 'test'        
        self.data_info[ds_name] = {}
        ds_test = LoadData(self.cfg.datasets, split_name = ds_name)
        self.data_info[ds_name]['frame_objs'] = ds_test.frame_objs

        self.data_info['body_betas'] = ds_test.sbj_betas
        self.data_info['obj_verts'] = ds_test.obj_verts
        self.data_info['obj_info'] = ds_test.obj_info
        
        self.ds_test = build_dataloader(ds_test, split='test', cfg=self.cfg.datasets)

        self.bps = ds_test.bps
        self.bps_torch = bps_torch()

    def _get_network_gnet(self):
        return self.network_gnet.module if isinstance(self.network_gnet, torch.nn.DataParallel) else self.network_gnet
    
    def _get_network_ponet(self):
        return self.network_ponet.module if isinstance(self.network_ponet, torch.nn.DataParallel) else self.network_ponet
    
    def forward_pos(self, x):
        if self.is_inference:
            return self.infer_pos(x)

    def infer_pos(self, x):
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
            loc=torch.zeros([bs*self.cfg.n_inf_sample, self.cfg.ponet_network.ponet_model.latentD], requires_grad=False).to(self.device).type(self.dtype),
            scale=torch.ones([bs*self.cfg.n_inf_sample, self.cfg.ponet_network.ponet_model.latentD], requires_grad=False).to(self.device).type(self.dtype))

        z_enc_s = z_enc.rsample()

        # repeat values
        for k, v in dec_x.items():
            dec_x[k] = torch.repeat_interleave(v, self.cfg.n_inf_sample, dim=0)
        dec_x['z'] = z_enc_s

        dec_x = torch.cat([v.reshape(bs*self.cfg.n_inf_sample, -1).to(self.device) for v in dec_x.values()], dim=1)
        # dec_x = torch.cat([v.reshape(bs, -1).to(self.device) for v in dec_x.values()], dim=1)

        if self.cfg.datasets.use_scene == 'True':
            net_output = self.network_ponet.decode(dec_x, dec_x_scene)
        else:
            net_output = self.network_ponet.decode(dec_x)

        # pose, trans = net_output['pose'], net_output['trans']
        trans, orient = net_output['trans'], net_output['orient']

        # rnet_in, cnet_output, m_refnet_params, f_refnet_params = self.prepare_rnet(x, pose, trans)
        # rnet_in, cnet_output, refnet_params = self.prepare_rnet(x, pose, trans)

        results = {}
        results['z_enc'] = {'mean': z_enc.mean, 'std': z_enc.scale}

        ponet_output = net_output


        # cnet_output.update(net_output)
        results['ponet'] = ponet_output
        return results

    def forward(self, x, translation, orient):
        if self.is_inference:
            return self.infer(x, translation, orient)

    def prepare_rnet(self, batch, pose, trans, num_samples):

        d62rot = pose.shape[-1] == 330
        bparams = parms_6D2full(pose, trans, d62rot=d62rot)

        cnet_output = {}
        
        bparams['betas'] = torch.repeat_interleave(batch['betas'], num_samples, dim=0)   # added betas here!!
        
        output = self.body_model(**bparams)
        verts = output.vertices

        cnet_output['verts_full'] = verts
        cnet_output['params'] = bparams

        return cnet_output

    def infer(self, x, translation, orient):
        ##############################################
        bs = x['transl'].shape[0]
        dec_x = {}

        dec_x['betas'] = x['betas']
        dec_x['transl_obj'] = x['transl_obj']
        dec_x['bps_obj'] = x['bps_obj_glob'].norm(dim=-1)

        # scene condition
        if self.cfg.datasets.use_scene == 'True':
            dec_x_scene = {}
            dec_x_scene['bps_scene'] = x['bps_scene_glob'].norm(dim=-1)
            for k, v in dec_x_scene.items():
                dec_x_scene[k] = torch.repeat_interleave(v, self.cfg.n_inf_sample, dim=0)
            dec_x_scene = torch.cat([v.reshape(bs*self.cfg.n_inf_sample, -1).to(self.device) for v in dec_x_scene.values()], dim=1)
        #####################################################
        z_enc = torch.distributions.normal.Normal(
            loc=torch.zeros([bs*self.cfg.n_inf_sample, self.cfg.gnet_network.gnet_model.latentD], requires_grad=False).to(self.device).type(self.dtype),
            scale=torch.ones([bs*self.cfg.n_inf_sample, self.cfg.gnet_network.gnet_model.latentD], requires_grad=False).to(self.device).type(self.dtype))

        z_enc_s = z_enc.rsample()

        # repeat values
        for k, v in dec_x.items():
            dec_x[k] = torch.repeat_interleave(v, self.cfg.n_inf_sample, dim=0)
        dec_x['z'] = z_enc_s

        dec_x = torch.cat([v.reshape(bs*self.cfg.n_inf_sample, -1).to(self.device) for v in dec_x.values()], dim=1)

        if self.cfg.datasets.use_scene == 'True':
            net_output = self.network_gnet.decode(dec_x, dec_x_scene)
        else:
            net_output = self.network_gnet.decode(dec_x)

        pose, trans, orientation = net_output['pose'], net_output['trans'], net_output['orient']
        # print(orientation.shape)
        # exit()
        
        cnet_output = self.prepare_rnet(x, pose, trans, self.cfg.n_inf_sample)

        results = {}
        results['z_enc'] = {'mean': z_enc.mean, 'std': z_enc.scale}

        cnet_output.update(net_output)
        results['cnet'] = cnet_output
        return results
    
    def euler_angles_to_rotation_matrix(self, euler_angles):
        """
        Convert Euler angles to rotation matrix.
        
        Args:
            euler_angles (torch.Tensor): Tensor of shape (batch_size, 3) containing Euler angles.
        
        Returns:
            torch.Tensor: Tensor of shape (batch_size, 9) containing flattened rotation matrices.
        """
        batch_size = euler_angles.shape[0]

        # Split the angles
        x, y, z = euler_angles[:, 0], euler_angles[:, 1], euler_angles[:, 2]

        # Compute cosines and sines of the angles
        cx, cy, cz = torch.cos(x), torch.cos(y), torch.cos(z)
        sx, sy, sz = torch.sin(x), torch.sin(y), torch.sin(z)

        # Rotation matrices for each axis
        rot_x = torch.stack([torch.ones_like(cx), torch.zeros_like(cx), torch.zeros_like(cx),
                            torch.zeros_like(cx), cx, -sx,
                            torch.zeros_like(cx), sx, cx], dim=1).view(batch_size, 3, 3)

        rot_y = torch.stack([cy, torch.zeros_like(cy), sy,
                            torch.zeros_like(cy), torch.ones_like(cy), torch.zeros_like(cy),
                            -sy, torch.zeros_like(cy), cy], dim=1).view(batch_size, 3, 3)

        rot_z = torch.stack([cz, -sz, torch.zeros_like(cz),
                            sz, cz, torch.zeros_like(cz),
                            torch.zeros_like(cz), torch.zeros_like(cz), torch.ones_like(cz)], dim=1).view(batch_size, 3, 3)

        # Combine the rotation matrices
        rot_matrix = torch.matmul(rot_z, torch.matmul(rot_y, rot_x))

        # Reshape to (batch_size, 9)
        rot_matrix = rot_matrix.view(batch_size, -1)
        
        return rot_matrix

    
    def inference_generate(self, gen_samples):
        self.network_ponet.eval()
        self.network_gnet.eval()
        device = self.device

        data = self.ds_test

        # create body model
        sbj_m = self.body_model

        self.refined_scannet_scene = config.refined_scannet_folder
        
        for batch_id, batch in enumerate(tqdm(data)):
            batch_obj_names = batch['obj_name']
            batch_scene_names = batch['scene_id']
            batch_motion_names = batch['motion_id']
            batch.pop('obj_name')
            batch.pop('scene_id')
            batch.pop('motion_id')
            bs = len(batch_obj_names)

            batch = {k:v.to(self.device) for k,v in batch.items()}

            obj_verts = torch.from_numpy(np.array([self.data_info['obj_info'][name]['verts_sample'] for name in batch_obj_names], dtype=np.float32)) # 128, 2048, 3
            obj_verts = torch.repeat_interleave(obj_verts, self.cfg.n_inf_sample, dim=0)  # batchsize*num_samples, 2048, 3

            obj_m = ObjectModel(v_template=obj_verts).to(device)

            fit_smplx = GNetOptim(sbj_model=sbj_m,
                                 obj_model=obj_m,
                                 cfg=self.cfg,
                                 verbose=True)
            
            pos_output = self.forward_pos(batch)

            translation = pos_output['ponet']['trans']
            orientation = pos_output['ponet']['orient']
            # print(translation)

            orient = self.euler_angles_to_rotation_matrix(orientation)
            # print(orient.shape)

            net_output = self.forward(batch, translation, orient)

            optim_output = fit_smplx.fitting(batch, net_output, self.cfg.n_inf_sample)

            for en_ind, jj in enumerate(range(0, optim_output['cnet_verts'].shape[0], self.cfg.n_inf_sample)):
                sc_n = batch_scene_names[en_ind]
                mo_n = batch_motion_names[en_ind]
                obj_name = batch_obj_names[en_ind]
                grasp_meshes_path = os.path.join(self.cfg.results_base_dir, f'{sc_n}_{mo_n}_{obj_name}_grasp_{en_ind}')
                
                cors = optim_output['cnet_verts'][jj:jj+self.cfg.n_inf_sample+1]
                refs = optim_output['opt_verts'][jj:jj+self.cfg.n_inf_sample+1]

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

def inference():
    instructions = 'Inference of GrabNet model'
    print(instructions)

    parser = argparse.ArgumentParser(description='GrabNet-Inference')

    parser.add_argument('--work-dir',
                        default="../goal/Grab",
                        type=str,
                        help='The path to the folder to save results')

    parser.add_argument('--grab-path',
                        default="../data/motion/align_walk_grasp_scene/",
                        type=str,
                        help='The path to the folder that contains GRAB data')
    
    parser.add_argument('--smplx-path',
                        default="../data/models_smplx_v1_1",
                        type=str,
                        help='The path to the folder containing SMPL-X model downloaded from the website')

    parser.add_argument('--gnet-model-path',
                        default="../goal/models/GNet_model.pt",
                        # default="../goal/GNet_testing/snapshots/E001_model.pt",
                        # default="../goal/E072_model.pt",
                        type=str,
                        help='The path to GNet model')
    
    parser.add_argument('--ponet-model-path',
                        default="../goal/PosOri/test_PosNet__wscene_lr0.001/snapshots/E026_model.pt",
                        type=str,
                        help='The path to GNet model')
    
    parser.add_argument('--save_dir',
                        default="../goal/Grab/new_trans",
                        type=str,
                        help='results save dir')

    parser.add_argument('--expr-id', default=None, type=str,
                        help='Training ID')
    
    cmd_args = parser.parse_args()

    if cmd_args.expr_id is None:
        cfg_path = './configs/GrabNet_orig.yaml'
        cfg = OmegaConf.load(cfg_path)
        cfg.best_model_gnet = cmd_args.gnet_model_path
        cfg.best_model_ponet = cmd_args.ponet_model_path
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
    
    cfg.batch_size = 1

    # my knobs
    cfg.datasets.use_scene = 'True'
    cfg.losses.pen_voxel_resolution = 25
    cfg.optim.lr = 0.001

    gen_samples = 10
    cfg.datasets.batch_size = 128

    # parse input arguments
    args = parse_args([])  # shared defaults only; this script's own flags are parsed above

    tester = Trainer(cfg=cfg, args=args, inference=True)
    tester.inference_generate(gen_samples)

if __name__ == '__main__':
    inference()