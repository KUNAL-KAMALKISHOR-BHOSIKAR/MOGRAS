r"""
Main file: Given an object, perform search for body-translation, body-orientation, latent (z) of VPoser & latent (w) of GrabNet that can minimize loss.
This is set up for obstacles in GRAB frame-of-reference (converted from Habitat environment).

NOTE:
- Results are saved in GRAB frame-of-reference.
- See visualization of data and results together in `notebooks/viz_results.ipynb`

CUDA_VISIBLE_DEVICES=0 python run.py \
--obj_name stapler \
--receptacle_name receptacle_aabb_TvStnd1_Top3_frl_apartment_tvstand \
--ornt_name all \
--index 0 \
--gender 'female'
"""
from flex.tools.utils import load_obj_verts, replace_topk, aa2rotmat, rotmat2aa, recompose_angle, euler_torch, point2point_signed, local2global
from flex.pretrained_models.loader_grabnet import Trainer as RHGrasp_Loader
from flex.pretrained_models.loader_vposer import Trainer as VPoser_Loader
from flex.tto.inf_opt import optimize_findz
from flex.tools.config import Config
from flex.tools.o3d_wrapper import Mesho3d

from bps_torch.bps import bps_torch
from omegaconf import OmegaConf
from datetime import datetime
# from psbody.mesh import Mesh
from scipy.spatial.transform import Rotation
import torch.optim as optim
import open3d as o3d
import numpy as np
import trimesh
import argparse
import torch
import time
import math
import os
import smplx
import mano


import random
random.seed(12345)


# =============Main classes====================================================================
class Optimize(RHGrasp_Loader, VPoser_Loader):

    def __init__(self, cfg_vp, cfg_rh):
        RHGrasp_Loader.__init__(self, cfg_rh)  # this sets the variable(s): self.coarse_net, self.refine_net
        VPoser_Loader.__init__(self, cfg_vp)   # this sets the variable(s): self.mime_net
        self.device = f'cuda:{cfg_vp.cuda_id}'
        self.cfg = OmegaConf.structured({**cfg_rh, **cfg_vp})


    def get_obstacle_info(self, obstacles_dict):
       """
       From obstacle_list with obstacle name, position and orientation, get vertices and normals from Mesh.

       :param obstacles_dict        (dict) with keys containing obstacle names and values list of [verts, faces]

       :return obstacles_info       (list) containing dicts with keys ['o_verts', 'o_faces'] - each a torch.Tensor.
       """
       obstacles_info = []
       for _, [verts, faces] in obstacles_dict.items():
            obj_verts = torch.from_numpy(verts.astype('float32'))  # (N, 3)
            obj_faces = torch.LongTensor(faces.astype('float32'))  # (F, 3)
            obstacles_info.append({'o_verts': obj_verts, 'o_faces': obj_faces})
       return obstacles_info


    def perform_optim(self, transl_motion_last, body_betas, z_init, transl_init, global_orient_init, w_init, a_init, obstacles_dict,
                      obj_bps, object_mesh, obj_transl, obj_global_orient, obj_name,
                      model_name='flex'):
        """
        Main controller for optimization across 4 parameters.

        :param z_init                (torch.Tensor) -- size (b, 32) on device
        :param transl_init           (torch.Tensor) -- size (b, 3) on device
        :param global_orient_init    (torch.Tensor) -- size (b, 3) on device
        :param w_init                (torch.Tensor) -- size (b, 16) on device
        :param a_init                (torch.Tensor) -- size (b, 3) on device
        :param obstacles_dict        (dict) with keys containing obstacle names and values list of [verts, faces]
        :param obj_bps               (torch.Tensor) -- size (1, 4096) object bps representation for grasping object
        :param obj_transl            (torch.Tensor) -- size (1, 3) object translation for grasping object
        :param obj_global_orient     (torch.Tensor) -- size (1, 3) object global orientation for grasping object
        :param model_name            (str) -- Model class. Either 'flex' or 'latent'

        :return curr_res             (dict) of ['pose_init', 'transl_init',  'global_orient_init', 'pose_final', 'transl_final', 'global_orient_final', 'rh_verts, 'loss_dict', 'losses']
        """
        bs = self.cfg.batch_size
        pose_init = self.mime_net.decode(z_init)['pose_body'].reshape(bs, -1).detach().cpu()  # save for return

        # Save obstacle info (vertices, normals) required for loss computation.
        obstacles_info = self.get_obstacle_info(obstacles_dict)

        # Define if optimization is over transl and/or global orient.
        extras = {'obj_transl': obj_transl, 'obj_global_orient': obj_global_orient,
                  'obstacles_info': obstacles_info, 'obj_name': obj_name,
                  'object_mesh': object_mesh, 'bps_obj': obj_bps, 'transl_motion_last': transl_motion_last, 
                  'body_betas': body_betas}

        # Body model.
        # import mano, smplx
        # sbj_m = smplx.create(model_path=self.cfg.smplx_dir,
        #                           model_type='smplx',
        #                           gender=self.cfg.gender,
        #                           use_pca=False,
        #                           flat_hand_mean=True,
        #                           batch_size=self.cfg.batch_size).to(self.device).eval()
        # # Hand model.
        # rh_m = mano.load(model_path=self.cfg.mano_dir,
        #                       is_right=True,
        #                       model_type='mano',
        #                       gender=self.cfg.gender,
        #                       num_pca_comps=45,
        #                       flat_hand_mean=True,
        #                       batch_size=self.cfg.batch_size).to(self.device).eval()

        # # (*) Adapt model to this example.
        # out_optim = optimize_findz(
        #                     cfg=self.cfg,
        #                     gan_body=self.mime_net,
        #                     gan_rh=[self.coarse_net, self.refine_net],
        #                     sbj_m=sbj_m,
        #                     rh_m=rh_m,
        #                     z_init=z_init,
        #                     transl_init=transl_init,
        #                     global_orient_init=global_orient_init,
        #                     w_init=w_init,
        #                     a_init=a_init,
        #                     num_iterations=self.cfg.n_iter,
        #                     display=True,
        #                     extras=extras,
        #                     model_name=model_name
        #                 )

        out_optim = optimize_findz(
                            cfg=self.cfg,
                            gan_body=self.mime_net,
                            gan_rh=[self.coarse_net, self.refine_net],
                            z_init=z_init,
                            transl_init=transl_init,
                            global_orient_init=global_orient_init,
                            w_init=w_init,
                            a_init=a_init,
                            num_iterations=self.cfg.n_iter,
                            display=True,
                            extras=extras,
                            model_name=model_name
                        )

        dout, loss_dict, losses = out_optim
        dout = {k: dout[k].detach() for k in dout.keys()}

        # Return loss and result dict.
        curr_res = {'pose_init': pose_init,          'transl_init': transl_init,     'global_orient_init': global_orient_init,
                    'pose_final': dout['pose_body'], 'transl_final': dout['transl'], 'global_orient_final': dout['global_orient'],
                    'rh_pose': dout['right_hand_pose'], 'r_rh_transl': dout['r_hand_transl'], 'r_rh_global_orient': dout['r_hand_global_orient'],
                    'rh_verts': dout['rh_verts'], 'z_final': dout['z'], 'human_vertices': dout['human_vertices'],
                    'rh_verts_coarse': dout['rh_verts_coarse'], 'c_hand_pose': dout['c_hand_pose'], 'c_hand_transl': dout['c_hand_transl'], 
                    'c_hand_global_orient': dout['c_hand_global_orient'], 'rh_info_R': dout['rh_info_R'], 'rh_info_t': dout['rh_info_t']}
        curr_res = {k: v.detach().cpu() for k,v in curr_res.items()}
        curr_res['loss_dict'] = loss_dict
        curr_res['losses'] = losses  # NOTE: losses is a dict of lists.

        return curr_res


    def displace(self, obj, test_pose, bs, object_mesh):
        """
        Given a new test-pose, displace the object.

        :param obj                  (str)
        :param test_pose            (list)
        :param bs                   (int)
        :param object_mesh          (list) -- [obj_verts, obj_faces] loaded directly from Mesh file

        :return bps_object          (torch.Tensor on device) -- (bs, 4096)     - bps representation of object in distribution for grasping (useful for GrabNet, not penetration losses)
        :return bps_object_verts    (torch.Tensor on device) -- (bs, 10000, 3) - vertex subset corresponding to above BPS representation   (useful for GrabNet, not penetration losses)
        :return rand_rotdeg         (torch.Tensor on device) -- (bs, 3)        - random rotation degrees applied to get BPS
        """
        # Displacement - Move object in a new translation & orientation (GRAB frame-of-reference).
        din = {}
        din['obj_tran'] = test_pose[0].to(self.device)
        din['obj_glob'] = test_pose[1].to(self.device)

        # Load object verts, bps, etc from the same distribution as training (random rotation).
        rand_rotdeg = torch.rand([bs, 3]) * 360                                                                 # (bs, 3)
        rnd_rotmat = euler_torch(rand_rotdeg)                                                                   # (bs, 3, 3)
        bps_object_verts, _ = load_obj_verts(rnd_rotmat, object_mesh)
        bps_object_verts = bps_object_verts.to(self.device)                                                     # (bs, 10000, 3)
        bps = bps_torch(custom_basis = torch.from_numpy(np.load(self.cfg.bps_pth)['basis']).to(self.device), device=self.device)
        bps_object = bps.encode(bps_object_verts, feature_type='dists')['dists']                                # (bs, 4096)
        rand_rotdeg = rand_rotdeg.to(self.device)

        # Return.
        return bps_object, bps_object_verts, rand_rotdeg


    def get_inits(self, test_pose, obj_bps, bs):
        """
        :param test_pose      (list) of 2 torch.Tensors of size (1,3) & (1,3) for transl and global_orient of object respectively
        :param obj_bps        (torch.Tensor) -- (bs, 4096)     - bps representation of object in distribution for grasping (useful for GrabNet, not penetration losses)
        :param bs             (int) - batch size - product of number of initializations for each variable

        :return t_inits       (torch.Tensor) on device (bs, 3)
        :return g_inits       (torch.Tensor) on device (bs, 3)
        :return z_inits       (torch.Tensor) on device (bs, 32)
        :return w_inits       (torch.Tensor) on device (bs, 16)
        """
        t_inits = (test_pose[0] + torch.rand(bs, 3) * 0.5).to(self.device)
        z_inits = torch.zeros(bs, 32).to(self.device)
        g_inits = recompose_angle(torch.rand(bs) * math.pi, torch.zeros(bs), torch.ones(bs) * 1.5, 'aa').to(self.device)
        w_inits = self.coarse_net.sample_poses(obj_bps, seed=12345)['z']
        return t_inits, g_inits, z_inits, w_inits


    def optimize(self, object_mesh, test_pose, transl_motion_last, body_betas, obj_name, obstacles_dict, bs=1, model_name='flex'):
        """Given an object, perform grid search to optimize over 4 variables: pelvis translation, pelvis global orientation, body pose and latent (z) of VPoser.
        Save the top-k results which have the lowest loss based on constraints specified in loss function in `optimize_findz`.

        :param obj_name       (str)
        :param test_pose      (list) of 2 torch.Tensors of size (1,3) & (1,3) for transl and global_orient of object respectively
        :param obstacles_dict (dict) with keys containing obstacle names and values list of [verts, faces]
        :param bs             (int) - batch size
        :param model_name     (str) - model class. Either 'flex' or 'latent'

        :return results       (dict) - keys ['pose_init', 'transl_init', 'global_orient_init', 'pose_final', 'transl_final', 'global_orient_final', 'rh_verts', 'loss_dict', 'losses']
                                       where each is a tensor of size (topk, ..) except `loss_dict` which is itself a dict of detailed losses.
        """
        # (*) Set generative model(s) to eval mode.
        self.mime_net.eval()
        self.coarse_net.eval()
        self.refine_net.eval()

        # object_mesh = Mesh(filename=os.path.join(self.cfg.obj_meshes_dir, obj_name + '.ply'), vscale=1.)
        # object_mesh.reset_normals()
        # object_mesh = trimesh.load(os.path.join(self.cfg.obj_meshes_dir, obj_name + '.ply'), process=False)
        object_mesh = [object_mesh.vertices, object_mesh.faces]

        # (*) Setup (heuristic) initialization for optimization parameters.
        obj_bps, _, a_inits = self.displace(obj_name, test_pose, bs, object_mesh)
        # NOTE: for above
        #   - a_inits stores the random rotation that we used to get obj_bps.
        #   - We will use a_inits later to tranform the predicted hand pose back in the correct coordinate system
        if not os.path.exists("./dataset/flex/inits/t_inits.npy"):
            print("not exits")
            os.makedirs("./dataset/flex/inits", exist_ok=True)
            t_inits, g_inits, z_inits, w_inits = self.get_inits(test_pose, obj_bps, bs)
            np.save("./dataset/flex/inits/t_inits.npy", t_inits.detach().cpu().numpy())
            np.save("./dataset/flex/inits/g_inits.npy", g_inits.detach().cpu().numpy())
            np.save("./dataset/flex/inits/z_inits.npy", z_inits.detach().cpu().numpy())
            np.save("./dataset/flex/inits/w_inits.npy", w_inits.detach().cpu().numpy())
        else:
            print("exits")
            t_inits = torch.from_numpy(np.load("./dataset/flex/inits/t_inits.npy")).to(self.device)
            g_inits = torch.from_numpy(np.load("./dataset/flex/inits/g_inits.npy")).to(self.device)
            z_inits = torch.from_numpy(np.load("./dataset/flex/inits/z_inits.npy")).to(self.device)
            w_inits = torch.from_numpy(np.load("./dataset/flex/inits/w_inits.npy")).to(self.device)
            
        # (*) Perform main optimization for 4 initializations.
        start_time = time.time()
        obj_transl, obj_global_orient = test_pose[0].to(self.device), test_pose[1].to(self.device)
        transl_motion_last = torch.Tensor(transl_motion_last).to(self.device)
        body_betas = torch.Tensor(body_betas).to(self.device)
        curr_res = self.perform_optim(transl_motion_last, body_betas, z_inits, t_inits, g_inits, w_inits, a_inits,
                                      obstacles_dict, obj_bps, object_mesh,
                                      obj_transl, obj_global_orient, obj_name, model_name)

        # (*) Save topk results.
        results = replace_topk(curr_res, self.cfg.topk)
        print("--- %s seconds ---" % (time.time() - start_time))

        return results


def gen_grab_pose(object_mesh, body_betas, transl_grab, orient_grab, transl_motion_last, scene_recept, cuda_id, scene_id, object_id, save_pth, obj_name="cup", exp_cfg='dataset/flex/configs/flex.yaml',
                  rh_cfg='dataset/flex/configs/rh.yaml', gender='neutral'):
    # === Add command line arguments.
    # parsering = argparse.ArgumentParser(description='Test-Time Optimization for Full-Body Human Pose Search')
    # parser.add_argument('--cuda_id', default=cuda_id, type=int)
    # parser.add_argument('--exp_cfg', default='flex/configs/flex.yaml', type=str, help='The default config path for this project.')
    # parser.add_argument('--rh_cfg', default='flex/configs/rh.yaml', type=str, help='The default config path for right-hand grasping model.')
    # parser.add_argument('--gender', default=gender, type=str, help='The gender for which the visualization should be generated.')
    # parser.add_argument('--save_pth', default=save_path, type=str, help='The path where to save the result.')
    # parser.add_argument('--obj_name', type=str, help='Name of the object.')
    # parser.add_argument('--receptacle_name', type=str, help='Name of the receptacle.')
    # parser.add_argument('--ornt_name', type=str, help='Orientation -- all or up.')
    # parser.add_argument('--index', default=0, type=int, help='0/1/2')
    # argss = parsering.parse_args()
    # print(argss)

    # === Configuration.
    cfg_vp = OmegaConf.structured(Config)                   # Load base config
    cfg_yaml = OmegaConf.load(exp_cfg)    # Load yaml config
    cfg_rh = OmegaConf.load(rh_cfg)       # Create config for right-hand model
    # Extract excess variables from args.
    cfg_rh.cuda_id = cuda_id
    # obj_name = vars(args).pop('obj_name')
    # receptacle_name = vars(args).pop('receptacle_name')
    receptacle_name = "table"
    # ornt_name = vars(args).pop('ornt_name')
    ornt_name = "all"
    index = 0
    # index = vars(args).pop('index')
    # Combine base, yaml and cmd configs to get final vposer config
    cfg_vp = OmegaConf.merge(cfg_vp, cfg_yaml, {"cuda_id": cuda_id})
    # Overwrite with excess as required.
    cfg_rh.batch_size = cfg_vp.bs
    cfg_vp.gender = gender

    # === Check if already computed.
    print(f'-------- Processing OBJ: {obj_name}, RECEPT: {receptacle_name}, GENDER: {cfg_vp.gender} -------------')
    # path_save = f'{save_pth}/{obj_name}/{receptacle_name}/{ornt_name}_{index}.npz'
    # if os.path.exists(path_save):
        # print(f'Already computed for {path_save}')
        # return
    # os.makedirs(f'{save_pth}/{obj_name}/{receptacle_name}', exist_ok=True)

    # === Main optimization instance.
    tto = Optimize(cfg_rh=cfg_rh, cfg_vp=cfg_vp)

    # === Load saved data from file.
    # recept_dict = dict(np.load('data/replicagrasp/receptacles.npz', allow_pickle=1))
    # dset_info_dict = dict(np.load('data/replicagrasp/dset_info.npz', allow_pickle=1))
    
    # orient_grab = Rotation.from_euler('XYZ', angles=np.array([-90, 0, 0]), degrees=True).as_matrix()
    pose = [torch.Tensor(transl_grab), rotmat2aa(torch.Tensor(orient_grab).reshape(1,1,1,9)).reshape(1,3)]
    
    scene_recept = Mesho3d(v=scene_recept.vertices, f=scene_recept.faces)
    # os.makedirs(os.path.join(save_pth, str(scene_id), str(object_id)), exist_ok=True)
    # scene_recept.write_obj(os.path.join(save_pth, str(scene_id), str(object_id), "recept.obj"))
    scene_recept = scene_recept.m.simplify_quadric_decimation(target_number_of_triangles=1000)
    recept_v = np.asarray(scene_recept.vertices)
    recept_f = np.asarray(scene_recept.triangles)
    
    obstacles_dict = {receptacle_name: [recept_v, recept_f]}

    # === Run search given an input object, it's pose and obstacles info.
    res = tto.optimize(object_mesh=object_mesh, test_pose=pose, transl_motion_last=transl_motion_last, body_betas=body_betas,
                       obj_name=obj_name, obstacles_dict=obstacles_dict, bs=cfg_vp.bs, model_name=cfg_vp.model_name)
    final_results = []
    for i in range(cfg_vp.topk):
        final_results.append({
            'human_vertices': res['human_vertices'][i].detach().cpu().numpy(),
            'pose': res['pose_final'][i].reshape(21, 3).detach().cpu().numpy(),
            'transl': res['transl_final'][i].detach().cpu().numpy(),
            # 'global_orient': aa2rotmat(res['global_orient_final'])[i].view(3, 3).detach().cpu().numpy(),
            'global_orient': res['global_orient_final'][i].detach().cpu().numpy(),
            'rh_pose': res['rh_pose'][i].reshape(15, 3).detach().cpu().numpy(),
            'r_rh_transl': res['r_rh_transl'][i].detach().cpu().numpy(),
            'r_rh_global_orient': res['r_rh_global_orient'][i].detach().cpu().numpy(),
            'rh_verts': res['rh_verts'][i].detach().cpu().numpy(),
            'rh_verts_coarse': res['rh_verts_coarse'][i].detach().cpu().numpy(),
            'c_hand_pose': res['c_hand_pose'][i].detach().cpu().numpy(),
            'c_hand_transl': res['c_hand_transl'][i].detach().cpu().numpy(),
            'c_hand_global_orient': res['c_hand_global_orient'][i].detach().cpu().numpy(),
            'rh_info_R': res['rh_info_R'][i],
            'rh_info_t': res['rh_info_t'][i],
            'z_final': res['z_final'][i].detach().cpu().numpy(),
        })


    # # === Save results.
    def get_sbj(res):
        # ---- (*) BODY
        sbj_m_dash = smplx.create(model_path=cfg_vp.smplx_dir,
                            model_type='smplx',
                            gender='neutral',
                            # num_pca_comps=np.array(24),
                            batch_size=1).to('cpu').eval()
        return res['human_vertices'], sbj_m_dash.faces
    
    def get_rh(res):
        # ---- (*) RHAND
        rh_m_dash = mano.load(model_path=cfg_vp.mano_dir,
                        is_right=True,
                        model_type='mano',
                        gender='neutral',
                        num_pca_comps=45,
                        flat_hand_mean=True,
                        batch_size=1).to('cpu').eval()
        return res['rh_verts'].reshape(-1, 3), res['rh_verts_coarse'].reshape(-1, 3), rh_m_dash.faces

    vs, fs = get_sbj(final_results[0])
    rh_v, rh_v_coarse, rh_f = get_rh(final_results[0])
    
    os.makedirs(save_pth, exist_ok=True)
    # Mesho3d(v=vs, f=fs).write_obj(os.path.join(save_pth, str(scene_id), str(object_id), str(0)+".obj"))
    # Mesho3d(v=rh_v, f=rh_f).write_obj(os.path.join(save_pth, str(scene_id), str(object_id), str(0)+"_hand.obj"))

    ####### Object Penetration Refinement #######################################################
    device = f'cuda:{cfg_vp.cuda_id}'

    rh_m = mano.load(model_path=cfg_vp.mano_dir,
                    is_right=True,
                    model_type='mano',
                    gender='neutral',
                    num_pca_comps=45,
                    flat_hand_mean=True,
                    batch_size=1).to(device)

    r_rh_params = {
        'global_orient'     : torch.from_numpy(final_results[0]['r_rh_global_orient']).reshape(1, -1).clone().to(device),
        'hand_pose'         : torch.from_numpy(final_results[0]['rh_pose']).reshape(1, -1).clone().to(device),
        'transl'            : torch.from_numpy(final_results[0]['r_rh_transl']).reshape(1, -1).clone().to(device),
        }
    
    r_rh_opt_params = {
        'global_orient'     : torch.from_numpy(final_results[0]['r_rh_global_orient']).reshape(1, -1).clone().to(device).requires_grad_(),
        'hand_pose'         : torch.from_numpy(final_results[0]['rh_pose']).reshape(1, -1).clone().to(device).requires_grad_(),
        'transl'            : torch.from_numpy(final_results[0]['r_rh_transl']).reshape(1, -1).clone().to(device).requires_grad_(),
        }
    
    hand_info_R, hand_info_t = final_results[0]['rh_info_R'][None].to(device), final_results[0]['rh_info_t'][None].to(device)


    #  Rotating and Translating the grab object with given rotmat and transl
    grab_obj_verts = torch.Tensor(object_mesh.vertices)[None]
    obj_R = torch.Tensor(orient_grab)[None]
    obj_t = torch.Tensor(transl_grab)[None]
    obj_verts_transformed = local2global(grab_obj_verts, obj_R, obj_t).numpy()[0]


    def remove_obj_penetration(params, opt_params, rh_m):

        opt_s2 = optim.Adam([opt_params[k] for k in ['global_orient', 'transl', 'hand_pose']], lr=5e-3)

        LossL1 = torch.nn.L1Loss(reduction='mean')
        LossL2 = torch.nn.MSELoss(reduction='mean')

        mesho = o3d.geometry.TriangleMesh()
        mesho.vertices = o3d.utility.Vector3dVector(obj_verts_transformed)
        mesho.triangles = o3d.utility.Vector3iVector(object_mesh.faces)
        mesho.compute_vertex_normals()
        o_normals = np.asarray(mesho.vertex_normals)
        o_normals  = torch.tensor(o_normals).to(torch.float32).to(device).view(-1, obj_verts_transformed.shape[0], 3)
        obj_verts = torch.tensor(obj_verts_transformed).clone()[None].to(device)

        rh_m = rh_m.train()
        for itr in range(100):
            opt_s2.zero_grad()
            verts = rh_m(**opt_params)
            verts = local2global(verts.vertices, hand_info_R, hand_info_t)

            # compute normal
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(verts.detach().cpu().numpy()[0])
            mesh.triangles = o3d.utility.Vector3iVector(rh_m.faces)
            mesh.compute_vertex_normals()
            normals = np.asarray(mesh.vertex_normals)
            rh_normals = torch.tensor(normals).to(torch.float32).to(device).view(-1, 778, 3)
        
            o2h_signed, h2o_signed = point2point_signed(verts.float(), obj_verts.float(), rh_normals, o_normals)
            v_collision = torch.zeros([1, h2o_signed.size(1)]).to(device)
            v_dist_neg = h2o_signed < 0
            # v_dist_pos = h2o_signed >= 0
            v_collision[v_dist_neg] = 10 # large weight for penetration

            w = torch.zeros([1, o2h_signed.size(1)]).to(device)
            w_dist = (o2h_signed < 0.01) * (o2h_signed > 0)
            w_dist_neg = o2h_signed < 0
            w[w_dist] = 0 # small weight for far away vertices
            w[w_dist_neg] = 20 # large weight for penetration

            h_collision = 1 * torch.mean(torch.einsum('ij,ij->ij', torch.abs(h2o_signed), v_collision))  # keep it
            loss_dist_o = 1 * torch.mean(torch.einsum('ij,ij->ij', torch.abs(o2h_signed), w)) #

            losses = {'h_collision': h_collision,
                    'loss_dist_o': loss_dist_o}

            # pullit = (0.005*torch.tanh(h2o_signed[v_dist_pos]/0.005)**2).sum()
            # pushit = (1.0*torch.tanh(h2o_signed[v_dist_neg]/0.04)**2).sum()
            # losses = {'push': pushit,
            #         'pull': pullit}
            
            hand_loss = {k: LossL2(params[k].detach().reshape(-1), opt_params[k].reshape(-1)) for k in ['global_orient']}
            hand_loss['right_hand_pose'] = .3*LossL2(params['hand_pose'].detach().reshape(-1), opt_params['hand_pose'].reshape(-1))
            hand_loss['transl'] = LossL1(opt_params['transl'], params['transl'].detach())

            losses.update(hand_loss)

            loss_total = torch.sum(torch.stack([torch.mean(v) for v in losses.values()]))
            losses['loss_total'] = loss_total

            losses['loss_total'].backward(retain_graph=True)
            opt_s2.step()
            if itr % 50 == 0:
                ext_msg = ' | '.join(['%s = %.2e' % (k, v) for k, v in losses.items() if k != 'loss_total'])
                print(f'Iter:{itr:04d} - Total Loss: {losses["loss_total"]:02e} | [{ext_msg}]')

        
        opt_results = {k:v.detach() for k,v in opt_params.items()}
        rh_m = rh_m.eval()
        with torch.no_grad():
            output = rh_m(**opt_results)
        handv_ref = local2global(output.vertices, hand_info_R, hand_info_t)

        return handv_ref, opt_results

    r_removpen_verts, r_removpen_opt_results = remove_obj_penetration(r_rh_params, r_rh_opt_params, rh_m)
    
    # Mesho3d(v=r_removpen_verts[0].cpu().numpy(), f=rh_m.faces).write_obj(os.path.join(save_pth, str(scene_id), str(object_id), str(0)+"_hand_rempen.obj"))


    ####### Match Whole Body Hand to Right Hand #######################################################

    # params got from flex
    coarse_params = {
        'betas'             : torch.from_numpy(body_betas).reshape(1, -1).clone().to(device),
        'global_orient'     : torch.from_numpy(final_results[0]['global_orient']).reshape(1, -1).clone().to(device),
        'body_pose'         : torch.from_numpy(final_results[0]['pose']).reshape(1, -1).clone().to(device),
        'right_hand_pose'   : torch.from_numpy(final_results[0]['rh_pose']).reshape(1, -1).clone().to(device),
        'transl'            : torch.from_numpy(final_results[0]['transl']).reshape(1, -1).clone().to(device),
        }

    # setting params for optimization
    opt_params = {
        'betas'             : torch.from_numpy(body_betas).reshape(1, -1).clone().to(device),
        'global_orient'     : torch.from_numpy(final_results[0]['global_orient']).reshape(1, -1).clone().to(device).requires_grad_(),
        'body_pose'         : torch.from_numpy(final_results[0]['pose']).reshape(1, -1).clone().to(device).requires_grad_(),
        'right_hand_pose'   : torch.from_numpy(final_results[0]['rh_pose']).reshape(1, -1).clone().to(device).requires_grad_(),
        'transl'            : torch.from_numpy(final_results[0]['transl']).reshape(1, -1).clone().to(device).requires_grad_(),
        }

    body_model = smplx.create(model_path=cfg_vp.smplx_dir,
                            model_type='smplx',
                            gender='neutral',
                            num_betas=body_betas.shape[0],
                            use_pca=False,
                            create_global_orient=True,
                            create_body_pose=True,
                            create_betas=True,
                            create_left_hand_pose=True,
                            create_right_hand_pose=True,
                            create_expression=True,
                            create_jaw_pose=True,
                            create_leye_pose=True,
                            create_reye_pose=True,
                            create_transl=True,
                            flat_hand_mean=True,
                            batch_size=1
                            ).to(device)
    
    def match_wholebody_hand(coarse_params, opt_params, body_model, hand_verts):
        
        verts_ids = torch.tensor(np.load(cfg_vp.verts_sampled))     # sampled verts indices from human body (400)
        rhand_idx = torch.tensor(np.load(cfg_vp.rh2smplx_idx))      # mano right hand indices from human body (778)
        rh_ids_sampled = torch.tensor(np.where([id in rhand_idx for id in verts_ids])[0]).to(torch.long)

        mano2smplx_ind_map, smplx2mano_ind_map = {}, {}
        for ind in range(rhand_idx.shape[0]):
            mano2smplx_ind_map[ind] = int(rhand_idx[ind])           # indices correspondence from mano right hand to smplx
            smplx2mano_ind_map[int(rhand_idx[ind].numpy())] = ind
        
        mano_sampled_indx = []
        for id in verts_ids:
            if id in rhand_idx:
                mano_sampled_indx.append(smplx2mano_ind_map[int(id)])
        mano_sampled_indx = np.array(mano_sampled_indx)

        opt_s3 = optim.Adam([opt_params[k] for k in ['global_orient', 'transl', 'body_pose', 'right_hand_pose']], lr=5e-3)

        LossL1 = torch.nn.L1Loss(reduction='mean')
        LossL2 = torch.nn.MSELoss(reduction='mean')
        
        bps = bps_torch()
        obj_verts = torch.tensor(obj_verts_transformed).to(device)                           # object verts (vs, 3)
        rh_verts_sampled = hand_verts[0][mano_sampled_indx].clone()[None].to(device)   # sampled verts from rhand (99, 3)
        rh2obj = bps.encode(x=obj_verts,
                                feature_type=['deltas'],
                                custom_basis=rh_verts_sampled)['deltas']                    # deltas from rh_verts_sampled to obj_verts (99, 3)
        rh2obj_w = torch.exp(-5 * rh2obj.norm(dim=-1, keepdim=True))
        
        body_model = body_model.train()
        for itr in range(200):
            opt_s3.zero_grad()

            output = body_model(**opt_params, return_full_pose = True)
            verts = output.vertices
            bodyrh_verts_sampled = verts[:,verts_ids[rh_ids_sampled]]                       # sampled verts from body rhand (99, 3)
            bodyrh2obj = bps.encode(x=obj_verts,
                                    feature_type=['deltas'],
                                    custom_basis=bodyrh_verts_sampled)['deltas']            # deltas from bodyrh_verts_sampled to obj_verts (99, 3)
            
            head_front, head_back = verts[0, 8970], verts[0, 8973]
            vec_head, vec_obj = head_front - head_back, torch.tensor(transl_grab).clone().to(device) - head_back
            vec_head, vec_obj = vec_head/(torch.norm(vec_head)+1e-4), vec_obj/(torch.norm(vec_obj)+1e-4)

            losses = {
                    "dist_rh2obj": 2*LossL1(bodyrh2obj, rh2obj),
                    # "dist_rh2obj": 2*LossL1(rh2obj_w*bodyrh2obj, rh2obj_w*rh2obj),
                    "gaze": 0.1 * LossL1(vec_obj.detach(), vec_head),
                }
            body_loss = {k: LossL2(coarse_params[k].detach().reshape(-1), opt_params[k].reshape(-1)) for k in ['global_orient', 'body_pose']}
            body_loss['right_hand_pose'] = .3*LossL2(coarse_params['right_hand_pose'].detach().reshape(-1), opt_params['right_hand_pose'].reshape(-1))
            body_loss['transl'] = LossL1(opt_params['transl'], coarse_params['transl'].detach())
            
            losses.update(body_loss)

            loss_total = torch.sum(torch.stack([torch.mean(v) for v in losses.values()]))
            losses['loss_total'] = loss_total

            losses['loss_total'].backward(retain_graph=True)
            opt_s3.step()
            if itr % 50 == 0:
                ext_msg = ' | '.join(['%s = %.2e' % (k, v) for k, v in losses.items() if k != 'loss_total'])
                print(f'Iter:{itr:04d} - Total Loss: {losses["loss_total"]:02e} | [{ext_msg}]')

        opt_results = {k:v.detach() for k,v in opt_params.items()}
        body_model = body_model.eval()
        with torch.no_grad():
            output = body_model(**opt_results, return_full_pose = True)
        
        return output, opt_results

    r_fullbody_refine_verts, r_fullbody_opt_results = match_wholebody_hand(coarse_params, opt_params, body_model, hand_verts=r_removpen_verts)

    # Mesho3d(v=r_fullbody_refine_verts.vertices[0].cpu().numpy(), f=fs).write_obj(os.path.join(save_pth, str(scene_id), str(object_id), str(0)+"_r_refined.obj"))

    return_results = {}
    return_results['body_pose'] = r_fullbody_opt_results['body_pose'][0].reshape(-1, 3).detach().cpu().numpy()
    return_results['global_orient'] = r_fullbody_opt_results['global_orient'][0].detach().cpu().numpy()
    return_results['transl'] = r_fullbody_opt_results['transl'][0].detach().cpu().numpy()
    return_results['right_hand_pose'] = r_fullbody_opt_results['right_hand_pose'][0].reshape(-1, 3).detach().cpu().numpy()
    
    return return_results
