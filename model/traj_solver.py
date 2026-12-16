from collections import defaultdict
import os
from typing import Any, Tuple
import time
import numpy as np
from tqdm import tqdm
import json
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model.models import TrajectoryCondNet, TrajectoryModel
from utils.utilities import Console
from utils.visualization import render_attention, frame2video, render_reconstructed_motion_in_scene, render_sample_k_motion_in_scene
import utils.configuration as config
import trimesh
from utils.model_utils import GeometryTransformer
# from human_body_prior.tools.model_loader import load_model
# from human_body_prior.models.vposer_model import VPoser
from utils.smplx_util import SMPLX_Util, marker_indic
import smplx
from utils.geo_utils import smplx_signed_distance
import pickle
import wandb

EPOCH_REPORT_TEMPLATE = """
----------------------summary----------------------
[train] train cost time:  {train_cost_time}
[train] train total loss: {train_total_loss}
[train] train rec_h loss: {train_rec_h_loss}
[train] train KLdiv loss: {train_KLdiv_loss}
[val]   val cost time:  {val_cost_time}
[val]   val total loss: {val_total_loss}
[val]   val rec_h loss: {val_rec_h_loss}
[val]   val KLdiv loss: {val_KLdiv_loss}
"""

BEST_REPORT_TEMPLATE = """
----------------------best----------------------
[best] best epoch: {best_epoch}
[best] best total loss: {best_total_loss}
[best] best rec_h loss: {best_rec_h_loss}
[best] best KLdiv loss: {best_KLdiv_loss}
"""

class TrajectorySolver():
    def __init__(self, conf: Any, dataloader: dict):
        self.config = conf

        self.cond_net = TrajectoryCondNet(self.config).to(self.config.device)
        self.base_model = TrajectoryModel(self.config).to(self.config.device)
        self.dataloader = dataloader

        cond_scene_param = []
        cond_rest_param = []
        for name, param, in self.cond_net.named_parameters():
            if 'scene_model' in name:
                cond_scene_param.append(param)
            else:
                cond_rest_param.append(param)
        self.optimizer_h = optim.Adam(
            [
                {'params': cond_scene_param, 'lr': self.config.lr * 0.1},
                {'params': cond_rest_param},
                {'params': list(self.base_model.parameters())},
            ],
            lr = self.config.lr
        )

        # log
        # contains all necessary info for all phases
        self.log = {phase: {} for phase in ["train", "val"]}
        self.dump_keys = ['loss', 'rec_loss', 'kl_loss']

        self.best = {
            'epoch': 0,
            'loss': float("inf"),
            'rec_loss': float("inf"),
            'kl_loss': float("inf"),
        }

        # report model size
        self._report_model_size()


    def __call__(self):
        # ==================
        # wandb
        # ==================
        wandb.init(project=self.config.proj_name, name=self.config.exp_name)

        start_epoch = self._load_state_dict()
        
        for epoch_id in range(start_epoch, self.config.num_epoch):
            Console.log('epoch {:0>5d} starting...'.format(epoch_id))

            ## train
            self._set_phase('train')
            self._train(self.dataloader['train'], epoch_id)

            ## val
            with torch.no_grad():
                self._set_phase('val')
                self._val(self.dataloader['val'], epoch_id)

            ## report log
            self._epoch_report(epoch_id)
            self._dump_log(epoch_id)

        # print best
        self._best_report()

        # save model
        Console.log("saving last models...\n")
        self._save_state_dict(epoch_id, 'model_last')


    def _train(self, train_dataloader: DataLoader, epoch_id: int):
        phase = 'train'
        self.log[phase][epoch_id] = defaultdict(list)
        
        for data in tqdm(train_dataloader):
            start = time.time()

            ## unpack data
            [scene_id, scene_T, grasp_T, point_coords, point_feats, offset, trans, orient, pelvis, betas, pose_body, pose_hand, motion_mask,
            grasp_obj_name, grasp_obj_verts, grasp_obj_position, start_trans, start_orient_6D, start_pelvis, start_pose_body, start_pose_hand,
            target_object_center, target_object_mask] = data

            point_coords = point_coords.to(self.config.device)
            point_feats = point_feats.to(self.config.device)
            offset = offset.to(self.config.device)
            pelvis = pelvis.to(self.config.device)
            motion_mask = motion_mask.to(self.config.device)
            grasp_obj_position = grasp_obj_position.to(self.config.device)
            start_pelvis = start_pelvis.to(self.config.device)

            # from dataset.flex.tools.o3d_wrapper import Mesho3d
            # Mesho3d(v=point_coords[self.config.npoints:, :].detach().cpu().numpy(), f=None).write_obj("./tmp/scene.obj")
            # Mesho3d(v=grasp_obj_verts[1].detach().cpu().numpy(), f=None).write_obj("./tmp/grasp.obj")
            # Mesho3d(v=grasp_obj_position[1][None].detach().cpu().numpy(), f=None).write_obj("./tmp/grasp_position.obj")
            # Mesho3d(v=pelvis[1].detach().cpu().numpy(), f=None).write_obj("./tmp/pelvis.obj")

            ## forward
            [rec_pelvis, mu, logvar] = self._forward(
                point_coords, point_feats, offset,  # for scene
                start_pelvis,                  # start position
                grasp_obj_position,            # grasp object position
                motion_mask, pelvis,                # trajectory
            )

            [rec_pelvis_loss, kl_loss] = self._cal_loss(
                pelvis,
                rec_pelvis,
                mu, logvar, motion_mask
            )
            
            rec_loss = self.config.weight_loss_rec * rec_pelvis_loss

            loss = self.config.weight_loss_kl * kl_loss + \
                    rec_loss

            ## backward
            self.optimizer_h.zero_grad()
            loss.backward()
            self.optimizer_h.step()

            ## record log
            iter_time = time.time() - start
            self.log[phase][epoch_id]['iter_time'].append(iter_time)
            self.log[phase][epoch_id]['loss'].append(loss.item())
            self.log[phase][epoch_id]['rec_loss'].append(rec_loss.item())
            self.log[phase][epoch_id]['kl_loss'].append(kl_loss.item())


    def _val(self, val_dataloader: DataLoader, epoch_id: int):
        phase = 'val'
        self.log[phase][epoch_id] = defaultdict(list)
        
        for data in val_dataloader:
            start = time.time()

            ## unpack data
            [scene_id, scene_T, grasp_T, point_coords, point_feats, offset, trans, orient, pelvis, betas, pose_body, pose_hand, motion_mask,
            grasp_obj_name, grasp_obj_verts, grasp_obj_position, start_trans, start_orient_6D, start_pelvis, start_pose_body, start_pose_hand,
            target_object_center, target_object_mask] = data

            point_coords = point_coords.to(self.config.device)
            point_feats = point_feats.to(self.config.device)
            offset = offset.to(self.config.device)
            pelvis = pelvis.to(self.config.device)
            motion_mask = motion_mask.to(self.config.device)
            grasp_obj_position = grasp_obj_position.to(self.config.device)
            start_pelvis = start_pelvis.to(self.config.device)

            ## forward
            [rec_pelvis, mu, logvar] = self._forward(
                point_coords, point_feats, offset,  # for scene
                start_pelvis,                  # start position
                grasp_obj_position,            # grasp object position
                motion_mask, pelvis,                # trajectory
            )
            [rec_pelvis_loss, kl_loss] = self._cal_loss(
                pelvis,
                rec_pelvis,
                mu, logvar, motion_mask
            )

            rec_loss = self.config.weight_loss_rec * rec_pelvis_loss

            loss = self.config.weight_loss_kl * kl_loss + \
                    rec_loss

            ## record log
            iter_time = time.time() - start
            self.log[phase][epoch_id]['iter_time'].append(iter_time)
            self.log[phase][epoch_id]['loss'].append(loss.item())
            self.log[phase][epoch_id]['rec_loss'].append(rec_loss.item())
            self.log[phase][epoch_id]['kl_loss'].append(kl_loss.item())
        
        ## ckeck best
        cur_criterion = 'loss'
        cur_best = np.mean(self.log[phase][epoch_id][cur_criterion])
        if cur_best < self.best[cur_criterion]:
            for key in self.best:
                if key != 'epoch':
                    self.best[key] = np.mean(self.log[phase][epoch_id][key])
            self.best['epoch'] = epoch_id
            
            ## save best
            self._save_state_dict(epoch_id, 'model_best')


    def _forward(
        self, 
        point_coords: torch.Tensor, 
        point_feats: torch.Tensor, 
        offset: torch.Tensor,
        start_position: torch.Tensor,
        grab_object_translation: torch.Tensor,
        seq_mask: torch.Tensor,
        pelvis: torch.Tensor,
    ):
        """ Forward function to predict

        Args:

            args: smplx parameters group for traning, (trans, orient, pose_body, pose_hand<optional>)

        Return:
            reconstruct results and (mu, logvar) pairs
        """

        cond_latent = self.cond_net(
            (point_coords, point_feats, offset),
            start_position,
            grab_object_translation,
        )

        rec_x, mu, logvar  = self.base_model(
            pelvis,
            cond_latent,
            seq_mask,
        )
        rec_x = rec_x.permute(1, 0, 2)

        return rec_x, mu, logvar


    def _cal_loss(self, pelvis, rec_pelvis, mu, logvar, motion_mask):
        """ Compute loss, rec_loss is `l1_loss`

        Args:
            pelvis: ground truth, (pelvis)
            rec_pelvis: reconstructed result, (pelvis)
            mu: 
            logvar:
            motion_mask:
        
        Return:
            recontruct loss and kl loss
        """

        B, S, _ = pelvis.shape
        
        ## rec loss, smplx parameters
        rec_pelvis_loss = (F.l1_loss(
            pelvis, rec_pelvis, reduction='none').mean(dim=-1) * (~motion_mask)).sum() / (~motion_mask).sum() # <B, Seq_Len, D>.mean(-1) * <B, Seq_Len>

        ## kl loss
        kl_loss = torch.mean(torch.exp(logvar) + mu ** 2 - 1.0 - logvar)

        return rec_pelvis_loss, kl_loss


    def _sample(
        self, 
        point_coords: torch.Tensor, 
        point_feats: torch.Tensor, 
        offset: torch.Tensor,
        start_position: torch.Tensor,
        grab_object_translation: torch.Tensor,
        k: int=1,
        sample_type: str='fixed',
        nframe: int=60,
        *args: Tuple,
    ):
        """ Forward function to predict

        Args:

            args: smplx parameters group for traning, (trans, orient, pose_body, pose_hand<optional>)

        Return:
            reconstruct results and (mu, logvar) pairs
        """

        D = [0]
        for arg in args:
            D.append(arg.shape[2])
        D = [sum(D[0:i]) for i in range(1, len(D)+1)]

        cond_latent = self.cond_net(
            (point_coords, point_feats, offset),
            start_position,
            grab_object_translation,
        )

        sample_x, sample_m  = self.base_model.sample(
            cond_latent,
            k=k,
            nframe_type=sample_type,
            nframe=nframe,
        )
        sample_x = sample_x.permute(2, 1, 0, 3) # <B, K, S, D>

        return sample_x, sample_m


    def save_rec(self, dataset='val'):
        self._set_phase('val')
        self.config.resume_model = os.path.join(self.config.log_dir, 'model_best.pth')
        self._load_state_dict()

        with torch.no_grad():
            for i, data in enumerate(self.dataloader['test']):
                [scene_id, scene_T, grasp_T, point_coords, point_feats, offset, trans, orient, pelvis, betas, pose_body, pose_hand, motion_mask,
                grasp_obj_name, grasp_obj_verts, grasp_obj_position, start_trans, start_orient_6D, start_pelvis, start_pose_body, start_pose_hand,
                target_object_center, target_object_mask] = data
                
                point_coords = point_coords.to(self.config.device)
                point_feats = point_feats.to(self.config.device)
                offset = offset.to(self.config.device)
                pelvis = pelvis.to(self.config.device)
                motion_mask = motion_mask.to(self.config.device)
                grasp_obj_position = grasp_obj_position.to(self.config.device)
                start_pelvis = start_pelvis.to(self.config.device)

                ## forward
                [rec_pelvis, mu, logvar] = self._forward(
                    point_coords, point_feats, offset,  # for scene
                    start_pelvis,                  # start position
                    grasp_obj_position,            # grasp object position
                    motion_mask, pelvis,                # trajectory
                )

                ## save gt
                pelvis = pelvis[0][~motion_mask[0]]

                # self._visualize(
                #     os.path.join(self.config.log_dir, '{}_visual_rec_save/{}'.format(dataset, str(i))),
                #     scene_id[0],
                #     scene_T[0],
                #     pelvis,
                #     None
                # )
                os.makedirs(os.path.join(self.config.log_dir, '{}_visual_rec_save/{}'.format(dataset, str(i))), exist_ok=True)
                p = os.path.join(self.config.log_dir, '{}_visual_rec_save/{}/gt_param.pkl'.format(dataset, str(i)))
                with open(p, 'wb') as fp:
                    pickle.dump(
                        (scene_id[0], scene_T[0], pelvis), fp)

                ## save rec sample
                rec_pelvis = rec_pelvis[0, ~motion_mask[0], :]

                self._visualize(
                    os.path.join(self.config.log_dir, '{}_visual_rec_save/{}'.format(dataset, str(i))),
                    scene_id[0],
                    scene_T[0],
                    start_pelvis,
                    grasp_obj_position,
                    rec_pelvis,
                    pelvis,
                    auto_camera=True
                )
                p = os.path.join(self.config.log_dir, '{}_visual_rec_save/{}/rec_param.pkl'.format(dataset, str(i)))
                with open(p, 'wb') as fp:
                    pickle.dump(
                        (scene_id[0], scene_T[0], rec_pelvis), fp)
                
                if i >= 20:
                    break


    def save_k_sample(self, dataset='val', k: int=10):
        self._set_phase('val')
        self.config.resume_model = os.path.join(self.config.log_dir, 'model_best.pth')
        self._load_state_dict()

        with torch.no_grad():
            for i, data in enumerate(self.dataloader['test']):
                [scene_id, scene_T, grasp_T, point_coords, point_feats, offset, trans, orient, pelvis, betas, pose_body, pose_hand, motion_mask,
                grasp_obj_name, grasp_obj_verts, grasp_obj_position, start_trans, start_orient_6D, start_pelvis, start_pose_body, start_pose_hand,
                target_object_center, target_object_mask] = data

                point_coords = point_coords.to(self.config.device)
                point_feats = point_feats.to(self.config.device)
                offset = offset.to(self.config.device)
                pelvis = pelvis.to(self.config.device)
                motion_mask = motion_mask.to(self.config.device)
                grasp_obj_position = grasp_obj_position.to(self.config.device)
                start_pelvis = start_pelvis.to(self.config.device)

                nframe = torch.sum(~motion_mask)
                [rec_pelvis, rec_mask] = self._sample(
                    point_coords, point_feats, offset, start_pelvis, grasp_obj_position, k, 'fixed', nframe
                )

                ## save gt
                pelvis = pelvis[0][~motion_mask[0]]

                # self._visualize(
                #     os.path.join(self.config.log_dir, '{}_visual_sample_save/{}/gt'.format(dataset, str(i))),
                #     scene_id[0],
                #     scene_T[0],
                #     pelvis,
                #     None
                # )
                os.makedirs(os.path.join(self.config.log_dir, '{}_visual_sample_save/{}'.format(dataset, str(i))), exist_ok=True)
                p = os.path.join(self.config.log_dir, '{}_visual_sample_save/{}/gt_param.pkl'.format(dataset, str(i)))
                with open(p, 'wb') as fp:
                    pickle.dump(
                        (scene_id[0], scene_T[0], pelvis), fp)

                ## save k sample
                rec_pelvis = rec_pelvis[0, :, ~motion_mask[0], :]

                self._visualize(
                        os.path.join(self.config.log_dir, '{}_visual_sample_save/{}/'.format(dataset, str(i))),
                        scene_id[0],
                        scene_T[0],
                        start_pelvis,
                        grasp_obj_position,
                        rec_pelvis,
                        pelvis,
                        auto_camera=False
                    )
                for j in range(k):
                    p = os.path.join(self.config.log_dir, '{}_visual_sample_save/{}/param_{}.pkl'.format(dataset, str(i), str(j)))
                    with open(p, 'wb') as fp:
                        pickle.dump(
                            (scene_id[0], scene_T[0], rec_pelvis[j]), fp)
                
                if i >= 10:
                    break


    def _visualize(self, save_folder, scene_id, scene_trans_mat, start_position, obj_position, motion1, motion2=None, auto_camera=False):
        import pyrender
        from PIL import Image
        from pyquaternion import Quaternion

        scene_path = os.path.join(config.scannet_folder, '{}/{}_vh_clean_2.ply'.format(scene_id, scene_id))
        
        sn = int(scene_id[5:9])
        refined_scene_path = os.path.join(config.refined_scannet_folder, "full_refined_scene_"+str(sn)+".obj")

        if refined_scene_path != None:
            sm = trimesh.load(scene_path, process=False)
            static_scene = trimesh.load(refined_scene_path, process=False)
            if len(sm.visual.vertex_colors)>len(static_scene.vertices):
                static_scene.visual.vertex_colors = sm.visual.vertex_colors[:len(static_scene.vertices)]
            else:
                static_scene.visual.vertex_colors = sm.visual.vertex_colors

        static_scene.apply_transform(scene_trans_mat)

        os.makedirs(save_folder, exist_ok=True)
        
        motion1 = motion1.detach().cpu().numpy()
        start_position = start_position.detach().cpu().numpy()
        obj_position = obj_position.detach().cpu().numpy()

        if motion2 is not None:
            motion2 = motion2.detach().cpu().numpy()
        else:
            motion2 = None

        ## rendering
        save_folder_rendering=os.path.join(save_folder, 'rendering')
        material_green = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode='OPAQUE',
            baseColorFactor=(0.0, 1.0, 0.0, 1.0))
        material_blue = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode='OPAQUE',
            baseColorFactor=(0.0, 0.0, 1.0, 1.0))
        material_red = pyrender.MetallicRoughnessMaterial(
        metallicFactor=0.0,
        alphaMode='OPAQUE',
        baseColorFactor=(1.0, 0.0, 0.0, 1.0))
        
        scene = pyrender.Scene()

        if auto_camera:
            ## compute a proper camera pose
            if len(motion1.shape)>2:
                if motion2 is not None:
                    pelvis_xy = motion2[:, 0:2]
                else:
                    pelvis_xy = motion1[0, :, 0:2]
            else:
                pelvis_xy = motion1[:, 0:2]
            traj_center = (pelvis_xy[0] + pelvis_xy[-1]) * 0.5
            traj_vec = (pelvis_xy[-1] - pelvis_xy[0])
            cam_vec = Quaternion(axis=[0, 0, 1], angle=np.pi / 2).rotation_matrix[0:2, 0:2] @ traj_vec
            cam_vec = np.array([*cam_vec, 0])
            cam_vec_init = np.array([0, 1., 0])
            a = np.arccos(np.dot(cam_vec, cam_vec_init) / np.linalg.norm(cam_vec))
            if np.cross(cam_vec, cam_vec_init)[-1] < 0:
                a = np.pi * 2 - a
            camera_pose = Quaternion(axis=[0, 0, 1], angle=-a).transformation_matrix @ Quaternion(axis=[1, 0, 0], angle=np.pi * 5 / 12).transformation_matrix
            cam_xy = np.array([*traj_center, 0]) - cam_vec / np.linalg.norm(cam_vec) * 2
            camera_pose[0:3, -1] = cam_xy + np.array([0, 0, 1.5])
        else:
            scene_center = static_scene.vertices.mean(axis=0)
            camera_pose = np.eye(4)
            camera_pose[0:3, -1] = np.array([*scene_center[0:2], 7])

        camera = pyrender.camera.IntrinsicsCamera(
                fx=1060, fy=1060,
                cx=951.30, cy=536.77)
        light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.0)
        scene.add(camera, pose=camera_pose)
        scene.add(light, pose=camera_pose)
        axis_mesh = trimesh.creation.axis(origin_size=0.02)
        scene.add(pyrender.Mesh.from_trimesh(axis_mesh, smooth=False), 'mesh_axis')
        scene.add(pyrender.Mesh.from_trimesh(static_scene, smooth=False), 'mesh_scene')

        # start and end position
        start_pos_trimesh = trimesh.creation.icosphere(radius=0.04)
        start_pos_trimesh.apply_translation(start_position[0])

        end_pos_trimesh = trimesh.creation.icosphere(radius=0.04)
        end_pos_trimesh.apply_translation(obj_position[0])

        start_pos_trimesh = pyrender.Mesh.from_trimesh(start_pos_trimesh, material=material_red)
        end_pos_trimesh = pyrender.Mesh.from_trimesh(end_pos_trimesh, material=material_red)
        scene.add(start_pos_trimesh)
        scene.add(end_pos_trimesh)

        if len(motion1.shape) > 2:
            frame_len = motion1.shape[1]
            sampling = True
        else:
            frame_len = motion1.shape[0]
            sampling = False

        for i in range(frame_len):
            
            if sampling:
                pelvis_rec = motion1[:, i]
                for j in range(len(pelvis_rec)):
                    pelvis_rec_trimesh = trimesh.creation.icosphere(radius=0.04)
                    pelvis_rec_trimesh.apply_translation(pelvis_rec[j])
                    pelvis_rec_trimesh = pyrender.Mesh.from_trimesh(pelvis_rec_trimesh, material=material_blue)
                    scene.add(pelvis_rec_trimesh)
            else:
                pelvis_rec =  motion1[i]
                pelvis_rec_trimesh = trimesh.creation.icosphere(radius=0.04)
                pelvis_rec_trimesh.apply_translation(pelvis_rec)
                pelvis_rec_trimesh = pyrender.Mesh.from_trimesh(pelvis_rec_trimesh, material=material_blue)
                scene.add(pelvis_rec_trimesh)

            pelvis_gt =  motion2[i]
            pelvis_rec_trimesh_gt = trimesh.creation.icosphere(radius=0.04)
            pelvis_rec_trimesh_gt.apply_translation(pelvis_gt)
            pelvis_rec_trimesh_gt = pyrender.Mesh.from_trimesh(pelvis_rec_trimesh_gt, material=material_green)
            scene.add(pelvis_rec_trimesh_gt)

            r = pyrender.OffscreenRenderer(viewport_width=1920,viewport_height=1080)
            color, _ = r.render(scene)
            color = color.astype(np.float32) / 255.0
            img = Image.fromarray((color * 255).astype(np.uint8))
            os.makedirs(save_folder_rendering, exist_ok = True)
            img.save(os.path.join(save_folder_rendering, '{:0>3d}.png'.format(i)))
            r.delete()
        
        frame2video(
            path=os.path.join(save_folder, 'rendering/%03d.png'),
            video=os.path.join(save_folder, 'motion.mp4'),
            start=0,
            framerate=20
        )

        # os.system('ffmpeg -i {} -vf "fps=10,scale=640:-1:flags=lanczos" -c:v pam -f image2pipe - | convert -delay 10 - -loop 0 -layers optimize {}'.format(
        #     os.path.join(save_folder, 'motion.mp4'),
        #     os.path.join(save_folder, 'motion.gif')
        # ))

        os.system('rm -rf {}'.format(os.path.join(save_folder, 'rendering/')))


    def _epoch_report(self, epoch_id: int):
        Console.log("epoch [{}/{}] done...".format(epoch_id+1, self.config.num_epoch))

        epoch_report_str = EPOCH_REPORT_TEMPLATE.format(
            train_cost_time=round(np.mean(self.log['train'][epoch_id]['iter_time']), 5),
            train_total_loss=round(np.mean(self.log['train'][epoch_id]['loss']), 5),
            train_rec_h_loss=round(np.mean(self.log['train'][epoch_id]['rec_loss']), 5),
            train_KLdiv_loss=round(np.mean(self.log['train'][epoch_id]['kl_loss']), 5),
            val_cost_time=round(np.mean(self.log['val'][epoch_id]['iter_time']), 5),
            val_total_loss=round(np.mean(self.log['val'][epoch_id]['loss']), 5),
            val_rec_h_loss=round(np.mean(self.log['val'][epoch_id]['rec_loss']), 5),
            val_KLdiv_loss=round(np.mean(self.log['val'][epoch_id]['kl_loss']), 5),
        )
        Console.log(epoch_report_str)


    def _report_model_size(self):
        sum_scene = sum([param.nelement() for param in self.cond_net.scene_model.parameters()])
        sum_cond_net = sum([param.nelement() for param in self.cond_net.parameters()])
        sum_cond_rest = sum_cond_net - sum_scene
        
        sum_base_model = sum([param.nelement() for param in self.base_model.parameters()])
        sum_encoder = sum([param.nelement() for param in self.base_model.encoder.parameters()])
        sum_decoder = sum([param.nelement() for param in self.base_model.decoder.parameters()])

        Console.log(
            'cond_scene ({}) + cond_rest ({}) = condnet ({}), cvae parameters : {} = encoder ({}) + decoder ({})'.format(
                sum_scene, sum_cond_rest, sum_cond_net, sum_base_model, sum_encoder, sum_decoder,
            )
        )
        Console.log('all parameters: {}'.format(sum_cond_net + sum_base_model))


    def _dump_log(self, epoch_id: int):
        wandb_log = {}
        for key in self.dump_keys:
            k = 'train/' + key
            wandb_log[k] = np.mean(self.log['train'][epoch_id][key])
        for key in self.dump_keys:
            k = 'val/' + key
            wandb_log[k] = np.mean(self.log['val'][epoch_id][key])
        wandb.log(wandb_log)


    def _save_state_dict(self, epoch: int, name: str):
        torch.save({
            'epoch': epoch + 1,
            'cond_net_state_dict': self.cond_net.state_dict(),
            'base_model_state_dict': self.base_model.state_dict(),
            'optimizer_h_state_dict': self.optimizer_h.state_dict()
        }, os.path.join(self.config.log_dir, '{}.pth'.format(name)))
        Console.log(f"Epoch {(epoch + 1)} checkpoint saved!")


    def _load_state_dict(self):
        if os.path.isdir(self.config.resume_model):
            ckp_file = os.path.join(self.config.resume_model, 'model_last.pth')
        elif os.path.isfile(self.config.resume_model):
            ckp_file = self.config.resume_model
        else:
            return 0
        
        state_dict = torch.load(ckp_file)
        ## load cond net weight
        cond_net_dict = self.cond_net.state_dict()
        cond_net_dict.update(state_dict['cond_net_state_dict'])
        self.cond_net.load_state_dict(cond_net_dict)
        ## load cvae model weight
        self.base_model.load_state_dict(state_dict['base_model_state_dict'])

        Console.log('Load checkpoint: {}, epoch: {}'.format(ckp_file, state_dict['epoch']))
        return state_dict['epoch']
    

    def _set_phase(self, phase: str):
        if phase == "train":
            self.cond_net.train()
            self.base_model.train()
        elif phase == "val":
            self.cond_net.eval()
            self.base_model.eval()
        else:
            raise Exception("Invalid phase")
        
    
    def _best_report(self):
        Console.log("training completed...")

        best_report_str = BEST_REPORT_TEMPLATE.format(
            best_epoch=self.best['epoch'],
            best_total_loss=self.best['loss'],
            best_rec_h_loss=self.best['rec_loss'],
            best_KLdiv_loss=self.best['kl_loss'],
        )
        Console.log(best_report_str)