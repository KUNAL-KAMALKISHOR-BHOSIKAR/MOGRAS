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
from scipy.spatial.transform import Rotation
from model.models import TrajectoryCondNet, TrajectoryModel, PoseCondNet, PoseModel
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
[train] train traj loss (rec+kl): {train_traj_loss}
[train] train pose loss (rec+kl): {train_pose_loss}
[train] train traj kl loss: {train_traj_kl_loss}
[train] train pose kl loss: {train_pose_kl_loss}
[val] val cost time:  {val_cost_time}
[val] val total loss: {val_total_loss}
[val] val traj loss (rec+kl): {val_traj_loss}
[val] val pose loss (rec+kl): {val_pose_loss}
[val] val traj kl loss: {val_traj_kl_loss}
[val] val pose kl loss: {val_pose_kl_loss}
"""

BEST_REPORT_TEMPLATE = """
----------------------best----------------------
[best] best epoch: {best_epoch}
[best] best total loss: {best_total_loss}
[best] best traj loss: {best_traj_loss}
[best] best pose loss: {best_pose_loss}
"""

class TrajectoryAndPoseSolver():
    def __init__(self, conf: Any, dataloader: dict):
        self.config = conf

        self.traj_cond_net = TrajectoryCondNet(self.config).to(self.config.device)
        self.traj_base_model = TrajectoryModel(self.config).to(self.config.device)

        if self.config.use_same_scene_model:
            self.pose_cond_net = PoseCondNet(self.config, self.traj_cond_net).to(self.config.device)
        else:
            self.pose_cond_net = PoseCondNet(self.config).to(self.config.device)
        self.pose_base_model = PoseModel(self.config).to(self.config.device)

        self.dataloader = dataloader

        traj_cond_scene_param = []
        traj_cond_rest_param = []
        pose_cond_scene_param = []
        pose_cond_rest_param = []

        for name, param, in self.traj_cond_net.named_parameters():
            if 'scene_model' in name:
                traj_cond_scene_param.append(param)
            else:
                traj_cond_rest_param.append(param)
        
        for name, param, in self.pose_cond_net.named_parameters():
            if self.config.use_same_scene_model:
                if 'scene_model' or 'scene_process_layers' or 'scene_final_layer' in name:
                    continue
                else:
                    pose_cond_rest_param.append(param)
            else:
                if 'scene_model' in name:
                    pose_cond_scene_param.append(param)
                else:
                    pose_cond_rest_param.append(param)

        if self.config.use_same_scene_model:
            self.optimizer_h = optim.Adam(
                [
                    {'params': traj_cond_scene_param, 'lr': self.config.lr * 0.1},
                    {'params': traj_cond_rest_param},
                    {'params': list(self.traj_base_model.parameters())},
                    {'params': pose_cond_rest_param},
                    {'params': list(self.pose_base_model.parameters())},
                ],
                lr = self.config.lr
            )
        else:
            self.optimizer_h = optim.Adam(
                [
                    {'params': traj_cond_scene_param, 'lr': self.config.lr * 0.1},
                    {'params': pose_cond_scene_param, 'lr': self.config.lr * 0.1},
                    {'params': traj_cond_rest_param},
                    {'params': list(self.traj_base_model.parameters())},
                    {'params': pose_cond_rest_param},
                    {'params': list(self.pose_base_model.parameters())},
                ],
                lr = self.config.lr
            )

        # log
        # contains all necessary info for all phases
        self.log = {phase: {} for phase in ["train", "val"]}
        self.dump_keys = ['total_loss', 'traj_loss(rec+kl)', 'pose_loss(rec+kl)', 'traj_rec_loss', 
                              'traj_kl_loss', 'pose_rec_loss', 'rec_trans_loss', 'rec_orient_loss', 
                              'rec_hand_pose_loss', 'rec_body_pose_loss', 'rec_body_mesh_loss', 
                              'pose_kl_loss']

        self.best = {
            'epoch': 0,
            'total_loss': float("inf"),
            'traj_loss(rec+kl)': float("inf"),
            'pose_loss(rec+kl)': float("inf"),
        }

        # report model size
        self._report_model_size()


        self.smplx_model = smplx.create(config.smplx_folder, model_type='smplx',
            gender='neutral', ext='npz',
            num_betas=self.config.num_betas,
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
            batch_size=self.config.batch_size,
        ).to(self.config.device)


    def __call__(self):
        # ==================
        # wandb
        # ==================
        wandb.init(project=self.config.proj_name, name=self.config.log_dir.split('/')[-2])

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
            end_trans, end_orient, end_pelvis, end_pose_body, end_pose_hand,
            target_object_center, target_object_mask] = data

            # scene
            point_coords = point_coords.to(self.config.device)
            point_feats = point_feats.to(self.config.device)
            offset = offset.to(self.config.device)
            # grasp object
            grasp_obj_verts = grasp_obj_verts.to(self.config.device)
            grasp_obj_position = grasp_obj_position.to(self.config.device)
            ### grasp_obj_orient = grasp_T[:, 0:3, 0:3].reshape([-1,9]).to(self.config.device)
            grasp_obj_orient = torch.FloatTensor(Rotation.from_matrix(grasp_T[:, 0:3, 0:3].numpy()).as_euler('xyz', degrees=True)).to(self.config.device)
            # pelvis start and motion
            start_pelvis = start_pelvis.to(self.config.device)
            pelvis = pelvis.to(self.config.device)
            motion_mask = motion_mask.to(self.config.device)
            # grasp pose
            end_trans = end_trans.to(self.config.device)
            end_orient = end_orient.to(self.config.device)
            betas = betas.to(self.config.device)
            end_pose_body = end_pose_body.to(self.config.device)
            end_pose_hand = end_pose_hand.to(self.config.device)


            ## forward
            [rec_pelvis, traj_mu, traj_logvar, rec_trans, rec_orient, rec_pose_body, rec_pose_hand, pose_mu, pose_logvar] = self._forward(
                point_coords, point_feats, offset,                      # for scene
                start_pelvis,                                           # start position
                grasp_obj_verts, grasp_obj_position, grasp_obj_orient,  # grasp object
                motion_mask, pelvis,                                    # trajectory
                betas,
                end_trans, end_orient, end_pose_body, end_pose_hand             # grasp pose
            )

            [rec_pelvis_loss, traj_kl_loss, rec_trans_loss, rec_orient_loss, rec_body_pose_loss, rec_hand_pose_loss, rec_body_mesh_loss, pose_kl_loss] = self._cal_loss(
                pelvis,
                rec_pelvis,
                traj_mu, traj_logvar, motion_mask,
                (end_trans, end_orient, end_pose_body, betas, end_pose_hand),
                (rec_trans, rec_orient, rec_pose_body, betas, rec_pose_hand),
                pose_mu, pose_logvar
            )

            # traj loss
            traj_rec_loss = self.config.traj_weight_loss_rec * rec_pelvis_loss

            traj_loss = self.config.traj_weight_loss_kl * traj_kl_loss + traj_rec_loss

            # pose loss
            pose_rec_loss = self.config.pose_weight_loss_rec * rec_trans_loss + \
                            self.config.pose_weight_loss_rec * rec_orient_loss + \
                            self.config.pose_weight_loss_rec * rec_hand_pose_loss + \
                            self.config.pose_weight_loss_rec * rec_body_pose_loss + \
                            self.config.pose_weight_loss_rec_vertex * rec_body_mesh_loss

            pose_loss = self.config.pose_weight_loss_kl * pose_kl_loss + pose_rec_loss

            total_loss = traj_loss + pose_loss

            ## backward
            self.optimizer_h.zero_grad()
            total_loss.backward()
            self.optimizer_h.step()

            ## record log
            iter_time = time.time() - start
            self.log[phase][epoch_id]['iter_time'].append(iter_time)
            self.log[phase][epoch_id]['total_loss'].append(total_loss.item())
            self.log[phase][epoch_id]['traj_loss(rec+kl)'].append(traj_loss.item())
            self.log[phase][epoch_id]['pose_loss(rec+kl)'].append(pose_loss.item())

            self.log[phase][epoch_id]['traj_rec_loss'].append(traj_rec_loss.item())
            self.log[phase][epoch_id]['traj_kl_loss'].append(traj_kl_loss.item())

            self.log[phase][epoch_id]['pose_rec_loss'].append(pose_rec_loss.item())
            self.log[phase][epoch_id]['rec_trans_loss'].append(rec_trans_loss.item())
            self.log[phase][epoch_id]['rec_orient_loss'].append(rec_orient_loss.item())
            self.log[phase][epoch_id]['rec_hand_pose_loss'].append(rec_hand_pose_loss.item())
            self.log[phase][epoch_id]['rec_body_pose_loss'].append(rec_body_pose_loss.item())
            self.log[phase][epoch_id]['rec_body_mesh_loss'].append(rec_body_mesh_loss.item())
            self.log[phase][epoch_id]['pose_kl_loss'].append(pose_kl_loss.item())
            

    def _val(self, val_dataloader: DataLoader, epoch_id: int):
        phase = 'val'
        self.log[phase][epoch_id] = defaultdict(list)

        for data in val_dataloader:
            start = time.time()

            ## unpack data
            [scene_id, scene_T, grasp_T, point_coords, point_feats, offset, trans, orient, pelvis, betas, pose_body, pose_hand, motion_mask,
            grasp_obj_name, grasp_obj_verts, grasp_obj_position, start_trans, start_orient_6D, start_pelvis, start_pose_body, start_pose_hand,
            end_trans, end_orient, end_pelvis, end_pose_body, end_pose_hand,
            target_object_center, target_object_mask] = data

            # scene
            point_coords = point_coords.to(self.config.device)
            point_feats = point_feats.to(self.config.device)
            offset = offset.to(self.config.device)
            # grasp object
            grasp_obj_verts = grasp_obj_verts.to(self.config.device)
            grasp_obj_position = grasp_obj_position.to(self.config.device)
            ### grasp_obj_orient = grasp_T[:, 0:3, 0:3].reshape([-1,9]).to(self.config.device)
            grasp_obj_orient = torch.FloatTensor(Rotation.from_matrix(grasp_T[:, 0:3, 0:3].numpy()).as_euler('xyz', degrees=True)).to(self.config.device)
            # pelvis start and motion
            start_pelvis = start_pelvis.to(self.config.device)
            pelvis = pelvis.to(self.config.device)
            motion_mask = motion_mask.to(self.config.device)
            # grasp pose
            end_trans = end_trans.to(self.config.device)
            end_orient = end_orient.to(self.config.device)
            betas = betas.to(self.config.device)
            end_pose_body = end_pose_body.to(self.config.device)
            end_pose_hand = end_pose_hand.to(self.config.device)


            ## forward
            [rec_pelvis, traj_mu, traj_logvar, rec_trans, rec_orient, rec_pose_body, rec_pose_hand, pose_mu, pose_logvar] = self._forward(
                point_coords, point_feats, offset,                      # for scene
                start_pelvis,                                           # start position
                grasp_obj_verts, grasp_obj_position, grasp_obj_orient,  # grasp object
                motion_mask, pelvis,                                    # trajectory
                betas,
                end_trans, end_orient, end_pose_body, end_pose_hand             # grasp pose
            )

            [rec_pelvis_loss, traj_kl_loss, rec_trans_loss, rec_orient_loss, rec_body_pose_loss, rec_hand_pose_loss, rec_body_mesh_loss, pose_kl_loss] = self._cal_loss(
                pelvis,
                rec_pelvis,
                traj_mu, traj_logvar, motion_mask,
                (end_trans, end_orient, end_pose_body, betas, end_pose_hand),
                (rec_trans, rec_orient, rec_pose_body, betas, rec_pose_hand),
                pose_mu, pose_logvar
            )

            # traj loss
            traj_rec_loss = self.config.traj_weight_loss_rec * rec_pelvis_loss

            traj_loss = self.config.traj_weight_loss_kl * traj_kl_loss + traj_rec_loss

            # pose loss
            pose_rec_loss = self.config.pose_weight_loss_rec * rec_trans_loss + \
                            self.config.pose_weight_loss_rec * rec_orient_loss + \
                            self.config.pose_weight_loss_rec * rec_hand_pose_loss + \
                            self.config.pose_weight_loss_rec * rec_body_pose_loss + \
                            self.config.pose_weight_loss_rec_vertex * rec_body_mesh_loss

            pose_loss = self.config.pose_weight_loss_kl * pose_kl_loss + pose_rec_loss

            total_loss = traj_loss + pose_loss

            ## record log
            iter_time = time.time() - start
            self.log[phase][epoch_id]['iter_time'].append(iter_time)
            self.log[phase][epoch_id]['total_loss'].append(total_loss.item())
            self.log[phase][epoch_id]['traj_loss(rec+kl)'].append(traj_loss.item())
            self.log[phase][epoch_id]['pose_loss(rec+kl)'].append(pose_loss.item())

            self.log[phase][epoch_id]['traj_rec_loss'].append(traj_rec_loss.item())
            self.log[phase][epoch_id]['traj_kl_loss'].append(traj_kl_loss.item())

            self.log[phase][epoch_id]['pose_rec_loss'].append(pose_rec_loss.item())
            self.log[phase][epoch_id]['rec_trans_loss'].append(rec_trans_loss.item())
            self.log[phase][epoch_id]['rec_orient_loss'].append(rec_orient_loss.item())
            self.log[phase][epoch_id]['rec_hand_pose_loss'].append(rec_hand_pose_loss.item())
            self.log[phase][epoch_id]['rec_body_pose_loss'].append(rec_body_pose_loss.item())
            self.log[phase][epoch_id]['rec_body_mesh_loss'].append(rec_body_mesh_loss.item())
            self.log[phase][epoch_id]['pose_kl_loss'].append(pose_kl_loss.item())

            ## ckeck best
            cur_criterion = 'total_loss'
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
        grab_object_verts: torch.Tensor,
        grab_object_translation: torch.Tensor,
        grab_object_orient: torch.Tensor,
        seq_mask: torch.Tensor,
        pelvis: torch.Tensor,
        betas: torch.Tensor,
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
            D.append(arg.shape[1])
        D = [sum(D[0:i]) for i in range(1, len(D)+1)]


        # Trajectory
        traj_cond_latent = self.traj_cond_net(
            (point_coords, point_feats, offset),
            start_position,
            grab_object_translation,
        )

        traj_rec_x, traj_mu, traj_logvar  = self.traj_base_model(
            pelvis,
            traj_cond_latent,
            seq_mask,
        )
        traj_rec_x = traj_rec_x.permute(1, 0, 2)
        nframe = torch.sum(~seq_mask, dim=1)
        last_pel_pos = traj_rec_x[torch.arange(traj_rec_x.size(0)), nframe-1]   # take the last predicted pelvis position

        # Grasp pose
        pose_cond_latent = self.pose_cond_net(
            (point_coords, point_feats, offset),
            (grab_object_verts, grab_object_translation, grab_object_orient),
            last_pel_pos,  # pelvis last position
            betas,
        )

        pose_rec_x, pose_mu, pose_logvar  = self.pose_base_model(
            torch.cat(args, dim=-1),
            pose_cond_latent,
        )

        rec_args = []
        for i in range(len(args)):
            rec_args.append(pose_rec_x[:, D[i]: D[i+1]])

        return traj_rec_x, traj_mu, traj_logvar, *rec_args, pose_mu, pose_logvar



    def _cal_loss(self, pelvis, rec_pelvis, traj_mu, traj_logvar, motion_mask, pose, rec_pose, pose_mu, pose_logvar):
        """ Compute loss, rec_loss is `l1_loss`

        Args:
            x: ground truth, (trans, orient, body_pose)
            rec_x: reconstructed result, (trans, orient, body_pose)
            mu: 
            logvar:
            motion_mask:
        
        Return:
            recontruct loss and kl loss
        """
        trans, orient, body_pose, betas, hand_pose = pose
        trans_rec, orient_rec, body_pose_rec, betas_rec, hand_pose_rec = rec_pose

        B, _ = trans.shape
        device = trans.device

        # Loss on traj (pelvis)
        rec_pelvis_loss = (F.l1_loss(
            pelvis, rec_pelvis, reduction='none').mean(dim=-1) * (~motion_mask)).sum() / (~motion_mask).sum() # <B, Seq_Len, D>.mean(-1) * <B, Seq_Len>

        traj_kl_loss = torch.mean(torch.exp(traj_logvar) + traj_mu ** 2 - 1.0 - traj_logvar)


        # Loss on pose

        ## rec loss, smplx parameters
        rec_trans_loss = (F.l1_loss(
            trans, trans_rec, reduction='none').mean(dim=-1)).mean()
        rec_orient_loss = (F.l1_loss(
            orient, orient_rec, reduction='none').mean(dim=-1)).mean()
        rec_body_pose_loss = (F.l1_loss(
            body_pose, body_pose_rec, reduction='none').mean(dim=-1)).mean()
        rec_hand_pose_loss = (F.l1_loss(
            hand_pose, hand_pose_rec, reduction='none').mean(dim=-1)).mean()

        ## rec loss, body vertices
        ## 1. get ground truth body vertices
        orient = GeometryTransformer.convert_to_3D_rot(orient)
        verts_gt, _ = self._get_body_vertices(
            torch.zeros(B, trans.shape[-1]).to(device),
            torch.zeros(B, orient.shape[-1]).to(device),
            betas,
            body_pose,
            hand_pose
        )
        ## 2. get rec body vertices
        orient_rec = GeometryTransformer.convert_to_3D_rot(orient_rec)
        verts_rec, _ = self._get_body_vertices(
            torch.zeros(B, trans.shape[-1]).to(device),
            torch.zeros(B, orient.shape[-1]).to(device),
            betas_rec,
            body_pose_rec,
            hand_pose_rec
        )
        ## 3. cal loss
        if self.config.all_body_vertices:
            verts_gt = verts_gt.reshape(B, -1)
            verts_rec = verts_rec.reshape(B, -1)
        else:
            verts_gt = verts_gt[:, marker_indic, :]
            verts_gt = verts_gt.reshape(B, -1)
            verts_rec = verts_rec[:, marker_indic, :]
            verts_rec = verts_rec.reshape(B, -1)

        rec_body_mesh_loss = (F.l1_loss(
            verts_gt, verts_rec, reduction='none').mean(dim=-1)).mean()

        ## kl loss
        pose_kl_loss = torch.mean(torch.exp(pose_logvar) + pose_mu ** 2 - 1.0 - pose_logvar)

        return rec_pelvis_loss, traj_kl_loss, rec_trans_loss, rec_orient_loss, rec_body_pose_loss, rec_hand_pose_loss, rec_body_mesh_loss, pose_kl_loss



    def _get_body_vertices(self, trans, orient, betas, body_pose, hand_pose):
        """ Get body vertices for regress body vertices

        Args:
            smplx paramters

        Returns:
            body vertices
        """
        torch_param = {}
        torch_param['body_pose'] = body_pose
        torch_param['betas'] = betas
        torch_param['transl'] = trans
        torch_param['global_orient'] = orient
        torch_param['left_hand_pose'] = hand_pose[:, 0:45]
        torch_param['right_hand_pose'] = hand_pose[:, 45:]

        output = self.smplx_model(return_verts=True, **torch_param)
        vertices = output.vertices
        joints = output.joints

        return vertices, joints


    def save_rec(self, dataset='val'):
        self._set_phase('val')
        self.config.resume_model = os.path.join(self.config.log_dir, 'model_best.pth')
        self._load_state_dict()

        with torch.no_grad():
            for i, data in enumerate(self.dataloader['test']):
                [scene_id, scene_T, grasp_T, point_coords, point_feats, offset, trans, orient, pelvis, betas, pose_body, pose_hand, motion_mask,
                grasp_obj_name, grasp_obj_verts, grasp_obj_position, start_trans, start_orient_6D, start_pelvis, start_pose_body, start_pose_hand,
                end_trans, end_orient, end_pelvis, end_pose_body, end_pose_hand,
                target_object_center, target_object_mask] = data

                # scene
                point_coords = point_coords.to(self.config.device)
                point_feats = point_feats.to(self.config.device)
                offset = offset.to(self.config.device)
                # grasp object
                grasp_obj_verts = grasp_obj_verts.to(self.config.device)
                grasp_obj_position = grasp_obj_position.to(self.config.device)
                ### grasp_obj_orient = grasp_T[:, 0:3, 0:3].reshape([-1,9]).to(self.config.device)
                grasp_obj_orient = torch.FloatTensor(Rotation.from_matrix(grasp_T[:, 0:3, 0:3].numpy()).as_euler('xyz', degrees=True)).to(self.config.device)
                # pelvis start and motion
                start_pelvis = start_pelvis.to(self.config.device)
                pelvis = pelvis.to(self.config.device)
                motion_mask = motion_mask.to(self.config.device)
                # grasp pose
                end_trans = end_trans.to(self.config.device)
                end_orient = end_orient.to(self.config.device)
                betas = betas.to(self.config.device)
                end_pose_body = end_pose_body.to(self.config.device)
                end_pose_hand = end_pose_hand.to(self.config.device)

                ## forward
                [rec_pelvis, traj_mu, traj_logvar, rec_trans, rec_orient, rec_pose_body, rec_pose_hand, pose_mu, pose_logvar] = self._forward(
                    point_coords, point_feats, offset,                      # for scene
                    start_pelvis,                                           # start position
                    grasp_obj_verts, grasp_obj_position, grasp_obj_orient,  # grasp object
                    motion_mask, pelvis,                                    # trajectory
                    betas,
                    end_trans, end_orient, end_pose_body, end_pose_hand             # grasp pose
                )

                ## save gt
                pelvis = pelvis[0][~motion_mask[0]]

                os.makedirs(os.path.join(self.config.log_dir, '{}_visual_rec_save/{}'.format(dataset, str(i))), exist_ok=True)
                p = os.path.join(self.config.log_dir, '{}_visual_rec_save/{}/gt_param.pkl'.format(dataset, str(i)))
                with open(p, 'wb') as fp:
                    pickle.dump(
                        (scene_id[0], scene_T[0], pelvis, (end_trans, end_orient, betas, end_pose_body, end_pose_hand)), fp)


                ## save rec sample
                rec_pelvis = rec_pelvis[0, ~motion_mask[0], :]

                self._visualize(
                    os.path.join(self.config.log_dir, '{}_visual_rec_save/{}'.format(dataset, str(i))),
                    scene_id[0],
                    scene_T[0],
                    start_pelvis,
                    grasp_obj_position,
                    (rec_trans, rec_orient, betas, rec_pose_body, rec_pose_hand, rec_pelvis),
                    (end_trans, end_orient, betas, end_pose_body, end_pose_hand, pelvis),
                    auto_camera=True
                )
                p = os.path.join(self.config.log_dir, '{}_visual_rec_save/{}/rec_param.pkl'.format(dataset, str(i)))
                with open(p, 'wb') as fp:
                    pickle.dump(
                        (scene_id[0], scene_T[0], rec_pelvis, (rec_trans, rec_orient, betas, rec_pose_body, rec_pose_hand)), fp)
                
                if i >= 20:
                    break


    def _sample(
        self, 
        point_coords: torch.Tensor, 
        point_feats: torch.Tensor, 
        offset: torch.Tensor,
        start_position: torch.Tensor,
        grasp_obj_verts: torch.Tensor,
        grab_object_translation: torch.Tensor,
        grasp_obj_orient: torch.Tensor,
        betas,
        k: int=1,
        sample_type: str='fixed',
        nframe: int=60,
        *args: Tuple,):
        """ Forward function to predict

        Args:

            args: smplx parameters group for traning, (trans, orient, pose_body, pose_hand<optional>)

        Return:
            reconstruct results and (mu, logvar) pairs
        """

        D = [0]
        for arg in args:
            D.append(arg.shape[1])
        D = [sum(D[0:i]) for i in range(1, len(D)+1)]

        # cond_latent = self.cond_net(
        #     (point_coords, point_feats, offset),
        #     start_position,
        #     grab_object_translation,
        # )

        # sample_x, sample_m  = self.base_model.sample(
        #     cond_latent,
        #     k=k,
        #     nframe_type=sample_type,
        #     nframe=nframe,
        # )
        # sample_x = sample_x.permute(2, 1, 0, 3) # <B, K, S, D>


        # Trajectory
        traj_cond_latent = self.traj_cond_net(
            (point_coords, point_feats, offset),
            start_position,
            grab_object_translation,
        )

        sample_pelvis_traj, sample_m  = self.traj_base_model.sample(
            traj_cond_latent,
            k=k,
            nframe_type=sample_type,
            nframe=nframe,
        )
        sample_pelvis_traj = sample_pelvis_traj.permute(2, 1, 0, 3) # <B, K, S, D>
    
        for xs in sample_pelvis_traj[0]:
            last_pel_pos = xs[nframe-1][None]   # take the last predicted pelvis position
            # Grasp pose
            pose_cond_latent = self.pose_cond_net(
                (point_coords, point_feats, offset),
                (grasp_obj_verts, grab_object_translation, grasp_obj_orient),
                last_pel_pos,  # pelvis last position
                betas,
            )

            sample_pose  = self.pose_base_model.sample(
            pose_cond_latent,
            k=k,
            )
            sample_pose = sample_pose.permute(1, 0, 2) # <B, K, D>

            rec_args = []
            for i in range(len(args)):
                rec_args.append(sample_pose[0][:, D[i]: D[i+1]])

        return sample_pelvis_traj, sample_m, rec_args


    def save_k_sample(self, dataset='val', k: int=10):
        self._set_phase('val')
        self.config.resume_model = os.path.join(self.config.log_dir, 'model_best.pth')
        self._load_state_dict()

        with torch.no_grad():
            for i, data in enumerate(self.dataloader['test']):
                [scene_id, scene_T, grasp_T, point_coords, point_feats, offset, trans, orient, pelvis, betas, pose_body, pose_hand, motion_mask,
                grasp_obj_name, grasp_obj_verts, grasp_obj_position, start_trans, start_orient_6D, start_pelvis, start_pose_body, start_pose_hand,
                end_trans, end_orient, end_pelvis, end_pose_body, end_pose_hand,
                target_object_center, target_object_mask] = data

                # scene
                point_coords = point_coords.to(self.config.device)
                point_feats = point_feats.to(self.config.device)
                offset = offset.to(self.config.device)
                # grasp object
                grasp_obj_verts = grasp_obj_verts.to(self.config.device)
                grasp_obj_position = grasp_obj_position.to(self.config.device)
                ### grasp_obj_orient = grasp_T[:, 0:3, 0:3].reshape([-1,9]).to(self.config.device)
                grasp_obj_orient = torch.FloatTensor(Rotation.from_matrix(grasp_T[:, 0:3, 0:3].numpy()).as_euler('xyz', degrees=True)).to(self.config.device)
                # pelvis start and motion
                start_pelvis = start_pelvis.to(self.config.device)
                pelvis = pelvis.to(self.config.device)
                motion_mask = motion_mask.to(self.config.device)
                # grasp pose
                end_trans = end_trans.to(self.config.device)
                end_orient = end_orient.to(self.config.device)
                betas = betas.to(self.config.device)
                end_pose_body = end_pose_body.to(self.config.device)
                end_pose_hand = end_pose_hand.to(self.config.device)

                nframe = torch.sum(~motion_mask)
                [rec_pelvis, rec_mask, rec_pose] = self._sample(
                    point_coords, point_feats, offset,                      # for scene
                    start_pelvis,                                           # start position
                    grasp_obj_verts, grasp_obj_position, grasp_obj_orient,  # grasp object
                    betas,
                    k, 'fixed', nframe,
                    end_trans, end_orient, end_pose_body, end_pose_hand             # grasp pose
                )


                ## save gt
                pelvis = pelvis[0][~motion_mask[0]]

                # os.makedirs(os.path.join(self.config.log_dir, '{}_visual_sample_save/{}'.format(dataset, str(i))), exist_ok=True)
                # p = os.path.join(self.config.log_dir, '{}_visual_sample_save/{}/gt_param.pkl'.format(dataset, str(i)))
                # with open(p, 'wb') as fp:
                #     pickle.dump(
                #         (scene_id[0], scene_T[0], pelvis), fp)

                ## save k sample
                rec_pelvis = rec_pelvis[0, :, ~motion_mask[0], :]

                rec_trans = rec_pose[0]
                rec_orient = rec_pose[1]
                rec_pose_body = rec_pose[2]
                rec_pose_hand = rec_pose[3]

                self._visualize(
                        os.path.join(self.config.log_dir, '{}_visual_sample_save/{}/'.format(dataset, str(i))),
                        scene_id[0],
                        scene_T[0],
                        start_pelvis,
                        grasp_obj_position,
                        (rec_trans, rec_orient, betas, rec_pose_body, rec_pose_hand, rec_pelvis),
                        (end_trans, end_orient, betas, end_pose_body, end_pose_hand, pelvis),
                        auto_camera=True,
                        sampling=True
                    )
                for j in range(k):
                    p = os.path.join(self.config.log_dir, '{}_visual_sample_save/{}/param_{}.pkl'.format(dataset, str(i), str(j)))
                    with open(p, 'wb') as fp:
                        pickle.dump(
                            (scene_id[0], scene_T[0], rec_pelvis[j], rec_trans[j], rec_orient[j], betas, rec_pose_body[j], rec_pose_hand[j]), fp)
                
                if i >= 20:
                    break

    
    def _visualize(self, save_folder, scene_id, scene_trans_mat, start_position, obj_position, motion1, motion2=None, auto_camera=False, sampling=False):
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

        motion1 = self._convert_compute_smplx_to_render_smplx(motion1)

        if motion2 is not None:
            motion2 = self._convert_compute_smplx_to_render_smplx(motion2)
        else:
            motion2 = None

        rec_pelvis = motion1[-1]
        if motion2 is not None:
            pelvis = motion2[-1]

        motion1 = motion1[:-1]
        if motion2 is not None:
            motion2 = motion2[:-1]
        start_position = start_position.detach().cpu().numpy()
        obj_position = obj_position.detach().cpu().numpy()

        if sampling:
            bvs = []
            for mm in range(len(motion1[0])):
                trans_ = motion1[0][mm][None]
                orient_ = motion1[1][mm][None]
                betas_ = motion1[2][None]
                body_ = motion1[3][mm][None]
                hand_ = motion1[4][mm][None]

                body_vertices_rec, body_faces, _ = SMPLX_Util.get_body_vertices_sequence(config.smplx_folder, (trans_, orient_, betas_, body_, hand_), num_betas=self.config.num_betas)
                bvs.append(body_vertices_rec[0])
        else:
            body_vertices_rec, body_faces, _ = SMPLX_Util.get_body_vertices_sequence(config.smplx_folder, motion1, num_betas=self.config.num_betas)
        
        if motion2 is not None:
            body_vertices_gt, _, _ = SMPLX_Util.get_body_vertices_sequence(config.smplx_folder, motion2, num_betas=self.config.num_betas)
        else:
            body_vertices_gt = None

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

        material_green_alpha = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode='BLEND',
            baseColorFactor=(0.0, 1.0, 0.0, 0.7))
        material_blue_alpha = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode='BLEND',
            baseColorFactor=(0.0, 0.0, 1.0, 0.7))

        scene = pyrender.Scene()
        
        if auto_camera:
            ## compute a proper camera pose
            if len(pelvis.shape)>2:
                    pelvis_xy = pelvis[0, :, 0:2]
            else:
                pelvis_xy = pelvis[:, 0:2]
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

        #### start and end position
        def add_point(pos, mat):
            pos_trimesh = trimesh.creation.icosphere(radius=0.04)
            pos_trimesh.apply_translation(pos)
            pos_trimesh = pyrender.Mesh.from_trimesh(pos_trimesh, material=mat)
            return pos_trimesh
        
        start_pos_trimesh = add_point(start_position[0], material_red)
        scene.add(start_pos_trimesh)

        end_pos_trimesh = add_point(obj_position[0], material_red)
        scene.add(end_pos_trimesh)

        #### grasp pose
        if sampling:
            for iii in range(len(bvs)):
                body_rec = trimesh.Trimesh(bvs[iii], body_faces, process=False)
                body_mesh_rec = pyrender.Mesh.from_trimesh(body_rec, material=material_blue_alpha)
                scene.add(body_mesh_rec)
        else:
            body_rec = trimesh.Trimesh(body_vertices_rec[0], body_faces, process=False)
            body_mesh_rec = pyrender.Mesh.from_trimesh(body_rec, material=material_blue_alpha)
            scene.add(body_mesh_rec)

        if motion2 is not None:
            body_gt = trimesh.Trimesh(body_vertices_gt[0], body_faces, process=False)
            body_mesh_gt = pyrender.Mesh.from_trimesh(body_gt, material=material_green_alpha)
            scene.add(body_mesh_gt)

        #### pelvis traj
        if len(pelvis.shape) > 2:
            frame_len = pelvis.shape[1]
        else:
            frame_len = pelvis.shape[0]

        for i in range(frame_len):
            if sampling:
                pelvis_rec = rec_pelvis[:, i]
                for j in range(len(pelvis_rec)):
                    pelvis_rec_trimesh = add_point(pelvis_rec[j], material_blue)
                    scene.add(pelvis_rec_trimesh)
            else:
                pelvis_rec =  rec_pelvis[i]
                pelvis_rec_trimesh = add_point(pelvis_rec, material_blue)
                scene.add(pelvis_rec_trimesh)
            
            pelvis_gt =  pelvis[i]
            pelvis_gt_trimesh = add_point(pelvis_gt, material_green)
            scene.add(pelvis_gt_trimesh)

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
        
        os.system('rm -rf {}'.format(os.path.join(save_folder, 'rendering/')))
        



    def _convert_compute_smplx_to_render_smplx(self, motion):
        tr, orr, be, rec_pose_b, rec_pose_hand, pel = motion

        tr = tr.detach().cpu().numpy()
        orr = GeometryTransformer.convert_to_3D_rot(orr.detach()).cpu().numpy()
        be = be.detach().cpu().numpy()
        rec_pose_b = rec_pose_b.detach().cpu().numpy()
        rec_pose_hand = rec_pose_hand.detach().cpu().numpy()
        pel = pel.detach().cpu().numpy()

        return (tr, orr, be, rec_pose_b, rec_pose_hand, pel)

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
            'traj_cond_net_state_dict': self.traj_cond_net.state_dict(),
            'traj_base_model_state_dict': self.traj_base_model.state_dict(),
            'pose_cond_net_state_dict': self.pose_cond_net.state_dict(),
            'pose_base_model_state_dict': self.pose_base_model.state_dict(),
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
        traj_cond_net_dict = self.traj_cond_net.state_dict()
        traj_cond_net_dict.update(state_dict['traj_cond_net_state_dict'])
        self.traj_cond_net.load_state_dict(traj_cond_net_dict)

        pose_cond_net_dict = self.pose_cond_net.state_dict()
        pose_cond_net_dict.update(state_dict['pose_cond_net_state_dict'])
        self.pose_cond_net.load_state_dict(pose_cond_net_dict)
        ## load cvae model weight
        self.traj_base_model.load_state_dict(state_dict['traj_base_model_state_dict'])
        self.pose_base_model.load_state_dict(state_dict['pose_base_model_state_dict'])

        Console.log('Load checkpoint: {}, epoch: {}'.format(ckp_file, state_dict['epoch']))
        return state_dict['epoch']



    def _set_phase(self, phase: str):
        if phase == "train":
            self.traj_cond_net.train()
            self.traj_base_model.train()
            self.pose_cond_net.train()
            self.pose_base_model.train()
        elif phase == "val":
            self.traj_cond_net.eval()
            self.traj_base_model.eval()
            self.pose_cond_net.eval()
            self.pose_base_model.eval()
        else:
            raise Exception("Invalid phase")


    def _epoch_report(self, epoch_id: int):
        Console.log("epoch [{}/{}] done...".format(epoch_id+1, self.config.num_epoch))

        epoch_report_str = EPOCH_REPORT_TEMPLATE.format(
            train_cost_time=round(np.mean(self.log['train'][epoch_id]['iter_time']), 5),
            train_total_loss=round(np.mean(self.log['train'][epoch_id]['total_loss']), 5),
            train_traj_loss=round(np.mean(self.log['train'][epoch_id]['traj_loss(rec+kl)']), 5),
            train_pose_loss=round(np.mean(self.log['train'][epoch_id]['pose_loss(rec+kl)']), 5),
            train_traj_kl_loss=round(np.mean(self.log['train'][epoch_id]['traj_kl_loss']), 5),
            train_pose_kl_loss=round(np.mean(self.log['train'][epoch_id]['pose_kl_loss']), 5),
            val_cost_time=round(np.mean(self.log['val'][epoch_id]['iter_time']), 5),
            val_total_loss=round(np.mean(self.log['val'][epoch_id]['total_loss']), 5),
            val_traj_loss=round(np.mean(self.log['val'][epoch_id]['traj_loss(rec+kl)']), 5),
            val_pose_loss=round(np.mean(self.log['val'][epoch_id]['pose_loss(rec+kl)']), 5),
            val_traj_kl_loss=round(np.mean(self.log['val'][epoch_id]['traj_kl_loss']), 5),
            val_pose_kl_loss=round(np.mean(self.log['val'][epoch_id]['pose_kl_loss']), 5),
        )
        Console.log(epoch_report_str)


    def _best_report(self):
        Console.log("training completed...")

        best_report_str = BEST_REPORT_TEMPLATE.format(
            best_epoch=self.best['epoch'],
            best_total_loss=self.best['total_loss'],
            best_traj_loss=self.best['traj_loss(rec+kl)'],
            best_pose_loss=self.best['pose_loss(rec+kl)'],
        )
        Console.log(best_report_str)


    def _report_model_size(self):
        sum_scene_traj = sum([param.nelement() for param in self.traj_cond_net.scene_model.parameters()])
        sum_traj_cond_net = sum([param.nelement() for param in self.traj_cond_net.parameters()])
        sum_traj_cond_rest = sum_traj_cond_net - sum_scene_traj

        sum_scene = sum([param.nelement() for param in self.pose_cond_net.scene_model.parameters()])
        sum_pose_cond_net = sum([param.nelement() for param in self.pose_cond_net.parameters()])
        sum_pose_cond_rest = sum_pose_cond_net - sum_scene
        
        sum_traj_base_model = sum([param.nelement() for param in self.traj_base_model.parameters()])
        sum_traj_encoder = sum([param.nelement() for param in self.traj_base_model.encoder.parameters()])
        sum_traj_decoder = sum([param.nelement() for param in self.traj_base_model.decoder.parameters()])
        
        sum_pose_base_model = sum([param.nelement() for param in self.pose_base_model.parameters()])
        sum_pose_encoder = sum([param.nelement() for param in self.pose_base_model.pose_encoder.parameters()])
        sum_pose_decoder = sum([param.nelement() for param in self.pose_base_model.pose_decoder.parameters()])

        Console.log(
            'traj_cond_scene ({}) + traj_cond_rest ({}) = traj_condnet ({}), traj cvae parameters : {} = traj encoder ({}) + traj decoder ({})'.format(
                sum_scene_traj, sum_traj_cond_rest, sum_traj_cond_net, sum_traj_base_model, sum_traj_encoder, sum_traj_decoder,
            )
        )

        Console.log(
            'pose condnet ({}), cvae parameters : {} = encoder ({}) + decoder ({})'.format(
                sum_pose_cond_rest, sum_pose_base_model, sum_pose_encoder, sum_pose_decoder,
            )
        )

        Console.log('all parameters: {}'.format(sum_traj_cond_net + sum_traj_base_model + sum_pose_cond_rest + sum_pose_base_model))