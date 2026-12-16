import numpy as np
import torch
import sys, os
import random
import shutil
import smplx
from flex.tools.o3d_wrapper import Mesho3d
from tqdm import tqdm
from typing import List, Dict
from typing import Union
from scipy.spatial.transform import Rotation as R
from pathlib import Path

import utils.configuration as config

from dataset.priormdm.dataset.convert_to_hml_format import plot_3d_motion
from dataset.priormdm.dataset.common.skeleton import Skeleton, t2m_raw_offsets, t2m_kinematic_chain
from dataset.priormdm.dataset.convert_to_hml_format import n_raw_offsets, kinematic_chain

from dataset.priormdm.body_models.body_model import BodyModel
from dataset.priormdm.dataset.convert_to_hml_format import HMLFormat
from dataset.priormdm.dataset.common.quaternion import *

from dataset.priormdm.diffusion.inpainting_gaussian_diffusion import InpaintingGaussianDiffusion
from dataset.priormdm.diffusion.respace import SpacedDiffusion
from dataset.priormdm.utils.model_util import load_model_blending_and_diffusion
from dataset.priormdm.utils.parser_util import edit_inpainting_args

from dataset.human_body_prior.models.ik_engine import IK_Engine
from human_body_prior.tools.omni_tools import create_list_chunks
from human_body_prior.body_model.body_model import BodyModel as BodyModel_
from human_body_prior.tools.omni_tools import copy2cpu as c2c



class MotionInfill():
    def __init__(self, cuda_id=0):
        self.trans_matrix = np.array([[1.0, 0.0, 0.0],
                                      [0.0, 0.0, 1.0],
                                      [0.0, 1.0, 0.0]])
        self.num_joints = 22
        self.max_motion_length = 196
        self.max_frames = 196
        self.data_mean = np.load('./dataset/priormdm/dataset/Mean.npy')
        self.data_std = np.load('./dataset/priormdm/dataset/Std.npy')
        self.device = torch.device(f"cuda:{cuda_id}")
        
        self.args_list = edit_inpainting_args()
        self.args = self.args_list[0]
        self.args.num_samples = 1
        self.args.batch_size = self.args.num_samples
        self.args.inpainting_mask = "root_horizontal,in_between"
        self.args.text_condition = "a person walks normally"
        self.args.model_path  = config.edit_roothorizontal_mdm_model_path

        self.face_joint_indx = [2, 1, 17, 16]

        # for getting smplx params
        self.vposer_expr_dir = config.vposer_expr_dir_for_infill
        self.bm_fname = config.smplx_dir_for_infill


    def inv_transform(self, data):
        return data * self.data_std + self.data_mean

    def skeleton_offset_correction(self, positions, target_positions):
        '''
        Given joints positions and target joint positions, the target joint position offsets are trasfered to the input joints.
        '''
        '''Inverse Kinematics'''
        wanted_skel = Skeleton(n_raw_offsets, kinematic_chain, 'cpu')
        quat_params = wanted_skel.inverse_kinematics_np(positions, self.face_joint_indx)

        '''Forward Kinematics'''
        ori_skel = Skeleton(n_raw_offsets, kinematic_chain, 'cpu')
        target_offset = ori_skel.get_offsets_joints(torch.from_numpy(target_positions[0]))
        
        ori_root_pos = target_positions[:, 0]
        wanted_skel.set_offset(target_offset)
        new_joints = wanted_skel.forward_kinematics_np(quat_params, ori_root_pos)
        
        return new_joints

    def get_inpainting_mask(self, mask_name, shape, **kwargs):
        HML_JOINT_NAMES = [
                            'pelvis',
                            'left_hip',
                            'right_hip',
                            'spine1',
                            'left_knee',
                            'right_knee',
                            'spine2',
                            'left_ankle',
                            'right_ankle',
                            'spine3',
                            'left_foot',
                            'right_foot',
                            'neck',
                            'left_collar',
                            'right_collar',
                            'head',
                            'left_shoulder',
                            'right_shoulder',
                            'left_elbow',
                            'right_elbow',
                            'left_wrist',
                            'right_wrist',
                        ]
        NUM_HML_JOINTS = len(HML_JOINT_NAMES)  # 22 SMPLH body joints
        HML_ROOT_BINARY = np.array([True] + [False] * (NUM_HML_JOINTS-1))
        HML_ROOT_HORIZONTAL_MASK = np.concatenate(([True]*(1+2) + [False],
                                    np.zeros_like(HML_ROOT_BINARY[1:].repeat(3)),
                                    np.zeros_like(HML_ROOT_BINARY[1:].repeat(6)),
                                    np.zeros_like(HML_ROOT_BINARY.repeat(3)),
                                    [False] * 4))
        
        mask_names = mask_name.split(',')
        
        def get_in_between_mask(shape, lengths, prefix_end=0.25, suffix_end=0.75, frame_start=None, frame_end=None):
            mask = np.ones(shape)  # True means use gt motion
            for i, length in enumerate(lengths):
                if frame_start != None and frame_end != None:
                    start_idx, end_idx = frame_start, frame_end
                else:
                    start_idx, end_idx = int(prefix_end * length), int(suffix_end * length)
                print(f"\nInpainting frames between: {start_idx} to {end_idx} ")
                mask[i, :, :, start_idx: end_idx] = 0  # do inpainting in those frames
            return mask

        def expand_mask(mask, shape):
            """
            expands a mask of shape (num_feat, seq_len) to the requested shape (usually, (batch_size, num_feat, 1, seq_len))
            """
            _, num_feat, _, _ = shape
            return np.ones(shape) * mask.reshape((1, num_feat, 1, -1))

        mask = np.zeros(shape)
        if 'in_between' in mask_names:
            mask = np.maximum(mask, get_in_between_mask(shape, **kwargs))
            
        if 'root_horizontal' in mask_names:
            mask = np.maximum(mask, expand_mask(HML_ROOT_HORIZONTAL_MASK, shape))
        
        return mask


    # @staticmethod
    def infill(self, smplx_folder: str, prefix_pose, suffix_pose, prefix_orient, suffix_orient, prefix_transl, suffix_transl, 
               prefix_hand, suffix_rhand, betas, infill_len=20, suffix_len=5):
        
        suffix_pose = suffix_pose.reshape(1, -1).repeat(suffix_len, axis=0)     # repeating grasping poe 'infill_len+suffix_repeat' number of times
        suffix_orient = suffix_orient.reshape(1, -1).repeat(suffix_len, axis=0)
        suffix_transl = suffix_transl.reshape(1, -1).repeat(suffix_len, axis=0)
        suffix_lhand = prefix_hand[-1, 0:45]
        suffix_hand = np.hstack((suffix_lhand.reshape(1, -1), suffix_rhand.reshape(1, -1))).repeat(suffix_len, axis=0)

        infill_pose = suffix_pose[0].reshape(1, -1).repeat(infill_len, axis=0)
        infill_orient = suffix_orient[0].reshape(1, -1).repeat(infill_len, axis=0)

        # linear interpolation of transl from prefix last to suffix first 
        # weights = np.array([i/infill_len for i in range(1, infill_len+1)])[..., None]
        # infill_transl = (1-weights)*prefix_transl[-1][None].repeat(infill_len, axis=0) + \
        #                 weights*suffix_transl[0][None].repeat(infill_len, axis=0)

        ### peicewise linear interpolation of transl
        len_for_xy = int(0.75*infill_len)
        len_for_z = int(infill_len-len_for_xy)

        # first, the infill x,y coordinates should move to the target x,y in (0.75*infill_len) len
        weights_xy = np.array([i/len_for_xy for i in range(1, len_for_xy+1)])[..., None]
        weights_xy = np.vstack((weights_xy, np.ones((len_for_z, 1))))
        infill_transl_xy = (1-weights_xy)*prefix_transl[-1][:2][None].repeat(infill_len, axis=0) + \
                            weights_xy*suffix_transl[0][:2][None].repeat(infill_len, axis=0)

        # the z coordinate of suffix should be same till 0.75*infill_len, then should go to target z' in rest of 0.25*infill_len
        weights_z = np.array([i/len_for_z for i in range(1, len_for_z+1)])[..., None]
        weights_z = np.vstack((np.zeros((len_for_xy, 1)), weights_z))
        infill_transl_z = (1-weights_z)*prefix_transl[-1][-1][None, None].repeat(infill_len, axis=0) + \
                            weights_z*suffix_transl[0][-1][None, None].repeat(infill_len, axis=0)
        # final piecewise linear interpolation of transl
        infill_transl = np.hstack((infill_transl_xy, infill_transl_z))

        # infill_hand = suffix_hand[0].reshape(1, -1).repeat(infill_len, axis=0)
        # linear interpolation of hand from prefix last to suffix first
        # infill_rhand = (1-weights)*prefix_hand[-1, 45:][None].repeat(infill_len, axis=0) + \
        #                 weights*suffix_rhand.reshape(1, -1).repeat(infill_len, axis=0)
        
        # linear interpolation of hand for last 0.25*infill_len from prefix_hand to suffix_hand
        infill_rhand = (1-weights_z)*prefix_hand[-1, 45:][None].repeat(infill_len, axis=0) + \
                        weights_z*suffix_rhand.reshape(1, -1).repeat(infill_len, axis=0)
        infill_lhand = suffix_lhand.reshape(1, -1).repeat(infill_len, axis=0)
        infill_hand = np.hstack((infill_lhand, infill_rhand)).astype('float32')        

        assert len(infill_pose)==infill_len and len(suffix_pose)==suffix_len, "infill or suffix len not correct"
        prefix_len, infill_len, suffix_len = len(prefix_pose), len(infill_pose), len(suffix_pose)
        total_len = prefix_len+infill_len+suffix_len
        if total_len>self.max_motion_length:
            print("\nSKIP: In infilling module total length more than max motion length.")
            return
        print(f"\nprefix: {prefix_len}, infill: {infill_len}, suffix: {suffix_len} | total: {total_len}")

        poses = np.vstack((prefix_pose, infill_pose, suffix_pose))
        orient = np.vstack((prefix_orient, infill_orient, suffix_orient))
        transl = np.vstack((prefix_transl, infill_transl, suffix_transl))
        hand = np.vstack((prefix_hand, infill_hand, suffix_hand))
        
        vertices, faces, joints = self.get_joints(smplx_folder, (poses, betas, transl, orient, hand))

        # for i in range(len(vertices)):
        #     vs = vertices[i]
        #     Mesho3d(v=vs, f=faces).write_obj(f"./happy/mesh_{i}.obj")

        joints_22 = joints[:, :self.num_joints]
        origi_joints_22 = joints_22.copy()
        # for i in range(len(joints_22)):
        #     vs = joints_22[i]
        #     Mesho3d(v=vs, f=None).write_obj(f"./happy/jts_{i}.obj")
        joints_22 = np.dot(joints_22, self.trans_matrix)   # change points coordinates from xyz to xzy
        joints_22[..., 0] *= -1

        # plot_3d_motion(f"./happy/input_motion22.mp4", t2m_kinematic_chain, joints_22, 'title', fps=20)



        '''Convert the motion from Joints representation to HML format and do some processing'''
        hm = HMLFormat()
        hm_vec, scale_rt, _, quat_conjugate = hm.convert(joints_22, recover_data=True)
        pad_vals = hm_vec[-1]
        pad_vals[:3] = np.array([0.0, 0.0, 0.0])        # making first 3 values 0, i.e xz velocity and y rotation velocity
        hm_vec = np.vstack((hm_vec,pad_vals[None]))     # padding one frame at last



        # Recover input motion
        # rec_ric_data = hm.recover_from_ric(torch.from_numpy(hm_vec).unsqueeze(0).float(), self.num_joints).numpy()[0]
        # rec_data = qrot_np(quat_conjugate, rec_ric_data)
        # # plot_3d_motion(f"./happy/rec_motion22.mp4", t2m_kinematic_chain, rec_data, 'title', fps=20)

        # rec_data = np.dot(rec_data, self.trans_matrix)
        # rec_data[..., 0] *= -1
        # root_pose_init_xz = origi_joints_22[0][0] * np.array([1, 1, 0])
        # rec_data = (rec_data/scale_rt)+root_pose_init_xz

        # rec_data = self.skeleton_offset_correction(rec_data, origi_joints_22)

        # for i in range(len(rec_data)):
        #     vs = rec_data[i]
        #     Mesho3d(v=vs, f=None).write_obj(f"./happy/jts_rec_{i}.obj")


        # Process HML format input
        motion = hm_vec.copy()
        # padding motion by last frame to make length divisible by 4
        pluslength = (len(motion) // 4 + 1) * 4
        pad_vals = motion[-1]
        pad_vals[:3] = np.array([0.0, 0.0, 0.0])    # making first 3 values 0, i.e xz velocity and y rotation velocity
        motion = np.vstack((motion, np.repeat(pad_vals[None], (pluslength-len(motion)), axis=0)))
        m_length = len(motion)

        "Z Normalization"
        motion = (motion - self.data_mean) / self.data_std

        "Padding"
        if m_length < self.max_motion_length:
            motion = np.concatenate([motion,
                                        np.zeros((self.max_motion_length - m_length, motion.shape[1]))
                                        ], axis=0)
        print(f"After process: {motion.shape}, having motion length: {m_length}")




        '''Preparing Input to Model'''
        dataTensor = torch.from_numpy(motion.T).float().unsqueeze(1).unsqueeze(0)   # [1, 263, 1, 196]
        lenTensor = torch.as_tensor([m_length])                                     # [1]
        maskTensor = torch.arange(dataTensor.shape[-1], device=lenTensor.device).expand(len(lenTensor), dataTensor.shape[-1]) < lenTensor.unsqueeze(1)
        maskTensor = maskTensor.unsqueeze(1).unsqueeze(1)

        input_motion = dataTensor
        model_kwargs = {'y': {'mask': maskTensor, 'lengths': lenTensor}}    # conditions
        model_kwargs['y'].update({'is_transition': torch.zeros(1)})

        input_motion = input_motion.to(self.device)
        if self.args.text_condition != '':
            texts = [self.args.text_condition]
            model_kwargs['y']['text'] = texts
        model_kwargs['y']['text'] = texts

        model_kwargs['y']['inpainted_motion'] = input_motion

        infill_frame_start, infill_frame_end = prefix_len-3, prefix_len+infill_len      # IMP: give last 3 frame of prefix to infill aswell
        model_kwargs['y']['inpainting_mask'] = torch.tensor(self.get_inpainting_mask(self.args.inpainting_mask, input_motion.shape, 
                                                                                lengths=model_kwargs['y']['lengths'], 
                                                                                frame_start=infill_frame_start, frame_end=infill_frame_end)).float().to(self.device)

        print("Creating model and diffusion...")
        DiffusionClass = InpaintingGaussianDiffusion if self.args_list[0].filter_noise else SpacedDiffusion
        model, diffusion = load_model_blending_and_diffusion(self.args_list, self.device, DiffusionClass=DiffusionClass)


        print(f'### Start sampling')
        # add CFG scale to batch
        model_kwargs['y']['scale'] = torch.ones(self.args.batch_size, device=self.device) * self.args.guidance_param

        sample_fn = diffusion.p_sample_loop

        sample = sample_fn(
            model,
            (self.args.batch_size, model.njoints, model.nfeats, self.max_frames),
            clip_denoised=False,
            model_kwargs=model_kwargs,
            skip_timesteps=0,  # 0 is the default value - i.e. don't skip any step
            init_image=input_motion,
            progress=True,
            dump_steps=None,
            noise=None,
            const_noise=False,
        )


        # Recover XYZ *positions* from HumanML3D vector representation
        if model.data_rep == 'hml_vec':
            n_joints = 22 if sample.shape[1] == 263 else 21
            sample = self.inv_transform(sample.cpu().permute(0, 2, 3, 1)).float()
            sample = hm.recover_from_ric(sample, n_joints)
            sample = sample.view(-1, *sample.shape[2:])[0, :m_length]
            sample = sample.cpu().numpy()

            quat_conjugate = np.vstack((quat_conjugate, quat_conjugate[-1][None].repeat(m_length-quat_conjugate.shape[0], axis=0)))
            sample = qrot_np(quat_conjugate, sample)
            sample = np.dot(sample, self.trans_matrix)
            sample[..., 0] *= -1
            root_pose_init_xz = origi_joints_22[0][0] * np.array([1, 1, 0])
            sample = (sample/scale_rt)+root_pose_init_xz
            sample = sample[:total_len]     # take only frames of prefix+infill+suffix

            sample_joints = self.skeleton_offset_correction(sample, origi_joints_22)
            
            # for i in range(len(sample_joints)):
            #     vs = sample_joints[i]
            #     Mesho3d(v=vs, f=None).write_obj(f"./happy/jts_sample_{i}.obj")
        
        params = self.get_smplx_params(sample_joints[infill_frame_start:infill_frame_end], betas=betas, device=self.device) # giving only infilled frames to IK engine
        sample_pose = params['pose_body']
        sample_orient = params['root_orient']
        sample_trans = params['trans']
        sample_hand = hand

        # vertices, faces, joints = self.get_joints(smplx_folder, (sample_pose, betas, sample_trans, sample_orient, sample_hand))
        # for i in range(len(vertices)):
        #     vs = vertices[i]
        #     Mesho3d(v=vs, f=faces).write_obj(f"./happy/mesh_{i}.obj")

        final_poses = np.vstack((sample_pose, suffix_pose))
        final_orient = np.vstack((sample_orient, suffix_orient))
        final_transl = np.vstack((sample_trans, suffix_transl))

        return (final_poses, final_transl, final_orient, sample_hand[infill_frame_start:], infill_frame_start, infill_frame_end)



    def get_smplx_params(self, motion, betas, device, body_model_type="smplx", gender='neutral', batch_size=128, verbosity=0):
        '''
        Given joints sequence, get smplx parameters
        '''
        num_betas = len(betas)

        if body_model_type=="smplx" and gender=="neutral":
            self.bm_fname = os.path.join(self.bm_fname, "smplx", "SMPLX_NEUTRAL.npz")

        # create source and target key points and make sure they are index aligned
        data_loss = torch.nn.MSELoss(reduction='sum')

        stepwise_weights = [
            {'data': 10., 'poZ_body': .01, 'betas': .5},
        ]

        optimizer_args = {'type': 'LBFGS', 'max_iter': 300, 'lr': 1, 'tolerance_change': 1e-4, 'history_size': 200}
        ik_engine = IK_Engine(vposer_expr_dir=self.vposer_expr_dir,
                              verbosity=verbosity,
                              display_rc=(2, 2),
                              data_loss=data_loss,
                              num_betas=num_betas,
                              stepwise_weights=stepwise_weights,
                              optimizer_args=optimizer_args).to(device)
        
        all_results = {}
        batched_frames = create_list_chunks(np.arange(len(motion)), batch_size, overlap_size=0, cut_smaller_batches=False)
        
        if verbosity<2:
            batched_frames = tqdm(batched_frames, desc='VPoser Advanced IK')


        known_body_params = {'betas': betas}
        for cur_frame_ids in batched_frames:

            target_pts = torch.from_numpy(motion[cur_frame_ids, :self.num_joints]).type(torch.float32).to(device)

            source_pts = SourceKeyPoints(bm=self.bm_fname, n_joints=self.num_joints, num_betas=num_betas).to(
                device)

            ik_res = ik_engine(source_pts, target_pts, known_body_params)       # sending betas as known parameters

            ik_res_detached = {k: c2c(v) for k, v in ik_res.items()}
            nan_mask = np.isnan(ik_res_detached['trans']).sum(-1) != 0
            if nan_mask.sum() != 0:
                print("\nSKIP: While optimizing for SMPL-X parameters got Nan as result in Motion Infilling step")
                return
            for k, v in ik_res_detached.items():
                if k not in all_results: all_results[k] = []
                all_results[k].append(v)

        d = {k: np.concatenate(v, axis=0) for k, v in all_results.items()}
        # d['betas'] = np.median(d['betas'], axis=0)
        # transformed_d = self.transform_smpl_coordinate(bm_fname=self.bm_fname, trans=d['trans'], root_orient=d['root_orient'],
        #                                           betas=d['betas'], rotxyz=[90, 0, 0])
        # d.update(transformed_d)

        # d['poses'] = np.concatenate([d['root_orient'], d['pose_body'], np.zeros([len(d['pose_body']), 99])], axis=1)

        # d['surface_model_type'] = body_model_type
        # d['gender'] = gender
        # d['mocap_frame_rate'] = 30
        # d['num_betas'] = num_betas
        # np.savez("./happy/savings.npz", **d)
        # logger.success(f'created: {out_fname}')

        return d


    def transform_smpl_coordinate(self, bm_fname: Path, trans: np.ndarray,
                              root_orient: np.ndarray, betas: np.ndarray, rotxyz: Union[np.ndarray, List]) -> Dict:
        """
        rotates smpl parameters while taking into account non-zero center of rotation for smpl
        Parameters
        ----------
        bm_fname: body model filename
        trans: Nx3
        root_orient: Nx3
        betas: num_betas
        rotxyz: desired XYZ rotation in degrees

        Returns
        -------

        """
        if isinstance(rotxyz, list):
            rotxyz = np.array(rotxyz).reshape(1, 3)
        if betas.ndim == 1: betas = betas[None]
        if betas.ndim == 2 and betas.shape[0] != 1:
            # logger.warning(
            #     f'betas should be the same for the entire sequence. 2D np.array with 1 x num_betas: {betas.shape}. taking the mean')
            betas = np.mean(betas, keepdims=True, axis=0)
        transformation_euler = np.deg2rad(rotxyz)

        coord_change_matrot = R.from_euler('XYZ', transformation_euler.reshape(1, 3)).as_matrix().reshape(3, 3)
        bm = BodyModel_(bm_fname=bm_fname,
                    num_betas=betas.shape[1])
        pelvis_offset = c2c(bm(**{'betas': torch.from_numpy(betas).type(torch.float32)}).Jtr[[0], 0])

        root_matrot = R.from_rotvec(root_orient).as_matrix().reshape([-1, 3, 3])

        transformed_root_orient_matrot = np.matmul(coord_change_matrot, root_matrot.T).T
        transformed_root_orient = R.from_matrix(transformed_root_orient_matrot).as_rotvec()
        transformed_trans = np.matmul(coord_change_matrot, (trans + pelvis_offset).T).T - pelvis_offset

        return {'root_orient': transformed_root_orient.astype(np.float32),
                'trans': transformed_trans.astype(np.float32), }



    # @staticmethod
    def get_joints(self, smplx_folder: str, pkl):
        poses, betas, transl, orient, hand = pkl

        body_model = smplx.create(smplx_folder, model_type='smplx',
                gender='neutral', ext='npz',
                num_betas=len(betas),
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
                batch_size=len(poses),
            ).eval()

        torch_param = {}
        torch_param['body_pose'] = torch.tensor(poses)
        torch_param['betas'] = torch.tensor(betas).reshape(1, -1).repeat(len(poses), 1)
        torch_param['transl'] = torch.tensor(transl)
        torch_param['global_orient'] = torch.tensor(orient)
        torch_param['left_hand_pose'] = torch.tensor(hand[:, 0:45])  # hand_pose[:, 0:45]
        torch_param['right_hand_pose'] = torch.tensor(hand[:, 45:])   # hand_pose[:, 45:]
        output = body_model(return_verts=True, **torch_param)

        return output.vertices.detach().cpu().numpy(), body_model.faces, output.joints.detach().cpu().numpy()
    


class SourceKeyPoints(torch.nn.Module):
    def __init__(self,
                 bm: Union[str, BodyModel_],
                 n_joints: int = 22,
                #  kpts_colors: Union[np.ndarray, None] = None,
                 num_betas=16
                 ):
        super(SourceKeyPoints, self).__init__()

        self.bm = BodyModel_(bm, num_betas=num_betas, persistant_buffer=False) if isinstance(bm, str) else bm
        self.bm_f = []  # self.bm.f
        self.n_joints = n_joints
        # self.kpts_colors = np.array(
        #     [Color('grey').rgb for _ in range(n_joints)]) if kpts_colors == None else kpts_colors

    def forward(self, body_parms):
        new_body = self.bm(**body_parms)

        return {'source_kpts': new_body.Jtr[:, :self.n_joints], 'body': new_body}