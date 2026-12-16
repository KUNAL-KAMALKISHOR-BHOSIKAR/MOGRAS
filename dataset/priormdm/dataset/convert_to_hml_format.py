from os.path import join as pjoin

from dataset.priormdm.dataset.common.skeleton import Skeleton, t2m_raw_offsets, t2m_kinematic_chain
import numpy as np
import os
from dataset.priormdm.dataset.common.quaternion import *

import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mpl_toolkits.mplot3d.axes3d as p3

import torch
from tqdm import tqdm
import os

n_raw_offsets = torch.from_numpy(t2m_raw_offsets)
kinematic_chain = t2m_kinematic_chain


def plot_3d_motion(save_path, kinematic_tree, joints, title, figsize=(10, 10), fps=120, radius=4):
    #     matplotlib.use('Agg')

        title_sp = title.split(' ')
        if len(title_sp) > 10:
            title = '\n'.join([' '.join(title_sp[:10]), ' '.join(title_sp[10:])])
        def init():
            ax.set_xlim3d([-radius / 2, radius / 2])
            ax.set_ylim3d([0, radius])
            ax.set_zlim3d([0, radius])
            # print(title)
            fig.suptitle(title, fontsize=20)
            ax.grid(b=False)

        def plot_xzPlane(minx, maxx, miny, minz, maxz):
            ## Plot a plane XZ
            verts = [
                [minx, miny, minz],
                [minx, miny, maxz],
                [maxx, miny, maxz],
                [maxx, miny, minz]
            ]
            xz_plane = Poly3DCollection([verts])
            xz_plane.set_facecolor((0.5, 0.5, 0.5, 0.5))
            ax.add_collection3d(xz_plane)

        #         return ax

        # (seq_len, joints_num, 3)
        data = joints.copy().reshape(len(joints), -1, 3)
        fig = plt.figure(figsize=figsize)
        ax = p3.Axes3D(fig)
        init()
        MINS = data.min(axis=0).min(axis=0)
        MAXS = data.max(axis=0).max(axis=0)
        colors = ['red', 'blue', 'black', 'red', 'blue',  
                'darkblue', 'darkblue', 'darkblue', 'darkblue', 'darkblue',
                'darkred', 'darkred','darkred','darkred','darkred']
        frame_number = data.shape[0]
        #     print(data.shape)

        height_offset = MINS[1]
        data[:, :, 1] -= height_offset
        trajec = data[:, 0, [0, 2]]
        
        data[..., 0] -= data[:, 0:1, 0]
        data[..., 2] -= data[:, 0:1, 2]

        #     print(trajec.shape)

        def update(index):
            #         print(index)
            ax.lines = []
            ax.collections = []
            ax.view_init(elev=120, azim=-90)
            ax.dist = 7.5
            #         ax =
            plot_xzPlane(MINS[0]-trajec[index, 0], MAXS[0]-trajec[index, 0], 0, MINS[2]-trajec[index, 1], MAXS[2]-trajec[index, 1])
    #         ax.scatter(data[index, :22, 0], data[index, :22, 1], data[index, :22, 2], color='black', s=3)
            
            if index > 1:
                ax.plot3D(trajec[:index, 0]-trajec[index, 0], np.zeros_like(trajec[:index, 0]), trajec[:index, 1]-trajec[index, 1], linewidth=1.0,
                        color='blue')
            #             ax = plot_xzPlane(ax, MINS[0], MAXS[0], 0, MINS[2], MAXS[2])
            
            
            for i, (chain, color) in enumerate(zip(kinematic_tree, colors)):
    #             print(color)
                if i < 5:
                    linewidth = 4.0
                else:
                    linewidth = 2.0
                ax.plot3D(data[index, chain, 0], data[index, chain, 1], data[index, chain, 2], linewidth=linewidth, color=color)
            #         print(trajec[:index, 0].shape)

            plt.axis('off')
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.set_zticklabels([])

        ani = FuncAnimation(fig, update, frames=frame_number, interval=1000/fps, repeat=False)
        writer = PillowWriter(fps=fps) 

        save_path = save_path[:-3]+"gif"
        ani.save(save_path, writer=writer)
        plt.close()



class HMLFormat():
    def __init__(self, n_raw_offsets=n_raw_offsets, kinematic_chain=kinematic_chain):
        self.l_idx1, self.l_idx2 = 5, 8
        # Right/Left foot
        self.fid_r, self.fid_l = [8, 11], [7, 10]
        # Face direction, r_hip, l_hip, sdr_r, sdr_l
        self.face_joint_indx = [2, 1, 17, 16]
        # l_hip, r_hip
        self.r_hip, self.l_hip = 2, 1
        self.joints_num = 22
        self.n_raw_offsets = n_raw_offsets
        self.kinematic_chain = kinematic_chain
    
    def uniform_skeleton(self, positions, target_offset):
        src_skel = Skeleton(self.n_raw_offsets, self.kinematic_chain, 'cpu')
        src_offset = src_skel.get_offsets_joints(torch.from_numpy(positions[0]))
        src_offset = src_offset.numpy()
        tgt_offset = target_offset.numpy()
        # print(src_offset)
        # print(tgt_offset)
        '''Calculate Scale Ratio as the ratio of legs'''
        src_leg_len = np.abs(src_offset[self.l_idx1]).max() + np.abs(src_offset[self.l_idx2]).max()
        tgt_leg_len = np.abs(tgt_offset[self.l_idx1]).max() + np.abs(tgt_offset[self.l_idx2]).max()

        scale_rt = tgt_leg_len / src_leg_len
        # print(scale_rt)
        src_root_pos = positions[:, 0]
        tgt_root_pos = src_root_pos * scale_rt

        '''Inverse Kinematics'''
        quat_params = src_skel.inverse_kinematics_np(positions, self.face_joint_indx)
        # print(quat_params.shape)

        '''Forward Kinematics'''
        src_skel.set_offset(target_offset)
        new_joints = src_skel.forward_kinematics_np(quat_params, tgt_root_pos)
        return new_joints, scale_rt

    def process_file(self, positions, feet_thre, tgt_offsets):
        # (seq_len, joints_num, 3)
        #     '''Down Sample'''
        #     positions = positions[::ds_num]
        # plot_3d_motion("./positions_initial.mp4", kinematic_chain, positions, 'title', fps=20)

        '''Uniform Skeleton'''
        positions, scale_rt = self.uniform_skeleton(positions, tgt_offsets)

        ''' Put on Floor
            ### Comment this, as it would change my origin data
        '''
        # floor_height = positions.min(axis=0).min(axis=0)[1]
        # positions[:, :, 1] -= floor_height

        # plot_3d_motion("./positions_1.mp4", kinematic_chain, positions, 'title', fps=20)

        '''XZ at origin'''
        root_pos_init = positions[0]
        root_pose_init_xz = root_pos_init[0] * np.array([1, 0, 1])
        positions = positions - root_pose_init_xz

        # '''Move the first pose to origin '''
        # root_pos_init = positions[0]
        # positions = positions - root_pos_init[0]

        ''' All initially face Z+'''
        r_hip, l_hip, sdr_r, sdr_l = self.face_joint_indx
        across1 = root_pos_init[r_hip] - root_pos_init[l_hip]
        across2 = root_pos_init[sdr_r] - root_pos_init[sdr_l]
        across = across1 + across2
        across = across / np.sqrt((across ** 2).sum(axis=-1))[..., np.newaxis]

        # forward (3,), rotate around y-axis
        forward_init = np.cross(np.array([[0, 1, 0]]), across, axis=-1)
        # forward (3,)
        forward_init = forward_init / np.sqrt((forward_init ** 2).sum(axis=-1))[..., np.newaxis]

        target = np.array([[0, 0, 1]])
        root_quat_init = qbetween_np(forward_init, target)
        root_quat_init = np.ones(positions.shape[:-1] + (4,)) * root_quat_init
        quat_conjugate = np.array([1, -1, -1, -1]) * root_quat_init

        positions_b = positions.copy()

        positions = qrot_np(root_quat_init, positions)

        # plot_3d_motion("./positions_2.mp4", kinematic_chain, positions, 'title', fps=20)


        '''New ground truth positions'''
        global_positions = positions.copy()

        # import matplotlib.pyplot as plt
        # plt.plot(positions_b[:, 0, 0], positions_b[:, 0, 2], marker='*')
        # plt.plot(positions[:, 0, 0], positions[:, 0, 2], marker='o', color='r')
        # plt.xlabel('x')
        # plt.ylabel('z')
        # plt.axis('equal')
        # plt.savefig("./dig.png")

        """ Get Foot Contacts """

        def foot_detect(positions, thres):
            velfactor, heightfactor = np.array([thres, thres]), np.array([3.0, 2.0])

            feet_l_x = (positions[1:, self.fid_l, 0] - positions[:-1, self.fid_l, 0]) ** 2
            feet_l_y = (positions[1:, self.fid_l, 1] - positions[:-1, self.fid_l, 1]) ** 2
            feet_l_z = (positions[1:, self.fid_l, 2] - positions[:-1, self.fid_l, 2]) ** 2
            #     feet_l_h = positions[:-1,fid_l,1]
            #     feet_l = (((feet_l_x + feet_l_y + feet_l_z) < velfactor) & (feet_l_h < heightfactor)).astype(np.float)
            feet_l = ((feet_l_x + feet_l_y + feet_l_z) < velfactor).astype(np.float32)

            feet_r_x = (positions[1:, self.fid_r, 0] - positions[:-1, self.fid_r, 0]) ** 2
            feet_r_y = (positions[1:, self.fid_r, 1] - positions[:-1, self.fid_r, 1]) ** 2
            feet_r_z = (positions[1:, self.fid_r, 2] - positions[:-1, self.fid_r, 2]) ** 2
            #     feet_r_h = positions[:-1,fid_r,1]
            #     feet_r = (((feet_r_x + feet_r_y + feet_r_z) < velfactor) & (feet_r_h < heightfactor)).astype(np.float)
            feet_r = (((feet_r_x + feet_r_y + feet_r_z) < velfactor)).astype(np.float32)
            return feet_l, feet_r
        #
        feet_l, feet_r = foot_detect(positions, feet_thre)
        # feet_l, feet_r = foot_detect(positions, 0.002)

        '''Quaternion and Cartesian representation'''
        r_rot = None

        def get_rifke(positions):
            '''Local pose'''
            positions[..., 0] -= positions[:, 0:1, 0]
            positions[..., 2] -= positions[:, 0:1, 2]
            '''All pose face Z+'''
            positions = qrot_np(np.repeat(r_rot[:, None], positions.shape[1], axis=1), positions)
            return positions

        def get_quaternion(positions):
            skel = Skeleton(n_raw_offsets, kinematic_chain, "cpu")
            # (seq_len, joints_num, 4)
            quat_params = skel.inverse_kinematics_np(positions, self.face_joint_indx, smooth_forward=False)

            '''Fix Quaternion Discontinuity'''
            quat_params = qfix(quat_params)
            # (seq_len, 4)
            r_rot = quat_params[:, 0].copy()
            #     print(r_rot[0])
            '''Root Linear Velocity'''
            # (seq_len - 1, 3)
            velocity = (positions[1:, 0] - positions[:-1, 0]).copy()
            #     print(r_rot.shape, velocity.shape)
            velocity = qrot_np(r_rot[1:], velocity)
            '''Root Angular Velocity'''
            # (seq_len - 1, 4)
            r_velocity = qmul_np(r_rot[1:], qinv_np(r_rot[:-1]))
            quat_params[1:, 0] = r_velocity
            # (seq_len, joints_num, 4)
            return quat_params, r_velocity, velocity, r_rot

        def get_cont6d_params(positions):
            skel = Skeleton(n_raw_offsets, kinematic_chain, "cpu")
            # (seq_len, joints_num, 4)
            quat_params = skel.inverse_kinematics_np(positions, self.face_joint_indx, smooth_forward=True)

            '''Quaternion to continuous 6D'''
            cont_6d_params = quaternion_to_cont6d_np(quat_params)
            # (seq_len, 4)
            r_rot = quat_params[:, 0].copy()
            #     print(r_rot[0])
            '''Root Linear Velocity'''
            # (seq_len - 1, 3)
            velocity = (positions[1:, 0] - positions[:-1, 0]).copy()
            #     print(r_rot.shape, velocity.shape)
            velocity = qrot_np(r_rot[1:], velocity)
            '''Root Angular Velocity'''
            # (seq_len - 1, 4)
            r_velocity = qmul_np(r_rot[1:], qinv_np(r_rot[:-1]))
            # (seq_len, joints_num, 4)
            return cont_6d_params, r_velocity, velocity, r_rot

        cont_6d_params, r_velocity, velocity, r_rot = get_cont6d_params(positions)
        positions = get_rifke(positions)

        #     trejec = np.cumsum(np.concatenate([np.array([[0, 0, 0]]), velocity], axis=0), axis=0)
        #     r_rotations, r_pos = recover_ric_glo_np(r_velocity, velocity[:, [0, 2]])

        # plt.plot(positions_b[:, 0, 0], positions_b[:, 0, 2], marker='*')
        # plt.plot(ground_positions[:, 0, 0], ground_positions[:, 0, 2], marker='o', color='r')
        # plt.plot(trejec[:, 0], trejec[:, 2], marker='^', color='g')
        # plt.plot(r_pos[:, 0], r_pos[:, 2], marker='s', color='y')
        # plt.xlabel('x')
        # plt.ylabel('z')
        # plt.axis('equal')
        # plt.show()

        '''Root height'''
        root_y = positions[:, 0, 1:2]

        '''Root rotation and linear velocity'''
        # (seq_len-1, 1) rotation velocity along y-axis
        # (seq_len-1, 2) linear velovity on xz plane
        r_velocity = np.arcsin(r_velocity[:, 2:3])
        l_velocity = velocity[:, [0, 2]]
        #     print(r_velocity.shape, l_velocity.shape, root_y.shape)
        root_data = np.concatenate([r_velocity, l_velocity, root_y[:-1]], axis=-1)

        '''Get Joint Rotation Representation'''
        # (seq_len, (joints_num-1) *6) quaternion for skeleton joints
        rot_data = cont_6d_params[:, 1:].reshape(len(cont_6d_params), -1)

        '''Get Joint Rotation Invariant Position Represention'''
        # (seq_len, (joints_num-1)*3) local joint position
        ric_data = positions[:, 1:].reshape(len(positions), -1)

        '''Get Joint Velocity Representation'''
        # (seq_len-1, joints_num*3)
        local_vel = qrot_np(np.repeat(r_rot[:-1, None], global_positions.shape[1], axis=1),
                            global_positions[1:] - global_positions[:-1])
        local_vel = local_vel.reshape(len(local_vel), -1)

        '''
        HML Representation Format
        1. root_data: [rotation_velocity along y-axis (seq_len-1, 1) || linear_velocity on xz plane (seq_len-1, 2) || root height (seq_len-1, 1)]
                    : (total size 4) INDEX [0:4]
        2. ric_data: [local joint positions (seq_len, (joints_num-1)*3)]
                    : (total size 63) INDEX [4:67]
        3. rot_data: [quaternion for skeleton joints (seq_len, (joints_num-1) *6)]
                    : (total size 126) INDEX [67:193]
        4. local_vel: [joint velocities (seq_len-1, joints_num*3)]
                    : (total size 66) INDEX [193:259]
        5. feet_info: [left feet contact (seq_len-1, 2) || right feet contact (seq_len-1, 2)]
                    : (total size 4) INDEX [259:263]
        '''
        data = root_data
        data = np.concatenate([data, ric_data[:-1]], axis=-1)
        data = np.concatenate([data, rot_data[:-1]], axis=-1)
        #     print(data.shape, local_vel.shape)
        data = np.concatenate([data, local_vel], axis=-1)
        data = np.concatenate([data, feet_l, feet_r], axis=-1)

        return data, global_positions, positions, l_velocity, scale_rt, root_pose_init_xz, quat_conjugate


    # Recover global angle and positions for rotation data
    # root_rot_velocity (B, seq_len, 1)
    # root_linear_velocity (B, seq_len, 2)
    # root_y (B, seq_len, 1)
    # ric_data (B, seq_len, (joint_num - 1)*3)
    # rot_data (B, seq_len, (joint_num - 1)*6)
    # local_velocity (B, seq_len, joint_num*3)
    # foot contact (B, seq_len, 4)
    def recover_root_rot_pos(self, data):
        rot_vel = data[..., 0]
        r_rot_ang = torch.zeros_like(rot_vel).to(data.device)
        '''Get Y-axis rotation from rotation velocity'''
        r_rot_ang[..., 1:] = rot_vel[..., :-1]
        r_rot_ang = torch.cumsum(r_rot_ang, dim=-1)

        r_rot_quat = torch.zeros(data.shape[:-1] + (4,)).to(data.device)
        r_rot_quat[..., 0] = torch.cos(r_rot_ang)
        r_rot_quat[..., 2] = torch.sin(r_rot_ang)

        r_pos = torch.zeros(data.shape[:-1] + (3,)).to(data.device)
        r_pos[..., 1:, [0, 2]] = data[..., :-1, 1:3]
        '''Add Y-axis rotation to root position'''
        r_pos = qrot(qinv(r_rot_quat), r_pos)

        r_pos = torch.cumsum(r_pos, dim=-2)

        r_pos[..., 1] = data[..., 3]
        return r_rot_quat, r_pos

    def recover_from_rot(self, data, joints_num, skeleton):
        r_rot_quat, r_pos = self.recover_root_rot_pos(data)

        r_rot_cont6d = quaternion_to_cont6d(r_rot_quat)

        start_indx = 1 + 2 + 1 + (joints_num - 1) * 3
        end_indx = start_indx + (joints_num - 1) * 6
        cont6d_params = data[..., start_indx:end_indx]
        #     print(r_rot_cont6d.shape, cont6d_params.shape, r_pos.shape)
        cont6d_params = torch.cat([r_rot_cont6d, cont6d_params], dim=-1)
        cont6d_params = cont6d_params.view(-1, joints_num, 6)

        positions = skeleton.forward_kinematics_cont6d(cont6d_params, r_pos)

        return positions

    def recover_from_ric(self, data, joints_num):
        r_rot_quat, r_pos = self.recover_root_rot_pos(data)
        positions = data[..., 4:(joints_num - 1) * 3 + 4]
        positions = positions.view(positions.shape[:-1] + (-1, 3))

        '''Add Y-axis rotation to local joints'''
        positions = qrot(qinv(r_rot_quat[..., None, :]).expand(positions.shape[:-1] + (4,)), positions)

        '''Add root XZ to joints'''
        positions[..., 0] += r_pos[..., 0:1]
        positions[..., 2] += r_pos[..., 2:3]

        '''Concate root and joints'''
        positions = torch.cat([r_pos.unsqueeze(-2), positions], dim=-2)

        return positions



    def convert(self, joints_xzy, recover_data=False):
        # Get offsets of target skeleton
        # example_data = np.load(os.path.join("data/mdm/joints/", "000021" + '.npy'))
        # example_data = example_data.reshape(len(example_data), -1, 3)
        # example_data = torch.from_numpy(example_data)
        # tgt_skel = Skeleton(n_raw_offsets, kinematic_chain, 'cpu')
        # tgt_offsets = tgt_skel.get_offsets_joints(example_data[0])
        tgt_offsets = np.load("./dataset/priormdm/dataset/tgt_offsets_for_hmlconvert.npy")
        tgt_offsets = torch.from_numpy(tgt_offsets)
        
        source_data = joints_xzy[:, :self.joints_num]
        data, ground_positions, positions, l_velocity, scale_rt, root_pose_init_xz, quat_conjugate = self.process_file(source_data, 0.002, tgt_offsets)
        '''
        # here padding data by data's last frame 50 times
        pad_vals = data[-1]
        pad_vals[:3] = np.array([0.0, 0.0, 0.0])
        data = np.vstack((data, np.repeat(pad_vals[None], 50, axis=0)))
        '''
        # add "root_pose_init_xz" and use "quat_conjugate" to rec_data to get exact input data.

        if recover_data:
            # To recover the original input data as joints,
            rec_ric_data = self.recover_from_ric(torch.from_numpy(data).unsqueeze(0).float(), self.joints_num).numpy()[0]
            rec_ric_data += root_pose_init_xz
            rec_data = np.vstack((rec_ric_data, rec_ric_data[-1][None]))
            # quat_conjugate = np.vstack((quat_conjugate, np.repeat(quat_conjugate[-1][None], 50, axis=0))) # Use when padding input data, padding last frame 50 times
            rec_data = qrot_np(quat_conjugate, rec_data)
            # plot_3d_motion("./positions_rec.mp4", kinematic_chain, rec_data, 'title', fps=20)
        
        return data, scale_rt, root_pose_init_xz, quat_conjugate



