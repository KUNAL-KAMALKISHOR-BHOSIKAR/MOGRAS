import os
import sys
sys.path.append(os.path.abspath('./'))
from bps_torch.bps import bps_torch
from goal.tools.objectmodel import ObjectModel
from goal.tools.utils import aa2rotmat, append2dict, params2torch, rotate, rotmat2aa, rotmul, to_cpu, to_tensor, torch2np
from natsort import natsorted
from pyquaternion import Quaternion as Q
from tqdm import tqdm
from trimesh import transform_points
from utils.smplx_util import SMPLX_Util
import argparse
import cProfile
import glob
import numpy as np
import pickle
import smplx
import torch
import trimesh
import utils.configuration as config

class Process():
    def __init__(self, action, phase):
        self.action = action
        self.phase = phase

        self.obj_meshes_dir = config.obj_meshes_dir     # contact_meshes(.ply files of objects inside this)
        self.sbj_dir = config.sbj_dir       # different smplx files
        self.align_data_folder = config.align_data_folder       # inside this folder we have walk folder and some gnet files
        self.pure_motion_folder = config.pure_motion_folder     # inside walk folder of pure motion
        self.smplx_folder = config.smplx_folder     # smplx files
        self.scene_folder = config.scannet_folder       # different scenes
        self.refined_scene_folder = config.refined_scannet_folder       # refined scenes obj files
        self.refined_scene_folder_npy = config.preprocess_refined_scene_folder      # refined preprocessed npy scene files

        bps_orig_path = os.path.join(self.obj_meshes_dir, '..', 'bps.pt')
        self.bps_torch = bps_torch()
        self.bps = torch.load(bps_orig_path)
        print(f"\nLoaded bps from {bps_orig_path}")

        scen_bps_orig_path = os.path.join(self.sbj_dir, '..', 'scene_bps.pt')
        print(f"\nLoaded bps from {scen_bps_orig_path}")

        self.verts_ids = to_tensor(np.load(os.path.join(self.sbj_dir, 'verts_ids_0512.npy')), dtype=torch.long)
        self.rh_verts_ids = to_tensor(np.load(os.path.join(self.sbj_dir, 'rhand_smplx_ids.npy')), dtype=torch.long)

        self.aligns = natsorted(glob.glob(os.path.join(self.align_data_folder, '{}/{}/*/anno.pkl'.format(action, phase)))) 
        print(f"\nWorking on {self.phase} split...")

        self.num_betas = config.num_betas
        assert self.num_betas==10, "Num betas not 10?"

        # loading grasp objects
        self.val_grab_objects = ['apple.ply', 'toothbrush.ply', 'elephant.ply', 'hand.ply']
        self.test_grab_objects = ['mug.ply', 'wineglass.ply', 'camera.ply', 'binoculars.ply', 'fryingpan.ply', 'toothpaste.ply']
        
        all_files = os.listdir(self.obj_meshes_dir)
        all_files = [fname for fname in all_files if fname.endswith('.ply')]
        # assert len(all_files)==50, "\n Number of contact meshes are more than 50! Check for redudant meshes."

        self.train_grab_objects = list(set(all_files) - set(self.val_grab_objects) - set(self.test_grab_objects) - set(['eyeglasses.ply', 'flute.ply', 'headphones.ply'])) 
        # assert len(self.train_grab_objects)==37 and len(self.val_grab_objects)==4 and len(self.test_grab_objects)==6, "\n Grab objects splits not as expected."

        self.obj_info_save_name = 'obj_info_test.npy'
        self.sv_path = os.path.join(self.align_data_folder, self.obj_info_save_name)
        if os.path.exists(self.sv_path):
            self.obj_info = np.load(self.sv_path, allow_pickle=True).item()
        else:
            self.obj_info = {}
            self.load_obj_verts(self.test_grab_objects)

    def _transform_smplx_from_origin_to_sampled_position(
        self,
        sampled_trans: np.ndarray,
        sampled_rotat: np.ndarray,
        origin_trans: np.ndarray,
        origin_orient: np.ndarray,
        origin_pelvis: np.ndarray,
        anchor_frame: int=0,
    ):
        """ Convert original smplx parameters to transformed smplx parameters

        Args:
            sampled_trans: sampled valid position
            sampled_rotat: sampled valid rotation
            origin_trans: original trans param array
            origin_orient: original orient param array
            origin_pelvis: original pelvis trajectory
            anchor_frame: the anchor frame index for transform motion, this value is very important!!!
        
        Return:
            Transformed trans, Transformed orient, Transformed pelvis
        """
        position = sampled_trans
        rotat = sampled_rotat

        T1 = np.eye(4, dtype=np.float32)
        T1[0:2, -1] = -origin_pelvis[anchor_frame, 0:2]
        T2 = Q(axis=[0, 0, 1], angle=rotat).transformation_matrix.astype(np.float32)
        T3 = np.eye(4, dtype=np.float32)
        T3[0:3, -1] = position
        T = T3 @ T2 @ T1

        trans_t = []
        orient_t = []
        for i in range(len(origin_trans)):
            t_, o_ = SMPLX_Util.convert_smplx_verts_transfomation_matrix_to_body(T, origin_trans[i], origin_orient[i], origin_pelvis[i])
            trans_t.append(t_)
            orient_t.append(o_)
        
        trans_t = np.array(trans_t)
        orient_t = np.array(orient_t)
        pelvis_t = transform_points(origin_pelvis, T)
        return trans_t, orient_t, pelvis_t
    
    def get_sbj_model(self, pkl):
        cur_orient, pose_body, pose_hand, cur_trans, betas = pkl

        cur_orient = cur_orient[-1][None]
        pose_body = pose_body[-1][None]
        pose_hand = pose_hand[-1][None]
        cur_trans = cur_trans[-1][None]

        bs = len(cur_trans)
        cur_sbj = {'global_orient': cur_orient,
                    'body_pose': pose_body,

                    'jaw_pose': np.zeros((bs, 3), dtype=np.float32),
                    'leye_pose': np.zeros((bs, 3), dtype=np.float32),
                    'reye_pose': np.zeros((bs, 3), dtype=np.float32),

                    'left_hand_pose': pose_hand[:, 0:45],
                    'right_hand_pose': pose_hand[:, 45:],

                    'transl': cur_trans,
                    'betas': betas[None].repeat(bs, 0),
                    'fullpose': np.zeros((bs, 165), dtype=np.float32)}
        return cur_sbj, bs
    
    def prepare_params_(self, params, rel_trans = None, dtype = np.float32):
        n_params = {k: v.astype(dtype)  for k, v in params.items()}
        if rel_trans is not None:
            n_params['transl'] -= rel_trans
        return n_params
    
    def get_body_offset(self, betas, sbj):
        bs = sbj.batch_size
        canon_sbj = {'global_orient': np.zeros((bs, 3), dtype=np.float32),
                    'body_pose': np.zeros((bs, 63), dtype=np.float32),

                    'jaw_pose': np.zeros((bs, 3), dtype=np.float32),
                    'leye_pose': np.zeros((bs, 3), dtype=np.float32),
                    'reye_pose': np.zeros((bs, 3), dtype=np.float32),

                    'left_hand_pose': np.zeros((bs, 45), dtype=np.float32),
                    'right_hand_pose': np.zeros((bs, 45), dtype=np.float32),

                    'transl': np.zeros((bs, 3), dtype=np.float32),
                    'betas': betas[None].repeat(bs, 0)}
        
        canon_sbj = params2torch(canon_sbj)
        canon_output = sbj(**canon_sbj)
        
        root_offset = canon_output.joints[0][0] # or even this
        return root_offset
    
    def glob2rel(self, motion_sbj, motion_obj, R, root_offset, rel_trans=None):

        fpose_sbj_rotmat = aa2rotmat(motion_sbj['fullpose'])
        global_orient_sbj_rel = rotmul(R, fpose_sbj_rotmat[:, 0])
        fpose_sbj_rotmat[:, 0] = global_orient_sbj_rel

        trans_sbj_rel = rotate((motion_sbj['transl'] + root_offset), R) - root_offset
        trans_obj_rel = rotate(motion_obj['transl'], R)

        global_orient_obj_rotmat = motion_obj['global_orient'].transpose(1, 2)
        global_orient_obj_rel = rotmul(global_orient_obj_rotmat, R.transpose(1, 2))
        
        if rel_trans is None:
            rel_trans = trans_sbj_rel.clone()
            rel_trans = motion_sbj['transl'].clone()
            rel_trans[:,1] -= rel_trans[:,1]

        motion_sbj['transl'] = to_tensor(trans_sbj_rel)
        motion_sbj['global_orient'] = rotmat2aa(to_tensor(global_orient_sbj_rel).squeeze())
        motion_sbj['global_orient_rotmat'] = to_tensor(global_orient_sbj_rel)
        motion_sbj['fullpose'][:, :3] = motion_sbj['global_orient']
        motion_sbj['fullpose_rotmat'] = fpose_sbj_rotmat

        motion_obj['transl'] = to_tensor(trans_obj_rel)
        motion_obj['global_orient'] = rotmat2aa(to_tensor(global_orient_obj_rel).squeeze())
        motion_obj['global_orient_rotmat'] = to_tensor(global_orient_obj_rel)

        return motion_sbj, motion_obj, rel_trans

    def profile(func):
        def wrapper(*args, **kwargs):
            pr = cProfile.Profile()
            pr.enable()
            retval = func(*args, **kwargs)
            pr.disable()
            pr.dump_stats('your_script.prof')  # Save to file
            return retval
        return wrapper
    
    @profile
    def add_features(self):
        saga_data = {
            # 'body' : {},
            # 'transf_tranl' : [],
            # 'global_orient_object' : [],
            # 'verts_object' : [],
            # 'normal_object' : [],
            # 'contact_object' : [],
            # 'contact_body' : [],

            # 'scene_id': [],
            # 'scene_translation': [],
            # 'verts2scene': [],
            # 'bps_scene_glob': [],
            'transl': [],
            'fullpose': [],
            'fullpose_rotmat': [],

            'motion_id': [],
            'betas': [],
            'verts': [],
            'verts_obj': [],

            'obj_name': [],
            'transl_obj': [],
            'global_orient_obj':[],
            'global_orient_rotmat_obj': [],

            'verts2obj': [],

            'bps_obj_glob':[],

            'scene_id': [],
            'scene_translation': [],
            'verts2scene': [],
            'bps_scene_glob': [],

            'object_id': [],
            'object_label': [],
            'object_semantic_label': [],
        }

        sbj_m = smplx.create(
            self.smplx_folder, 
            model_type='smplx',
            gender='neutral', ext='npz',
            num_betas=self.num_betas,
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
            batch_size=1,
        ).eval()
        
        for a in tqdm(self.aligns):
            with open(a, 'rb') as fp:
                data = pickle.load(fp)

            for i, p in enumerate(data):
                motion_id = p['motion']
                motion_trans = p['translation']
                motion_rotat = p['rotation']
                anchor_frame_index = -1
                grab_object_name = p['grab_object_name'][:-4]
                grab_object_translation = p['grab_object_translation']
                grab_object_rotation = p['grab_object_rotation']
                scene_id = p['scene']
                scene_translation = p['scene_translation']
                object_id = p['object_id']
                object_label = p['object_label']
                object_semantic_label = p['object_semantic_label']

                with open(os.path.join(self.pure_motion_folder, self.action, motion_id, 'motion.pkl'), 'rb') as fp:
                    mdata = pickle.load(fp)
                gender, origin_trans, origin_orient, betas, pose_body, pose_hand, pose_jaw, pose_eye, joints_traj = mdata

                # Converting the loaded 30 fps motion to 20 fps
                origin_trans, origin_orient, pose_body, pose_hand, joints_traj = np.repeat(origin_trans, 2, axis=0), np.repeat(origin_orient, 2, axis=0), np.repeat(pose_body, 2, axis=0), np.repeat(pose_hand, 2, axis=0), np.repeat(joints_traj, 2, axis=0)
                FRAME_RATIO = int(60/20)    # padded frame rate: 60 / wanted frame rate: 20
                indic = list(range(0, len(origin_trans), FRAME_RATIO))
                origin_trans, origin_orient, pose_body, pose_hand, joints_traj  = origin_trans[indic], origin_orient[indic], pose_body[indic], pose_hand[indic], joints_traj[indic]
                ## transform smplx bodies in motion sequence, convert smplx parameter, be careful
                cur_trans, cur_orient, cur_pelvis = self._transform_smplx_from_origin_to_sampled_position(motion_trans, motion_rotat, origin_trans, origin_orient, joints_traj[:, 0, :], anchor_frame_index)

                grasp_trans = p['towards_grab_motion_transl']
                grasp_orient = p['towards_grab_motion_orient']
                grasp_body_pose = p['towards_grab_motion_pose']
                grasp_hand_pose = p['towards_grab_motion_hands_pose']
                infill_start_frame_num = p['infill_start_frame_num']
                betas = betas[:self.num_betas]

                cur_trans = np.concatenate((cur_trans[:infill_start_frame_num], grasp_trans), axis=0)
                cur_orient = np.concatenate((cur_orient[:infill_start_frame_num], grasp_orient), axis=0)
                pose_body = np.concatenate((pose_body[:infill_start_frame_num], grasp_body_pose), axis=0)
                pose_hand = np.concatenate((pose_hand[:infill_start_frame_num], grasp_hand_pose), axis=0)
                
                cur_sbj, bs = self.get_sbj_model((cur_orient, pose_body, pose_hand, cur_trans, betas))

                fullpose_keys = ['global_orient', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'left_hand_pose', 'right_hand_pose']
                cursor = 0
                for k in fullpose_keys:
                    last = cursor + cur_sbj[k].shape[1]
                    cur_sbj['fullpose'][:, cursor:last] = cur_sbj[k]
                    cursor = last * 1
                
                with torch.no_grad():
                    obj_m = ObjectModel(v_template=self.obj_info[grab_object_name]['verts'], batch_size=bs)

                    # making everything relative to the grasp object position
                    cur_obj = {'transl': grab_object_translation.repeat(bs, 0), 
                               'global_orient': grab_object_rotation.repeat(bs, 0)}

                    rel_offset = grab_object_translation.copy()
                    rel_offset[:, 2] -= rel_offset[:, 2]

                    sbj_params = self.prepare_params_(cur_sbj, rel_offset)
                    obj_params = self.prepare_params_(cur_obj, rel_offset)
                    scene_translation = -(-scene_translation + rel_offset[0])  # need only this

                    sc_mesh_path = os.path.join(self.scene_folder, scene_id, scene_id+'_vh_clean_2.labels.ply')  # original scene mesh
                    sm = trimesh.load(sc_mesh_path, process=False)
                    
                    sn = int(scene_id[5:9])
                    ref_sc_mesh_path = os.path.join(self.refined_scene_folder, "full_refined_scene_"+str(sn)+".obj")    # refined scene mesh
                    scene_mesh = trimesh.load(ref_sc_mesh_path, process=False)
                    if len(sm.visual.vertex_colors)>len(scene_mesh.vertices):
                        scene_mesh.visual.vertex_colors = sm.visual.vertex_colors[:len(scene_mesh.vertices)]
                    else:
                        scene_mesh.visual.vertex_colors = sm.visual.vertex_colors
                    scene_mesh.apply_translation(scene_translation)

                    sbj_params_orig = params2torch(sbj_params)
                    obj_params_orig = params2torch(obj_params)

                    root_offset = self.get_body_offset(betas, sbj_m)

                    # transformation from vicon to smplx coordinate frame
                    R_v2s = torch.tensor(
                        [[1., 0., 0.],
                         [0., 0., -1.],
                         [0., 1., 0.]]).reshape(1, 3, 3)

                    motion_sbj, motion_obj, rel_trans = self.glob2rel(sbj_params_orig, obj_params_orig, R_v2s.transpose(1,2), root_offset)

                    sbj_output = sbj_m(**motion_sbj)
                    verts_sbj = sbj_output.vertices

                    obj_out = obj_m(**motion_obj)
                    verts_obj = obj_out.vertices

                    obj_in = {k + '_obj': v for k, v in motion_obj.items()}
                   
                    append2dict(saga_data, motion_sbj)
                    append2dict(saga_data, obj_in)

                    saga_data['verts'].append(to_cpu(verts_sbj[:, self.verts_ids]))

                    verts2obj = self.bps_torch.encode(x=verts_obj, feature_type=['deltas'], custom_basis=verts_sbj[:, self.verts_ids])['deltas']

                    saga_data['verts2obj'].append(to_cpu(verts2obj))

                    obj_bps = self.bps['obj'] + motion_obj['transl'].reshape(bs, 1, 3)

                    bps_obj = self.bps_torch.encode(x=verts_obj, feature_type=['deltas'], custom_basis=obj_bps)['deltas']

                    saga_data['bps_obj_glob'].append(to_cpu(bps_obj))

                    # 'verts2scene' and 'bps_scene'
                    # getting scene information
                    scene_pts = scene_mesh.vertices
                    R_v2s = torch.tensor([[1., 0., 0.],
                                        [0., 0., -1.],
                                        [0., 1., 0.]]).reshape(1,3,3).transpose(1,2)
                    scene_pts = rotate(scene_pts[None], R_v2s)[0]
                    
                    area_size = torch.tensor([1.0, 2.0, 1.0])

                    min_bound = motion_obj['transl'][0] - area_size
                    max_bound = motion_obj['transl'][0] + area_size

                    # Extract points inside given area
                    inside_mask = ((scene_pts >= min_bound) & (scene_pts <= max_bound)).all(dim=1)
                    inside_points = scene_pts[inside_mask][None]

                    verts2scene = self.bps_torch.encode(x=inside_points, feature_type=['deltas'], custom_basis=verts_sbj[:, self.verts_ids])['deltas']

                    saga_data['verts2scene'].append(to_cpu(verts2scene))

                    saga_data['scene_id'].append(scene_id)
                    saga_data['motion_id'].append(motion_id)
                    saga_data['scene_translation'].append(scene_translation[None])

                    saga_data['obj_name'].append(grab_object_name)

                    saga_data['object_id'].append(object_id)
                    saga_data['object_label'].append(object_label)
                    saga_data['object_semantic_label'].append(object_semantic_label)
                
        out_data = [saga_data]
        print(saga_data)
        exit()
        out_data_name = ['GNet_data_wscene_wreceptacle']

        for idx, _ in enumerate(out_data):
            data_name = out_data_name[idx]
            out_data[idx] = torch2np(out_data[idx])
            outfname = os.path.join(self.align_data_folder, f'{data_name}_{self.phase}.npy')

            pickle.dump(out_data[idx], open(outfname, 'wb'), protocol=4)

        if not os.path.exists(self.sv_path):
            np.save(self.sv_path, self.obj_info)

def main(args):
    proc = Process(args.action, args.phase)     # Process(walk, train)
    proc.add_features()

if __name__ == '__main__':

    ## parse input arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--action', 
                        type=str, 
                        default='walk',
                        help='motion action')
    parser.add_argument('--phase', 
                        type=str, 
                        default='test',
                        help='give dataset split (train/val/test)')    
    args = parser.parse_args()

    main(args)