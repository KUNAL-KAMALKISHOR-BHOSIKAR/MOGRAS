import glob
import os
import pickle
import sys
sys.path.append(os.path.abspath('./'))
import torch
import random
import numpy as np
import smplx
import utils.configuration as config
from natsort import natsorted
import argparse
import open3d as o3d
from tqdm import tqdm
from bps_torch.bps import bps_torch
import trimesh
from trimesh import transform_points
from utils.smplx_util import SMPLX_Util
from dataset.flex.tools.utils import local2global
from pyquaternion import Quaternion as Q
from psbody.mesh import Mesh
from psbody.mesh.colors import name_to_rgb
from goal.tools.utils import aa2rotmat, rotmat2aa, rotate, rotmul, to_cpu, to_np, to_tensor, prepare_params, params2torch, torch2np, append2dict, makepath
from goal.tools.objectmodel import ObjectModel

import cProfile

from vit_pytorch import ViT
import torch.nn.functional as F

class Process():
    def __init__(self, action, phase):      # action = walk, phase = train/val/test

        self.action = action    # walk
        self.phase = phase      # train

        # Add device initialization
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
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

        # scen_bps_orig_path = os.path.join(self.sbj_dir, '..', 'scene_bps.pt')
        # self.scene_bps = torch.load(scen_bps_orig_path)
        # print(f"\nLoaded bps from {scen_bps_orig_path}")

        self.scene_vit = ViT(
        image_size=32,  # Adjust based on your scene representation
        patch_size=4,
        num_classes=256,  # Adjust based on your desired output dimension
        dim=512,
        depth=6,
        heads=8,
        mlp_dim=1024,
        channels=3  # Assuming RGB input, adjust if necessary
        )
        self.scene_vit = self.scene_vit.to(self.device)
        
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
        assert len(all_files)==50, "\n Number of contact meshes are more than 50! Check for redudant meshes."

        self.train_grab_objects = list(set(all_files) - set(self.val_grab_objects) - set(self.test_grab_objects) - set(['eyeglasses.ply', 'flute.ply', 'headphones.ply'])) 
        assert len(self.train_grab_objects)==37 and len(self.val_grab_objects)==4 and len(self.test_grab_objects)==6, "\n Grab objects splits not as expected."
        
        if self.phase == 'train':
            self.obj_info_save_name = 'obj_info_train.npy'
            self.sv_path = os.path.join(self.align_data_folder, self.obj_info_save_name)
            if os.path.exists(self.sv_path):
                self.obj_info = np.load(self.sv_path, allow_pickle=True).item()
            else:
                self.obj_info = {}
                self.load_obj_verts(self.train_grab_objects)
        elif self.phase == 'val':
            self.obj_info_save_name = 'obj_info_val.npy'
            self.sv_path = os.path.join(self.align_data_folder, self.obj_info_save_name)
            if os.path.exists(self.sv_path):
                self.obj_info = np.load(self.sv_path, allow_pickle=True).item()
            else:
                self.obj_info = {}
                self.load_obj_verts(self.val_grab_objects)
        elif self.phase == 'test':
            self.obj_info_save_name = 'obj_info_test.npy'
            self.sv_path = os.path.join(self.align_data_folder, self.obj_info_save_name)
            if os.path.exists(self.sv_path):
                self.obj_info = np.load(self.sv_path, allow_pickle=True).item()
            else:
                self.obj_info = {}
                self.load_obj_verts(self.test_grab_objects)
        else:
            Exception(f"\nNot valid self.phase:{self.phase}...")


    
    
    def load_obj_verts(self, obj_names, n_verts_sample=2048):

        for n in obj_names:
            obj_name = n[:-4]
            if obj_name not in self.obj_info:
                fn = os.path.join(self.obj_meshes_dir, n)
                np.random.seed(100)
                obj_mesh = Mesh(filename=fn)
                verts_obj = np.array(obj_mesh.v)
                faces_obj = np.array(obj_mesh.f)

                if verts_obj.shape[0] > n_verts_sample:
                    verts_sample_id = np.random.choice(verts_obj.shape[0], n_verts_sample, replace=False)
                else:
                    verts_sample_id = np.arange(verts_obj.shape[0])

                verts_sampled = verts_obj[verts_sample_id]
                self.obj_info[obj_name] = {'verts': verts_obj,
                                        'faces': faces_obj,
                                        'verts_sample_id': verts_sample_id,
                                        'verts_sample': verts_sampled,
                                        'obj_mesh_file': fn}

    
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


    def _get_anchor_frame_index(self, action: str):
        if action == 'sit':
            return -1
        elif action == 'stand up':
            return 0
        elif action == 'walk':
            return -1
        elif action == 'lie':
            return -1
        else:
            raise Exception('Unexcepted action type.')


    def get_sbj_model(self, only_grasp, pkl):
        cur_orient, pose_body, pose_hand, cur_trans, betas = pkl

        if only_grasp=="True":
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
        
        # root_offset = smplx.lbs.vertices2joints(sbj.J_regressor, canon_output.vertices[0].view(1, -1, 3))[0, 0]   # can use this for root_offset
        root_offset = canon_output.joints[0][0] # or even this
        return root_offset


    def glob2rel(self, motion_sbj, motion_obj, R, root_offset, rel_trans=None):

        fpose_sbj_rotmat = aa2rotmat(motion_sbj['fullpose'])
        global_orient_sbj_rel = rotmul(R, fpose_sbj_rotmat[:, 0])
        fpose_sbj_rotmat[:, 0] = global_orient_sbj_rel

        trans_sbj_rel = rotate((motion_sbj['transl'] + root_offset), R) - root_offset
        trans_obj_rel = rotate(motion_obj['transl'], R)

        # global_orient_obj_rotmat = aa2rotmat(motion_obj['global_orient']) # not needed
        global_orient_obj_rotmat = motion_obj['global_orient'].transpose(1, 2)
        global_orient_obj_rel = rotmul(global_orient_obj_rotmat, R.transpose(1, 2))
        # global_orient_obj_rel = rotmul(R, global_orient_obj_rotmat)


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
    
    def points_to_image(self, points, image_size=32):
        # Normalize points to [0, 1] range
        min_coords = points.min(dim=0)[0]
        max_coords = points.max(dim=0)[0]
        normalized_points = (points - min_coords) / (max_coords - min_coords)
        
        # Create a 3D grid
        grid = torch.zeros((image_size, image_size, image_size))
        
        # Quantize points to grid
        indices = (normalized_points * (image_size - 1)).long()
        grid[indices[:, 0], indices[:, 1], indices[:, 2]] = 1
        
        # Collapse 3D grid to 2D image (you can experiment with different projections)
        image = grid.sum(dim=2)
        
        # Normalize and expand to 3 channels
        image = F.normalize(image, p=1, dim=1)
        image = image.unsqueeze(0).expand(3, -1, -1)
        
        return image.unsqueeze(0)  # Add batch dimension

    @profile
    def add_features(self, only_grasp):
        
        GNet_data = {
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
                    # 'bps_scene_glob': [],
                    'vit_scene_glob': [],

                    'recept_id': [],
                    'recept_label': [],
                    'recept_sem_label': [],
                    }

        if only_grasp=="True":
            sbj_m = smplx.create(self.smplx_folder, model_type='smplx',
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
                                batch_size=1,   # 1 when taking only grasp pose
                                ).eval()
        else:
            "only_grasp=False, not supported yet"


        for a in tqdm(self.aligns):
            new_anno_path = a[:-8]+"full_anno.pkl"
            
            # if os.path.exists(new_anno_path):
            #     print(f"\nEXISTS!: {new_anno_path}")
            #     continue

            with open(a, 'rb') as fp:
                data = pickle.load(fp)
            
            new_data = []
            for i, p in enumerate(data):
                motion_id = p['motion']
                motion_trans = p['translation']
                motion_rotat = p['rotation']
                anchor_frame_index = self._get_anchor_frame_index(p['action'])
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
                origin_trans, origin_orient, pose_body, pose_hand, joints_traj = np.repeat(origin_trans, 2, axis=0), np.repeat(origin_orient, 2, axis=0),\
                                                    np.repeat(pose_body, 2, axis=0), np.repeat(pose_hand, 2, axis=0), np.repeat(joints_traj, 2, axis=0)
                FRAME_RATIO = int(60/20)    # padded frame rate: 60 / wanted frame rate: 20
                indic = list(range(0, len(origin_trans), FRAME_RATIO))
                origin_trans, origin_orient, pose_body, pose_hand, joints_traj  = origin_trans[indic], origin_orient[indic],\
                                                                    pose_body[indic], pose_hand[indic], joints_traj[indic]
                ## transform smplx bodies in motion sequence, convert smplx parameter, be careful
                cur_trans, cur_orient, cur_pelvis = self._transform_smplx_from_origin_to_sampled_position(
                motion_trans, motion_rotat, origin_trans, origin_orient, joints_traj[:, 0, :], anchor_frame_index)

                grasp_trans = p['towards_grab_motion_transl']
                grasp_orient = p['towards_grab_motion_orient']
                grasp_body_pose = p['towards_grab_motion_pose']
                grasp_hand_pose = p['towards_grab_motion_hands_pose']
                infill_start_frame_num = p['infill_start_frame_num']
                betas = betas[:self.num_betas]

                # 1st feature: 'grasp_joints_traj' (check if we want this)
                # verts_sbj, faces_sbj, grasp_joints_traj = self.get_joints(self.smplx_folder, (grasp_body_pose, betas, grasp_trans, grasp_orient, grasp_hand_pose))

                cur_trans = np.concatenate((cur_trans[:infill_start_frame_num], grasp_trans), axis=0)
                cur_orient = np.concatenate((cur_orient[:infill_start_frame_num], grasp_orient), axis=0)
                # cur_pelvis = np.concatenate((cur_pelvis[:infill_start_frame_num], grasp_joints_traj[:, 0, :]), axis=0)
                pose_body = np.concatenate((pose_body[:infill_start_frame_num], grasp_body_pose), axis=0)
                pose_hand = np.concatenate((pose_hand[:infill_start_frame_num], grasp_hand_pose), axis=0)

                
                cur_sbj, bs = self.get_sbj_model(only_grasp, (cur_orient, pose_body, pose_hand, cur_trans, betas))

                # cur_sbj['fullpose'][:, :3] = cur_sbj['global_orient']
                # cur_sbj['fullpose'][:, 3:66] = cur_sbj['body_pose']
                # cur_sbj['fullpose'][:, 66:69] = cur_sbj['jaw_pose']
                # cur_sbj['fullpose'][:, 69:72] = cur_sbj['leye_pose']
                # cur_sbj['fullpose'][:, 72:75] = cur_sbj['reye_pose']
                # cur_sbj['fullpose'][:, 75:120] = cur_sbj['left_hand_pose']
                # cur_sbj['fullpose'][:, 120:] = cur_sbj['right_hand_pose']

                fullpose_keys = ['global_orient', 'body_pose', 'jaw_pose', 
                                 'leye_pose', 'reye_pose', 'left_hand_pose', 'right_hand_pose']
                cursor = 0
                for k in fullpose_keys:
                    last = cursor + cur_sbj[k].shape[1]
                    cur_sbj['fullpose'][:, cursor:last] = cur_sbj[k]
                    cursor = last * 1
                

                with torch.no_grad():
                    
                    obj_m = ObjectModel(v_template=self.obj_info[grab_object_name]['verts'],
                                        batch_size=bs)


                    # making everything relative to the grasp object position
                    cur_obj = {'transl': grab_object_translation.repeat(bs, 0), 
                               'global_orient': grab_object_rotation.repeat(bs, 0)}

                    rel_offset = grab_object_translation.copy()
                    rel_offset[:, 2] -= rel_offset[:, 2]

                    sbj_params = self.prepare_params_(cur_sbj, rel_offset)
                    obj_params = self.prepare_params_(cur_obj, rel_offset)
                    scene_translation = -(-scene_translation + rel_offset[0])  # need only this

                    ###
                    # this is not needed, just for visualization
                    # scene_data = np.load(os.path.join(self.refined_scene_folder_npy, scene_id+'.npy'))  # refined processed scene
                    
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
                    # this is not needed, just for visualization
                    ###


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
                    verts_sbj = sbj_output.vertices #.detach().cpu().numpy()
                    
                    # for i, v in enumerate(verts_sbj):
                    #     m = o3d.geometry.TriangleMesh()
                    #     m.vertices = o3d.utility.Vector3dVector(v.astype(np.float32))
                    #     m.triangles = o3d.utility.Vector3iVector(sbj_m.faces.astype(np.int32))
                    #     o3d.io.write_triangle_mesh("./tmp/rot_rel_body_"+str(i)+".obj", m, write_ascii=True)
                    

                    #### scene (I think we will not save the changed scene axis)
                    # sc = o3d.geometry.TriangleMesh()
                    # sc.vertices = o3d.utility.Vector3dVector(scene_mesh.vertices.astype(np.float32))
                    # sc.triangles = o3d.utility.Vector3iVector(scene_mesh.faces.astype(np.int32))
                    # o3d.io.write_triangle_mesh("./tmp/scene.obj", sc, write_ascii=True)

                    
                    #### grasp object
                    # obj_output = obj_m(motion_obj['global_orient'], motion_obj['transl'])
                    # ob = o3d.geometry.TriangleMesh()
                    # ob.vertices = o3d.utility.Vector3dVector(obj_output.vertices[0].numpy().astype(np.float32))
                    # o3d.io.write_triangle_mesh("./tmp/rot_graspob.obj", ob, write_ascii=True)


                    obj_out = obj_m(**motion_obj)
                    verts_obj = obj_out.vertices

                    obj_in = {k + '_obj': v for k, v in motion_obj.items()}

                    append2dict(GNet_data,motion_sbj)
                    append2dict(GNet_data,obj_in)

                    GNet_data['verts'].append(to_cpu(verts_sbj[:, self.verts_ids]))

                    verts2obj = self.bps_torch.encode(x=verts_obj,
                                                       feature_type=['deltas'],
                                                       custom_basis=verts_sbj[:, self.verts_ids])['deltas']

                    GNet_data['verts2obj'].append(to_cpu(verts2obj))

                    obj_bps = self.bps['obj'] + motion_obj['transl'].reshape(bs, 1, 3)

                    bps_obj = self.bps_torch.encode(x=verts_obj,
                                                       feature_type=['deltas'],
                                                       custom_basis=obj_bps)['deltas']

                    GNet_data['bps_obj_glob'].append(to_cpu(bps_obj))

                    # 'verts2scene' and 'bps_scene'
                    # getting scene information
                    scene_pts = scene_mesh.vertices
                    R_v2s = torch.tensor([[1., 0., 0.],
                                        [0., 0., -1.],
                                        [0., 1., 0.]]).reshape(1,3,3).transpose(1,2)
                    scene_pts = rotate(scene_pts[None], R_v2s)[0]
                    
                    # center = rotate(obj_params['transl'][None], R_v2s)[0].numpy()
                    area_size = torch.tensor([1.0, 2.0, 1.0])

                    min_bound = motion_obj['transl'][0] - area_size
                    max_bound = motion_obj['transl'][0] + area_size

                    # Extract points inside given area
                    inside_mask = ((scene_pts >= min_bound) & (scene_pts <= max_bound)).all(dim=1)
                    # inside_points = scene_pts[inside_mask][None]
                    inside_points = scene_pts[inside_mask]

                    # Convert points to image-like representation
                    scene_image = self.points_to_image(inside_points).to(self.device)
                    
                    # Encode scene using ViT
                    scene_features = self.scene_vit(scene_image)
                    
                    # Replace 'verts2scene' and 'bps_scene_glob' with ViT features
                    GNet_data['verts2scene'].append(to_cpu(scene_features))
                    GNet_data['vit_scene_glob'].append(to_cpu(scene_features))

                    # verts2scene = self.bps_torch.encode(x=inside_points,
                    #                                    feature_type=['deltas'],
                    #                                    custom_basis=verts_sbj[:, self.verts_ids])['deltas']

                    # GNet_data['verts2scene'].append(to_cpu(verts2scene))


                    # scene_bps = self.scene_bps['local_scene_hd'] + motion_obj['transl'].reshape(bs, 1, 3)

                    # bps_scene = self.bps_torch.encode(x=inside_points,
                    #                                    feature_type=['deltas'],
                    #                                    custom_basis=scene_bps)['deltas']

                    # GNet_data['bps_scene_glob'].append(to_cpu(bps_scene))

                    GNet_data['scene_id'].append(scene_id)
                    GNet_data['motion_id'].append(motion_id)
                    GNet_data['scene_translation'].append(scene_translation[None])

                    GNet_data['obj_name'].append(grab_object_name)

                    GNet_data['recept_id'].append(object_id)
                    GNet_data['recept_label'].append(object_label)
                    GNet_data['recept_sem_label'].append(object_semantic_label)

            ## keep this commented
            # p['towards_grab_motion_joints_traj'] = grasp_joints_traj
            # new_data.append(p)
        
            # os.makedirs(os.path.dirname(new_anno_path), exist_ok=True)
            # with open(new_anno_path, 'wb') as fp:
            #     pickle.dump(new_data, fp)

        # self.align_data_folder  # save the GNET data here
        # self.sv_path # save the obj_info dict here
                
        out_data = [GNet_data]
        out_data_name = ['GNet_data_wscene_wreceptacle']

        for idx, _ in enumerate(out_data):
            # data = np2torch(data)
            data_name = out_data_name[idx]
            out_data[idx] = torch2np(out_data[idx])
            # outfname = os.path.join(self.align_data_folder, f'{data_name}_{self.phase}.npy')
            outfname = os.path.join(config.ROOT_DIR, 'results', f'{data_name}_{self.phase}.npy')

            pickle.dump(out_data[idx], open(outfname, 'wb'), protocol=4)

        # np.savez(os.path.join(self.out_path, split, 'frame_names.npz'), frame_names=frame_names)

        if not os.path.exists(self.sv_path):
            np.save(self.sv_path, self.obj_info)
        # np.save(os.path.join(self.out_path, 'sbj_info.npy'), self.sbj_info)




        


def main(args):
    
    proc = Process(args.action, args.phase)     # Process(walk, train)
    proc.add_features(args.only_grasp)



if __name__ == '__main__':

    ## parse input arguments
    parser = argparse.ArgumentParser()
    parser.add_argument('--action', 
                        type=str, 
                        default='walk',
                        help='motion action')
    parser.add_argument('--only_grasp', 
                        type=str, 
                        required=True,
                        help='give dataset split (True/False)') 
    parser.add_argument('--phase', 
                        type=str, 
                        required=True,
                        help='give dataset split (train/val/test)')    
    args = parser.parse_args()

    main(args)