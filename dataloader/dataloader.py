import glob
import os
import pickle
import torch
import numpy as np
import smplx
import trimesh
from torch.utils.data import Dataset
import utils.configuration as config
from utils.smplx_util import SMPLX_Util
from scipy.spatial.transform import Rotation
from pyquaternion import Quaternion as Q
from tqdm import tqdm
from utils.utilities import Console
from utils.model_utils import GeometryTransformer
from trimesh import transform_points
from natsort import natsorted



############################################################
## Pose Dataset class
############################################################
class MotionDataset(Dataset):
    """ Motion Dataset for fetching a padded motion sequence data
    """

    def __init__(self, phase: str, npoints: int=8192, use_color: bool=False, use_normal: bool=False, max_lang_len: int=128, max_motion_len: int=120, action: str='*', num_betas: int=10, num_pca_comps: int=12):
        """ Init function, prepare train/val data
        """
        self.anno_folder = config.align_data_folder
        self.scene_folder = config.preprocess_refined_scene_folder
        self.motion_folder = config.pure_motion_folder
        self.phase = phase
        self.npoints = npoints
        self.use_color = use_color
        self.use_normal = use_normal
        self.max_lang_len = max_lang_len
        self.max_motion_len = max_motion_len
        self.num_betas = num_betas
        self.num_pca_comps = num_pca_comps

        aligns = natsorted(glob.glob(os.path.join(self.anno_folder, '{}/{}/*/full_anno.pkl'.format(action, phase))))
        if phase in ['train', 'val', 'test']:
            motion_data = self._get_anno_split(aligns)
        else:
            raise Exception('Unexpected phase.')

        ## prepare motion data
        self._prepare_motion_data_list(motion_data)
        Console.log('Total {} motion data examples in {} set.'.format(len(self.motion_data_list), self.phase))

        ## prepare grasp objects
        self._prepare_grasp_objects(config.obj_meshes_dir, config.obj_verts_num)
        Console.log(f'Loaded {len(self.grasp_objects)} grasp objects!')

        ## prepapre object bps
        self.bps = torch.load(os.path.join(config.obj_meshes_dir, '..', 'bps.pt'))

    def _get_anno_split(self, align_annos: list):
        self.anno_list = []
        self.scene_data = {}
        
        motion_data = {}

        for a in align_annos:
            with open(a, 'rb') as fp:
                data = pickle.load(fp)
            
            for i, p in enumerate(data):
                action = p['action']
                scene_id = p['scene']
                motion_id = p['motion']

                self.anno_list.append(p)

                if scene_id not in self.scene_data:
                    scene_data = np.load(os.path.join(self.scene_folder, scene_id+'.npy'))
                    self.scene_data[scene_id] = scene_data.astype(np.float32)
                
                if motion_id not in motion_data:
                    with open(os.path.join(self.motion_folder, action, motion_id, 'motion.pkl'), 'rb') as fp:
                        mdata = pickle.load(fp)
                    motion_data[motion_id] = mdata
        
        return motion_data
    
    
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
    
    def _prepare_motion_data_list(self, motion_data):
        """ Prepare motion data by constructing the motion data according to annotation data

        Args:
            motion_data: a dict, all pure motion data, `{motion_id: motion_data, ...}`
        """
        self.motion_data_list = []

        for anno_index in tqdm(range(int(len(self.anno_list)))):
            anno_data = self.anno_list[anno_index]
            motion_id = anno_data['motion']
            motion_trans = anno_data['translation']
            motion_rotat = anno_data['rotation']
            anchor_frame_index = self._get_anchor_frame_index(anno_data['action'])

            gender, origin_trans, origin_orient, betas, pose_body, pose_hand, pose_jaw, pose_eye, joints_traj = motion_data[motion_id]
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

            # joining the walk motion with the infilled grasping motion
            grasp_trans = anno_data['towards_grab_motion_transl']
            grasp_orient = anno_data['towards_grab_motion_orient']
            grasp_body_pose = anno_data['towards_grab_motion_pose']
            grasp_hand_pose = anno_data['towards_grab_motion_hands_pose']
            grasp_joints_traj = anno_data['towards_grab_motion_joints_traj']
            infill_start_frame_num = anno_data['infill_start_frame_num']
   
            cur_trans = np.concatenate((cur_trans[:infill_start_frame_num], grasp_trans), axis=0)
            cur_orient = np.concatenate((cur_orient[:infill_start_frame_num], grasp_orient), axis=0)
            cur_pelvis = np.concatenate((cur_pelvis[:infill_start_frame_num], grasp_joints_traj[:, 0, :]), axis=0)
            pose_body = np.concatenate((pose_body[:infill_start_frame_num], grasp_body_pose), axis=0)
            pose_hand = np.concatenate((pose_hand[:infill_start_frame_num], grasp_hand_pose), axis=0)

            ## Check body vertices
            # vs, fs, js = SMPLX_Util.get_body_vertices_sequence(config.smplx_folder, (cur_trans, cur_orient, betas, pose_body, pose_hand))
            # import open3d as o3d
            # for i, v in enumerate(cur_pelvis):
            #     m = o3d.geometry.TriangleMesh()
            #     m.vertices = o3d.utility.Vector3dVector(v[None].astype(np.float32))
            #     # m.triangles = o3d.utility.Vector3iVector(fs.astype(np.int32))
            #     o3d.io.write_triangle_mesh("./tmp/body_"+str(i)+".obj", m, write_ascii=True)
            # exit()

            ### representation transfer
            ## 1. only use 10 components of betas
            betas = betas[:self.num_betas]

            mdata = (anno_index, cur_trans, cur_orient, betas.copy(), pose_body, pose_hand, cur_pelvis)
            self.motion_data_list.append(mdata)


    def _prepare_grasp_objects(self, grasp_obj_path, obj_verts_num):
        self.grasp_objects = {}

        for name in os.listdir(grasp_obj_path):
            if ".ply" in name:
                path = os.path.join(grasp_obj_path, name)
                trim = trimesh.load(path, process=False)
                pts, _ = trimesh.sample.sample_surface(trim, count=obj_verts_num)
                self.grasp_objects[name[:-4]] = pts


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

    def _pad_motion(self, trans: np.ndarray, orient: np.ndarray, pelvis: np.ndarray, pose_body: np.ndarray, pose_hand: np.ndarray):
        """ Add padding to smplx parameter sequence

        Args:
            trans:
            orient:
            pelvis:
            pose_body:
            pose_hand:
        
        Return:
            Padded smplx parameters, i.e. trans, orient, pelvis, pose_body, pose_hand, and a mask array
        """
        if trans.shape[0] > self.max_motion_len:
            trans = trans[0:self.max_motion_len]
            orient = orient[0:self.max_motion_len]
            pelvis = pelvis[0:self.max_motion_len]
            pose_body = pose_body[0:self.max_motion_len]
            pose_hand = pose_hand[0:self.max_motion_len]
        
        S, D = trans.shape
        trans_padding = np.zeros((self.max_motion_len - S, D), dtype=np.float32)
        trans = np.concatenate([trans, trans_padding], axis=0)

        _, D = orient.shape
        orient_padding = np.zeros((self.max_motion_len - S, D), dtype=np.float32)
        orient = np.concatenate([orient, orient_padding], axis=0)

        _, D = pelvis.shape
        pelvis_padding = np.zeros((self.max_motion_len - S, D), dtype=np.float32)
        pelvis = np.concatenate([pelvis, pelvis_padding], axis=0)

        _, D = pose_body.shape
        pose_body_padding = np.zeros((self.max_motion_len - S, D), dtype=np.float32)
        pose_body = np.concatenate([pose_body, pose_body_padding], axis=0)

        _, D = pose_hand.shape
        pose_hand_padding = np.zeros((self.max_motion_len - S, D), dtype=np.float32)
        pose_hand = np.concatenate([pose_hand, pose_hand_padding], axis=0)

        ## generate mask
        motion_mask = np.zeros(self.max_motion_len, dtype=bool)
        motion_mask[S:] = True

        return trans, orient, pelvis, pose_body, pose_hand, motion_mask

    def __getitem__(self, index):
        ## get motion data, e.g. smplx parameter sequence
        ## smplx parameters are pre-processed, need to add padding
        anno_index, trans, orient, betas, pose_body, pose_hand, pelvis = self.motion_data_list[index]
        anno_data = self.anno_list[anno_index]
        
        ## get grasp object
        name = anno_data['grab_object_name']
        grasp_obj_verts = self.grasp_objects[name[:-4]]
        grab_object_translation = anno_data['grab_object_translation'][0]
        grab_object_rotation = anno_data['grab_object_rotation'][0]

        ## process scene
        scene_id = anno_data['scene']
        scene_trans = anno_data['scene_translation']

        scene_data = self.scene_data[scene_id]
        if len(scene_data) < self.npoints:
            sel_indic = np.random.choice(len(scene_data), self.npoints, replace=True)
        else:
            sel_indic = np.random.choice(len(scene_data), self.npoints, replace=False)
        scene_data = scene_data[sel_indic] # sample npoints points in scene point cloud
        scene_data[:, 0:3] += scene_trans # translate scene to origin center

        point_set = scene_data[:, :3]

        if self.use_color:
            rgb = scene_data[:, 3:6] / 255
            point_set = np.concatenate([point_set, rgb], axis=1)
        
        if self.use_normal:
            normal = scene_data[:, 6:9]
            point_set = np.concatenate([point_set, normal], axis=1)

        ## prepare scene transformation matrix
        scene_T = np.eye(4, dtype=np.float32)
        scene_T[0:3, -1] = scene_trans
        grasp_T = np.eye(4, dtype=np.float32)
        grasp_T[0:3, 0:3] = grab_object_rotation
        grasp_T[0:3, -1] = grab_object_translation

        ## data augmentation
        if self.phase == 'train':
            rand_T, cur_scene, trans, orient, pelvis = self._augment(point_set[:, 0:3], trans, orient, pelvis)
            point_set[:, 0:3] = cur_scene
            scene_T = rand_T @ scene_T
            grasp_T = rand_T @ grasp_T
        
        grasp_obj_verts = transform_points(grasp_obj_verts, grasp_T)
        grasp_obj_position = np.mean(grasp_obj_verts, axis=0)
        
        target_object_mask = scene_data[:, -2] == anno_data['object_id'] # target object mask
        target_object_verts  = point_set[target_object_mask, 0:3] # target object verts
        target_object_center = (target_object_verts.min(axis=0) + target_object_verts.max(axis=0)) * 0.5 # target object bounding box center
        orient_6D = GeometryTransformer.convert_to_6D_rot(torch.tensor(orient)).numpy()
        trans = trans.astype(np.float32)
        pelvis = pelvis.astype(np.float32)

        # take the first frame
        start_trans, trans = trans[0], trans[1:]
        start_orient_6D, orient_6D = orient_6D[0], orient_6D[1:]
        start_pelvis, pelvis = pelvis[0], pelvis[1:]
        start_pose_body, pose_body = pose_body[0], pose_body[1:]
        start_pose_hand, pose_hand = pose_hand[0], pose_hand[1:]

        end_trans = trans[-1]
        end_orient_6D = orient_6D[-1]
        end_pose_body = pose_body[-1]
        end_pelvis = pelvis[-1]
        end_pose_hand = pose_hand[-1]

        ## padding motion sequence
        trans, orient_6D, pelvis, pose_body, pose_hand, motion_mask = self._pad_motion(trans, orient_6D, pelvis, pose_body, pose_hand)

        # print(scene_id)
        # print(scene_T.dtype, scene_T.shape)
        # print(point_set.dtype, point_set.shape)
        # print(lang_desc.dtype, lang_desc.shape, lang_desc)
        # print(lang_mask.dtype, lang_mask.shape, lang_mask)
        # print(trans.dtype, trans.shape)
        # print(orient.dtype, orient.shape)
        # print(betas.dtype, betas.shape)
        # print(pose_body.dtype, pose_body.shape)
        # print(pose_hand.dtype, pose_hand.shape)
        # print(motion_mask.dtype, motion_mask.shape)
        # exit(0)

        return (scene_id, scene_T, grasp_T, point_set, trans, orient_6D, pelvis, betas, pose_body, pose_hand, motion_mask, name[:-4],
                 grasp_obj_verts, grasp_obj_position, start_trans, start_orient_6D, start_pelvis, start_pose_body, start_pose_hand,
                 end_trans, end_orient_6D, end_pose_body, end_pelvis, end_pose_hand,
                 target_object_center, target_object_mask)

    def __len__(self):
        return len(self.motion_data_list)
    
    def _augment(self, origin_scene, origin_trans, origin_orient, origin_pelvis):
        """ Random augmentation, transform the scene and motion with a random rotation angle and translation vector

        Args:
            origin_scene: origin scene vertices coordinates
            origin_trans: origin trans parameter of smplx
            origin_orient: origin orient parameter of smplx
            origin_pelvis: origin pelvis of smplx body
            grab_object_translation: origin grab object translation
            grab_object_rotation: origin grab object rotation
        
        Return:
            Random transformed scene vertices coordinates, trans parameters, orient parameters and smplx body pelvis
        """
        random_angle = np.random.uniform(0, 2 * np.pi)
        random_trans = np.random.uniform(-2.0, 2.0, 2)

        T = Q(axis=np.array([0, 0, 1]), angle=random_angle).transformation_matrix
        T[0:2, -1] = random_trans

        # scene
        cur_scene = transform_points(origin_scene, T)

        # motion translation, orientation, pelvis
        cur_trans = []
        cur_orient = []
        for i in range(len(origin_trans)):
            t, o = SMPLX_Util.convert_smplx_verts_transfomation_matrix_to_body(
                T, 
                origin_trans[i], 
                origin_orient[i], 
                origin_pelvis[i],
            )
            cur_trans.append(t)
            cur_orient.append(o)

        cur_trans = np.array(cur_trans)
        cur_orient = np.array(cur_orient)
        cur_pelvis = transform_points(origin_pelvis, T)

        return T, cur_scene, cur_trans, cur_orient, cur_pelvis


def collate_random_motion(data):
    (scene_id, scene_T, grasp_T, point_set, trans, orient, pelvis, betas, pose_body, pose_hand, motion_mask, name,
    grasp_obj_verts, grasp_obj_position, start_trans, start_orient_6D, start_pelvis, start_pose_body, start_pose_hand,
    end_trans, end_orient_6D, end_pose_body, end_pelvis, end_pose_hand,
    target_object_center, target_object_mask) = zip(*data)

    ## convert to tensor
    grasp_T = torch.FloatTensor(np.array(grasp_T))
    trans = torch.FloatTensor(np.array(trans))
    orient = torch.FloatTensor(np.array(orient))
    pelvis = torch.FloatTensor(np.array(pelvis))
    betas = torch.FloatTensor(np.array(betas))
    pose_body = torch.FloatTensor(np.array(pose_body))
    pose_hand = torch.FloatTensor(np.array(pose_hand))
    motion_mask = torch.BoolTensor(np.array(motion_mask))
    grasp_obj_verts = torch.FloatTensor(np.array(grasp_obj_verts))
    grasp_obj_position = torch.FloatTensor(np.array(grasp_obj_position))
    start_trans = torch.FloatTensor(np.array(start_trans))
    start_orient_6D = torch.FloatTensor(np.array(start_orient_6D))
    start_pelvis = torch.FloatTensor(np.array(start_pelvis))
    start_pose_body = torch.FloatTensor(np.array(start_pose_body))
    start_pose_hand = torch.FloatTensor(np.array(start_pose_hand))
    end_trans = torch.FloatTensor(np.array(end_trans))
    end_orient_6D = torch.FloatTensor(np.array(end_orient_6D))
    end_pose_body = torch.FloatTensor(np.array(end_pose_body))
    end_pelvis = torch.FloatTensor(np.array(end_pelvis))
    end_pose_hand = torch.FloatTensor(np.array(end_pose_hand))
    target_object_center = torch.FloatTensor(np.array(target_object_center))
    target_object_mask = torch.BoolTensor(np.array(target_object_mask))
    
    offset, count = [], 0
    for item in point_set:
        count += item.shape[0]
        offset.append(count)
    offset = torch.IntTensor(offset)
    ## split points to coords and feats
    point_set = np.concatenate(point_set)
    point_set = torch.FloatTensor(np.array(point_set))
    point_coords = point_set[:, :3]
    point_feats = point_set[:, 3:]

    # batch = (
    #     scene_id,
    #     scene_T, 
    #     grasp_T,
    #     point_coords.cuda(),
    #     point_feats.cuda(),
    #     offset.cuda(),
    #     trans.cuda(),
    #     orient.cuda(),
    #     pelvis.cuda(),
    #     betas.cuda(),
    #     pose_body.cuda(),
    #     pose_hand.cuda(),
    #     motion_mask.cuda(),
    #     name,
    #     grasp_obj_verts.cuda(),
    #     grasp_obj_position.cuda(),
    #     start_trans.cuda(),
    #     start_orient_6D.cuda(),
    #     start_pelvis.cuda(),
    #     start_pose_body.cuda(),
    #     start_pose_hand.cuda(),
    #     target_object_center.cuda(),
    #     target_object_mask.cuda(),
    # )

    batch = (
        scene_id,
        scene_T, 
        grasp_T,
        point_coords,
        point_feats,
        offset,
        trans,
        orient,
        pelvis,
        betas,
        pose_body,
        pose_hand,
        motion_mask,
        name,
        grasp_obj_verts,
        grasp_obj_position,
        start_trans,
        start_orient_6D,
        start_pelvis,
        start_pose_body,
        start_pose_hand,
        end_trans,
        end_orient_6D,
        end_pelvis,
        end_pose_body,
        end_pose_hand,
        target_object_center,
        target_object_mask,
    )

    return batch