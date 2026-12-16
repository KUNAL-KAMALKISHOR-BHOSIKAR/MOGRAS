
# To run: python dataset/align_sub.py --split train --output_path results/train

from omegaconf import OmegaConf
from tqdm import tqdm
import argparse
import numpy as np
import os
import smplx
from sklearn.cluster import KMeans
import sys
sys.path.append(os.path.abspath('./'))
from goal.tools.objectmodel import ObjectModel
from goal.tools.utils import np2torch, rotate, params2torch
import torch
import trimesh
import utils.configuration as config  
import random
from flex.tools.o3d_wrapper import Mesho3d
import pickle

# Set the random seed for reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42) 


########################################
## Scene provider, a utility
########################################
class SceneProvider():
    def __init__(self, split: str=None, sort: bool=False, use_refine_scene: bool=False, cfg=None):

        self.smplx_folder = config.smplx_folder
        self.preproc_refined_scene = config.preprocess_refined_scene_folder
        self.npoints = cfg.scene_sampling_pts
        self.split_name = split
        self.cfg = cfg
        self.num_betas = config.num_betas

        dataset_dir = cfg.dataset_dir
        self.ds = {}
        if self.cfg.use_scene == 'True':
            self.ds_path = os.path.join(dataset_dir, f'GNet_data_wscene_wreceptacle_{split}.npy')
        else:
            self.ds_path = os.path.join(dataset_dir, f'GNet_data_{split}.npy')
        datasets = [self.ds_path]

        self.load_ds(datasets)

        self.obj_info = np.load(os.path.join(dataset_dir, f'obj_info_{split}.npy'), allow_pickle=True).item()
        self.objs = list(self.obj_info.keys())
        self.obj_verts = torch.from_numpy(np.asarray([self.obj_info[obj]['verts_sample'].astype(np.float32) for obj in self.objs]))

        self.frame_objs = np.asarray(self.ds['obj_name'].copy())
        for idx, name in enumerate(self.objs):
            self.frame_objs[(self.frame_objs == name)] = idx
        self.frame_objs = torch.from_numpy(self.frame_objs.astype(np.int8)).to(torch.long)

        # load all scenes
        if split == "train":
            start_idx, end_idx = 0, 600
        elif split == "val":
            start_idx, end_idx = 600, 637
        elif split == "test":
            start_idx, end_idx = 637, 707

        idxes = [i for i in range(start_idx, end_idx)]
        self.scene_data = {}
        for s_in in idxes:
            s_in_ = "scene" + "0" * (4 - len(str(s_in))) + str(s_in) + "_00"
            fpath = os.path.join(self.preproc_refined_scene, f"{s_in_}.npy")
            self.scene_data[s_in_] = np.load(fpath).astype(np.float32)
        
        print(f"\n\n*** Synthesizing split: {split} ***")
        print(f"Total number of scenes: {len(self.scene_data)}")

        self.total = len(self.ds['scene_id'])
        self.index = 0

        self.sbj_m = smplx.create(self.smplx_folder, model_type='smplx',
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
        
    def load_ds(self, dataset_names):
        self.ds = {}
        for name in dataset_names:
            self.ds.update(np.load(name, allow_pickle=True))

        scene_ids, obj_names, motion_ids, receptacle_id, receptacle_semantic = self.ds['scene_id'], self.ds['obj_name'], self.ds['motion_id'], self.ds['recept_id'], self.ds['recept_sem_label']
        del self.ds['recept_label']
        self.ds = np2torch(self.ds)
        self.ds['scene_id'] = scene_ids
        self.ds['obj_name'] = obj_names
        self.ds['motion_id'] = motion_ids
        self.ds['receptacle_id'] = receptacle_id
        self.ds['receptacle_semantic'] = receptacle_semantic

    def get_pelvis(self, betas, sbj, fullpose, transl):
        bs = sbj.batch_size
        canon_sbj = {'global_orient': fullpose[:3].reshape(1, 3),
                    'body_pose': fullpose[3:66].reshape(1, 63),

                    'jaw_pose': fullpose[66:69].reshape(1, 3),
                    'leye_pose': fullpose[69:72].reshape(1, 3),
                    'reye_pose': fullpose[72:75].reshape(1, 3),

                    'left_hand_pose': fullpose[75:120].reshape(1, 45),
                    'right_hand_pose': fullpose[120:165].reshape(1, 45),

                    'transl': transl.reshape(1, 3),
                    'betas': betas[None].repeat(bs, 0)}
        
        canon_sbj = params2torch(canon_sbj)
        canon_output = sbj(**canon_sbj)
        
        # root_offset = smplx.lbs.vertices2joints(sbj.J_regressor, canon_output.vertices[0].view(1, -1, 3))[0, 0]   # can use this for root_offset
        root_ = canon_output.joints[0][0] # or even this
        
        return root_
    
    def create_cuboid_mesh(self, center_point, pelvic=False):
        """
        Create a cuboid mesh around the given center point with specific dimensions.
        The cuboid has a distance of 0.2m on left, right, and above from the point,
        and the bottom four points lie on y=0.
        
        Parameters:
        - center_point (numpy.ndarray): A 3D point of shape (3,)
        
        Returns:
        - cuboid (trimesh.Trimesh): The created cuboid mesh
        """
        x, y, z = center_point
        
        # Define the cuboid vertices
        if pelvic:
            vertices = np.array([
                [x - 0.1, 0.1, z - 0.1],
                [x - 0.1, 0.1, z + 0.1],
                [x + 0.1, 0.1, z - 0.1],
                [x + 0.1, 0.1, z + 0.1],
                [x - 0.1, 1.7, z - 0.1],
                [x - 0.1, 1.7, z + 0.1],
                [x + 0.1, 1.7, z - 0.1],
                [x + 0.1, 1.7, z + 0.1]
            ])
        else:
            vertices = np.array([
                [x - 0.2, 0.1, z - 0.2],
                [x - 0.2, 0.1, z + 0.2],
                [x + 0.2, 0.1, z - 0.2],
                [x + 0.2, 0.1, z + 0.2],
                [x - 0.2, 1.7, z - 0.2],
                [x - 0.2, 1.7, z + 0.2],
                [x + 0.2, 1.7, z - 0.2],
                [x + 0.2, 1.7, z + 0.2]
            ])
        
        # Define the cuboid faces
        faces = np.array([
            [0, 1, 5], [0, 5, 4],
            [0, 2, 6], [0, 6, 4],
            [1, 3, 7], [1, 7, 5],
            [2, 3, 7], [2, 7, 6],
            [4, 5, 7], [4, 7, 6],
            [0, 1, 3], [0, 3, 2]
        ])
        
        # Create the cuboid mesh
        cuboid = trimesh.Trimesh(vertices=vertices, faces=faces)
        
        return cuboid, vertices
    
    def check_points_inside_cuboid(self, cuboid, scene_points, pelvic=False):
        """
        Check if any scene points are inside the cuboid.
        
        Parameters:
        - cuboid (trimesh.Trimesh): The cuboid mesh
        - scene_points (numpy.ndarray): Array of scene points of shape (N, 3)
        
        Returns:
        - bool: False if there are any points inside the cuboid, True otherwise
        """
        # Check if any points are inside the cuboid
        inside = cuboid.contains(scene_points)

        if pelvic:
            if np.sum(inside) > 20:
                return False
            else:
                return True
        
        return not np.any(inside)

    def farthest_point_sample(self, xyz, npoint):
        """
        Input:
            xyz: pointcloud data, [B, C, N]
            npoint: number of samples
        Return:
            centroids: sampled pointcloud index, [B, npoint]
        """
        device = xyz.device

        B, C, N = xyz.shape
        centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
        distance = torch.ones(B, N).to(device) * 1e10
        farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
        batch_indices = torch.arange(B, dtype=torch.long).to(device)
        centroids_vals = torch.zeros(B, C, npoint).to(device)
        for i in range(npoint):
            centroids[:, i] = farthest  # save current chosen point index
            centroid = xyz[batch_indices, :, farthest].view(B, 3, 1)  # get the current chosen point value
            centroids_vals[:, :, i] = centroid[:, :, 0].clone()
            dist = torch.sum((xyz - centroid) ** 2, 1)  # euclidean distance of points from the current centroid
            mask = dist < distance  # save index of all point that are closer than the current max distance
            distance[mask] = dist[mask]  # save the minimal distance of each point from all points that were chosen until now
            farthest = torch.max(distance, -1)[1]  # get the index of the point farthest away
        return centroids, centroids_vals

    def vector_to_axis_angle(self, v):
        B, dim = v.shape
        v[:, 1] = 0
        u = v / np.linalg.norm(v, axis=1, keepdims=True)
        default_dir = np.repeat(np.array([[0, 0, 1]]), B, axis=0)
        k = np.cross(default_dir, u)
        k_norm = np.linalg.norm(k, axis=1, keepdims=True)
        k = k / k_norm
        theta = np.arccos(np.clip(np.diag(np.dot(default_dir, u.T)), -1.0, 1.0))
        axis_angle = k * theta[:, None]
        return axis_angle

    def load_idx(self, idx, args, source=None):
        if source is None:
            source = self.ds

        ## get scenes
        scene_data = torch.from_numpy(self.scene_data[source['scene_id'][idx:idx+1][0]]).clone()
        scene_data[:, 0:3] += source['scene_translation'][idx:idx+1].to(torch.float32)
        
        point_set = scene_data[:, :3]
        normal = scene_data[:, 6:9]
        rgb = scene_data[:, 3:6] / 255
        object_id = scene_data[:, 9:10]
        object_semantic = scene_data[:, 10:11]

        area_size = torch.tensor([1.5, 1.5, 2.0])
        min_bound = torch.tensor([0.0, 0.0, 0.0]) - area_size
        max_bound = torch.tensor([0.0, 0.0, 0.0]) + area_size

        # Extract points inside given area
        inside_mask = ((point_set >= min_bound) & (point_set <= max_bound)).all(dim=1)
        point_set = point_set[inside_mask]
        normal = normal[inside_mask]
        rgb = rgb[inside_mask]
        object_id = object_id[inside_mask]
        object_semantic = object_semantic[inside_mask]

        R_v2s = torch.tensor([[1., 0., 0.], 
                              [0., 0., -1.], 
                              [0., 1., 0.]]).reshape(1, 3, 3).transpose(1, 2)
        point_set = rotate(point_set.unsqueeze(0), R_v2s)[0]
        normal = rotate(normal.unsqueeze(0), R_v2s)[0]
        point_set = torch.cat((point_set, rgb), dim=1)
        point_set = torch.cat((point_set, normal), dim=1)

        receptacle_id = source['receptacle_id'][idx:idx+1][0]
        receptacle_semantic = source['receptacle_semantic'][idx:idx+1][0]
        scene_id = source['scene_id'][idx:idx+1][0]
        
        grasp_center = self.ds['transl_obj'][idx:idx+1][0]
        fullpose = source['fullpose'][idx:idx+1][0]
        betas = source['betas'][idx:idx+1][0]
        transl = source['transl'][idx:idx+1][0]
        
        betas = betas[:self.num_betas]
        pelvic = self.get_pelvis(betas.numpy(), self.sbj_m, fullpose.numpy(), transl.numpy())
        offset = self.get_pelvis(betas.numpy(), self.sbj_m, fullpose.numpy(), np.array([0, 0, 0]))      # offset of the body from the origin
        
        # Reject the data points in which there are more than 20 points in the cuboid mesh made on the pelvic
        pelvic_cuboid, pelvic_cuboid_verts = self.create_cuboid_mesh(pelvic.detach().numpy(), pelvic=True)

        # Mesho3d(v=point_set[:, :3].numpy(), f=None).write_obj("./tmp/scene.obj")
        # Mesho3d(v=pelvic.detach().numpy()[None], f=None).write_obj("./tmp/pelvic.obj")
        # pelvic_cuboid.export("./tmp/pelvic_cuboid.obj")
        # exit()

        pelvic_result = self.check_points_inside_cuboid(pelvic_cuboid, point_set[:, :3], pelvic=True)

#----------------------------------------------------------------------------------------------------------------
        if pelvic_result:
            num_points = 500
            radius = 0.8  # distance from the grasp object center

            # Generate random points within a cube of side length 2*radius
            points = torch.rand((num_points, 3)) * 2 * radius - radius

            # Filter out points that lie outside the sphere
            distances = torch.norm(points, dim=1)
            inside_sphere_mask = distances <= radius
            inside_sphere_points = points[inside_sphere_mask]

            # If not enough points, keep generating more until we have enough
            while len(inside_sphere_points) < num_points:
                extra_points = torch.rand((num_points, 3)) * 2 * radius - radius
                distances = torch.norm(extra_points, dim=1)
                inside_sphere_mask = distances <= radius
                inside_sphere_points = torch.cat((inside_sphere_points, extra_points[inside_sphere_mask]), dim=0)

            # Ensure exactly num_points
            inside_sphere_points = inside_sphere_points[:num_points]

            # Translate the points to be centered around the given 3D point
            inside_sphere_points += grasp_center
            
            mask = ((inside_sphere_points[:, 1] < (pelvic[1] + 0.1)) & (inside_sphere_points[:, 1] > (pelvic[1]-0.1)))
            filtered_pelvic_height_points = inside_sphere_points[mask]

            filtered_cuboid_points = []
            filtered_cuboid_vertices = []
            # Draw a filled rectangle around each filtered point and filter the points which do not have any intersection with the scene
            for point in filtered_pelvic_height_points:
                cuboid, cuboid_verts = self.create_cuboid_mesh(point)
                result = self.check_points_inside_cuboid(cuboid, point_set[:, :3])
                if result:
                    filtered_cuboid_points.append(point.numpy())
                    filtered_cuboid_vertices.append(cuboid_verts)


    #----------------------------------------------------------------------------------------------------------------
            filtered_cuboid_points = torch.from_numpy(np.array(filtered_cuboid_points))
            filtered_cuboid_vertices = np.array(filtered_cuboid_vertices)

            if len(filtered_cuboid_points) != 0:

                if len(filtered_cuboid_points) > args.augment_num:
                    sampled_points_ = self.farthest_point_sample(filtered_cuboid_points[None].permute(0, 2, 1), args.augment_num)[0][0]
                    sampled_points = filtered_cuboid_points[sampled_points_].numpy()
                    sampled_points_cub_verts = filtered_cuboid_vertices[sampled_points_]
                else:
                    sampled_points = filtered_cuboid_points.numpy().copy()
                    sampled_points_cub_verts = filtered_cuboid_vertices.copy()

                # Mesho3d(v=sampled_points[:, :3].numpy(), f=None).write_obj("./tmp/augs.obj")
                # cuboid.export("./tmp/cuboid.obj")
                # exit()

                vectors_to_center = grasp_center - sampled_points

                output = {}
                output['augmented_positions'] = sampled_points
                output['positions_to_center'] = vectors_to_center.detach().numpy()
                output['augpositions_cuboid_vertices'] = np.array(sampled_points_cub_verts, dtype=np.float32)

                transl_sampled = sampled_points - offset.detach().numpy()
                axis_angle_vectors = self.vector_to_axis_angle(vectors_to_center.numpy())

                output['sampled_global_orients'] = np.array(axis_angle_vectors, dtype=np.float32)
                output['sampled_transls'] = transl_sampled

                # output['sc'] = point_set[:, :3]

                return output
        else:
            return None

    
def save_points_as_obj(points, filepath):
    with open(filepath, 'w') as f:
        if isinstance(points, torch.Tensor) and points.ndim == 1:
            points = [points]
        for point in points:
            f.write(f"v {point[0]} {point[1]} {point[2]}\n")

def augment_position_and_orients(args):
    """ K motions to one scene, K - 1"""

    from goal.configs.GNet_config import conf as cfg
    cfg.datasets.dataset_dir = args.grab_path
    cfg.datasets.use_scene = 'True'

    scene_provider = SceneProvider(split=args.split, cfg=cfg.datasets)

    ds_path = os.path.join(cfg.datasets.dataset_dir, f'GNet_data_wscene_wreceptacle_{args.split}.npy')
    ds = {}
    ds.update(np.load(ds_path, allow_pickle=True))
    # for k, v in ds.items():
    #     ds[k] = list(v)
    
    ds['augmented_positions'] = []
    ds['positions_to_center'] = []
    ds['sampled_global_orients'] = []
    ds['sampled_transls'] = []
    ds['augpositions_cuboid_vertices'] = []

    for i in tqdm(range(scene_provider.total)):
        out = scene_provider.load_idx(i, args)
        if out is None:
            ds['augmented_positions'].append("None")
            ds['positions_to_center'].append("None")
            ds['sampled_global_orients'].append("None")
            ds['sampled_transls'].append("None")
            ds['augpositions_cuboid_vertices'].append("None")
            continue
        
        ds['augmented_positions'].append(out['augmented_positions'])
        ds['positions_to_center'].append(out['positions_to_center'])
        ds['sampled_global_orients'].append(out['sampled_global_orients'])
        ds['sampled_transls'].append(out['sampled_transls'])
        ds['augpositions_cuboid_vertices'].append(out['augpositions_cuboid_vertices'])

        # bs = len(out['augmented_positions'])
        # canon_sbj = {
        #             # 'global_orient': fullpose[:3][None].repeat(bs, 1),
        #             'global_orient': torch.from_numpy(out['sampled_global_orients']).to(torch.float32),
        #             'body_pose': torch.from_numpy(ds['fullpose'])[i][3:66][None].repeat(bs, 1),

        #             'jaw_pose': torch.from_numpy(ds['fullpose'])[i][66:69][None].repeat(bs, 1),
        #             'leye_pose': torch.from_numpy(ds['fullpose'])[i][69:72][None].repeat(bs, 1),
        #             'reye_pose': torch.from_numpy(ds['fullpose'])[i][72:75][None].repeat(bs, 1),

        #             'left_hand_pose': torch.from_numpy(ds['fullpose'])[i][75:120][None].repeat(bs, 1),
        #             'right_hand_pose': torch.from_numpy(ds['fullpose'])[i][120:165][None].repeat(bs, 1),

        #             # 'transl': transl[None].repeat(bs, 1),
        #             'transl': torch.from_numpy(out['sampled_transls']),
        #             'betas': torch.from_numpy(ds['betas'])[i][None].repeat(bs, 1)
        #             }
        # sbj_m = smplx.create(config.smplx_folder, model_type='smplx',
        #                     gender='neutral', ext='npz',
        #                     num_betas=config.num_betas,
        #                     use_pca=False,
        #                     create_global_orient=True,
        #                     create_body_pose=True,
        #                     create_betas=True,
        #                     create_left_hand_pose=True,
        #                     create_right_hand_pose=True,
        #                     create_expression=True,
        #                     create_jaw_pose=True,
        #                     create_leye_pose=True,
        #                     create_reye_pose=True,
        #                     create_transl=True,
        #                     flat_hand_mean=True,
        #                     batch_size=bs,
        #                     ).eval()
        # canon_output = sbj_m(**canon_sbj)
        # out_v, out_j = canon_output.vertices, canon_output.joints
        
        # for ii in range(bs):
        #     os.makedirs(f"./tmp/{i}", exist_ok=True)
        #     # Mesho3d(v=out_j[ii].detach().numpy(), f=None).write_obj(f"./tmp/{i}/{ii}_jts.obj")
        #     Mesho3d(v=out['sc'].numpy(), f=None).write_obj(f"./tmp/{i}/scene.obj")
        #     Mesho3d(v=out['augmented_positions'], f=None).write_obj(f"./tmp/{i}/pos.obj")
        
        # if i==10:
        #     exit()
        # if i%100==0:
        #     # Save the final npy file
        #     save_dir = args.output_path
        #     os.makedirs(save_dir, exist_ok=True)
        #     npy_filename = f"GNet_data_wscene_wreceptacle_wposori_{args.split}.npy"
        #     npy_filepath = os.path.join(save_dir, npy_filename)
        #     # np.save(npy_filepath, ds)
        #     pickle.dump(ds, open(npy_filepath, 'wb'), protocol=4)

    
    # Save the final npy file
    save_dir = args.output_path
    os.makedirs(save_dir, exist_ok=True)
    npy_filename = f"GNet_data_wscene_wreceptacle_wposori_{args.split}.npy"
    npy_filepath = os.path.join(save_dir, npy_filename)
    # np.save(npy_filepath, ds)
    pickle.dump(ds, open(npy_filepath, 'wb'), protocol=4)

if __name__ == '__main__':

    parser2 = argparse.ArgumentParser("Args for align motion")
    parser2.add_argument('--augment_num', type=int, default=10, help="give number of augmentation to et")
    parser2.add_argument('--output_path', type=str, help="output path")
    parser2.add_argument('--split', type=str, help="choose from train/val/test")
    parser2.add_argument('--grab-path',
                        default=config.align_data_folder,
                        type=str,
                        help='The path to the folder that contains grasp data')
    args2 = parser2.parse_args()
    print(args2)
    
    augment_position_and_orients(args2)