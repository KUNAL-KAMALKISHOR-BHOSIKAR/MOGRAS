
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
        self.sbj_betas = self.ds['betas']
        self.objs = list(self.obj_info.keys())
        self.obj_verts = torch.from_numpy(np.asarray([self.obj_info[obj]['verts_sample'].astype(np.float32) for obj in self.objs]))

        self.frame_objs = np.asarray(self.ds['obj_name'].copy())
        for idx, name in enumerate(self.objs):
            self.frame_objs[(self.frame_objs == name)] = idx
        self.frame_objs = torch.from_numpy(self.frame_objs.astype(np.int8)).to(torch.long)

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
        
    def load_ds(self, dataset_names):
        self.ds = {}
        for name in dataset_names:
            self.ds.update(np.load(name, allow_pickle=True))

        scene_ids, obj_names, motion_ids, receptacle_id, receptacle_semantic = self.ds['scene_id'], self.ds['obj_name'], self.ds['motion_id'], self.ds['object_id'], self.ds['object_semantic_label']
        del self.ds['object_label']
        self.ds = np2torch(self.ds)
        self.ds['scene_id'] = scene_ids
        self.ds['obj_name'] = obj_names
        self.ds['motion_id'] = motion_ids
        self.ds['receptacle_id'] = receptacle_id
        self.ds['receptacle_semantic'] = receptacle_semantic

    def get_body_offset(self, betas, sbj, fullpose, transl):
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
        root_offset = canon_output.joints[0][0] # or even this
        
        return root_offset
    
    def get_body_verts(self, betas, sbj, fullpose, transl, vector, point):
        bs = sbj.batch_size
        canon_sbj = {'global_orient': vector.reshape(1, 3),
                    'body_pose': fullpose[3:66].reshape(1, 63),

                    'jaw_pose': fullpose[66:69].reshape(1, 3),
                    'leye_pose': fullpose[69:72].reshape(1, 3),
                    'reye_pose': fullpose[72:75].reshape(1, 3),

                    'left_hand_pose': fullpose[75:120].reshape(1, 45),
                    'right_hand_pose': fullpose[120:165].reshape(1, 45),

                    'transl': point.reshape(1, 3),
                    'betas': betas[None].repeat(bs, 0)}
        
        canon_sbj = params2torch(canon_sbj)
        canon_output = sbj(**canon_sbj)
        
        # root_offset = smplx.lbs.vertices2joints(sbj.J_regressor, canon_output.vertices[0].view(1, -1, 3))[0, 0]   # can use this for root_offset
        root_offset = canon_output.joints # or even this
        
        return root_offset

    def create_cuboid_mesh(self, center_point):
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
        vertices = np.array([
            [x - 0.2, 0.1, z - 0.2],
            [x - 0.2, 0.1, z + 0.2],
            [x + 0.2, 0.1, z - 0.2],
            [x + 0.2, 0.1, z + 0.2],
            [x - 0.2, 2, z - 0.2],
            [x - 0.2, 2, z + 0.2],
            [x + 0.2, 2, z - 0.2],
            [x + 0.2, 2, z + 0.2]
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
    
    def check_points_inside_cuboid(self, cuboid, scene_points):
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
        
        return not np.any(inside)
    
    def create_cuboid_mesh_pelvic(self, center_point):
        """
        Create a cuboid mesh around the pelvic point with specific dimensions.
        The cuboid has a distance of 0.1m on left, right, and above from the point,
        and the bottom four points lie on y=0.1.
        
        Parameters:
        - center_point (numpy.ndarray): A 3D point of shape (3,)
        
        Returns:
        - cuboid (trimesh.Trimesh): The created cuboid mesh
        """
        x, y, z = center_point
        
        # Define the cuboid vertices
        vertices = np.array([
            [x - 0.1, 0.1, z - 0.1],
            [x - 0.1, 0.1, z + 0.1],
            [x + 0.1, 0.1, z - 0.1],
            [x + 0.1, 0.1, z + 0.1],
            [x - 0.1, 2, z - 0.1],
            [x - 0.1, 2, z + 0.1],
            [x + 0.1, 2, z - 0.1],
            [x + 0.1, 2, z + 0.1]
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
    
    def check_points_inside_cuboid_pelvic(self, cuboid, scene_points):
        """
        Check if any scene points are inside the cuboid.
        
        Parameters:
        - cuboid (trimesh.Trimesh): The cuboid mesh
        - scene_points (numpy.ndarray): Array of scene points of shape (N, 3)
        
        Returns:
        - bool: False if there are more than 20 points inside the cuboid, True otherwise
        """
        # Check if any points are inside the cuboid
        inside = cuboid.contains(scene_points)

        if np.sum(inside) > 20:
            return False
        
        return True
    
    def vector_to_axis_angle(self, v):
        v[1] = 0
        v = np.array(v)
        u = v / np.linalg.norm(v)
        default_dir = np.array([0, 0, 1])
        k = np.cross(default_dir, u)
        k_norm = np.linalg.norm(k)
        
        if k_norm < 1e-8:
            if np.allclose(u, default_dir):
                return np.array([0, 0, 0])
            else:
                return np.array([0, 1, 0]) * np.pi
        
        k = k / k_norm
        theta = np.arccos(np.clip(np.dot(default_dir, u), -1.0, 1.0))
        axis_angle = k * theta
        return axis_angle

    def load_idx(self, idx, source=None):
        if source is None:
            source = self.ds

        out = {}
        for k, v in source.items():
            if isinstance(v, dict):
                out[k] = self.load_idx(idx, v)
            else:
                out[k] = v[idx]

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

        inside_mask = ((point_set >= min_bound) & (point_set <= max_bound)).all(dim=1)
        point_set = point_set[inside_mask]
        normal = normal[inside_mask]
        rgb = rgb[inside_mask]
        object_id = object_id[inside_mask]
        object_semantic = object_semantic[inside_mask]

        if len(point_set) < self.npoints:
            sel_indic = np.random.choice(len(point_set), self.npoints, replace=True)
        else:
            sel_indic = np.random.choice(len(point_set), self.npoints, replace=False)
        point_set = point_set[sel_indic]
        normal = normal[sel_indic]
        rgb = rgb[sel_indic]
        object_id = object_id[sel_indic]
        object_semantic = object_semantic[sel_indic]

        R_v2s = torch.tensor([[1., 0., 0.], 
                              [0., 0., -1.], 
                              [0., 1., 0.]]).reshape(1, 3, 3).transpose(1, 2)
        point_set = rotate(point_set.unsqueeze(0), R_v2s)[0]
        normal = rotate(normal.unsqueeze(0), R_v2s)[0]
        point_set = torch.cat((point_set, rgb), dim=1)
        point_set = torch.cat((point_set, normal), dim=1)
        # out['point_set'] = point_set

        scene_points = point_set.clone()

        scene_points = torch.cat((scene_points, object_id), dim=1)
        scene_points = torch.cat((scene_points, object_semantic), dim=1)

        motion_obj = {
            'transl': self.ds['transl_obj'][idx:idx+1],
            'global_orient': self.ds['global_orient_rotmat_obj'][idx:idx+1]
        }

        idx_obj = self.obj_verts[self.frame_objs[idx:idx+1]]
        obj_m = ObjectModel(v_template=idx_obj, batch_size=1)
        obj_out = obj_m(**motion_obj, pose2rot=False)
        # out['verts_obj'] = obj_out.vertices[0].detach()

        receptacle_id = source['receptacle_id'][idx:idx+1][0]
        receptacle_semantic = source['receptacle_semantic'][idx:idx+1][0]
        scene_id = source['scene_id'][idx:idx+1][0]
        motion_id = source['motion_id'][idx:idx+1][0]
        
        receptacle_points = []
        for point in scene_points:
            if int(point[9]) == receptacle_id:
                point = point[:3].numpy()
                receptacle_points.append(point)

        # grasp_center = out['verts_obj'].mean(dim=0)
        grasp_center = self.ds['transl_obj'][idx:idx+1][0]
        fullpose = source['fullpose'][idx:idx+1][0]
        betas = source['betas'][idx:idx+1][0]
        transl = source['transl'][idx:idx+1][0]
        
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
        betas = betas[:self.num_betas]
        pelvic = self.get_body_offset(betas.numpy(), sbj_m, fullpose.numpy(), transl.numpy())
        offset = self.get_body_offset(betas.numpy(), sbj_m, fullpose.numpy(), np.array([0, 0, 0]))      # offset of the body from the origin
        
        # Reject the data points in which there are more than 20 points in the cuboid mesh made on the pelvic
        pelvic_cuboid, pelvic_cuboid_verts = self.create_cuboid_mesh_pelvic(pelvic.detach().numpy())
        pelvic_result = self.check_points_inside_cuboid_pelvic(pelvic_cuboid, point_set[:, :3])

#----------------------------------------------------------------------------------------------------------------
        if pelvic_result:
            num_points = 500
            radius = 1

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

            # Initialize lists for the filtered points and vertices
            filtered_cuboid_points = []

            # Loop through each point in the inside sphere points
            for point in inside_sphere_points:
                # Check if the point is within the pelvic height range
                if (pelvic[1] - 0.5) < point[1] < (pelvic[1] + 0.5):
                    # Convert the point to a NumPy array
                    point_np = point.numpy()
                    
                    # Create a cuboid mesh for the point
                    cuboid, cuboid_verts = self.create_cuboid_mesh(point_np)
                    
                    # Check if there are points inside the cuboid
                    result = self.check_points_inside_cuboid(cuboid, point_set[:, :3])
                    
                    # If the check returns true, add the point and vertices to the filtered lists
                    if result:
                        filtered_cuboid_points.append(point_np)

    #----------------------------------------------------------------------------------------------------------------
            filtered_cuboid_points = np.array(filtered_cuboid_points)

            if filtered_cuboid_points.size != 0:
                if len(filtered_cuboid_points) < 10:
                    sampled_points = torch.tensor(filtered_cuboid_points)
                else:
                    # Perform k-means clustering to create 10 clusters
                    kmeans = KMeans(n_clusters=10)
                    kmeans.fit(filtered_cuboid_points)

                    # Get the cluster labels for each point
                    labels = kmeans.labels_

                    # Sample one point from each cluster
                    sampled_points = np.array([filtered_cuboid_points[labels == i][0] for i in range(10)])
                    sampled_points = torch.tensor(sampled_points)
                
                vectors_to_center = grasp_center - sampled_points

                filtered_cuboid_vertices = []
                for point in sampled_points:
                    sampled_cuboid, sampled_cuboid_verts = self.create_cuboid_mesh(point.numpy())
                    min_values = np.min(sampled_cuboid_verts,axis=0)
                    max_values = np.max(sampled_cuboid_verts,axis=0)
                    sampled_cuboid_vertices = [[min_values[0], min_values[1], min_values[2]],[min_values[0], min_values[1], max_values[2]],[min_values[0], max_values[1], min_values[2]],[min_values[0], max_values[1], max_values[2]],[max_values[0], min_values[1], min_values[2]],[max_values[0], min_values[1], max_values[2]],[max_values[0], max_values[1], min_values[2]],[max_values[0], max_values[1], max_values[2]]]
                    filtered_cuboid_vertices.append(sampled_cuboid_vertices)

                output = {}

                output['scene_id'] = scene_id
                output['receptacle_id'] = receptacle_id
                output['receptacle_semantic'] = receptacle_semantic
                output['motion_id'] = motion_id

                output['sampled_points'] = sampled_points
                output['vectors_to_center'] = vectors_to_center
                output['filtered_cuboid_vertices'] = filtered_cuboid_vertices

                axis_angle_vectors = []
                transl_sampled = []
                for i in range(len(output['vectors_to_center'])):
                    axis_angle_vector = self.vector_to_axis_angle(output['vectors_to_center'][i])
                    axis_angle_vectors.append(axis_angle_vector)
                    transl_sampled.append(output['sampled_points'][i] - offset)

                    # body_verts = self.get_body_verts(betas.numpy(), sbj_m, fullpose.numpy(), transl.numpy(), axis_angle_vector, (out['sampled_points'][i].numpy()-offset.detach().numpy()))

                output['global_orient_sampled'] = axis_angle_vectors
                output['transl_sampled'] = transl_sampled

                return output
    
def save_points_as_obj(points, filepath):
    with open(filepath, 'w') as f:
        if isinstance(points, torch.Tensor) and points.ndim == 1:
            points = [points]
        for point in points:
            f.write(f"v {point[0]} {point[1]} {point[2]}\n")

def save_body_points_as_obj(points, filepath):
    with open(filepath, 'w') as f:
        if isinstance(points, torch.Tensor) and points.ndim == 1:
            points = [points]
        for point in points:
            for p in point:
                f.write(f"v {p[0]} {p[1]} {p[2]}\n")

def align_motions_to_scene(args):
    """ K motions to one scene, K - 1"""

    cfg_path = '././goal/configs/GNet_orig.yaml'
    cfg = OmegaConf.load(cfg_path)
    cfg.datasets.dataset_dir = config.align_data_folder
    cfg.datasets.use_scene = 'True'

    scene_provider = SceneProvider(split=args.split, cfg=cfg.datasets)

    data = {}
    data['scene_id'] = []
    data['receptacle_id'] = []
    data['receptacle_semantic'] = []
    data['motion_id'] = []
    data['sampled_points'] = []
    data['vectors_to_center'] = []
    data['global_orient_sampled'] = []
    data['transl_sampled'] = []
    data['filtered_cuboid_vertices'] = []

    for i in tqdm(range(scene_provider.total)):
        
        if i > 0:
            out = scene_provider.load_idx(i)
            if out is None:
                continue
            data['scene_id'].append(out['scene_id'])
            data['receptacle_id'].append(out['receptacle_id'])
            data['receptacle_semantic'].append(out['receptacle_semantic'])
            data['motion_id'].append(out['motion_id'])
            data['sampled_points'].append(out['sampled_points'])
            data['vectors_to_center'].append(out['vectors_to_center'])
            data['global_orient_sampled'].append(out['global_orient_sampled'])
            data['transl_sampled'].append(out['transl_sampled'])
            data['filtered_cuboid_vertices'].append(out['filtered_cuboid_vertices'])

    # Save the final npy file
    save_dir = args.output_path
    os.makedirs(save_dir, exist_ok=True)
    npy_filename = f"GNet_data_wscene_wreceptacle_wpoints_{args2.split}.npy"
    npy_filepath = os.path.join(save_dir, npy_filename)
    np.save(npy_filepath, data)

if __name__ == '__main__':

    parser2 = argparse.ArgumentParser("Args for align motion")
    parser2.add_argument('--output_path', type=str, help="output path")
    parser2.add_argument('--split', type=str, help="choose from train/val/test")
    args2 = parser2.parse_args()
    print(args2)
    
    align_motions_to_scene(args2)