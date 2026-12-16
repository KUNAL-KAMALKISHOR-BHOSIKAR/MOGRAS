import sys
import os
sys.path.append(os.path.abspath('./'))
import random
import glob
import json
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from plyfile import PlyData, PlyElement
from sklearn.neighbors import KDTree
from flex.tools.o3d_wrapper import Mesho3d
import open3d as o3d
import utils.configuration as config
from lmfit import Parameters, minimize, report_fit
from scipy.spatial import distance



class RefineGround():
    def __init__(self):
        with open('./dataset/data/scannet_instance_class_to_semantic_class.json', 'r') as fp:
            self.instance_to_semantic = json.load(fp)
        
        with open('./dataset/data/label_mapping.json', 'r') as fp:
            self.label_mapping = json.load(fp)
    
    
    def get_scene_floor_occupancy(self, scene_labels: np.ndarray):
        """ Get scene floor indices

        Args:
            scene_labels: scene semantic lable array
        
        Return:
            A bool array, True indicate the floor
        """
        floor_space_indices = (scene_labels == self.label_mapping['floor']) | (scene_labels == self.label_mapping['floor mat'])
        return floor_space_indices

    def point_to_point_icp_svd(self, source_points, target_points, max_iterations=100, tolerance=1e-6):
        """
        Iterative Closest Point (ICP) algorithm with point-to-point matching

        Args:
        source_points (numpy.ndarray): Source point cloud (N,3).
        target_points (numpy.ndarray): Target point cloud (M,3).
        max_iterations (int): Maximum number of iterations.
        tolerance (float): Convergence criterion.

        Returns:
        R (numpy.ndarray): (3,3) rotation matrix.
        T (numpy.ndarray): (3,) translation vector.
        """

        R = np.eye(3)  # Initialize rotation matrix as identity
        T = np.zeros(3)  # Initialize translation vector as zeros

        for iteration in range(max_iterations):
            # Transform the source points using the current rotation and translation
            transformed_source = (R @ source_points.T).T + T

            # Find the closest points in the target cloud for each point in the transformed source cloud
            tree = KDTree(target_points)
            _, nearest_indices = tree.query(transformed_source)

            # Calculate the centroids of the point clouds
            source_centroid = np.mean(transformed_source, axis=0)
            target_centroid = np.mean(target_points, axis=0)

            # Calculate the deltas and outer products efficiently using vectorized operations
            delta_source = transformed_source - source_centroid
            delta_target = target_points[nearest_indices] - target_centroid

            H = delta_source.T @ delta_target[:, 0, :]
            # H = np.dot((transformed_source - source_centroid).T, (target_points[nearest_indices] - target_centroid)[:, 0, :])

            # Compute the optimal rotation matrix R using SVD
            U, _, Vt = np.linalg.svd(H)
            R_update = Vt.T @ U.T

            # Calculate the translation vector T
            T_update = target_centroid - (R_update @ source_centroid)

            # Update the transformation
            R = R_update @ R
            T += T_update

            # Check for convergence
            if np.linalg.norm(np.eye(3) - R_update) < tolerance:
                break
        return R, T

    def point_to_point_lsm(self, source_points, target_points, max_iterations=100, tolerance=1e-6):

        tx = 0
        ty = 0
        tz = 0
        thetax = 0
        thetay = 0
        thetaz = 0
        
        tree = KDTree(target_points)
        deg_con = np.pi/180.
        
        for iteration in range(max_iterations):
            R = Rotation.from_rotvec([thetax, thetay, thetaz], degrees=True).as_matrix()
            T = np.array([tx, ty, tz])

            # Transform the source points using the current rotation and translation
            transformed_source = np.dot(R, source_points.T).T + T

            _, nearest_indices = tree.query(transformed_source)
            
            error = transformed_source - target_points[nearest_indices][:, 0, :]

            # Calculate Jacobian matrix J for all points at once
            J = np.zeros((len(source_points), 3, 6))

            J[:, 0, 0] = 1
            J[:, 1, 1] = 1
            J[:, 2, 2] = 1

            J[:, 0, 4] = -np.sin(thetay*deg_con)*source_points[:, 0]+np.cos(thetay*deg_con)*source_points[:, 2]
            J[:, 0, 5] = -np.sin(thetaz*deg_con)*source_points[:, 0]-np.cos(thetaz*deg_con)*source_points[:, 1]

            J[:, 1, 3] = -np.sin(thetax*deg_con)*source_points[:, 1]-np.cos(thetax*deg_con)*source_points[:, 2]
            J[:, 1, 5] = np.cos(thetaz*deg_con)*source_points[:, 0]-np.sin(thetaz*deg_con)*source_points[:, 1]

            J[:, 2, 3] = np.cos(thetax*deg_con)*source_points[:, 1]-np.sin(thetax*deg_con)*source_points[:, 2]
            J[:, 2, 4] = -np.cos(thetay*deg_con)*source_points[:, 0]-np.sin(thetay*deg_con)*source_points[:, 2]


            H = np.matmul(np.transpose(J, (0, 2, 1)), J).sum(axis=0)
            b = np.matmul(np.transpose(J, (0, 2, 1)), error[:, :, None]).sum(axis=0)

            offs = np.dot(np.linalg.inv(-H), b)

            tx, ty, tz, thetax, thetay, thetaz = tx+offs[0][0], ty+offs[1][0], tz+offs[2][0], thetax+offs[3][0], thetay+offs[4][0], thetaz+offs[5][0]

        R = Rotation.from_rotvec([thetax, thetay, thetaz], degrees=True).as_matrix()
        T = np.array([tx, ty, tz])

        return R, T
    




    def refine_scene_ground(self, static_scene, static_scene_faces, static_scene_label, segments=5, segments_per=20):
        
        ''' Get floor from scene'''
        floor_occupancy = self.get_scene_floor_occupancy(static_scene_label)
        floor_verts = static_scene.vertices[floor_occupancy]
        print(f"\nNumber of floor verts: {len(floor_verts)}")
        
        
        '''Get ideal ground plane and its points'''
        # if len(floor_verts) == 0: # some scene doesn't have floor
        #     translate_mat = np.zeros(3, dtype=np.float32)
        # else:
        #     translate_mat = -floor_verts.mean(axis=0)
        # static_scene.apply_translation(translate_mat) # move scene to origin center, floor approximately equals to xy plane

        # Mesho3d(v=static_scene.vertices, f=static_scene_faces).write_obj("./happy/scene.obj")
        # Mesho3d(v=floor_verts, f=None).write_obj("./floor15")

        scene_minx, scene_miny = static_scene.vertices[:, 0:2].min(axis=0)
        scene_maxx, scene_maxy = static_scene.vertices[:, 0:2].max(axis=0)
        '''
                (mx,maxy)           (maxx,maxy)
                2----------------------3
                | -                    |
        side a  |          -           |
                |                   -  |
                0----------------------1
                (mx,my)              (maxx,miny)
                        side b
        '''
        ideal_ground_verts = np.array([[scene_minx, scene_miny, 0],
                                       [scene_maxx, scene_miny, 0],
                                       [scene_minx, scene_maxy, 0],
                                       [scene_maxx, scene_maxy, 0]])
        ideal_ground_faces = np.array([[0, 2, 1],
                                       [1, 2, 3]])
        # Mesho3d(v=ideal_ground_verts, f=ideal_ground_faces).write_obj("./ideal_floor15")
        
        side_a_mag = np.sqrt(np.sum(abs(np.array([scene_minx, scene_miny]) - np.array([scene_minx, scene_maxy]))**2))
        side_b_mag = np.sqrt(np.sum(abs(np.array([scene_minx, scene_miny]) - np.array([scene_maxx, scene_miny]))**2))
        side_a_points = np.linspace(scene_miny, scene_maxy, num=int(25*side_a_mag)) # 25 points every 1 unit
        side_b_points = np.linspace(scene_minx, scene_maxx, num=int(25*side_b_mag)) # 25 points every 1 unit
        
        ideal_ground_points_x, ideal_ground_points_y = np.meshgrid(side_b_points, side_a_points)
        ideal_ground_points = np.hstack((ideal_ground_points_x.reshape(-1, 1), ideal_ground_points_y.reshape(-1, 1)))
        ideal_ground_points3d = np.hstack((ideal_ground_points, np.zeros((len(ideal_ground_points), 1))))
        print(f"Number of ideal floor verts: {len(ideal_ground_points3d)}")
        # Mesho3d(v=ideal_ground_points3d, f=None).write_obj("./happy/ideal_floor_points.obj")


        '''Get block segments and try to match with ideal ground plane'''
        x_space = np.linspace(scene_minx, scene_maxx, num=segments)
        y_space = np.linspace(scene_miny, scene_maxy, num=segments)

        refined_scene = np.zeros((len(static_scene.vertices), 3))
        nochange_record = {}
        change_record = {}
        for i in range(len(x_space)-1):
            for j in range(len(y_space)-1):
                x_start, x_end = x_space[i], x_space[i+1]
                y_start, y_end = y_space[j], y_space[j+1]

                # full scene segment
                mask_x = (static_scene.vertices[:, 0] >= x_start) & (static_scene.vertices[:, 0] <= x_end)
                mask_y = (static_scene.vertices[:, 1] >= y_start) & (static_scene.vertices[:, 1] <= y_end)
                scene_segment_points = static_scene.vertices[mask_x & mask_y]
                selected_pts_indices = np.where((mask_x & mask_y)==True)[0]

                # scene floor segment
                mask_x = (floor_verts[:, 0] >= x_start) & (floor_verts[:, 0] <= x_end)
                mask_y = (floor_verts[:, 1] >= y_start) & (floor_verts[:, 1] <= y_end)
                segment_floor_points = floor_verts[mask_x & mask_y]

                if not len(segment_floor_points)>500:
                    if len(scene_segment_points)>0:
                        seg_x_mid, seg_y_mid = (x_start+x_end)/2, (y_start+y_end)/2
                        nochange_record[str(i)+str(j)] = [seg_x_mid, seg_y_mid, x_start, x_end, y_start, y_end]
                    refined_scene[selected_pts_indices] = scene_segment_points
                    continue
                
                # ideal floor segment
                mask_x = (ideal_ground_points3d[:, 0] >= x_start) & (ideal_ground_points3d[:, 0] <= x_end)
                mask_y = (ideal_ground_points3d[:, 1] >= y_start) & (ideal_ground_points3d[:, 1] <= y_end)
                ideal_floor_segment = ideal_ground_points3d[mask_x & mask_y]
                seg_minx, seg_miny = segment_floor_points[:, 0:2].min(axis=0)
                seg_maxx, seg_maxy = segment_floor_points[:, 0:2].max(axis=0)

                # compact idea floor segment
                mask_x = (ideal_floor_segment[:, 0] >= seg_minx) & (ideal_floor_segment[:, 0] <= seg_maxx)
                mask_y = (ideal_floor_segment[:, 1] >= seg_miny) & (ideal_floor_segment[:, 1] <= seg_maxy)
                if not sum(mask_x)<10:
                    ideal_floor_segment = ideal_floor_segment[mask_x & mask_y]

                print(f"\nScan segment points: {len(segment_floor_points)}")
                print(f"Compact Ideal segment points: {len(ideal_floor_segment)}\n")
                # if not len(ideal_floor_segment)>9:
                #     refined_scene[selected_pts_indices] = scene_segment_points
                #     continue

                # open3d source segment and target segment
                segment_p = o3d.geometry.PointCloud()
                segment_p.points = o3d.utility.Vector3dVector(segment_floor_points.astype(np.float32))

                target_p = o3d.geometry.PointCloud()
                target_p.points = o3d.utility.Vector3dVector(ideal_floor_segment.astype(np.float32))
                ideal_nor = np.array([[0,0,1.0]]).repeat(len(ideal_floor_segment), axis=0)
                target_p.normals = o3d.utility.Vector3dVector(ideal_nor.astype(np.float32))

                # init transformation
                init_R = Rotation.from_rotvec([0, 0, 0], degrees=True).as_matrix()
                init_t = np.mean(ideal_floor_segment, axis=0, keepdims=True) - np.mean(segment_floor_points, axis=0, keepdims=True)
                init_transform = np.vstack((np.hstack((init_R, init_t.T)), np.array([[0.0, 0.0, 0.0, 1.0]])))

                # open3d compute and transform
                # reg_p2l = o3d.pipelines.registration.registration_icp(segment_p, target_p, 10, init_transform, o3d.pipelines.registration.TransformationEstimationPointToPlane())
                # print(reg_p2l)
                # segment_p.transform(reg_p2l.transformation)
                # seg_transformed = np.dot(reg_p2l.transformation[:3, :3], segment_floor_points.T).T + reg_p2l.transformation[:3, 3]

                # custom implementaion for point to point ICP using svd
                # RR, tt = self.point_to_point_icp_svd(segment_floor_points, ideal_floor_segment)
                # seg_transformed_scratch = np.dot(RR, segment_floor_points.T).T + tt

                # point to point ICP using least square method
                # RR, tt = self.point_to_point_lsm(segment_floor_points, ideal_floor_segment)

                # simpleICP
                from simpleicp import PointCloud, SimpleICP

                # Create point cloud objects
                pc_fix = PointCloud(ideal_floor_segment, columns=["x", "y", "z"])
                pc_mov = PointCloud(segment_floor_points, columns=["x", "y", "z"])

                # Create simpleICP object, add point clouds, and run algorithm!
                icp = SimpleICP()
                icp.add_point_clouds(pc_fix, pc_mov)
                H, X_mov_transformed, rigid_body_transformation_params, distance_residuals = icp.run(max_overlap_distance=np.inf, correspondences=len(pc_fix), 
                                                                                                     neighbors=10, min_change=1.0, max_iterations=50,
                                                                                                     rbp_observation_weights=(0, 0, np.inf, np.inf, np.inf, 0))
                RR, tt = rigid_body_transformation_params.H[:3, :3], rigid_body_transformation_params.H[:3, 3]
                seg_transformed_simicp = np.dot(RR, segment_floor_points.T).T + tt

                # full scene segment
                mask_x = (static_scene.vertices[:, 0] >= x_start) & (static_scene.vertices[:, 0] <= x_end)
                mask_y = (static_scene.vertices[:, 1] >= y_start) & (static_scene.vertices[:, 1] <= y_end)
                scene_segment_points = static_scene.vertices[mask_x & mask_y]
                selected_pts_indices = np.where((mask_x & mask_y)==True)[0]
                seg_x_mid, seg_y_mid = (x_start+x_end)/2, (y_start+y_end)/2
                change_record[str(i)+str(j)] = [seg_x_mid, seg_y_mid, x_start, x_end, y_start, y_end, RR, tt]

                # scene_segment_points = np.dot(reg_p2l.transformation[:3, :3], scene_segment_points.T).T + reg_p2l.transformation[:3, 3]
                scene_segment_points = np.dot(RR, scene_segment_points.T).T + tt

                refined_scene[selected_pts_indices] = scene_segment_points

                # Mesho3d(v=segment_floor_points, f=None).write_obj(f"./happy/block{i}_{j}.obj")
                # Mesho3d(v=ideal_floor_segment, f=None).write_obj(f"./happy/block_ideal{i}_{j}.obj")
                # Mesho3d(v=np.asarray(segment_p.points), f=None).write_obj(f"./happy/block_open_transformed{i}_{j}.obj")
                # Mesho3d(v=seg_transformed, f=None).write_obj(f"./happy/block_transformed{i}_{j}.obj")
                # Mesho3d(v=seg_transformed_scratch, f=None).write_obj(f"./happy/block_scratch_transformed{i}_{j}.obj")
                # Mesho3d(v=scene_segment_points, f=None).write_obj(f"./happy/block_refine{i}_{j}.obj")
                # Mesho3d(v=seg_transformed_simicp, f=None).write_obj(f"./happy/block_simpicp_transformed{i}_{j}.obj")

        nochange_mids, change_mids = [], []
        for k, v in nochange_record.items():
            nochange_mids.append([v[0], v[1]])
        for k, v in change_record.items():    
            change_mids.append([v[0], v[1]])

        nochange_mids, change_mids = np.array(nochange_mids), np.array(change_mids)
        
        if len(change_mids)==0:
            return static_scene.vertices
        
        if len(nochange_mids)>0:
            dists = distance.cdist(nochange_mids, change_mids, 'euclidean')

            for idx, (k, v) in enumerate(nochange_record.items()):
                x_start, x_end, y_start, y_end = v[2], v[3], v[4], v[5]

                selected_index = np.argmin(dists[idx, :])
                recorded_values = list(change_record.values())[selected_index]

                mask_x = (static_scene.vertices[:, 0] >= x_start) & (static_scene.vertices[:, 0] <= x_end)
                mask_y = (static_scene.vertices[:, 1] >= y_start) & (static_scene.vertices[:, 1] <= y_end)
                scene_segment_points = static_scene.vertices[mask_x & mask_y]
                selected_pts_indices = np.where((mask_x & mask_y)==True)[0]
                RR, tt = recorded_values[6], recorded_values[7]
                scene_segment_points = np.dot(RR, scene_segment_points.T).T + tt
                refined_scene[selected_pts_indices] = scene_segment_points

        # Mesho3d(v=refined_scene, f=static_scene_faces).write_obj("./happy/refined_scene.obj")
        return refined_scene


class SceneProvider():
    def __init__(self, scannet_folder: str, sort: bool=False):
        self.scannet_folder = scannet_folder
        self.scenes = glob.glob(os.path.join(scannet_folder, '*/*_00_vh_clean_2.labels.ply'))
        if sort:
            from natsort import natsorted
            self.scenes = natsorted(self.scenes)
        
        self.total = len(self.scenes)
        self.index = 0
        
    def next_scene(self):
        scene = self.scenes[self.index]
        self.index = (self.index + 1) % self.total

        return scene
    
    def scene_by_number(self, num):
        num = str(num)
        if len(num)<4: num='0'*(4-len(num))+num
        sn = "scene"+num+"_00"
        scene_path = os.path.join(self.scannet_folder, sn, sn+'_vh_clean_2.labels.ply')

        return scene_path

    def read_ply(self, ply_p: str):
        """ Read scanned scene model from .ply data. For different dataset, need to overrider this function.

        Args:
            ply_p: .ply model path

        Return:
            A trimesh.Trimesh of scene and the semantic label array of scene vertices.
        """
        with open(ply_p, 'rb') as f:
            plydata = PlyData.read(f)
        
            num_verts = plydata['vertex'].count
            # vertices = np.zeros(shape=[num_verts, 3], dtype=np.float32)
            # colors = np.zeros(shape=[num_verts, 4], dtype=np.uint8)
            labels = np.zeros(shape=num_verts, dtype=np.ushort)

            # vertices[:, 0] = plydata['vertex'].data['x']
            # vertices[:, 1] = plydata['vertex'].data['y']
            # vertices[:, 2] = plydata['vertex'].data['z']

            # colors[:, 0] = plydata['vertex'].data['red']
            # colors[:, 1] = plydata['vertex'].data['green']
            # colors[:, 2] = plydata['vertex'].data['blue']
            # colors[:, 3] = plydata['vertex'].data['alpha']

            labels[:] = plydata['vertex'].data['label']
        
        scene = trimesh.load(ply_p, process=False)
        verts = scene.vertices
        faces = scene.faces
        color = scene.visual.vertex_colors

        return trimesh.PointCloud(vertices=verts, colors=color), faces, labels


def main():

    scene_provider = SceneProvider(config.scannet_folder, sort=True)

    for scannumber in range(29, 707):
        # scannumber = "8"

        scene_path = scene_provider.scene_by_number(scannumber)
        scene_id = scene_path.split('/')[-2]
        
        print(f"\nRefining ground of scene: {scene_id}")

        static_scene, static_scene_faces, static_scene_label  = scene_provider.read_ply(scene_path)

        Mesho3d(v=static_scene.vertices, f=static_scene_faces).write_obj(f"{config.refined_scannet_folder}/scene_{scannumber}.obj")

        refinement = RefineGround()
        refined_scene = refinement.refine_scene_ground(static_scene, static_scene_faces, static_scene_label)

        Mesho3d(v=refined_scene, f=static_scene_faces).write_obj(f"{config.refined_scannet_folder}/full_refined_scene_{scannumber}.obj")





if __name__ == '__main__':
    main()