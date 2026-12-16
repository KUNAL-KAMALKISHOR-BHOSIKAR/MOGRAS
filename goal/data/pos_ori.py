import os
import numpy as np
import torch
from torch.utils import data
import utils.configuration as config
from tools.utils import np2torch, rotate
from tools.objectmodel import ObjectModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class LoadData(data.Dataset):
    def __init__(self, cfg, split_name='train'):
        super().__init__()
        
        self.obj_meshes_dir = config.obj_meshes_dir
        self.scannet_scene = config.scannet_folder
        self.refined_scannet_scene = config.refined_scannet_folder
        self.preproc_scene = config.preprocess_scene_folder
        self.preproc_refined_scene = config.preprocess_refined_scene_folder
        self.npoints = cfg.scene_sampling_pts
        self.split_name = split_name
        self.ds_dir = cfg.dataset_dir
        self.cfg = cfg

        dataset_dir = cfg.dataset_dir
        self.ds = {}
        if self.cfg.use_scene == 'True':
            self.ds_path = os.path.join(dataset_dir, f'GNet_data_wscene_{split_name}.npy')
        else:
            self.ds_path = os.path.join(dataset_dir, f'GNet_data_{split_name}.npy')
        datasets = [self.ds_path]
        
        self.load_ds(datasets)

        self.obj_info = np.load(os.path.join(dataset_dir, f'obj_info_{split_name}.npy'), allow_pickle=True).item()
        self.sbj_betas = self.ds['betas']
        self.objs = list(self.obj_info.keys())
        self.obj_verts = torch.from_numpy(np.asarray([self.obj_info[obj]['verts_sample'].astype(np.float32) for obj in self.objs]))

        self.frame_objs = np.asarray(self.ds['obj_name'].copy())
        for idx, name in enumerate(self.objs):
            self.frame_objs[(self.frame_objs == name)] = idx
        self.frame_objs = torch.from_numpy(self.frame_objs.astype(np.int8)).to(torch.long)

        if split_name == "train":
            start_idx, end_idx = 0, 600
        elif split_name == "val":
            start_idx, end_idx = 600, 637
        elif split_name == "test":
            start_idx, end_idx = 637, 707

        idxes = [i for i in range(start_idx, end_idx)]
        self.scene_data = {}
        for s_in in idxes:
            s_in_ = "scene" + "0" * (4 - len(str(s_in))) + str(s_in) + "_00"
            fpath = os.path.join(self.preproc_refined_scene, f"{s_in_}.npy")
            self.scene_data[s_in_] = np.load(fpath).astype(np.float32)

    def load_ds(self, dataset_names):
        self.ds = {}
        for name in dataset_names:
            self.ds.update(np.load(name, allow_pickle=True))
        scene_ids, obj_names, motion_ids = self.ds['scene_id'], self.ds['obj_name'], self.ds['motion_id']
        self.ds = np2torch(self.ds)
        self.ds['scene_id'] = scene_ids
        self.ds['obj_name'] = obj_names
        self.ds['motion_id'] = motion_ids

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

        area_size = torch.tensor([1.5, 1.5, 2.0])
        min_bound = torch.tensor([0.0, 0.0, 0.0]) - area_size
        max_bound = torch.tensor([0.0, 0.0, 0.0]) + area_size

        inside_mask = ((point_set >= min_bound) & (point_set <= max_bound)).all(dim=1)
        point_set = point_set[inside_mask]
        normal = normal[inside_mask]
        rgb = rgb[inside_mask]

        if len(point_set) < self.npoints:
            sel_indic = np.random.choice(len(point_set), self.npoints, replace=True)
        else:
            sel_indic = np.random.choice(len(point_set), self.npoints, replace=False)
        point_set = point_set[sel_indic]
        normal = normal[sel_indic]
        rgb = rgb[sel_indic]

        R_v2s = torch.tensor([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]).reshape(1, 3, 3).transpose(1, 2)
        point_set = rotate(point_set.unsqueeze(0), R_v2s)[0]
        normal = rotate(normal.unsqueeze(0), R_v2s)[0]
        point_set = torch.cat((point_set, rgb), dim=1)
        point_set = torch.cat((point_set, normal), dim=1)
        out['point_set'] = point_set

        motion_obj = {
            'transl': self.ds['transl_obj'][idx:idx+1],
            'global_orient': self.ds['global_orient_rotmat_obj'][idx:idx+1]
        }

        idx_obj = self.obj_verts[self.frame_objs[idx:idx+1]]
        obj_m = ObjectModel(v_template=idx_obj, batch_size=1)
        obj_out = obj_m(**motion_obj, pose2rot=False)
        out['verts_obj'] = obj_out.vertices[0].detach()

        grasp_center = out['verts_obj'].mean(dim=0)

        # Add noise to the sampled points and find the nearest 5 points
        noisy_points = point_set[:, :3] + torch.randn(point_set[:, :3].shape) * 0.1
        distances = torch.norm(noisy_points - grasp_center, dim=1)
        nearest_indices = distances.topk(5, largest=False).indices
        nearest_points = noisy_points[nearest_indices]
        vectors_to_center = grasp_center - nearest_points

        out['nearest_points'] = nearest_points
        out['vectors_to_center'] = vectors_to_center

        return out

    def __len__(self):
        return self.ds['fullpose'].shape[0]

    def __getitem__(self, idx):
        data_out = self.load_idx(idx)
        data_out['idx'] = torch.from_numpy(np.array(idx, dtype=np.int32))
        return data_out
