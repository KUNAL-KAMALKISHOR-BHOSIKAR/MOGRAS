from omegaconf import DictConfig
from tools.objectmodel import ObjectModel
from tools.utils import np2torch, rotate
from torch.utils import data
import numpy as np
import os
import torch
import utils.configuration as config

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DEFAULT_NUM_WORKERS = {
    'train': 0,
    'val': 0,
    'test': 0
}

class LoadData(data.Dataset):
    def __init__(self,
                 cfg,
                 split_name='train'):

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

        self.split_name = split_name
        self.ds_dir = dataset_dir

        self.ds = {}

        if self.cfg.use_scene == 'True':
            self.ds_path = os.path.join(dataset_dir,f'GNet_data_wscene_wreceptacle_wposori_{split_name}.npy')
        else:
            self.ds_path = os.path.join(dataset_dir,f'GNet_data_wreceptacle_wposori_{split_name}.npy')
        datasets = [self.ds_path]

        self.load_ds(datasets)

        self.obj_info = np.load(os.path.join(dataset_dir, f'obj_info_{split_name}.npy'), allow_pickle=True).item()

        self.bps = torch.load(os.path.join(self.obj_meshes_dir, '..', 'bps.pt'))

        self.sbj_betas = self.ds['betas']

        self.objs = list(self.obj_info.keys())
        self.obj_verts = torch.from_numpy(np.asarray([self.obj_info[obj]['verts_sample'].astype(np.float32) for obj in self.objs]))
        
        self.frame_objs = np.asarray(self.ds['obj_name'].copy())
        for idx, name in enumerate(self.objs):
            self.frame_objs[(self.frame_objs == name)] = idx

        self.frame_objs = torch.from_numpy(self.frame_objs.astype(np.int8)).to(torch.long)

        # load all scenes
        if split_name == "train":
            start_idx, end_idx = 0, 600
        elif split_name == "val":
            start_idx, end_idx = 600, 637
        elif split_name == "test":
            start_idx, end_idx = 637, 707

        idxes = [i for i in range(start_idx, end_idx)]

        self.scene_data = {}
        
        self.refined_scenes_names = []
        self.preproc_refined_scenes_names = []
        for s_in in idxes:
            s_in_ = "scene"+"0"*(4-len(str(s_in)))+str(s_in)+"_00"
            
            fpath = os.path.join(self.preproc_refined_scene, f"{s_in_}.npy")
            self.scene_data[s_in_] = np.load(fpath).astype(np.float32)

    def load_ds(self, dataset_names):
        self.ds = {}
        for name in dataset_names:
            self.ds.update(np.load(name, allow_pickle=True))
        key_names = []
        for k, v in self.ds.items():
            if isinstance(v, list):
                key_names.append(k)
        
        cond_names = ['transl_obj', 'global_orient_rotmat_obj', 'bps_scene_glob']
        scene_info = ['scene_id', 'scene_translation']
        extra = ['obj_name', 'motion_id']
        every = ['transl', 'fullpose', 'fullpose_rotmat', 'betas', 'verts', 'global_orient_obj', 'verts2obj', 'bps_obj_glob', 'verts2scene', 'recept_id', 'recept_sem_label']
        key_names += cond_names
        key_names += scene_info
        key_names += extra
        key_names += every
        
        if 'test' not in dataset_names[0]:

            # record None elements
            remove_idx = []
            for idx, ii in enumerate(self.ds['augmented_positions']):
                if ii=="None":
                    remove_idx.append(idx)

            # take only needed keys and filter None elements
            self.new_ds = {}
            for k in key_names:
                if k not in self.new_ds.keys():
                    self.new_ds[k] = []
                for idx, v in enumerate(self.ds[k]):
                    if idx not in remove_idx:
                        self.new_ds[k].append(v)

            for k in cond_names+scene_info+extra+every:
                self.new_ds[k] = np.array(self.new_ds[k])

            # record by how much to extend other keys
            extend_record = []
            for k, v in self.new_ds.items():
                if isinstance(v, list):
                    for ii in v:
                        extend_record.append(ii.shape[0])
                break
            
            # extend keys
            extending_ = {}
            for k in cond_names+scene_info+extra+every:
                extending_[k] = []
                for idx, ii in enumerate(self.new_ds[k]):
                    if isinstance(ii, np.str_):
                        extending_[k].append(np.array([ii for i in range(extend_record[idx])]))
                    else:
                        extending_[k].append(np.repeat(ii[None], extend_record[idx], axis=0))
                extending_[k] = np.concatenate(extending_[k])

            # get final new_ds
            for k, v in self.new_ds.items():
                if isinstance(v, list):
                    self.new_ds[k] = np.concatenate(v)
                else:
                    self.new_ds[k] = extending_[k]
            del extending_
            del extend_record

        else:
            # take only needed keys
            self.new_ds = {}
            for k in key_names:
                if k not in self.new_ds.keys():
                    self.new_ds[k] = []
                for idx, v in enumerate(self.ds[k]):
                    self.new_ds[k].append(v)

            for k in cond_names+scene_info+extra+every:
                self.new_ds[k] = np.array(self.new_ds[k])

            for k, v in self.new_ds.items():
                if isinstance(v, list):
                    max_len = 0
                    for ii in v:
                        if len(ii)>max_len:
                            max_len = len(ii)

            for k, v in self.new_ds.items():
                if isinstance(v, list):
                    for ii in range(len(v)):
                        if v[ii] == "None":
                            v[ii] = np.array([[-1, -1, -1]], dtype=np.float32)
                            
                        if max_len-len(v[ii]) > 0:
                            if k == "augpositions_cuboid_vertices" and len(v[ii].shape)<3:
                                v[ii] = np.ones((max_len, 8, 3))*-1
                            else:
                                pad = np.repeat(v[ii][-1][None], max_len-len(v[ii]), axis=0)
                                v[ii] = np.concatenate((v[ii], pad), axis=0)

                    self.new_ds[k] = np.array(self.new_ds[k])

        scene_ids, obj_names, motion_ids = self.new_ds['scene_id'], self.new_ds['obj_name'], self.new_ds['motion_id']
        self.ds = np2torch(self.new_ds)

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
        # out['betas'] = self.sbj_betas[idx]    # dont need to update betas here
        # out['sbj_vtemp'] =  self.sbj_vtemp[self.frame_sbjs[idx]]

        ## get scenes
        scene_data = torch.from_numpy(self.scene_data[source['scene_id'][idx:idx+1][0]]).clone()
        scene_data[:, 0:3] += source['scene_translation'][idx:idx+1].to(torch.float32) # translate scene to origin center
        
        point_set = scene_data[:, :3]
        normal = scene_data[:, 6:9]
        rgb = scene_data[:, 3:6] / 255

        area_size = torch.tensor([1.5, 1.5, 2.0])
        min_bound = torch.tensor([0.0, 0.0, 0.0]) - area_size
        max_bound = torch.tensor([0.0, 0.0, 0.0]) + area_size

        # Extract points inside given area
        inside_mask = ((point_set >= min_bound) & (point_set <= max_bound)).all(dim=1)
        point_set = point_set[inside_mask]
        normal = normal[inside_mask]
        rgb = rgb[inside_mask]

        if len(point_set) < self.npoints:
            sel_indic = np.random.choice(len(point_set), self.npoints, replace=True)
        else:
            sel_indic = np.random.choice(len(point_set), self.npoints, replace=False)
        point_set = point_set[sel_indic] # sample npoints points in scene point cloud
        normal = normal[sel_indic]
        rgb = rgb[sel_indic]

        R_v2s = torch.tensor([[1., 0., 0.],
                              [0., 0., -1.],
                              [0., 1., 0.]]).reshape(1,3,3).transpose(1,2)
        point_set = rotate(point_set.unsqueeze(0), R_v2s)[0]
        normal = rotate(normal.unsqueeze(0), R_v2s)[0]
        point_set = torch.concat((point_set, rgb), dim=1)
        point_set = torch.concat((point_set, normal), dim=1)
        out['point_set'] = point_set
        
        ## compute object vertices on the fly
        motion_obj = {
            'transl': self.ds['transl_obj'][idx:idx+1],
            'global_orient': self.ds['global_orient_rotmat_obj'][idx:idx+1]
        }

        bs = 1
        idx_obj = self.obj_verts[self.frame_objs[idx:idx+1]]
        obj_m = ObjectModel(v_template=idx_obj,
                            batch_size=bs)
        obj_out = obj_m(**motion_obj, pose2rot=False)
        out['verts_obj'] = obj_out.vertices[0].detach()

        return out

    def __len__(self):
        return self.ds['fullpose'].shape[0]

    def __getitem__(self, idx):

        data_out = self.load_idx(idx)
        data_out['idx'] = torch.from_numpy(np.array(idx, dtype=np.int32))
        return data_out

def build_dataloader(dataset: torch.utils.data.Dataset,
                     cfg: DictConfig,
                     split: str = 'train',
                     ) -> torch.utils.data.DataLoader:

    dataset_cfg = cfg
    is_train    = 'train' in split
    is_test    = 'test' in split

    num_workers = dataset_cfg.get('num_workers', DEFAULT_NUM_WORKERS)
    shuffle     = dataset_cfg.get('shuffle', True)

    collate_fn  = None

    data_loader = torch.utils.data.DataLoader(
        dataset,
        # batch_size  =   dataset_cfg.batch_size if not is_test else 1,
        batch_size  =   dataset_cfg.batch_size,
        num_workers =   num_workers.get(split, 0),
        collate_fn  =   collate_fn,
        drop_last   =   True and (is_train or not is_test),
        pin_memory  =   dataset_cfg.get('pin_memory', False),
        shuffle     =   shuffle and is_train and not is_test,
    )
    return data_loader