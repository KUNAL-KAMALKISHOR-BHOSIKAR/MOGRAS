
# -*- coding: utf-8 -*-
#
# Copyright (C) 2022 Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG),
# acting on behalf of its Max Planck Institute for Intelligent Systems and the
# Max Planck Institute for Biological Cybernetics. All rights reserved.
#
# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is holder of all proprietary rights
# on this computer program. You can only use this computer program if you have closed a license agreement
# with MPG or you get the right to use the computer program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and liable to prosecution.
# Contact: ps-license@tuebingen.mpg.de
#


import os
import glob
import numpy as np
import torch
import utils.configuration as config
from torch.utils import data
from tools.utils import np2torch, torch2np
from tools.utils import to_cpu, to_np, to_tensor, rotate

from torch.utils.data.dataloader import default_collate
from omegaconf import DictConfig


from psbody.mesh import Mesh, MeshViewers
import time
from tools.objectmodel import ObjectModel

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DEFAULT_NUM_WORKERS = {
    'train': 0,
    'val': 0,
    'test': 0
}

class LoadData(data.Dataset):   # yaha pe hum apna scene wala data denge
    def __init__(self,
                 cfg,
                 split_name='train'):

        super().__init__()

        self.obj_meshes_dir = config.obj_meshes_dir     # apni config file hai scene wali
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
        # dataset_dir = cfg.out_path
        if self.cfg.use_scene == 'True':
            # self.ds_path = os.path.join(dataset_dir,f'GNet_data_wscene_{split_name}.npy')
            self.ds_path = os.path.join(dataset_dir,f'GNet_data_wscene_wreceptacle_wposori_{split_name}.npy')
        else:
            self.ds_path = os.path.join(dataset_dir,f'GNet_data_{split_name}.npy')
        datasets = [self.ds_path]

        self.load_ds(datasets)
        # self.normalize()
        # self.frame_names = np.load(os.path.join(dataset_dir,split_name, 'frame_names.npz'))['frame_names']
        # self.frame_sbjs = np.asarray([name.split('/')[-2] for name in self.frame_names])
        # self.frame_st_end = np.asarray([int(name.split('_')[-1]) for name in self.frame_names])
        # self.frame_objs = np.asarray([os.path.basename(name).split('_')[0] for name in self.frame_names])


        self.obj_info = np.load(os.path.join(dataset_dir, f'obj_info_{split_name}.npy'), allow_pickle=True).item()
        # self.sbj_info = np.load(os.path.join(dataset_dir, 'sbj_info.npy'), allow_pickle=True).item()

        # self.sbjs = np.unique(self.frame_sbjs)

        #######################################

        self.bps = torch.load(os.path.join(self.obj_meshes_dir, '..', 'bps.pt'))

        ## v_templates
        # base_path = os.path.join(self.cfg.grab_path,'tools/subject_meshes/male')
        # file_list = []
        # for sbj in self.sbjs:
            # vt_path = os.path.join(base_path,sbj+'.ply')
            # if os.path.exists(vt_path):
                # file_list.append(vt_path)
            # else:
                # file_list.append(vt_path.replace('male','female'))
        # self.sbj_vtemp = torch.from_numpy(np.asarray([Mesh(filename=file).v.astype(np.float32) for file in file_list]))
        # self.sbj_betas = torch.from_numpy(np.asarray([np.load(file=f.replace('.ply','_betas.npy')).astype(np.float32) for f in file_list]))
        self.sbj_betas = self.ds['betas']

        # for idx, name in enumerate(self.sbjs):
            # self.frame_sbjs[(self.frame_sbjs == name)] = idx

        # self.frame_sbjs=torch.from_numpy(self.frame_sbjs.astype(np.int8)).to(torch.long)
        # self.ds['frame_sbj_ids'] = self.frame_sbjs

        # self.genders = [self.sbj_info[sbj]['gender'] for sbj in self.sbjs]
        # self.frame_genders = [self.genders[sbj] for sbj in self.frame_sbjs]
        # self.ds['gender'] = torch.Tensor([1 if self.genders[sbj_id] == 'male' else 2 for sbj_id in self.ds['frame_sbj_ids']]).to(torch.long)



        self.objs = list(self.obj_info.keys())      # obj_info_{split}.npy --> list of keys
        self.obj_verts = torch.from_numpy(np.asarray([self.obj_info[obj]['verts_sample'].astype(np.float32) for obj in self.objs]))     # torch array of verts_sample of each key value in obj_info
        
        self.frame_objs = np.asarray(self.ds['obj_name'].copy())
        for idx, name in enumerate(self.objs):
            self.frame_objs[(self.frame_objs == name)] = idx        # setting the dataset object names to the indices as per the obj_info

        self.frame_objs = torch.from_numpy(self.frame_objs.astype(np.int8)).to(torch.long)      # torch array of numbers before it was names

        # load all scenes
        if split_name == "train":
            start_idx, end_idx = 0, 600
        elif split_name == "val":
            start_idx, end_idx = 600, 637
        elif split_name == "test":
            start_idx, end_idx = 637, 707

        idxes = [i for i in range(start_idx, end_idx)]

        self.scene_data = {}
        # self.scenes = glob.glob(os.path.join(self.scannet_scene, '*/*_00_vh_clean_2.labels.ply'))
        self.refined_scenes_names = []
        self.preproc_refined_scenes_names = []
        for s_in in idxes:
            # self.refined_scenes_names.append(os.path.join(self.refined_scannet_scene, f"full_refined_scene_{s_in}.obj"))
            s_in_ = "scene"+"0"*(4-len(str(s_in)))+str(s_in)+"_00"
            # self.preproc_refined_scenes_names.append()
            fpath = os.path.join(self.preproc_refined_scene, f"{s_in_}.npy")
            self.scene_data[s_in_] = np.load(fpath).astype(np.float32)
            # if len(self.scene_data[s_in_]) < self.npoints:
            #     sel_indic = np.random.choice(len(self.scene_data[s_in_]), self.npoints, replace=True)
            # else:
            #     sel_indic = np.random.choice(len(self.scene_data[s_in_]), self.npoints, replace=False)
            # self.scene_data[s_in_] = self.scene_data[s_in_][sel_indic] # sample npoints points in scene point cloud

    def load_ds(self, dataset_names):
        # self.ds = {}
        # for name in dataset_names:
        #     self.ds.update(np.load(name, allow_pickle=True))
        # # scene_ids, obj_names, motion_ids = self.ds['scene_id'], self.ds['obj_name'], self.ds['motion_id']
        # # self.ds = np2torch(self.ds)
        # # self.ds['scene_id'] = scene_ids
        # # self.ds['obj_name'] = obj_names
        # # self.ds['motion_id'] = motion_ids
        # scene_ids, obj_names, motion_ids, receptacle_id, receptacle_semantic = self.ds['scene_id'], self.ds['obj_name'], self.ds['motion_id'], self.ds['recept_id'], self.ds['recept_sem_label']
        # # del self.ds['object_label']
        # print(self.ds['augmented_positions'])
        # exit()
        # self.ds = np2torch(self.ds)
        # self.ds['scene_id'] = scene_ids
        # self.ds['obj_name'] = obj_names
        # self.ds['motion_id'] = motion_ids
        # self.ds['recept_id'] = receptacle_id
        # self.ds['recept_sem_label'] = receptacle_semantic
        self.ds = {}
        for name in dataset_names:
            self.ds.update(np.load(name, allow_pickle=True))
        key_names = []
        for k, v in self.ds.items():
            if isinstance(v, list):
                key_names.append(k)
        
        cond_names = ['transl_obj', 'global_orient_rotmat_obj', 'vit_scene_glob']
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

    def normalize(self):

        norm_data_dir = os.path.join(self.ds_dir,'norm_data.pt')
        if os.path.exists(norm_data_dir):
            self.norm_data = torch.load(norm_data_dir)
        elif self.split_name =='train':
            in_p = {k: (v.mean(0, keepdim=True), v.std(0, keepdim=True) + 1e-10) for k, v in self.ds['in'].items() if v.dtype==torch.float}
            out_p = {k: (v.mean(0, keepdim=True), v.std(0, keepdim=True) + 1e-10) for k, v in self.ds['out'].items()}
            self.norm_data = {'in':in_p, 'out':out_p}
            torch.save(self.norm_data,norm_data_dir)
        else:
            raise('Please run the train split first to normalize the data')

        in_p = self.norm_data['in']
        out_p = self.norm_data['out']

        for k, v in in_p.items():
            self.ds['in'][k] = (self.ds['in'][k]-v[0])/v[1]

        # for k, v in out_p.items():
        #     self.ds['out'][k] = (self.ds['out'][k]-v[0])/v[1]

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
        # return len(self.frame_names)

    def __getitem__(self, idx):

        data_out = self.load_idx(idx)
        data_out['idx'] = torch.from_numpy(np.array(idx, dtype=np.int32))
        return data_out

def loc2vel(loc,fps):
    B = loc.shape[0]
    idxs = [0] + list(range(B-1))
    # vel = (loc - loc[idxs])/(1/float(fps))
    vel = (loc[1:] - loc[:-1])/(1/float(fps))
    return vel[idxs]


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

