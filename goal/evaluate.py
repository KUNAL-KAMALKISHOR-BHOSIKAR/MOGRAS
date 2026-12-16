import os
import shutil
import sys
sys.path.append('.')
sys.path.append('..')
import json
import numpy as np
from typing import Any
import torch
import random
import kaolin

import smplx
from smplx import SMPLXLayer

from datetime import datetime
# from tools.train_tools import EarlyStopping

from torch import nn, optim
from torch.utils.data import DataLoader
import utils.configuration as config
from utils.configuration import parse_args

from pytorch3d.structures import Meshes

from psbody.mesh import MeshViewers, Mesh
from psbody.mesh.lines import Lines

from psbody.mesh.colors import name_to_rgb
from tools.objectmodel import ObjectModel

from tools.utils import makepath, aa2rotmat, rotmat2aa, rotmul, rotate, to_cpu, to_tensor
from tools.utils import smplx_loc2glob, pointclouds_to_voxelgrids
from tools.gnet_optim import GNetOptim

from models.model_utils import parms_6D2full

from loguru import logger
from tools.utils import LOGGER_DEFAULT_FORMAT

from bps_torch.bps import bps_torch

from omegaconf import OmegaConf

from models.cvae import gnet_model

from data.gnet_dataloader import LoadData, build_dataloader
from dataloader.dataloader import MotionDataset, collate_random_motion


import glob, time
from tqdm import tqdm

import point_cloud_utils as pcu

verts_sc_pen_sampled = 'consts/sbj_pen_verts_nohandfoot.npy'
verts_scene_pen = to_tensor(np.load(verts_sc_pen_sampled), dtype=torch.long)


import json
segs = json.load(open('./consts/smplx_vert_segmentation.json'))
rh_samp = [segs['rightHand'][i] for i in range(0, len(segs['rightHand']))] + [segs['rightHandIndex1'][i] for i in range(0, len(segs['rightHandIndex1']))]
rh_samp = to_tensor(np.array(rh_samp), dtype=torch.long)


def get_intersection(vs, voxels, ori, scal, scene_pen_voxel_resolution):
    # use only sampled verts that are for pentration loss
    cors_pts = (vs[:, verts_scene_pen] - ori.unsqueeze(1)) / scal.view(-1, 1, 1)

    voxel_indices = torch.round(cors_pts * scene_pen_voxel_resolution).long()
    less, grea = voxel_indices<=-scene_pen_voxel_resolution, voxel_indices>=scene_pen_voxel_resolution
    voxel_indices[less], voxel_indices[grea] = -(scene_pen_voxel_resolution-1), scene_pen_voxel_resolution-1
    ii, jj, kk = voxel_indices[:, :, 0], voxel_indices[:, :, 1], voxel_indices[:, :, 2]
    is_occupied = voxels[:, ii, jj, kk]
    is_occupied = is_occupied[torch.arange(voxels.shape[0]), torch.arange(voxels.shape[0])]
    
    occ_mask = is_occupied == 1.0

    return occ_mask

def evaluate(dir, num_samples, scene_pen_voxel_resolution, obj_pen_voxel_resolution=50):

    folders = os.listdir(dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    

    cors_scores_store = []
    ref_scores_store = []

    obj_cors_scores_store = []
    obj_ref_scores_store = []

    for en, f in enumerate(tqdm(folders)):
        f = os.path.join(dir, f)
        print(f)

        grasp_obj = Mesh(filename=os.path.join(f, 'grasp_obj.obj'))
        scene_obj = Mesh(filename=os.path.join(f, 'scene.obj'))

        scene_pts = torch.from_numpy(scene_obj.v).to(device)
        area_size = torch.tensor([1.5, 1.5, 2.0]).to(device)
        min_bound = torch.tensor([0.0, 0.0, 0.0]).to(device) - area_size
        max_bound = torch.tensor([0.0, 0.0, 0.0]).to(device) + area_size
        inside_mask = ((scene_pts >= min_bound) & (scene_pts <= max_bound)).all(dim=1)
        scene_pts = scene_pts[inside_mask][None].repeat(num_samples, 1, 1)

        v, ori, scal = pointclouds_to_voxelgrids(scene_pts, resolution=scene_pen_voxel_resolution) #, origin=origin)
        
        # for viz
        # sv, sf = kaolin.ops.conversions.voxelgrid.voxelgrids_to_cubic_meshes(v)
        # sv = ((sv[0]/scene_pen_voxel_resolution)*scal[0])+ori[0]
        # occ_sc = Mesh(v=to_cpu(sv), f=to_cpu(sf[0]))
        # occ_sc.write_obj(os.path.join(f, 'occ_sc.obj'))


        call = []
        rall = []
        for n in range(num_samples):
            c_mesh = Mesh(filename=os.path.join(f, f'{n:04d}_sbj_coarse.obj'))
            ref_mesh = Mesh(filename=os.path.join(f, f'{n:04d}_sbj_refine.obj'))
            call.append(c_mesh.v)
            rall.append(ref_mesh.v)
        cvs = torch.from_numpy(np.array(call)).to(device)
        refvs = torch.from_numpy(np.array(rall)).to(device)

        cors_occ_mask = get_intersection(cvs, v, ori, scal, scene_pen_voxel_resolution)
        ref_occ_mask = get_intersection(refvs, v, ori, scal, scene_pen_voxel_resolution)

        sco_cors = (torch.sum(cors_occ_mask, dim=-1)/10475).mean()
        sco_refs = (torch.sum(ref_occ_mask, dim=-1)/10475).mean()
        
        cors_scores_store.append(sco_cors.detach().cpu().numpy().item())
        ref_scores_store.append(sco_refs.detach().cpu().numpy().item())

        obj_cors_pen, obj_ref_pen = [], []
        for jj in range(num_samples):
            # sdf, face_ids, barycentric_coords = pcu.signed_distance_to_mesh(to_cpu(cvs[jj, rh_samp]), grasp_obj.v, grasp_obj.f)
            # no_of_negs =  len(list(filter(lambda x: x < 0, sdf.tolist())))/len(sdf.tolist())
            # obj_cors_pen.append(no_of_negs)

            sdf, face_ids, barycentric_coords = pcu.signed_distance_to_mesh(to_cpu(refvs[jj, rh_samp]), grasp_obj.v, grasp_obj.f)
            no_of_negs =  len(list(filter(lambda x: x < 0, sdf.tolist())))/len(sdf.tolist())
            obj_ref_pen.append(no_of_negs)
        
        # obj_cors_scores_store.append(np.array(obj_cors_pen).mean())
        obj_ref_scores_store.append(np.array(obj_ref_pen).mean())


        # for viz
        # for nnn in range(num_samples):
        #     ccc, fff, mmm = cvs[nnn], refvs[nnn], cors_occ_mask[nnn]

        #     ccc = ccc[verts_scene_pen][mmm]
        #     fff = fff[verts_scene_pen][mmm]

        #     ccc = Mesh(v=to_cpu(ccc), f=None)
        #     fff = Mesh(v=to_cpu(fff), f=None)
            
        #     ccc.write_obj(os.path.join(f, f'cors_pen_{nnn}.obj'))
        #     fff.write_obj(os.path.join(f, f'refs_pen_{nnn}.obj'))
        
        # if en==3:
        #     exit()



    cors_scores_store = np.array(cors_scores_store)
    ref_scores_store = np.array(ref_scores_store)

    # obj_cors_scores_store = np.array(obj_cors_scores_store)
    obj_ref_scores_store = np.array(obj_ref_scores_store)


    np.save(os.path.join(dir, "cors_scene_penetration.npy"), cors_scores_store)
    np.save(os.path.join(dir, "refs_scene_penetration.npy"), ref_scores_store)
    np.save(os.path.join(dir, "refs_obj_penetration.npy"), obj_ref_scores_store)


    print("cors scene penetration mean: ", cors_scores_store.mean())
    print("refs scene penetration mean: ", ref_scores_store.mean())

    # print("cors obj penetration: ", obj_cors_scores_store.mean())
    print("refs obj penetration mean: ", obj_ref_scores_store.mean())


    print("cors scene penetration median: ", np.median(cors_scores_store))
    print("refs scene penetration median: ", np.median(ref_scores_store))

    # print("cors obj penetration: ", obj_cors_scores_store.mean())
    print("refs obj penetration median: ", np.median(obj_ref_scores_store))

def evaluate_saga(dir, num_samples, scene_pen_voxel_resolution, obj_pen_voxel_resolution=50):
    folders = os.listdir(dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_scores_store = []
    obj_ref_scores_store = []

    for en, f in enumerate(tqdm(folders)):
        f = os.path.join(dir, f)
        print(f)
        grasp_obj = Mesh(filename=os.path.join(f, 'object.ply'))
        scene_obj = Mesh(filename=os.path.join(f, 'scene.ply'))
        scene_pts = torch.from_numpy(scene_obj.v).to(device)
        area_size = torch.tensor([1.5, 1.5, 2.0]).to(device)
        min_bound = torch.tensor([0.0, 0.0, 0.0]).to(device) - area_size
        max_bound = torch.tensor([0.0, 0.0, 0.0]).to(device) + area_size
        inside_mask = ((scene_pts >= min_bound) & (scene_pts <= max_bound)).all(dim=1)
        scene_pts = scene_pts[inside_mask][None].repeat(num_samples, 1, 1)

        if scene_pts.shape[1] == 0:
            continue
        
        v, ori, scal = pointclouds_to_voxelgrids(scene_pts, resolution=scene_pen_voxel_resolution) #, origin=origin)

        rall = []
        for n in range(num_samples):
            ref_mesh = Mesh(filename=os.path.join(f, f'human_{n}.obj'))
            rall.append(ref_mesh.v)

        refvs = torch.from_numpy(np.array(rall)).to(device)
        ref_occ_mask = get_intersection(refvs, v, ori, scal, scene_pen_voxel_resolution)
        sco_refs = (torch.sum(ref_occ_mask, dim=-1)/10475).mean()
        ref_scores_store.append(sco_refs.detach().cpu().numpy().item())

        obj_cors_pen, obj_ref_pen = [], []
        for jj in range(num_samples):
            sdf, face_ids, barycentric_coords = pcu.signed_distance_to_mesh(to_cpu(refvs[jj, rh_samp]), grasp_obj.v, grasp_obj.f)
            no_of_negs =  len(list(filter(lambda x: x < 0, sdf.tolist())))/len(sdf.tolist())
            obj_ref_pen.append(no_of_negs)
        
        obj_ref_scores_store.append(np.array(obj_ref_pen).mean())

    ref_scores_store = np.array(ref_scores_store)
    obj_ref_scores_store = np.array(obj_ref_scores_store)
    np.save(os.path.join(dir, "refs_scene_penetration.npy"), ref_scores_store)
    np.save(os.path.join(dir, "refs_obj_penetration.npy"), obj_ref_scores_store)
    print("refs scene penetration mean: ", ref_scores_store.mean())
    print("refs obj penetration mean: ", obj_ref_scores_store.mean())
    print("refs scene penetration median: ", np.median(ref_scores_store))
    print("refs obj penetration median: ", np.median(obj_ref_scores_store))

def eval():



    # root_dir = "../goal/GOAL_test_results" (did not run this; it is wrong)

    # root_dir = "../goal/GNet_finetune_wscene_tuneonlylast_scinterw15.0_voxres25_lr0.0001_results"
    # root_dir = "../goal/GOAL_correct_results"

    num_samples = 5
    scene_pen_voxel_resolution = 35

    # evaluate(root_dir, num_samples, scene_pen_voxel_resolution)



    root_dir = "../goal_results/goal_epoch1"

    evaluate(root_dir, num_samples, scene_pen_voxel_resolution)





if __name__ == '__main__':

    eval()