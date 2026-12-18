"""Rebuild the meshes of one MOGRAS sequence from your own copies of ScanNet, GRAB and SMPL-X.

The MOGRAS release holds no scene, object or body meshes, only the parameters that place them. This script
puts them together the same way dataset/align_motion.py did when it generated the sequence:

  scene   ScanNet's sceneXXXX_00_vh_clean_2.labels.ply with the floor refinement of dataset/scenes_refine.py
          (stored as per-block rigid transforms in scene_refinement.npz), then shifted by anno['scene_translation']
  object  the GRAB contact mesh <object>.ply, moved by anno['grab_object_rotation'] and anno['grab_object_translation']
  body    SMPL-X (neutral, 16 betas, flat hand mean) posed by motion_<index>.npz; this part needs torch and smplx

Run it from the repository root, for example:

  python dataset/export_sequence.py \
      --sequence data/motion/align_walk_grasp_scene/walk/train/scene0000_000180_f678327a-3b67-4a28-83d7-630aab5f942a \
      --index 0 --out exports/example

It writes scene.ply, object.ply and body_<frame>.ply. By default only the last frame's body is written: that is
the frame where the object is grasped. All meshes share one coordinate frame (z up, metres).
"""
import argparse
import os
import pickle

import numpy as np
import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')


def refine_floor(vertices, refinement, scene):
    """Floor refinement of scenes_refine.py: each block of a 4 x 4 xy grid moves by its own rigid transform."""
    k = np.flatnonzero(refinement['scene'] == scene)
    if len(k) == 0:
        raise SystemExit(f'{scene} is not in the refinement file')
    xe, ye = refinement['x_edges'][k[0]], refinement['y_edges'][k[0]]
    fitted, transform = refinement['fitted'][k[0]], refinement['transform'][k[0]]
    extent = (vertices[:, 0].min(), vertices[:, 0].max(), vertices[:, 1].min(), vertices[:, 1].max())
    if not np.allclose(extent, (xe[0], xe[-1], ye[0], ye[-1]), atol=1e-6):
        raise SystemExit(f'{scene}: this ScanNet mesh is not the one MOGRAS was built from (its extent differs)')
    if not fitted.any():
        return vertices.copy()

    def blocks():
        for i in range(len(xe) - 1):
            for j in range(len(ye) - 1):
                yield i, j, ((vertices[:, 0] >= xe[i]) & (vertices[:, 0] <= xe[i + 1]) &
                             (vertices[:, 1] >= ye[j]) & (vertices[:, 1] <= ye[j + 1]))

    def move(m, v):
        return v @ m[:3, :3].T + m[:3, 3]

    # Same order as scenes_refine.py: blocks with their own fit first, then the blocks that use a neighbour's.
    out = vertices.copy()
    for i, j, mask in blocks():
        out[mask] = move(transform[i, j], vertices[mask]) if fitted[i, j] else vertices[mask]
    for i, j, mask in blocks():
        if not fitted[i, j] and mask.any():
            out[mask] = move(transform[i, j], vertices[mask])
    return out


def scene_mesh(anno, scannet_dir, refinement):
    scene = anno['scene']
    path = os.path.join(scannet_dir, scene, f'{scene}_vh_clean_2.labels.ply')
    mesh = trimesh.load(path, process=False)
    vertices = refine_floor(np.asarray(mesh.vertices, dtype=np.float64), refinement, scene)
    vertices = vertices + np.asarray(anno['scene_translation'], dtype=np.float64).reshape(3)
    # The .labels.ply colours encode semantic classes; use the RGB colours of _vh_clean_2.ply when it is there.
    colors = mesh.visual.vertex_colors
    rgb_path = os.path.join(scannet_dir, scene, f'{scene}_vh_clean_2.ply')
    if os.path.exists(rgb_path):
        rgb = trimesh.load(rgb_path, process=False)
        if len(rgb.vertices) == len(vertices):
            colors = rgb.visual.vertex_colors
    return trimesh.Trimesh(vertices, mesh.faces, vertex_colors=colors, process=False)


def object_mesh(anno, grab_dir):
    mesh = trimesh.load(os.path.join(grab_dir, anno['grab_object_name']), process=False)
    rotation = np.asarray(anno['grab_object_rotation'], dtype=np.float64).reshape(3, 3)
    translation = np.asarray(anno['grab_object_translation'], dtype=np.float64).reshape(3)
    # local2global in dataset/flex/tools/utils.py: v' = R v + t
    return trimesh.Trimesh(mesh.vertices @ rotation.T + translation, mesh.faces, process=False)


def body_meshes(motion, smplx_dir, frames):
    """SMPL-X bodies with the settings of render_motion_in_scene in utils/visualization.py."""
    import smplx
    import torch

    poses, trans, betas = motion['poses'], motion['trans'], motion['betas']
    model = smplx.create(smplx_dir, model_type='smplx', gender='neutral', ext='npz', num_betas=len(betas),
                         use_pca=False, flat_hand_mean=True, batch_size=len(frames))

    def t(x):
        return torch.tensor(np.asarray(x, dtype=np.float32))

    p = poses[frames]
    with torch.no_grad():
        out = model(global_orient=t(p[:, 0:3]), body_pose=t(p[:, 3:66]), jaw_pose=t(p[:, 66:69]),
                    leye_pose=t(p[:, 69:72]), reye_pose=t(p[:, 72:75]), left_hand_pose=t(p[:, 75:120]),
                    right_hand_pose=t(p[:, 120:165]), betas=t(np.tile(betas, (len(frames), 1))),
                    transl=t(trans[frames]))
    return [trimesh.Trimesh(v, model.faces, process=False) for v in out.vertices.numpy()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sequence', required=True, help='a MOGRAS sequence folder (with anno.pkl)')
    parser.add_argument('--index', type=int, default=0, help='which entry of anno.pkl, and so which motion_<index>.npz')
    parser.add_argument('--out', required=True, help='folder to write the meshes to')
    parser.add_argument('--body-frames', default='last',
                        help="'last' (default), 'all', 'none', or frame numbers such as 0,40,80")
    parser.add_argument('--refinement', default=os.path.join(DATA, 'motion/align_walk_grasp_scene/scene_refinement.npz'))
    parser.add_argument('--scannet', default=os.path.join(DATA, 'scannetv2/scans'), help='ScanNet v2 scans folder')
    parser.add_argument('--grab-objects', default=os.path.join(DATA, 'obj/contact_meshes'), help='GRAB contact meshes')
    parser.add_argument('--smplx', default=os.path.join(DATA, 'models_smplx_v1_1'), help='folder that holds smplx/')
    args = parser.parse_args()

    with open(os.path.join(args.sequence, 'anno.pkl'), 'rb') as f:
        anno = pickle.load(f)[args.index]
    motion = np.load(os.path.join(args.sequence, f'motion_{args.index}.npz'))
    n = len(motion['poses'])
    os.makedirs(args.out, exist_ok=True)

    scene_mesh(anno, args.scannet, np.load(args.refinement)).export(os.path.join(args.out, 'scene.ply'))
    object_mesh(anno, args.grab_objects).export(os.path.join(args.out, 'object.ply'))
    written = ['scene.ply', 'object.ply']

    if args.body_frames != 'none':
        frames = {'last': [n - 1], 'all': list(range(n))}.get(args.body_frames)
        if frames is None:
            frames = [int(x) for x in args.body_frames.split(',')]
        for frame, mesh in zip(frames, body_meshes(motion, args.smplx, frames)):
            mesh.export(os.path.join(args.out, f'body_{frame:04d}.ply'))
            written.append(f'body_{frame:04d}.ply')

    print(f"{anno['scene']}, {anno['grab_object_name'][:-4]}, {n} frames at 20 fps "
          f"(walk 0-{anno['infill_start_frame_num'] - 1}, then reach and grasp)")
    print(f"wrote {', '.join(written)} to {args.out}")


if __name__ == '__main__':
    main()
