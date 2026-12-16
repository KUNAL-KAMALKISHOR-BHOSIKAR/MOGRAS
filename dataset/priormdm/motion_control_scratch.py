import numpy as np
import torch
import sys, os
import random
import shutil

from dataset.priormdm.body_models.body_model import BodyModel
from dataset.priormdm.dataset.convert_to_hml_format import HMLFormat
from dataset.priormdm.dataset.common.quaternion import *
from dataset.priormdm.visualize.plot_script import plot_3d_motion

from dataset.priormdm.diffusion.inpainting_gaussian_diffusion import InpaintingGaussianDiffusion
from dataset.priormdm.diffusion.respace import SpacedDiffusion
from dataset.priormdm.utils.model_util import load_model_blending_and_diffusion
from dataset.priormdm.utils.parser_util import edit_inpainting_args

'''
# New files added for this script:
./body_models/body_model.py
./body_models/lbs.py
./dataset/common/
        /common/quaternion.py
        /common/skeleton.py
./dataset/convert_to_hml_format.py
./dataset/tgt_offsets_for_hmlconvert.npy
'''


class BodyHelper():
    def __init__(self, device):
        self.comp_device = device

        male_bm_path = 'data/mdm/body_models/smplh/male/model.npz'
        male_dmpl_path = 'data/mdm/body_models/dmpls/male/model.npz'
        female_bm_path = 'data/mdm/body_models/smplh/female/model.npz'
        female_dmpl_path = 'data/mdm/body_models/dmpls/female/model.npz'

        num_betas = 10 # number of body parameters
        num_dmpls = 8 # number of DMPL parameters

        self.male_bm = BodyModel(bm_fname=male_bm_path, num_betas=num_betas, num_dmpls=num_dmpls, dmpl_fname=male_dmpl_path).to(self.comp_device)
        self.female_bm = BodyModel(bm_fname=female_bm_path, num_betas=num_betas, num_dmpls=num_dmpls, dmpl_fname=female_dmpl_path).to(self.comp_device)
        self.faces = self.c2c(self.male_bm.f)

    def c2c(self, tensor):
        if isinstance(tensor, np.ndarray): return tensor
        return tensor.detach().cpu().numpy()


def get_inpainting_mask(mask_name, shape, **kwargs):
    HML_JOINT_NAMES = [
                        'pelvis',
                        'left_hip',
                        'right_hip',
                        'spine1',
                        'left_knee',
                        'right_knee',
                        'spine2',
                        'left_ankle',
                        'right_ankle',
                        'spine3',
                        'left_foot',
                        'right_foot',
                        'neck',
                        'left_collar',
                        'right_collar',
                        'head',
                        'left_shoulder',
                        'right_shoulder',
                        'left_elbow',
                        'right_elbow',
                        'left_wrist',
                        'right_wrist',
                    ]
    NUM_HML_JOINTS = len(HML_JOINT_NAMES)  # 22 SMPLH body joints
    HML_ROOT_BINARY = np.array([True] + [False] * (NUM_HML_JOINTS-1))
    HML_ROOT_HORIZONTAL_MASK = np.concatenate(([True]*(1+2) + [False],
                                np.zeros_like(HML_ROOT_BINARY[1:].repeat(3)),
                                np.zeros_like(HML_ROOT_BINARY[1:].repeat(6)),
                                np.zeros_like(HML_ROOT_BINARY.repeat(3)),
                                [False] * 4))
    
    mask_names = mask_name.split(',')
    
    def get_in_between_mask(shape, lengths, prefix_end=0.25, suffix_end=0.75, frame_start=None, frame_end=None):
        mask = np.ones(shape)  # True means use gt motion
        for i, length in enumerate(lengths):
            if frame_start != None and frame_end != None:
                start_idx, end_idx = frame_start, frame_end
            else:
                start_idx, end_idx = int(prefix_end * length), int(suffix_end * length)
            print(f"\n Inpainting frames between: {start_idx} to {end_idx} ")
            mask[i, :, :, start_idx: end_idx] = 0  # do inpainting in those frames
        return mask

    def expand_mask(mask, shape):
        """
        expands a mask of shape (num_feat, seq_len) to the requested shape (usually, (batch_size, num_feat, 1, seq_len))
        """
        _, num_feat, _, _ = shape
        return np.ones(shape) * mask.reshape((1, num_feat, 1, -1))

    mask = np.zeros(shape)
    if 'in_between' in mask_names:
        mask = np.maximum(mask, get_in_between_mask(shape, **kwargs))
        
    if 'root_horizontal' in mask_names:
        mask = np.maximum(mask, expand_mask(HML_ROOT_HORIZONTAL_MASK, shape))
    
    return mask


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    bodyh = BodyHelper(device)
    root = "data/mdm/amass_data_smplh"
    max_motion_length = 196
    max_frames = 196
    data_mean = np.load('./dataset/priormdm/dataset/Mean.npy')
    data_std = np.load('./dataset/priormdm/dataset/Std.npy')
    def inv_transform(data):
        return data * data_std + data_mean

    args_list = edit_inpainting_args()
    args = args_list[0]
    args.num_samples = 1
    args.batch_size = args.num_samples
    args.inpainting_mask = "root_horizontal,in_between"
    args.text_condition = "a person walks normally"

    out_path = args.output_dir
    niter = os.path.basename(args.model_path).replace('model', '').replace('.pt', '')
    if out_path == '':
        out_path = os.path.join('./dataset/priormdm/edit_{}_{}'.format(niter, args.inpainting_mask))
        if args.text_condition != '':
            out_path += '_' + args.text_condition.replace(' ', '_').replace('.', '')

    ################################# File names #################################
    # subset_name = "KIT"
    # subj = "4"
    # file_name = "WalkInCounterClockwiseCircle02_poses.npz"

    subset_name = "KIT"
    subj = "167"
    file_name = "parkour02_poses.npz"

    # subset_name = "CMU"
    # subj = "01"
    # file_name = "01_01_poses.npz"
    ##############################################################################


    '''Read motion data and get joints'''
    file_path = os.path.join(root, subset_name, subj, file_name)
    print(file_path)

    bdata = np.load(file_path, allow_pickle=True)
    fps = bdata['mocap_framerate']
    frame_number = bdata['trans'].shape[0]

    trans_matrix = np.array([[1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0],
                            [0.0, 1.0, 0.0]])
    fId = 0 # frame id of the mocap sequence
    pose_seq = []
    ex_fps = 20
    if bdata['gender'] == 'male':
        bm = bodyh.male_bm
    else:
        bm = bodyh.female_bm
    down_sample = int(fps / ex_fps)

    with torch.no_grad():
        for fId in range(0, frame_number, down_sample):
            root_orient = torch.Tensor(bdata['poses'][fId:fId+1, :3]).to(bodyh.comp_device) # controls the global root orientation
            pose_body = torch.Tensor(bdata['poses'][fId:fId+1, 3:66]).to(bodyh.comp_device) # controls the body
            pose_hand = torch.Tensor(bdata['poses'][fId:fId+1, 66:]).to(bodyh.comp_device) # controls the finger articulation
            betas = torch.Tensor(bdata['betas'][:10][np.newaxis]).to(bodyh.comp_device) # controls the body shape
            trans = torch.Tensor(bdata['trans'][fId:fId+1]).to(bodyh.comp_device)    
            body = bm(pose_body=pose_body, pose_hand=pose_hand, betas=betas, root_orient=root_orient)
            joint_loc = body.Jtr[0] + trans
            pose_seq.append(joint_loc.unsqueeze(0))
    pose_seq = torch.cat(pose_seq, dim=0)
    
    pose_seq_np = pose_seq.detach().cpu().numpy()
    pose_seq_np_n = np.dot(pose_seq_np, trans_matrix)   # change points coordinates from xyz to xzy
    pose_seq_np_n[..., 0] *= -1
    print("Joints format: ", pose_seq_np_n.shape)


    '''Convert the motion from Joints representation to HML format and do some processing'''
    hm = HMLFormat()
    hm_vec, root_pose_init_xz, quat_conjugate = hm.convert(pose_seq_np_n, recover_data=True)   # we get motion data in hml format, as needed by MDM

    if len(hm_vec) >= max_motion_length:
        print("\nMotion length more than MDM's capacity!")
        bias = random.randint(0, len(hm_vec) - max_motion_length)
        print(f"Taking frames from {bias}:{bias + max_motion_length}...")
        motion = hm_vec[bias: bias + max_motion_length]
        quat_conjugate = quat_conjugate[bias: bias + max_motion_length]
        m_length = max_motion_length
    else:
        motion = hm_vec
        # padding motion by last frame to make length divisible by 4
        pluslength = (len(motion) // 4 + 1) * 4
        pad_vals = motion[-1]
        pad_vals[:3] = np.array([0.0, 0.0, 0.0])
        motion = np.vstack((motion, np.repeat(pad_vals[None], (pluslength-len(motion)), axis=0)))
        m_length = len(motion)

    "Z Normalization"
    motion = (motion - data_mean) / data_std

    "Padding"
    if m_length < max_motion_length:
        motion = np.concatenate([motion,
                                    np.zeros((max_motion_length - m_length, motion.shape[1]))
                                    ], axis=0)
    print(f"After process: {motion.shape}, having motion length: {m_length}")


    '''Preparing Input to Model'''
    dataTensor = torch.from_numpy(motion.T).float().unsqueeze(1).unsqueeze(0)   # [1, 263, 1, 196]
    lenTensor = torch.as_tensor([m_length])                                     # [1]
    maskTensor = torch.arange(dataTensor.shape[-1], device=lenTensor.device).expand(len(lenTensor), dataTensor.shape[-1]) < lenTensor.unsqueeze(1)
    maskTensor = maskTensor.unsqueeze(1).unsqueeze(1)

    input_motion = dataTensor
    model_kwargs = {'y': {'mask': maskTensor, 'lengths': lenTensor}}    # conditions
    model_kwargs['y'].update({'is_transition': torch.zeros(1)})

    input_motion = input_motion.to(device)
    if args.text_condition != '':
        texts = [args.text_condition]
        model_kwargs['y']['text'] = texts
    model_kwargs['y']['text'] = texts

    gt_frames_per_sample = {}
    model_kwargs['y']['inpainted_motion'] = input_motion
    model_kwargs['y']['inpainting_mask'] = torch.tensor(get_inpainting_mask(args.inpainting_mask, input_motion.shape, 
                                                                            lengths=model_kwargs['y']['lengths'], frame_start=20, frame_end=m_length)).float().to(device)


    print("Creating model and diffusion...")
    DiffusionClass = InpaintingGaussianDiffusion if args_list[0].filter_noise else SpacedDiffusion
    model, diffusion = load_model_blending_and_diffusion(args_list, device, DiffusionClass=DiffusionClass)

    gt_frames_per_sample = {}
    all_motions = []
    all_lengths = []
    all_text = []

    for rep_i in range(args.num_repetitions):
        print(f'### Start sampling [repetitions #{rep_i}]')

        # add CFG scale to batch
        model_kwargs['y']['scale'] = torch.ones(args.batch_size, device=device) * args.guidance_param

        sample_fn = diffusion.p_sample_loop

        sample = sample_fn(
            model,
            (args.batch_size, model.njoints, model.nfeats, max_frames),
            clip_denoised=False,
            model_kwargs=model_kwargs,
            skip_timesteps=0,  # 0 is the default value - i.e. don't skip any step
            init_image=input_motion,
            progress=True,
            dump_steps=None,
            noise=None,
            const_noise=False,
        )


        # Recover XYZ *positions* from HumanML3D vector representation
        if model.data_rep == 'hml_vec':
            n_joints = 22 if sample.shape[1] == 263 else 21
            sample = inv_transform(sample.cpu().permute(0, 2, 3, 1)).float()
            sample = hm.recover_from_ric(sample, n_joints)

            sample = sample.view(-1, *sample.shape[2:])
            sample[0, :m_length] = sample[0, :m_length] + root_pose_init_xz
            sample = sample.cpu().numpy()
            if quat_conjugate.shape[0] == sample[0, :m_length].shape[0]:
                sample[0, :m_length] = qrot_np(quat_conjugate, sample[0, :m_length])
            else:
                sample[0, :m_length] = qrot_np(np.vstack((quat_conjugate, quat_conjugate[-1][None])), sample[0, :m_length])

            sample = np.transpose(sample, (0, 2, 3, 1))

        all_text += model_kwargs['y']['text']
        all_motions.append(sample)
        all_lengths.append(model_kwargs['y']['lengths'].cpu().numpy())

        print(f"created {len(all_motions) * args.batch_size} samples")
    
    all_motions = np.concatenate(all_motions, axis=0)
    all_lengths = np.concatenate(all_lengths, axis=0)

    if os.path.exists(out_path):
        shutil.rmtree(out_path)
    os.makedirs(out_path)

    npy_path = os.path.join(out_path, 'results.npy')
    print(f"saving results file to [{npy_path}]")
    np.save(npy_path,
            {'motion': all_motions, 'text': all_text, 'lengths': all_lengths,
             'num_samples': args.num_samples, 'num_repetitions': args.num_repetitions})
    with open(npy_path.replace('.npy', '.txt'), 'w') as fw:
        fw.write('\n'.join(all_text))
    with open(npy_path.replace('.npy', '_len.txt'), 'w') as fw:
        fw.write('\n'.join([str(l) for l in all_lengths]))

    print(f"saving visualizations to [{out_path}]...")
    t2m_kinematic_chain = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
    skeleton = t2m_kinematic_chain

    # Recover XYZ *positions* from HumanML3D vector representation
    if model.data_rep == 'hml_vec':
        input_motion = inv_transform(input_motion.cpu().permute(0, 2, 3, 1)).float()
        input_motion = hm.recover_from_ric(input_motion, n_joints)

        input_motion = input_motion.view(-1, *input_motion.shape[2:])
        input_motion[0, :m_length] = input_motion[0, :m_length] + root_pose_init_xz
        input_motion = input_motion.cpu().numpy()
        if quat_conjugate.shape[0] == input_motion[0, :m_length].shape[0]:
            input_motion[0, :m_length] = qrot_np(quat_conjugate, input_motion[0, :m_length])
        else:
            input_motion[0, :m_length] = qrot_np(np.vstack((quat_conjugate, quat_conjugate[-1][None])), input_motion[0, :m_length])

        input_motion = np.transpose(input_motion, (0, 2, 3, 1))


    for sample_i in range(args.num_samples):
        rep_files = []
        if args.show_input:
            caption = 'Input Motion'
            length = model_kwargs['y']['lengths'][sample_i]
            motion = input_motion[sample_i].transpose(2, 0, 1)[:length]
            save_file = 'input_motion{:02d}.mp4'.format(sample_i)
            animation_save_path = os.path.join(out_path, save_file)
            rep_files.append(animation_save_path)
            print(f'[({sample_i}) "{caption}" | -> {save_file}]')
            plot_3d_motion(animation_save_path, skeleton, motion, title=caption,
                        dataset=args.dataset, fps=20, vis_mode='gt',
                        gt_frames=gt_frames_per_sample.get(sample_i, []))
        for rep_i in range(args.num_repetitions):
            caption = all_text[rep_i*args.batch_size + sample_i]
            if args.guidance_param == 0:
                caption = 'Edit [{}] unconditioned'.format(args.inpainting_mask)
            else:
                caption = 'Edit [{}]: {}'.format(args.inpainting_mask, caption)
            length = all_lengths[rep_i*args.batch_size + sample_i]
            motion = all_motions[rep_i*args.batch_size + sample_i].transpose(2, 0, 1)[:length]
            save_file = 'sample{:02d}_rep{:02d}.mp4'.format(sample_i, rep_i)
            animation_save_path = os.path.join(out_path, save_file)
            rep_files.append(animation_save_path)
            print(f'[({sample_i}) "{caption}" | Rep #{rep_i} | -> {animation_save_path}]')
            plot_3d_motion(animation_save_path, skeleton, motion, title=caption,
                           dataset=args.dataset, fps=20, vis_mode=args.inpainting_mask,
                           gt_frames=gt_frames_per_sample.get(sample_i, []), painting_features=args.inpainting_mask.split(','))
            # Credit for visualization: https://github.com/EricGuo5513/text-to-motion

        if args.num_repetitions > 1:
            all_rep_save_file = os.path.join(out_path, 'sample{:02d}.gif'.format(sample_i))
            ffmpeg_rep_files = [f' -i {f} ' for f in rep_files]
            hstack_args = f' -filter_complex hstack=inputs={args.num_repetitions + (1 if args.show_input else 0)} '
            ffmpeg_rep_cmd = f'ffmpeg -y -loglevel warning ' + ''.join(ffmpeg_rep_files) + f'{hstack_args} {all_rep_save_file}'
            os.system(ffmpeg_rep_cmd)
            print(f'[({sample_i}) "{caption}" | all repetitions | -> {all_rep_save_file}]')

    abs_path = os.path.abspath(out_path)
    print(f'[Done] Results are at [{abs_path}]')

if __name__ == "__main__":
    main()