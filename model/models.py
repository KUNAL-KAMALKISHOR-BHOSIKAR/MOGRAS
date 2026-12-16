import os
import sys

# sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
from model.blocks import ResBlock, AnotherResBlock, TransformerEncoderLayer, PositionalEncoding
from utils.utilities import Console
from model.pointtransformer.pointtransformer_semseg import pointtransformer_feature_extractor as PointTransformerEnc
import random


class TrajectoryCondNet(nn.Module):
    def __init__(self, config):
        super(TrajectoryCondNet, self).__init__()
        self.config = config
        self.device = self.config.device

        self.scene_post_layer_out_size = 16

        ## scene model, point transformer
        fea_dim = 3 + int(self.config.use_color) * 3 + int(self.config.use_normal) * 3
        self.scene_model = PointTransformerEnc(c=fea_dim).to(self.config.device)
        if self.config.pretrained_scene_model != '':
            model_dict = torch.load(self.config.pretrained_scene_model)
            static_dict = self._process_scene_model_static_dict(model_dict)
            self.scene_model.load_state_dict(static_dict)
            Console.log('Load pre-trained scene model weigth \'{}\'..'.format(self.config.pretrained_scene_model))

        ## post process modules
        self.scene_process_layers = nn.Sequential(
            nn.Linear(self.config.scene_feat_size + 3, self.scene_post_layer_out_size),
            nn.ReLU(),
        )
        self.scene_final_layer = nn.Linear(self.config.scene_group_size * self.scene_post_layer_out_size, self.config.scene_feat_size)

        ## final fusion layer
        self.fuse_layer = nn.Linear(3 + 3 + self.config.scene_feat_size, self.config.condition_latent_size) # 3 (start pelvis position) + 3 (obj position xyz) + 512 (scene_feats) -> 512 fuse feats


    def _process_scene_model_static_dict(self, model_dict):
        static_dict = {}
        for key in model_dict.keys():
            if 'enc' in key:
                static_dict[key] = model_dict[key]
        return static_dict
    

    def forward(self, scene, start_position, grab_object_translation):
        
        B, _ = grab_object_translation.shape

        ## scene processing
        pxos = self.scene_model(scene)
        p5, x5, o5 = pxos[-1] # position <B * NS, 3>, feature <B * NS, 512>, offset <B> 

        _, NS, _ = p5.view(B, -1, 3).shape
        raw_fscene = x5.view(B, NS, -1) # <B, NS, 512>  point cloud local features
        scene_feature = torch.cat([raw_fscene, p5.view(B, -1, 3)], dim=-1) # <B, NS, C=512 + 3>

        scene_feature = self.scene_process_layers(scene_feature) # <B, NS, 16>
        scene_feature = self.scene_final_layer(scene_feature.view(B, -1)) # final_layer(<B, 16 * NS>) = <B, 512>

        fusion_feat = torch.cat([start_position, grab_object_translation, scene_feature], dim=-1)
        fusion_feat = self.fuse_layer(fusion_feat)  # final conditional feature

        return fusion_feat
    

class TrajectoryEncoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, condition_latent_size: int, z_size: int=32):
        super(TrajectoryEncoder, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.condition_latent_size = condition_latent_size
        self.z_size = z_size

        self.sequential_ecoder = nn.GRU(
            input_size=self.input_size,
            hidden_size=self.hidden_size // 2,
            num_layers=1,
            bias=False,
            batch_first=True,
            bidirectional=True,
        )
        self.res_module = nn.Sequential(
            ResBlock(self.hidden_size + self.condition_latent_size),
        )

        self.mu_encoder = nn.Linear(self.hidden_size + self.condition_latent_size, self.z_size) # mu
        self.logvar_encoder = nn.Linear(self.hidden_size + self.condition_latent_size, self.z_size) # logvar

    def forward(self, x, cond_z, seq_mask):
        B, nframe, f_dim = x.shape
        length = (~seq_mask).sum(-1)
        
        packed_x = nn.utils.rnn.pack_padded_sequence(x, length.cpu(), batch_first=True, enforce_sorted=False)
        h0 = torch.zeros(2, B, self.hidden_size // 2, dtype=torch.float32, device=cond_z.device) # <2, B, hidden_size>, use bidirectional rnn
        w_feats, hn = self.sequential_ecoder(packed_x, h0) # _ , <2, B, hidden_size>
        w_feats, max_ = nn.utils.rnn.pad_packed_sequence(w_feats, batch_first=True, total_length=nframe) # <B, L, 2 * hidden_size>
        w_feats = w_feats.contiguous()

        B, L, H = w_feats.size()
        idx = (length-1).long() # 0-indexed
        idx = idx.view(B, 1, 1).expand(B, 1, H//2)
        fLSTM = w_feats[:,:,:H//2].gather(1, idx).view(B, H//2) # <B, hidden_size // 2>
        bLSTM = w_feats[:,0,H//2:].view(B,H//2) # <B, hidden_size // 2>
        s_feats = torch.cat([fLSTM, bLSTM], dim=1) # <B, hidden_size>
        
        hidden = torch.cat([s_feats, cond_z], dim=1) # <B, D>, D = hidden_size + condition_size
        hidden = self.res_module(hidden) # <B, D>

        mu = self.mu_encoder(hidden) # <B, z_dim>
        logvar = self.logvar_encoder(hidden) # <B, z_dim>

        return mu, logvar


class TrajectoryDecoder(nn.Module):
    def __init__(self, output_size: int, hidden_size: int, condition_latent_size: int, z_size: int=32):
        super(TrajectoryDecoder, self).__init__()

        self.output_size = output_size
        self.hidden_size = hidden_size
        self.condition_latent_size = condition_latent_size
        self.z_size = z_size

        ## layer for fusing latent and condition
        self.latent_linear_layer = nn.Linear(self.z_size + self.condition_latent_size, self.hidden_size)
        
        ## transformer decoder for human pose
        self.num_heads = 8
        self.ff_size = 1024
        self.num_layers = 2
        self.dropout = 0.1
        self.activation = "gelu"
        self.sequence_pos_encoder = PositionalEncoding(self.hidden_size, dropout=0.0)
        seqTransDecoderLayer = nn.TransformerDecoderLayer(d_model=self.hidden_size,
                                                          nhead=self.num_heads,
                                                          dim_feedforward=self.ff_size,
                                                          dropout=self.dropout,
                                                          activation=self.activation)
        self.seqTransDecoder = nn.TransformerDecoder(seqTransDecoderLayer, num_layers=self.num_layers)

        ## final output layer
        self.output_layer = nn.Linear(self.hidden_size, self.output_size)

    
    def forward(self, z_h, cond_z, tgt_mask):
        B, nframe = tgt_mask.shape

        rec_hidden = torch.cat([z_h, cond_z], dim=1) # <B, z_size + condition_size>
        rec_hidden = self.latent_linear_layer(rec_hidden) # <B, hidden_size>
        rec_hidden = rec_hidden.unsqueeze(dim=0) # <1, B, D>, sequence size is 1

        ## positional encoding as query
        timequeries = torch.zeros(nframe, B, self.hidden_size, device=z_h.device)
        timequeries = self.sequence_pos_encoder(timequeries) # <nframe, B, D>
        output = self.seqTransDecoder(tgt=timequeries, memory=rec_hidden, tgt_key_padding_mask=tgt_mask) # <nframe, B, D>

        rec_x = self.output_layer(output) # <nframe, B, h_dim>

        return rec_x



class TrajectoryModel(nn.Module):
    def __init__(self, config):
        super(TrajectoryModel, self).__init__()

        self.config = config
        self.device = self.config.device

        self.encoder = TrajectoryEncoder(self.config.input_size, self.config.hidden_size, self.config.condition_latent_size, self.config.z_size)
        self.decoder = TrajectoryDecoder(self.config.input_size, self.config.hidden_size, self.config.condition_latent_size, self.config.z_size)
    
    def _sampler(self, mu, logvar):
        var = logvar.mul(0.5).exp_()
        eps = torch.FloatTensor(var.size()).normal_()
        eps = eps.to(self.device)
        return eps.mul(var).add_(mu)

    def forward(self, x, cond_z, seq_mask):
        mu, logvar = self.encoder(x, cond_z, seq_mask)
        z_h = self._sampler(mu, logvar)
        rec_x = self.decoder(z_h, cond_z, seq_mask)

        return rec_x, mu, logvar
    
    def sample(self, cond_z, k: int=1, nframe_type: str='fixed', nframe: int=60):
        B = cond_z.shape[0] # must be 1
        assert B == 1, 'Batch size in eval must be 1.'
        sample_res = []
        sample_mask = []

        for i in range(k):
            z_h = torch.randn([B, self.config.z_size], dtype=torch.float32).to(cond_z.device)

            if nframe_type == 'fixed':
                seq_mask = torch.zeros(B, self.config.max_motion_len, dtype=torch.bool).to(self.device)
                seq_mask[:, nframe:] = True
            elif nframe_type == 'rand':
                seq_mask = torch.zeros(B, self.config.max_motion_len, dtype=torch.bool).to(self.device)
                for j in range(B):
                    rn = random.randint(30, 120)
                    seq_mask[j, rn:] = True
            else:
                raise Exception('Unexcepted nframes type.')

            rec_x = self.decoder(z_h, cond_z, seq_mask)

            ## decode
            sample_res.append(rec_x.unsqueeze(1)) # [<S, 1, B, D>, ...]
            sample_mask.append(seq_mask.unsqueeze(1)) # [<B, 1, S>, ...]
        
        return torch.cat(sample_res, dim=1), torch.cat(sample_mask, dim=1) # <S, K, B, D>, <B, K, S>



###################### Pose model ######################
class conv_2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, activation='relu', bias=True):
        super(conv_2d, self).__init__()
        if activation == 'relu':
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=kernel, bias=bias),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )
        elif activation == 'leakyrelu':
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=kernel, bias=bias),
                nn.BatchNorm2d(out_ch),
                nn.LeakyReLU(negative_slope=0.2, inplace=True)
            )

    def forward(self, x):
        x = self.conv(x)
        return x


class PointNet(nn.Module):
    def __init__(self):
        super(PointNet, self).__init__()

        self.conv1 = conv_2d(3, 64, 1)
        self.conv2 = conv_2d(64, 64, 1)
        self.conv3 = conv_2d(64, 64, 1)
        self.conv4 = conv_2d(64, 128, 1)
        self.conv5 = conv_2d(128, 1024, 1)

        self.inv_head = nn.Sequential(
                            nn.Linear(1024, 512),
                            nn.BatchNorm1d(512),
                            nn.ReLU(inplace=True),
                            nn.Linear(512, 256)
                            )

    def forward(self, x):
        x = torch.unsqueeze(x, dim=3)

        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(x3)
        x = self.conv5(x4)
        x5, _ = torch.max(x, dim=2, keepdim=False)
        x = x5.squeeze(dim=2)  # batchsize*1024

        inv_x = self.inv_head(x)

        return inv_x


class PoseCondNet(nn.Module):
    def __init__(self, config, *args):
        super(PoseCondNet, self).__init__()
        self.config = config
        self.device = self.config.device

        self.scene_post_layer_out_size = 16

        ## scene model, point transformer
        if len(args)>0:
            self.scene_model = args[0].scene_model
            self.scene_process_layers = args[0].scene_process_layers
            self.scene_final_layer = args[0].scene_final_layer
        else:
            fea_dim = 3 + int(self.config.use_color) * 3 + int(self.config.use_normal) * 3
            self.scene_model = PointTransformerEnc(c=fea_dim).to(self.config.device)
            if self.config.pretrained_scene_model != '':
                model_dict = torch.load(self.config.pretrained_scene_model)
                static_dict = self._process_scene_model_static_dict(model_dict)
                self.scene_model.load_state_dict(static_dict)
                Console.log('Load pre-trained scene model weigth \'{}\'..'.format(self.config.pretrained_scene_model))

            ## post process modules
            self.scene_process_layers = nn.Sequential(
                nn.Linear(self.config.scene_feat_size + 3, self.scene_post_layer_out_size),
                nn.ReLU(),
            )
            self.scene_final_layer = nn.Linear(self.config.scene_group_size * self.scene_post_layer_out_size, self.config.scene_feat_size)

        ## grab object encode, pointnet
        self.pointnet = PointNet()

        ## final fusion layer
        self.fuse_layer = nn.Linear(3 + 256 + 3 + 3 + self.config.scene_feat_size + 10, self.config.condition_latent_size) # 3 (end traj position xyz) + 256 (obj verts emb) + 3 (obj position xyz) + 3 (obj orient) + 512 (scene_feats) + 10 (body) -> 512 fuse feats


    def _process_scene_model_static_dict(self, model_dict):
        static_dict = {}
        for key in model_dict.keys():
            if 'enc' in key:
                static_dict[key] = model_dict[key]
        return static_dict
    

    def forward(self, scene, grab_object, pelvis_last_pos, betas):
        
        B, _ = betas.shape

        grab_object_verts, grab_object_translation, grab_object_orient = grab_object
        centroid = torch.mean(grab_object_verts, dim=1, keepdim=True)
        grab_object_verts -= centroid
        furthest_distance = torch.max(torch.sqrt(torch.sum(grab_object_verts ** 2, dim=-1)))
        grab_object_verts /= furthest_distance
        grab_object_verts = grab_object_verts.permute(0, 2, 1)

        ## scene processing
        pxos = self.scene_model(scene)
        p5, x5, o5 = pxos[-1] # position <B * NS, 3>, feature <B * NS, 512>, offset <B> 

        _, NS, _ = p5.view(B, -1, 3).shape
        raw_fscene = x5.view(B, NS, -1) # <B, NS, 512>  point cloud local features
        scene_feature = torch.cat([raw_fscene, p5.view(B, -1, 3)], dim=-1) # <B, NS, C=512 + 3>

        scene_feature = self.scene_process_layers(scene_feature) # <B, NS, 16>
        scene_feature = self.scene_final_layer(scene_feature.view(B, -1)) # final_layer(<B, 16 * NS>) = <B, 512>


        ## grab object encode
        grab_obj_emb = self.pointnet(grab_object_verts)
        
        ## final fusion
        fusion_feat = torch.cat([pelvis_last_pos, grab_obj_emb, grab_object_translation, grab_object_orient, scene_feature, betas], dim=-1)
        fusion_feat = self.fuse_layer(fusion_feat)  # final conditional feature


        return fusion_feat



class PoseEncoder(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, condition_latent_size: int, z_size: int=32):
        super(PoseEncoder, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.condition_latent_size = condition_latent_size
        self.z_size = z_size

        self.enc_bn1 = nn.BatchNorm1d(self.input_size)
        self.enc_rb1 = AnotherResBlock(self.input_size, self.hidden_size, self.hidden_size)
        self.enc_rb2 = AnotherResBlock(self.hidden_size + self.input_size, self.hidden_size, self.hidden_size)
        self.enc_rb3 = AnotherResBlock(self.hidden_size, self.hidden_size, self.hidden_size)

        self.res_module = nn.Sequential(
            ResBlock(self.hidden_size + self.condition_latent_size),
        )

        self.mu_encoder = nn.Linear(self.hidden_size + self.condition_latent_size, self.z_size) # mu
        self.logvar_encoder = nn.Linear(self.hidden_size + self.condition_latent_size, self.z_size) # logvar

        self.dout = nn.Dropout(p=.2, inplace=False)

    def forward(self, x, cond_z):

        X0 = self.enc_bn1(x)
        X  = self.enc_rb1(X0, True)
        X  = self.dout(X)
        X  = self.enc_rb2(torch.cat([X0, X], dim=1), True)
        X  = self.enc_rb3(X)

        hidden = torch.cat([X, cond_z], dim=1) # hidden_size + condition_size
        hidden = self.res_module(hidden) #

        mu = self.mu_encoder(hidden) # <B, z_dim>
        logvar = self.logvar_encoder(hidden) # <B, z_dim>

        return mu, logvar


class PoseDecoder(nn.Module):
    def __init__(self, output_size: int, hidden_size: int, condition_latent_size: int, z_size: int=32):
        super(PoseDecoder, self).__init__()

        self.output_size = output_size
        self.hidden_size = hidden_size
        self.condition_latent_size = condition_latent_size
        self.z_size = z_size

        ## layer for fusing latent and condition
        self.latent_linear_layer = nn.Linear(self.z_size + self.condition_latent_size, self.hidden_size)

        self.dec_rb1 = AnotherResBlock(self.hidden_size, self.hidden_size, self.hidden_size)
        self.dec_rb2 = AnotherResBlock(self.hidden_size, self.hidden_size, self.hidden_size)
        self.dec_rb3 = AnotherResBlock(self.hidden_size, self.hidden_size, self.hidden_size)

        ## final output layer
        self.output_layer = nn.Linear(self.hidden_size, self.output_size)

        self.dout = nn.Dropout(p=.2, inplace=False)

    def forward(self, z_h, cond_z):

        rec_hidden = torch.cat([z_h, cond_z], dim=1) # <B, z_size + condition_size>
        rec_hidden = self.latent_linear_layer(rec_hidden) # <B, hidden_size>

        X  = self.dec_rb1(rec_hidden, True)
        X  = self.dout(X)
        X  = self.dec_rb2(X, True)
        X  = self.dout(X)
        output  = self.dec_rb3(X)

        rec_x = self.output_layer(output)

        return rec_x


class PoseModel(nn.Module):
    def __init__(self, config, *args):
        super(PoseModel, self).__init__()
        self.config = config
        self.device = self.config.device

        self.pose_encoder = PoseEncoder(self.config.pose_input_size, self.config.hidden_size, self.config.condition_latent_size, self.config.z_size)
        self.pose_decoder = PoseDecoder(self.config.pose_input_size, self.config.hidden_size, self.config.condition_latent_size, self.config.z_size)

    def _sampler(self, mu, logvar):
        var = logvar.mul(0.5).exp_()
        eps = torch.FloatTensor(var.size()).normal_()
        eps = eps.to(self.device)
        return eps.mul(var).add_(mu)

    def forward(self, x, cond_z):
        mu, logvar = self.pose_encoder(x, cond_z)
        z_h = self._sampler(mu, logvar)
        rec_x = self.pose_decoder(z_h, cond_z)

        return rec_x, mu, logvar

    def sample(self, cond_z, k: int=1):
        B = cond_z.shape[0] # must be 1
        assert B == 1, 'Batch size in eval must be 1.'
        sample_res = []
        sample_mask = []

        for i in range(k):
            z_h = torch.randn([B, self.config.z_size], dtype=torch.float32).to(cond_z.device)

            rec_x = self.pose_decoder(z_h, cond_z)

            ## decode
            sample_res.append(rec_x.unsqueeze(0)) # [<1, B, D>, ...]
        
        return torch.cat(sample_res, dim=0) # <K, B, D>
