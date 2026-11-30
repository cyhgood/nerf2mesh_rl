import os
import glob
import tqdm
import math
import imageio
import random
import warnings
import tensorboardX

from pytorch3d.structures import Meshes
from pytorch3d.loss import mesh_laplacian_smoothing, mesh_normal_consistency, mesh_edge_loss

import numpy as np

import time

import cv2
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributed as dist
from torchmetrics.functional import structural_similarity_index_measure

import trimesh
from rich.console import Console
from torch_ema import ExponentialMovingAverage

from packaging import version as pver
import lpips
from nerf.silhouette_loss import stage1_silhouette_loss, stage1_foreground_alpha
from nerf.refinement_texture import stage1_image_gradient_loss, stage1_texture_weighted_gradient_loss
from nerf.stage1_depth import Stage1DepthSource, stage1_depth_loss

def custom_meshgrid(*args):
    # ref: https://pytorch.org/docs/stable/generated/torch.meshgrid.html?highlight=meshgrid#torch.meshgrid
    if pver.parse(torch.__version__) < pver.parse('1.10'):
        return torch.meshgrid(*args)
    else:
        return torch.meshgrid(*args, indexing='ij')


@torch.jit.script
def linear_to_srgb(x):
    return torch.where(x < 0.0031308, 12.92 * x, 1.055 * x ** 0.41666 - 0.055)


@torch.jit.script
def srgb_to_linear(x):
    return torch.where(x < 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def plot_pointcloud(pc, color=None):
    # pc: [N, 3]
    # color: [N, 3/4]
    print('[visualize points]', pc.shape, pc.dtype, pc.min(0), pc.max(0))
    pc = trimesh.PointCloud(pc, color)
    # axis
    axes = trimesh.creation.axis(axis_length=4)
    # sphere
    box = trimesh.primitives.Box(extents=(2, 2, 2)).as_outline()
    box.colors = np.array([[128, 128, 128]] * len(box.entities))

    trimesh.Scene([pc, axes, box]).show()


def create_dodecahedron_cameras(radius=1, center=np.array([0, 0, 0])):

    vertices = np.array([
        -0.57735,  -0.57735,  0.57735,
        0.934172,  0.356822,  0,
        0.934172,  -0.356822,  0,
        -0.934172,  0.356822,  0,
        -0.934172,  -0.356822,  0,
        0,  0.934172,  0.356822,
        0,  0.934172,  -0.356822,
        0.356822,  0,  -0.934172,
        -0.356822,  0,  -0.934172,
        0,  -0.934172,  -0.356822,
        0,  -0.934172,  0.356822,
        0.356822,  0,  0.934172,
        -0.356822,  0,  0.934172,
        0.57735,  0.57735,  -0.57735,
        0.57735,  0.57735,  0.57735,
        -0.57735,  0.57735,  -0.57735,
        -0.57735,  0.57735,  0.57735,
        0.57735,  -0.57735,  -0.57735,
        0.57735,  -0.57735,  0.57735,
        -0.57735,  -0.57735,  -0.57735,
        ]).reshape((-1,3), order="C")

    length = np.linalg.norm(vertices, axis=1).reshape((-1, 1))
    vertices = vertices / length * radius + center

    # construct camera poses by lookat
    def normalize(x):
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)

    # forward is simple, notice that it is in fact the inversion of camera direction!
    forward_vector = normalize(vertices - center)
    # pick a temp up_vector, usually [0, 1, 0]
    up_vector = np.array([0, 1, 0], dtype=np.float32)[None].repeat(forward_vector.shape[0], 0)
    # cross(up, forward) --> right
    right_vector = normalize(np.cross(up_vector, forward_vector, axis=-1))
    # rectify up_vector, by cross(forward, right) --> up
    up_vector = normalize(np.cross(forward_vector, right_vector, axis=-1))

    ### construct c2w
    poses = np.eye(4, dtype=np.float32)[None].repeat(forward_vector.shape[0], 0)
    poses[:, :3, :3] = np.stack((right_vector, up_vector, forward_vector), axis=-1)
    poses[:, :3, 3] = vertices

    return poses

def laplacian_cot(verts, faces):
    """
    Compute the cotangent laplacian
    Inspired by https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/loss/mesh_laplacian_smoothing.html
    Parameters
    ----------
    verts : torch.Tensor
        Vertex positions.
    faces : torch.Tensor
        array of triangle faces.
    """

    # V = sum(V_n), F = sum(F_n)
    V, F = verts.shape[0], faces.shape[0]

    face_verts = verts[faces]
    v0, v1, v2 = face_verts[:, 0], face_verts[:, 1], face_verts[:, 2]

    # Side lengths of each triangle, of shape (sum(F_n),)
    # A is the side opposite v1, B is opposite v2, and C is opposite v3
    A = (v1 - v2).norm(dim=1)
    B = (v0 - v2).norm(dim=1)
    C = (v0 - v1).norm(dim=1)

    # Area of each triangle (with Heron's formula); shape is (sum(F_n),)
    s = 0.5 * (A + B + C)
    # note that the area can be negative (close to 0) causing nans after sqrt()
    # we clip it to a small positive value
    area = (s * (s - A) * (s - B) * (s - C)).clamp_(min=1e-12).sqrt()

    # Compute cotangents of angles, of shape (sum(F_n), 3)
    A2, B2, C2 = A * A, B * B, C * C
    cota = (B2 + C2 - A2) / area
    cotb = (A2 + C2 - B2) / area
    cotc = (A2 + B2 - C2) / area
    cot = torch.stack([cota, cotb, cotc], dim=1)
    cot /= 4.0

    # Construct a sparse matrix by basically doing:
    # L[v1, v2] = cota
    # L[v2, v0] = cotb
    # L[v0, v1] = cotc
    ii = faces[:, [1, 2, 0]]
    jj = faces[:, [2, 0, 1]]
    idx = torch.stack([ii, jj], dim=0).view(2, F * 3)
    L = torch.sparse.FloatTensor(idx, cot.view(-1), (V, V))

    # Make it symmetric; this means we are also setting
    # L[v2, v1] = cota
    # L[v0, v2] = cotb
    # L[v1, v0] = cotc
    L += L.t()

    # Add the diagonal indices
    vals = torch.sparse.sum(L, dim=0).to_dense()
    indices = torch.arange(V, device='cuda')
    idx = torch.stack([indices, indices], dim=0)
    L = torch.sparse.FloatTensor(idx, vals, (V, V)) - L
    return L

def laplacian_uniform(verts, faces):
    """
    Compute the uniform laplacian
    Parameters
    ----------
    verts : torch.Tensor
        Vertex positions.
    faces : torch.Tensor
        array of triangle faces.
    """
    V = verts.shape[0]
    F = faces.shape[0]

    # Neighbor indices
    ii = faces[:, [1, 2, 0]].flatten()
    jj = faces[:, [2, 0, 1]].flatten()
    adj = torch.stack([torch.cat([ii, jj]), torch.cat([jj, ii])], dim=0).unique(dim=1)
    adj_values = torch.ones(adj.shape[1], device=verts.device, dtype=torch.float)

    # Diagonal indices
    diag_idx = adj[0]

    # Build the sparse matrix
    idx = torch.cat((adj, torch.stack((diag_idx, diag_idx), dim=0)), dim=1)
    values = torch.cat((-adj_values, adj_values))

    # The coalesce operation sums the duplicate indices, resulting in the
    # correct diagonal
    return torch.sparse_coo_tensor(idx, values, (V,V)).coalesce()

def laplacian_smooth_loss(verts, faces, cotan=False):
    with torch.no_grad():
        if cotan:
            L = laplacian_cot(verts, faces.long())
            norm_w = torch.sparse.sum(L, dim=1).to_dense().view(-1, 1)
            mask = norm_w > 0
            norm_w[mask] = 1.0 / norm_w[mask]
        else:
            L = laplacian_uniform(verts, faces.long())
    if cotan:
        loss = L.mm(verts) * norm_w - verts
    else:
        loss = L.mm(verts)
    loss = loss.norm(dim=1)
    loss = loss.mean()
    return loss

@torch.cuda.amp.autocast(enabled=False)
def get_rays(poses, intrinsics, H, W, N=-1, patch_size=1, coords=None):
    ''' get rays
    Args:
        poses: [N/1, 4, 4], cam2world
        intrinsics: [N/1, 4] tensor or [4] ndarray
        H, W, N: int
    Returns:
        rays_o, rays_d: [N, 3]
        i, j: [N]
    '''

    device = poses.device
    
    if isinstance(intrinsics, np.ndarray):
        fx, fy, cx, cy = intrinsics
    else:
        fx, fy, cx, cy = intrinsics[:, 0], intrinsics[:, 1], intrinsics[:, 2], intrinsics[:, 3]

    i, j = custom_meshgrid(torch.linspace(0, W-1, W, device=device), torch.linspace(0, H-1, H, device=device)) # float
    i = i.t().contiguous().view(-1) + 0.5
    j = j.t().contiguous().view(-1) + 0.5

    results = {}

    if N > 0:
       
        if coords is not None:
            inds = coords[:, 0] * W + coords[:, 1]

        elif patch_size > 1:

            # random sample left-top cores.
            num_patch = N // (patch_size ** 2)
            inds_x = torch.randint(0, H - patch_size, size=[num_patch], device=device)
            inds_y = torch.randint(0, W - patch_size, size=[num_patch], device=device)
            inds = torch.stack([inds_x, inds_y], dim=-1) # [np, 2]

            # create meshgrid for each patch
            pi, pj = custom_meshgrid(torch.arange(patch_size, device=device), torch.arange(patch_size, device=device))
            offsets = torch.stack([pi.reshape(-1), pj.reshape(-1)], dim=-1) # [p^2, 2]

            inds = inds.unsqueeze(1) + offsets.unsqueeze(0) # [np, p^2, 2]
            inds = inds.view(-1, 2) # [N, 2]
            inds = inds[:, 0] * W + inds[:, 1] # [N], flatten


        else: # random sampling
            inds = torch.randint(0, H*W, size=[N], device=device) # may duplicate

        i = torch.gather(i, -1, inds)
        j = torch.gather(j, -1, inds)

        results['i'] = i.long()
        results['j'] = j.long()

    else:
        inds = torch.arange(H*W, device=device)

    zs = -torch.ones_like(i) # z is flipped
    xs = (i - cx) / fx
    ys = -(j - cy) / fy # y is flipped
    directions = torch.stack((xs, ys, zs), dim=-1) # [N, 3]
    # do not normalize to get actual depth, ref: https://github.com/dunbar12138/DSNeRF/issues/29
    # directions = directions / torch.norm(directions, dim=-1, keepdim=True) 
    rays_d = (directions.unsqueeze(1) @ poses[:, :3, :3].transpose(-1, -2)).squeeze(1) # [N, 1, 3] @ [N, 3, 3] --> [N, 1, 3]

    rays_o = poses[:, :3, 3].expand_as(rays_d) # [N, 3]

    results['rays_o'] = rays_o
    results['rays_d'] = rays_d

    # visualize_rays(rays_o[0].detach().cpu().numpy(), rays_d[0].detach().cpu().numpy())

    return results


def visualize_rays(rays_o, rays_d):
    
    axes = trimesh.creation.axis(axis_length=4)
    box = trimesh.primitives.Box(extents=(2, 2, 2)).as_outline()
    box.colors = np.array([[128, 128, 128]] * len(box.entities))
    objects = [axes, box]

    for i in range(0, rays_o.shape[0], 10):
        ro = rays_o[i]
        rd = rays_d[i]

        segs = np.array([[ro, ro + rd * 3]])
        segs = trimesh.load_path(segs)
        objects.append(segs)

    trimesh.Scene(objects).show()


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    #torch.backends.cudnn.deterministic = True
    #torch.backends.cudnn.benchmark = True


def torch_vis_2d(x, renormalize=False):
    # x: [3, H, W], [H, W, 3] or [1, H, W] or [H, W]
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    
    if isinstance(x, torch.Tensor):
        if len(x.shape) == 3 and x.shape[0] == 3:
            x = x.permute(1,2,0).squeeze()
        x = x.detach().cpu().numpy()
        
    print(f'[torch_vis_2d] {x.shape}, {x.dtype}, {x.min()} ~ {x.max()}')
    
    x = x.astype(np.float32)
    
    # renormalize
    if renormalize:
        x = (x - x.min(axis=0, keepdims=True)) / (x.max(axis=0, keepdims=True) - x.min(axis=0, keepdims=True) + 1e-8)

    plt.imshow(x)
    plt.show()


class PSNRMeter:
    def __init__(self):
        self.V = 0
        self.N = 0

    def clear(self):
        self.V = 0
        self.N = 0

    def prepare_inputs(self, *inputs):
        outputs = []
        for i, inp in enumerate(inputs):
            if torch.is_tensor(inp):
                inp = inp.detach().cpu().numpy()
            outputs.append(inp)

        return outputs

    def update(self, preds, truths):
        preds, truths = self.prepare_inputs(preds, truths) # [B, N, 3] or [B, H, W, 3], range[0, 1]
          
        # simplified since max_pixel_value is 1 here.
        psnr = -10 * np.log10(np.mean((preds - truths) ** 2))
        
        self.V += psnr
        self.N += 1

        return psnr

    def measure(self):
        return self.V / self.N

    def write(self, writer, global_step, prefix=""):
        writer.add_scalar(os.path.join(prefix, "PSNR"), self.measure(), global_step)

    def report(self):
        return f'PSNR = {self.measure():.6f}'

class LPIPSMeter:
    def __init__(self, net='vgg', device=None):
        self.V = 0
        self.N = 0
        self.net = net

        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.fn = lpips.LPIPS(net=net).eval().to(self.device)

    def clear(self):
        self.V = 0
        self.N = 0

    def prepare_inputs(self, *inputs):
        outputs = []
        for i, inp in enumerate(inputs):
            if len(inp.shape) == 3:
                inp = inp.unsqueeze(0)
            inp = inp.permute(0, 3, 1, 2).contiguous() # [B, 3, H, W]
            inp = inp.to(self.device)
            outputs.append(inp)
        return outputs
    
    def update(self, preds, truths):
        preds, truths = self.prepare_inputs(preds, truths) # [H, W, 3] --> [B, 3, H, W], range in [0, 1]
        v = self.fn(truths, preds, normalize=True).item() # normalize=True: [0, 1] to [-1, 1]
        self.V += v
        self.N += 1

        return v
    
    def measure(self):
        return self.V / self.N

    def write(self, writer, global_step, prefix=""):
        writer.add_scalar(os.path.join(prefix, f"LPIPS ({self.net})"), self.measure(), global_step)

    def report(self):
        return f'LPIPS ({self.net}) = {self.measure():.6f}'

class SSIMMeter:
    def __init__(self, device=None):
        self.V = 0
        self.N = 0

        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def clear(self):
        self.V = 0
        self.N = 0

    def prepare_inputs(self, *inputs):
        outputs = []
        for i, inp in enumerate(inputs):
            if len(inp.shape) == 3:
                inp = inp.unsqueeze(0)
            inp = inp.permute(0, 3, 1, 2).contiguous() # [B, 3, H, W]
            inp = inp.to(self.device)
            outputs.append(inp)
        return outputs

    def update(self, preds, truths):
        preds, truths = self.prepare_inputs(preds, truths) # [B, H, W, 3] --> [B, 3, H, W], range in [0, 1]

        ssim = structural_similarity_index_measure(preds, truths)

        self.V += ssim
        self.N += 1

    def measure(self):
        return self.V / self.N

    def write(self, writer, global_step, prefix=""):
        writer.add_scalar(os.path.join(prefix, "SSIM"), self.measure(), global_step)

    def report(self):
        return f'SSIM = {self.measure():.6f}'

class Trainer(object):
    def __init__(self, 
                 name, # name of this experiment
                 opt, # extra conf
                 model, # network 
                 criterion=None, # loss function, if None, assume inline implementation in train_step
                 optimizer=None, # optimizer
                 ema_decay=None, # if use EMA, set the decay
                 lr_scheduler=None, # scheduler
                 metrics=[], # metrics for evaluation, if None, use val_loss to measure performance, else use the first metric.
                 local_rank=0, # which GPU am I
                 world_size=1, # total num of GPUs
                 device=None, # device to use, usually setting to None is OK. (auto choose device)
                 mute=False, # whether to mute all print
                 fp16=False, # amp optimize level
                 eval_interval=1, # eval once every $ epoch
                 save_interval=1, # save once every $ epoch (independently from eval)
                 max_keep_ckpt=2, # max num of saved ckpts in disk
                 workspace='workspace', # workspace to save logs & ckpts
                 best_mode='min', # the smaller/larger result, the better
                 use_loss_as_metric=True, # use loss as the first metric
                 report_metric_at_train=False, # also report metrics at training
                 use_checkpoint="latest", # which ckpt to use at init time
                 use_tensorboardX=True, # whether to use tensorboard for logging
                 scheduler_update_every_step=False, # whether to call scheduler.step() after every train step
                 ):
        
        self.opt = opt
        self.name = name + f'_stage{opt.stage}'
        self.mute = mute
        self.metrics = metrics
        self.local_rank = local_rank
        self.world_size = world_size
        self.workspace = workspace
        self.ema_decay = ema_decay
        self.fp16 = fp16
        self.best_mode = best_mode
        self.use_loss_as_metric = use_loss_as_metric
        self.report_metric_at_train = report_metric_at_train
        self.max_keep_ckpt = max_keep_ckpt
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.use_checkpoint = use_checkpoint
        self.use_tensorboardX = use_tensorboardX
        self.time_stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.scheduler_update_every_step = scheduler_update_every_step
        self.device = device if device is not None else torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
        self.console = Console()

        # try out torch 2.0 [no significant acc for V100...]
        #禁用 torch.compole 避免动态网格细化时发生段错误
        # if torch.__version__[0] == '2':
        #     model = torch.compile(model)

        model = model.to(self.device)
        if self.world_size > 1:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
        self.model = model

        if isinstance(criterion, nn.Module):
            criterion.to(self.device)
        self.criterion = criterion

        # optionally use LPIPS loss for patch-based training
        if self.opt.stage > 0 and self.opt.lambda_lpips > 0:
            import lpips
            self.criterion_lpips = lpips.LPIPS(net='vgg').to(self.device)

        self.optimizer_fn = optimizer
        self.lr_scheduler_fn = lr_scheduler

        if optimizer is None:
            self.optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=5e-4) # naive adam
        else:
            self.optimizer = self.optimizer_fn(self.model)

        if lr_scheduler is None:
            self.lr_scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lambda epoch: 1) # fake scheduler
        else:
            self.lr_scheduler = self.lr_scheduler_fn(self.optimizer)

        if ema_decay is not None:
            self.ema = ExponentialMovingAverage(self.model.parameters(), decay=ema_decay)
        else:
            self.ema = None

        self.scaler = torch.cuda.amp.GradScaler(enabled=self.fp16)

        # variable init
        self.epoch = 0
        self.global_step = 0
        self.training_seconds = 0.0
        self.short_refinement_events = []
        self.short_refinement_seconds = 0.0
        self.local_step = 0
        self.stats = {
            "loss": [],
            "valid_loss": [],
            "results": [], # metrics[0], or valid_loss
            "checkpoints": [], # record path of saved ckpt, to automatically remove old ckpt
            "best_result": None,
            }

        # auto fix
        if len(metrics) == 0 or self.use_loss_as_metric:
            self.best_mode = 'min'

        # workspace prepare
        self.log_ptr = None
        if self.workspace is not None:
            os.makedirs(self.workspace, exist_ok=True)        
            self.log_path = os.path.join(workspace, f"log_{self.name}.txt")
            self.log_ptr = open(self.log_path, "a+")

            self.ckpt_path = os.path.join(self.workspace, 'checkpoints')
            self.best_path = f"{self.ckpt_path}/{self.name}.pth"
            os.makedirs(self.ckpt_path, exist_ok=True)
            
        self.log(f'[INFO] Trainer: {self.name} | {self.time_stamp} | {self.device} | {"fp16" if self.fp16 else "fp32"} | {self.workspace}')
        self.log(f'[INFO] #parameters: {sum([p.numel() for p in model.parameters() if p.requires_grad])}')

        self.log(opt)
        self.log(self.model)

        if self.workspace is not None:

            # stage1 model will always first load stage0 best model
            if self.opt.stage == 1 and not getattr(self.opt, 'stage1_recovery_checkpoint', ''):
                self.log("[INFO] Loading stage 0 model to init stage 1 ...")
                if getattr(self.opt, 'stage0_checkpoint', ''):
                    from nerf.stage0_initialization import load_stage0_network
                    self.stage0_initialization = load_stage0_network(self.model, self.opt.stage0_checkpoint, self.device)
                    self.log('[INFO] Verified Stage 0 initialization: {}'.format(self.stage0_initialization))
                else:
                    self.load_checkpoint(f"{self.ckpt_path}/{self.name.replace('stage1', 'stage0')}.pth", model_only=True)

            if self.use_checkpoint == "scratch":
                self.log("[INFO] Training from scratch ...")
            elif self.use_checkpoint == "latest":
                self.log("[INFO] Loading latest checkpoint ...")
                self.load_checkpoint()
            elif self.use_checkpoint == "latest_model":
                self.log("[INFO] Loading latest checkpoint (model only)...")
                self.load_checkpoint(model_only=True)
            elif self.use_checkpoint == "best":
                if os.path.exists(self.best_path):
                    self.log("[INFO] Loading best checkpoint ...")
                    self.load_checkpoint(self.best_path)
                else:
                    self.log(f"[INFO] {self.best_path} not found, loading latest ...")
                    self.load_checkpoint()
            else: # path to ckpt
                self.log(f"[INFO] Loading {self.use_checkpoint} ...")
                self.load_checkpoint(self.use_checkpoint)

        self.stage1_run_identity = None
        if getattr(self.opt, 'stage1_full_report', False):
            from nerf.stage0_initialization import sha256_file
            non_training_options = ('ckpt', 'stage1_resume_checkpoint', 'refine_update_method', 'refine_ppo_clip',
                                    'refine_ppo_epochs', 'refine_ppo_value_coef', 'refine_ppo_entropy_coef',
                                    'refine_ppo_init_actor', 'refine_ppo_init_critic', 'refine_ppo_bootstrap_steps')
            self.stage1_run_identity = {'stage0_sha256': sha256_file(self.opt.stage0_checkpoint),
                                        'mesh_sha256': sha256_file(self.opt.mesh),
                                        'options': {key: value for key, value in vars(self.opt).items()
                                                    if key not in non_training_options}}
            saved_identity = getattr(self, '_pending_stage1_run_identity', None)
            if saved_identity is not None:
                saved_identity = dict(saved_identity)
                saved_identity['options'] = dict(saved_identity['options'])
                for key in non_training_options:
                    saved_identity['options'].pop(key, None)
                saved_identity['options'].setdefault('stage1_policy_allow_early_mesh', False)
                saved_identity['options'].setdefault('stage1_recovery_checkpoint', '')
                saved_identity['options'].setdefault('stage1_recovery_output', '')
                saved_identity['options'].setdefault('stage1_short_compare', False)
            if self.global_step and saved_identity != self.stage1_run_identity:
                raise ValueError('Stage 1 resume checkpoint does not match the initial files or run configuration')
        self.fixed_stage1_policy = None
        if getattr(self.opt, 'stage1_fixed_policy', ''):
            if (self.opt.stage != 1 or not self.opt.refine or self.opt.refine_mode != 'local' or
                    self.opt.bound > 1 or self.world_size != 1 or getattr(self.opt, 'train_split', 'train') != 'train' or
                    not getattr(self.opt, 'stage0_checkpoint', '') or not self.opt.mesh):
                raise ValueError('Fixed policy requires Stage 1 local refinement, bound <= 1, single GPU and train split')
            views = self.opt.stage1_policy_views
            if (not views or len(views) != len(set(views)) or self.opt.stage1_policy_round_budget <= 0 or
                    self.opt.stage1_policy_total_budget <= 0 or self.opt.stage1_policy_start_step < 0):
                raise ValueError('Fixed policy requires unique training views and positive per-round and total budgets')
            from nerf.stage1_fixed_policy import FixedStage1Policy
            from nerf.stage0_initialization import sha256_file
            policy_context = {'stage0_sha256': sha256_file(self.opt.stage0_checkpoint),
                              'initial_mesh_sha256': sha256_file(self.opt.mesh),
                              'start_step': self.opt.stage1_policy_start_step, 'iters': self.opt.iters,
                              'seed': self.opt.seed, 'dataset': os.path.abspath(self.opt.path),
                              'ssaa': self.opt.ssaa, 'downscale': self.opt.downscale}
            rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                   torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
            try:
                self.fixed_stage1_policy = FixedStage1Policy(self.model, self.opt.stage1_fixed_policy, views,
                    self.opt.stage1_policy_round_budget, self.opt.stage1_policy_total_budget,
                    getattr(self, '_pending_fixed_policy_state', None), policy_context,
                    allow_early_mesh=getattr(self.opt, 'stage1_policy_allow_early_mesh', False))
            finally:
                random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2])
                if rng[3] is not None:
                    torch.cuda.set_rng_state_all(rng[3])
            self.log('[INFO] Fixed policy: early_mesh_experiment={}, policy_training_step={}, '
                     'policy_training_faces={}, current_step={}, current_faces={}. '
                     'Actual application step and face count are recorded at each refinement.'.format(
                         self.fixed_stage1_policy.allow_early_mesh, self.fixed_stage1_policy.minimum_step,
                         self.fixed_stage1_policy.minimum_faces, self.global_step, len(self.model.triangles)))
        if getattr(self, '_pending_training_rng', None) is not None:
            rng = self._pending_training_rng
            random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'].cpu())
            if rng['cuda'] is not None:
                torch.cuda.set_rng_state_all([state.cpu() for state in rng['cuda']])

    def __del__(self):
        if self.log_ptr: 
            self.log_ptr.close()


    def log(self, *args, **kwargs):
        if self.local_rank == 0:
            if not self.mute: 
                #print(*args)
                self.console.print(*args, **kwargs)
            if self.log_ptr: 
                print(*args, file=self.log_ptr)
                self.log_ptr.flush() # write immediately to file

    ### ------------------------------	

    def train_step(self, data):

        self.loss_sil = None
        self.loss_stage1_depth = None
        self.stage1_depth_valid_count = None
        self.loss_image_grad = None
        self.weighted_loss_image_grad = None
        self.image_grad_valid_pixels = None
        self.loss_texture_weighted_grad = None
        self.scaled_loss_texture_weighted_grad = None
        self.texture_gradient_weight_stats = None
        self._gradient_diagnostic_losses = None
        rays_o = data['rays_o'] # [N, 3]
        rays_d = data['rays_d'] # [N, 3]
        index = data['index'] # [1/N]
        cam_near_far = data['cam_near_far'] if 'cam_near_far' in data else None # [1/N, 2] or None

        images = data['images'] # [N, 3/4]

        N, C = images.shape

        if self.opt.color_space == 'linear':
            images[..., :3] = srgb_to_linear(images[..., :3])

        # if C == 3:
        #     bg_color = 1
        # # train with random background color if not using a bg model and has alpha channel.
        # else:
        #     #bg_color = torch.ones(3, device=self.device) # [3], fixed white background
        #     # bg_color = torch.rand(3, device=self.device) # [3], frame-wise random.
        #     bg_color = torch.rand(N, 3, device=self.device) # [N, 3], pixel-wise random.

        if self.opt.background == 'white':
            bg_color = 1
        else: # random
            bg_color = torch.rand(N, 3, device=self.device) # [N, 3], pixel-wise random.

        if C == 4:
            gt_rgb = images[..., :3] * images[..., 3:] + bg_color * (1 - images[..., 3:])
        else:
            gt_rgb = images
        
        if self.opt.stage == 0 and self.global_step < self.opt.diffuse_step:
            shading = 'diffuse'
        else:
            shading = 'full'

        # MSE loss (stage 0)
        if self.opt.stage == 0:
            outputs = self.model.render(rays_o, rays_d, index=index, staged=False, bg_color=bg_color, perturb=True, cam_near_far=cam_near_far, shading=shading, **vars(self.opt))

            pred_rgb = outputs['image']
            loss = self.criterion(pred_rgb, gt_rgb).mean(-1) # [N, 3] --> [N]

            if 'depth' in data:
                gt_depth = data['depth'].view(-1, 1)
                pred_depth = outputs['depth'].view(-1, 1)

                if 'depth_weight' in data:
                    depth_weight = data['depth_weight'].view(-1, 1)
                else:
                    depth_weight = 1

                # empirically estimate a "local" scale and bias for gt_depth by LS (ref: monosdf paper)
                # with torch.no_grad():
                #     A = torch.cat([gt_depth, torch.ones_like(gt_depth)], dim=-1) # [B, 2]
                #     B = pred_depth # [B, 1]
                #     X = torch.linalg.lstsq(A, B).solution # [2, 1]
                #     gt_depth = A @ X # [B, 1]
                
                lambda_depth = self.opt.lambda_depth * min(1.0, self.global_step / 1000)
                mask = gt_depth > 0

                loss_depth = depth_weight * self.criterion(pred_depth * mask, gt_depth * mask) # [N]
                loss = loss + lambda_depth * loss_depth

        # stage 1
        else:
            mvp = data['mvp'].squeeze(0) # [4, 4]
            H, W = data['H'], data['W']
            depth_options = {}
            if getattr(self.opt, 'lambda_stage1_depth', 0) > 0:
                if getattr(self.opt, 'data_format', 'nerf') != 'nerf' or getattr(self.opt, 'train_split', 'train') != 'train':
                    raise ValueError('Stage 1 depth manifest currently supports only nerf train split')
                if not getattr(self.opt, 'stage1_depth_manifest', ''):
                    raise ValueError('Set --stage1_depth_manifest when enabling Stage 1 depth')
                if not hasattr(self, 'stage1_depth_source'):
                    self.stage1_depth_source = Stage1DepthSource(self.opt.stage1_depth_manifest)
                    self.log('[INFO] Stage 1 depth source: {}'.format(self.stage1_depth_source.describe()))
                if 'camera_pose' not in data:
                    raise ValueError('Stage 1 depth needs the training camera pose')
                target_depth, target_valid = self.stage1_depth_source.load(index[0], (H, W), self.device)
                depth_options = {'depth_definition': self.stage1_depth_source.metadata['definition'],
                                 'camera_pose': data['camera_pose']}
            outputs = self.model.render_stage1(rays_o, rays_d, mvp, H, W, bg_color=bg_color, shading=shading, **depth_options, **vars(self.opt))

            pred_rgb = outputs['image']
            loss = self.criterion(pred_rgb, gt_rgb).mean(-1) # [H, W]

            if self.opt.refine:
                self.model.update_triangles_errors(loss.detach())

        loss = loss.mean()
        rgb_training_loss = loss

        # extra loss...
        if self.opt.stage == 0:

            if self.opt.lambda_entropy > 0:
                w = outputs['weights'].clamp(1e-5, 1 - 1e-5)
                entropy = - w * torch.log2(w) - (1 - w) * torch.log2(1 - w)
                w2 = outputs['weights_sum'].clamp(1e-5, 1 - 1e-5)
                entropy2 = - w2 * torch.log2(w2) - (1 - w2) * torch.log2(1 - w2)
                loss = loss + self.opt.lambda_entropy * (entropy.mean() + entropy2.mean())
            
            if self.opt.lambda_specular > 0:
                specs = outputs['speculars'] # [N, 3] in [0, 1]
                if specs is not None:
                    loss = loss + self.opt.lambda_specular * (specs ** 2).sum(-1).mean()
 
        if self.opt.stage == 1:
            lambda_image_grad = getattr(self.opt, 'lambda_image_grad', 0.0)
            lambda_texture_grad = getattr(self.opt, 'lambda_texture_weighted_grad', 0.0)
            gradient_diagnostic = getattr(self, '_gradient_diagnostic_requested', False)
            if lambda_image_grad > 0 or lambda_texture_grad > 0 or gradient_diagnostic:
                try:
                    foreground = stage1_foreground_alpha(images, data, (H, W), pred_rgb.device)
                except ValueError:
                    if lambda_image_grad > 0 or lambda_texture_grad > 0:
                        raise
                    foreground = None
                    self._gradient_diagnostic_losses = (rgb_training_loss, None, None, 'missing_or_invalid_foreground_mask')
            if (lambda_image_grad > 0 or lambda_texture_grad > 0 or gradient_diagnostic) and foreground is not None:
                # Undo the random-background composite using the attached AA alpha.
                # The result is exactly the same rendering on a fixed white background.
                alpha = outputs['alpha'].reshape(-1, 1)
                prediction_white = pred_rgb.reshape(-1, 3) + (1 - alpha) * (1 - bg_color)
                if C == 4:
                    target_white = images[..., :3] * images[..., 3:] + (1 - images[..., 3:])
                else:
                    target_white = images[..., :3]
                if lambda_texture_grad > 0:
                    loss_image_grad, texture_loss, valid_pixels, weight_stats = stage1_texture_weighted_gradient_loss(
                        prediction_white.reshape(H, W, 3), target_white.reshape(H, W, 3), foreground,
                        getattr(self.opt, 'texture_gradient_gain', 1.), getattr(self.opt, 'texture_gradient_weight_cap', 4.))
                    self.loss_texture_weighted_grad = texture_loss.detach()
                    self.scaled_loss_texture_weighted_grad = (lambda_texture_grad * texture_loss).detach()
                    self.texture_gradient_weight_stats = weight_stats
                    loss = loss + lambda_texture_grad * texture_loss
                    if gradient_diagnostic:
                        diagnostic_gradient_loss, diagnostic_pixels = stage1_image_gradient_loss(
                            prediction_white.reshape(H, W, 3), target_white.reshape(H, W, 3), foreground)
                else:
                    loss_image_grad, valid_pixels = stage1_image_gradient_loss(
                        prediction_white.reshape(H, W, 3), target_white.reshape(H, W, 3), foreground)
                if gradient_diagnostic:
                    if lambda_texture_grad <= 0:
                        diagnostic_gradient_loss, diagnostic_pixels = loss_image_grad, valid_pixels
                    self._gradient_diagnostic_losses = (rgb_training_loss, diagnostic_gradient_loss, diagnostic_pixels, None)
                if lambda_image_grad > 0 or lambda_texture_grad > 0:
                    self.loss_image_grad = loss_image_grad.detach()
                    self.weighted_loss_image_grad = (lambda_image_grad * loss_image_grad).detach()
                    self.image_grad_valid_pixels = valid_pixels
                if lambda_image_grad > 0 or lambda_texture_grad > 0:
                    loss = loss + lambda_image_grad * loss_image_grad
            if getattr(self.opt, 'lambda_stage1_depth', 0) > 0:
                loss_depth, valid_count = stage1_depth_loss(outputs['surface_depth'], outputs['surface_depth_hit'], target_depth, target_valid)
                self.loss_stage1_depth = loss_depth.detach()
                self.stage1_depth_valid_count = valid_count
                loss = loss + self.opt.lambda_stage1_depth * loss_depth
            lambda_sil = getattr(self.opt, 'lambda_sil', 0.0)
            if lambda_sil > 0:
                loss_sil = stage1_silhouette_loss(outputs['alpha'], images, data)
                self.loss_sil = loss_sil.detach()
                loss = loss + lambda_sil * loss_sil
            # perceptual loss
            if self.opt.lambda_lpips > 0:
                loss = loss + self.opt.lambda_lpips * self.criterion_lpips(pred_rgb.view(1, H, W, 3).permute(0,3,1,2).contiguous(), gt_rgb.view(1, H, W, 3).permute(0,3,1,2).contiguous())
            
            # smoothness
            _mesh = None
            if self.opt.lambda_lap > 0:
                loss_lap = laplacian_smooth_loss(self.model.vertices + self.model.vertices_offsets, self.model.triangles)
                # if _mesh is None:
                #     _mesh = Meshes(verts=[self.model.vertices + self.model.vertices_offsets], faces=[self.model.triangles])
                # loss_lap = mesh_laplacian_smoothing(_mesh)
                loss = loss + self.opt.lambda_lap * loss_lap

            if self.opt.lambda_normal > 0:
                if _mesh is None:
                    _mesh = Meshes(verts=[self.model.vertices + self.model.vertices_offsets], faces=[self.model.triangles])
                loss_normal = mesh_normal_consistency(_mesh)
                loss = loss + self.opt.lambda_normal * loss_normal
            
            if self.opt.lambda_edgelen > 0:
                if _mesh is None:
                    _mesh = Meshes(verts=[self.model.vertices + self.model.vertices_offsets], faces=[self.model.triangles])
                loss_edge = mesh_edge_loss(_mesh)
                loss = loss + self.opt.lambda_edgelen * loss_edge

            # L1 reg on vertices offsets
            if self.opt.lambda_offsets > 0:

                if self.opt.bound > 1:
                    abs_offsets_inner = self.model.vertices_offsets[:self.model.v_cumsum[1]].abs()
                    abs_offsets_outer = self.model.vertices_offsets[self.model.v_cumsum[1]:].abs()
                else:
                    abs_offsets_inner = self.model.vertices_offsets.abs()

                # inner mesh
                # loss_offsets = torch.where(abs_offsets_inner > 0.01, abs_offsets_inner * 100, abs_offsets_inner * 0.01).sum(-1).mean()
                loss_offsets = (abs_offsets_inner ** 2).sum(-1).mean()

                # outer mesh
                if self.opt.bound > 1:
                    # loss_offsets = loss_offsets + torch.where(abs_offsets_outer > 0.02, abs_offsets_outer * 100, abs_offsets_outer * 0.01).sum(-1).mean()
                    loss_offsets = loss_offsets + 0.1 * (abs_offsets_outer ** 2).sum(-1).mean()
                
                loss = loss + self.opt.lambda_offsets * loss_offsets
                
        # tmp fix: we need this in post_train_step...
        if self.opt.stage == 0 and self.opt.lambda_tv > 0:
            self.tmp_xyzs = outputs['xyzs'] if 'xyzs' in outputs else None

        # adaptive num_rays
        if self.opt.stage == 0 and self.opt.adaptive_num_rays:
            self.opt.num_rays = int(round((self.opt.num_points / outputs['num_points']) * self.opt.num_rays))
            
        return pred_rgb, gt_rgb, loss

    def post_train_step(self):

        # the new inplace TV loss
        if self.opt.stage == 0 and self.opt.lambda_tv > 0:

            # # progressive...
            # lambda_tv = min(1.0, self.global_step / 10000) * self.opt.lambda_tv
            lambda_tv = self.opt.lambda_tv
            
            # unscale grad before modifying it!
            # ref: https://pytorch.org/docs/stable/notes/amp_examples.html#gradient-clipping
            self.scaler.unscale_(self.optimizer)

            # different tv weights for inner and outer points
            if self.opt.bound > 1:
                mask_inner = self.tmp_xyzs.abs().amax(dim=-1) <= 1
                xyzs_inner = self.tmp_xyzs[mask_inner].contiguous()
                xyzs_outer = self.tmp_xyzs[~mask_inner].contiguous()

                self.model.encoder.grad_total_variation(lambda_tv, xyzs_inner, self.model.bound)
                self.model.encoder.grad_total_variation(lambda_tv * 10, xyzs_outer, self.model.bound)
            else:
                self.model.encoder.grad_total_variation(lambda_tv, self.tmp_xyzs, self.model.bound)
                

    def eval_step(self, data):

        rays_o = data['rays_o'] # [N, 3]
        rays_d = data['rays_d'] # [N, 3]
        images = data['images'] # [H, W, 3/4]
        index = data['index'] # [1/N]
        H, W, C = images.shape

        cam_near_far = data['cam_near_far'] if 'cam_near_far' in data else None # [1/N, 2] or None

        if self.opt.color_space == 'linear':
            images[..., :3] = srgb_to_linear(images[..., :3])

        # eval with fixed background color
        bg_color = 1
        if C == 4:
            gt_rgb = images[..., :3] * images[..., 3:] + bg_color * (1 - images[..., 3:])
        else:
            gt_rgb = images
        
        if self.opt.stage > 0:
            mvp = data['mvp'].squeeze(0) # [4, 4]
            outputs = self.model.render_stage1(rays_o, rays_d, mvp, H, W, index=index, bg_color=bg_color, **vars(self.opt))
        else:    
            outputs = self.model.render(rays_o, rays_d, index=index, staged=True, bg_color=bg_color, perturb=False, cam_near_far=cam_near_far, **vars(self.opt))

        pred_rgb = outputs['image'].reshape(H, W, 3)
        pred_depth = outputs['depth'].reshape(H, W)

        loss = self.criterion(pred_rgb, gt_rgb).mean()

        return pred_rgb, pred_depth, gt_rgb, loss

    # moved out bg_color and perturb for more flexible control...
    def test_step(self, data, bg_color=None, perturb=False, shading='full'):  

        rays_o = data['rays_o'] # [N, 3]
        rays_d = data['rays_d'] # [N, 3]
        index = data['index'] # [1/N]
        H, W = data['H'], data['W']

        cam_near_far = data['cam_near_far'] if 'cam_near_far' in data else None # [1/N, 2] or None

        if bg_color is not None:
            bg_color = bg_color.to(self.device)

        if self.opt.stage > 0:
            mvp = data['mvp'].squeeze(0) # [4, 4]
            outputs = self.model.render_stage1(rays_o, rays_d, mvp, H, W, index=index, bg_color=bg_color, shading=shading, **vars(self.opt))
        else:
            outputs = self.model.render(rays_o, rays_d, index=index, staged=True, bg_color=bg_color, perturb=perturb, cam_near_far=cam_near_far, shading=shading, **vars(self.opt))

        pred_rgb = outputs['image'].reshape(H, W, 3)
        pred_depth = outputs['depth'].reshape(H, W)

        return pred_rgb, pred_depth


    def save_mesh(self, save_path=None, resolution=128, decimate_target=1e5, dataset=None):

        if save_path is None:
            save_path = os.path.join(self.workspace, 'mesh_stage0')

        self.log(f"==> Saving mesh to {save_path}")

        os.makedirs(save_path, exist_ok=True)

        self.model.export_stage0(save_path, resolution=resolution, decimate_target=decimate_target, dataset=dataset)

        self.log(f"==> Finished saving mesh.")

    def export_stage1(self, save_path=None, resolution=2048):

        if save_path is None:
            save_path = os.path.join(self.workspace, 'mesh_stage1')

        self.log(f"==> Exporting mesh to {save_path}")
        os.makedirs(save_path, exist_ok=True)

        self.model.export_stage1(save_path, resolution, resolution)

        self.log(f"==> Exported mesh to {save_path}")

    ### ------------------------------

    def train(self, train_loader, valid_loader, max_epochs):
        if self.use_tensorboardX and self.local_rank == 0:
            self.writer = tensorboardX.SummaryWriter(os.path.join(self.workspace, "run", self.name))

        # mark untrained region (i.e., not covered by any camera from the training dataset)
        resumed_stage1 = (self.global_step > 0 and self.opt.stage == 1 and
                          (getattr(self.opt, 'stage1_resume_checkpoint', '') or getattr(self.opt, 'stage1_full_report', False)))
        if self.opt.mark_untrained and not resumed_stage1:
            self.model.mark_untrained_grid(train_loader._data)

        start_t = time.time()
        previous_training_seconds = self.training_seconds
        if getattr(self.opt, 'stage1_short_compare', False):
            self._short_training_start = start_t
            self._short_training_previous = previous_training_seconds
        
        for epoch in range(self.epoch + 1, max_epochs + 1):
            self.epoch = epoch

            self.train_one_epoch(train_loader)
            self.training_seconds = previous_training_seconds + time.time() - start_t

            if (self.epoch % self.save_interval == 0 or self.epoch == max_epochs) and self.workspace is not None and self.local_rank == 0:
                self.save_checkpoint(full=True, best=False)

            if self.epoch % self.eval_interval == 0 and not getattr(self.opt, 'stage1_short_compare', False):
                self.evaluate_one_epoch(valid_loader)
                self.save_checkpoint(full=False, best=True)

        end_t = time.time()
        self.training_seconds = previous_training_seconds + end_t - start_t

        self.log(f"[INFO] training takes {(end_t - start_t)/ 60:.6f} minutes.")

        if self.use_tensorboardX and self.local_rank == 0:
            self.writer.close()

    def evaluate(self, loader, name=None):
        self.use_tensorboardX, use_tensorboardX = False, self.use_tensorboardX
        self.evaluate_one_epoch(loader, name)
        self.use_tensorboardX = use_tensorboardX

    def test(self, loader, save_path=None, name=None, write_video=True):

        if save_path is None:
            save_path = os.path.join(self.workspace, 'results')

        if name is None:
            name = f'{self.name}_ep{self.epoch:04d}'

        os.makedirs(save_path, exist_ok=True)
        
        self.log(f"==> Start Test, save results to {save_path}")

        pbar = tqdm.tqdm(total=len(loader) * loader.batch_size, bar_format='{percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        self.model.eval()

        if write_video:
            all_preds = []
            all_preds_depth = []

        with torch.no_grad():

            for i, data in enumerate(loader):
                
                preds, preds_depth = self.test_step(data)

                if self.opt.color_space == 'linear':
                    preds = linear_to_srgb(preds)

                pred = preds.detach().cpu().numpy()
                pred = (pred * 255).astype(np.uint8)

                pred_depth = preds_depth.detach().cpu().numpy()
                pred_depth = (pred_depth - pred_depth.min()) / (pred_depth.max() - pred_depth.min() + 1e-6)
                pred_depth = (pred_depth * 255).astype(np.uint8)

                if write_video:
                    all_preds.append(pred)
                    all_preds_depth.append(pred_depth)
                else:
                    cv2.imwrite(os.path.join(save_path, f'{name}_{i:04d}_rgb.png'), cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(os.path.join(save_path, f'{name}_{i:04d}_depth.png'), pred_depth)

                pbar.update(loader.batch_size)
        
        if write_video:
            all_preds = np.stack(all_preds, axis=0) # [N, H, W, 3]
            all_preds_depth = np.stack(all_preds_depth, axis=0) # [N, H, W]

            # fix ffmpeg not divisible by 2
            all_preds = np.pad(all_preds, ((0, 0), (0, 1 if all_preds.shape[1] % 2 != 0 else 0), (0, 1 if all_preds.shape[2] % 2 != 0 else 0), (0, 0)))
            all_preds_depth = np.pad(all_preds_depth, ((0, 0), (0, 1 if all_preds_depth.shape[1] % 2 != 0 else 0), (0, 1 if all_preds_depth.shape[2] % 2 != 0 else 0)))

            imageio.mimwrite(os.path.join(save_path, f'{name}_rgb.mp4'), all_preds, fps=24, quality=8, macro_block_size=1)
            imageio.mimwrite(os.path.join(save_path, f'{name}_depth.mp4'), all_preds_depth, fps=24, quality=8, macro_block_size=1)

        self.log(f"==> Finished Test.")
    
    # [GUI] just train for 16 steps, without any other overhead that may slow down rendering.
    def train_gui(self, train_loader, step=16):

        self.model.train()

        total_loss = torch.tensor([0], dtype=torch.float32, device=self.device)
        
        loader = iter(train_loader)

        # mark untrained grid
        if self.global_step == 0 and self.opt.mark_untrained:
            self.model.mark_untrained_grid(train_loader._data)

        for _ in range(step):
            
            # mimic an infinite loop dataloader (in case the total dataset is smaller than step)
            try:
                data = next(loader)
            except StopIteration:
                loader = iter(train_loader)
                data = next(loader)

            # update grid every 16 steps
            if self.model.cuda_ray and self.global_step % self.opt.update_extra_interval == 0:
                loss_grid = self.model.update_extra_state()
            else:
                loss_grid = None
            
            self.global_step += 1

            self.optimizer.zero_grad()

            preds, truths, loss_net = self.train_step(data)
            
            if loss_grid is not None:
                loss = loss_net + loss_grid
            else:
                loss = loss_net
         
            self.scaler.scale(loss).backward()

            self.post_train_step() # for TV loss...

            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            if self.scheduler_update_every_step:
                self.lr_scheduler.step()

            total_loss += loss_net.detach()

        if self.ema is not None:
            self.ema.update()

        average_loss = total_loss.item() / step

        if not self.scheduler_update_every_step:
            if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.lr_scheduler.step(average_loss)
            else:
                self.lr_scheduler.step()

        outputs = {
            'loss': average_loss,
            'lr': self.optimizer.param_groups[0]['lr'],
        }
        
        return outputs

    
    # [GUI] test on a single image
    def test_gui(self, pose, intrinsics, mvp, W, H, bg_color=None, spp=1, downscale=1, shading='full'):
        
        # render resolution (may need downscale to for better frame rate)
        rH = int(H * downscale)
        rW = int(W * downscale)
        intrinsics = intrinsics * downscale

        pose = torch.from_numpy(pose).unsqueeze(0).to(self.device)

        rays = get_rays(pose, intrinsics, rH, rW, -1)

        data = {
            'mvp': mvp,
            'rays_o': rays['rays_o'],
            'rays_d': rays['rays_d'],
            'H': rH,
            'W': rW,
            'index': [0],
        }
        
        self.model.eval()

        if self.ema is not None:
            self.ema.store()
            self.ema.copy_to()

        with torch.no_grad():
            # here spp is used as perturb random seed! (but not perturb the first sample)
            preds, preds_depth = self.test_step(data, bg_color=bg_color, perturb=False if spp == 1 else spp, shading=shading)

        if self.ema is not None:
            self.ema.restore()

        # interpolation to the original resolution
        if downscale != 1:
            # TODO: have to permute twice with torch...
            preds = F.interpolate(preds.unsqueeze(0).permute(0, 3, 1, 2), size=(H, W), mode='nearest').permute(0, 2, 3, 1).squeeze(0).contiguous()
            preds_depth = F.interpolate(preds_depth.unsqueeze(0).unsqueeze(1), size=(H, W), mode='nearest').squeeze(0).squeeze(1)

        if self.opt.color_space == 'linear':
            preds = linear_to_srgb(preds)

        pred = preds.detach().cpu().numpy()
        pred_depth = preds_depth.detach().cpu().numpy()

        outputs = {
            'image': pred,
            'depth': pred_depth,
        }

        return outputs

    def train_one_epoch(self, loader):
        self.log(f"==> Start Training Epoch {self.epoch}, lr={self.optimizer.param_groups[0]['lr']:.6f} ...")

        total_loss = 0
        if self.local_rank == 0 and self.report_metric_at_train:
            for metric in self.metrics:
                metric.clear()

        self.model.train()

        # distributedSampler: must call set_epoch() to shuffle indices across multiple epochs
        # ref: https://pytorch.org/docs/stable/data.html
        if self.world_size > 1:
            loader.sampler.set_epoch(self.epoch)
        
        if self.local_rank == 0:
            pbar = tqdm.tqdm(total=len(loader) * loader.batch_size, bar_format='{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')

        self.local_step = 0

        if getattr(self.opt, 'stage1_short_compare', False):
            from nerf.stage1_short_comparison import training_indices, SHORT_STEPS
            indices = training_indices(self.opt.seed, len(loader._data.poses), self.global_step,
                                       min(self.global_step + len(loader), SHORT_STEPS))
            epoch_data = indices
        else:
            epoch_data = loader
        for data in epoch_data:
            if getattr(self.opt, 'stage1_full_report', False) and self.global_step >= self.opt.iters:
                break
            
            # update grid every 16 steps
            if self.model.cuda_ray and self.global_step % self.opt.update_extra_interval == 0:
                loss_grid = self.model.update_extra_state()
            else:
                loss_grid = None
                    
            self.local_step += 1
            self.global_step += 1

            if getattr(self.opt, 'stage1_short_compare', False):
                from nerf.stage1_short_comparison import seed_training_step
                seed_training_step(self.opt.seed, self.global_step)
                data = loader._data.collate([data])

            self.optimizer.zero_grad()

            preds, truths, loss_net = self.train_step(data)
            
            if loss_grid is not None:
                loss = loss_net + loss_grid
            else:
                loss = loss_net
         
            self.scaler.scale(loss).backward()

            self.post_train_step() # for TV loss...

            ema_norms = None
            finite_step = True
            old_scale = self.scaler.get_scale()
            if self.fixed_stage1_policy is not None:
                self.scaler.unscale_(self.optimizer)
                gradient = self.model.vertices_offsets.grad
                if gradient is not None:
                    ema_norms = gradient.detach().norm(dim=-1).cpu().numpy().copy()
                if not self.scaler.is_enabled():
                    finite_step = all(torch.isfinite(p.grad).all().item() for group in self.optimizer.param_groups
                                      for p in group['params'] if p.grad is not None)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.fixed_stage1_policy is not None:
                self.fixed_stage1_policy.update_ema(ema_norms, finite_step and self.scaler.get_scale() >= old_scale)

            if self.scheduler_update_every_step:
                self.lr_scheduler.step()

            loss_val = loss_net.item()
            total_loss += loss_val

            if self.local_rank == 0:
                if self.report_metric_at_train:
                    for metric in self.metrics:
                        metric.update(preds, truths)
                        
                if self.use_tensorboardX:
                    self.writer.add_scalar("train/loss", loss_val, self.global_step)
                    if self.loss_sil is not None:
                        self.writer.add_scalar("train/loss_sil", self.loss_sil.item(), self.global_step)
                    if self.loss_image_grad is not None:
                        self.writer.add_scalar("train/loss_image_grad", self.loss_image_grad.item(), self.global_step)
                        self.writer.add_scalar("train/weighted_loss_image_grad", self.weighted_loss_image_grad.item(), self.global_step)
                        self.writer.add_scalar("train/image_grad_valid_pixels", self.image_grad_valid_pixels, self.global_step)
                    if self.loss_texture_weighted_grad is not None:
                        self.writer.add_scalar("train/loss_texture_weighted_grad", self.loss_texture_weighted_grad.item(), self.global_step)
                        self.writer.add_scalar("train/scaled_loss_texture_weighted_grad", self.scaled_loss_texture_weighted_grad.item(), self.global_step)
                        for key, value in self.texture_gradient_weight_stats.items():
                            if value is not None:
                                self.writer.add_scalar("train/texture_weight_" + key, value, self.global_step)
                    if self.loss_stage1_depth is not None:
                        self.writer.add_scalar("train/loss_stage1_depth", self.loss_stage1_depth.item(), self.global_step)
                        self.writer.add_scalar("train/stage1_depth_valid_pixels", self.stage1_depth_valid_count, self.global_step)
                    self.writer.add_scalar("train/lr", self.optimizer.param_groups[0]['lr'], self.global_step)

                if self.scheduler_update_every_step:
                    pbar.set_description(f"loss={loss_val:.6f} ({total_loss/self.local_step:.6f}), lr={self.optimizer.param_groups[0]['lr']:.6f}")
                else:
                    pbar.set_description(f"loss={loss_val:.6f} ({total_loss/self.local_step:.6f})")
                pbar.update(loader.batch_size)
            
            # if stage1, periodically cleaning mesh and re-init model
            if self.opt.stage == 1 and self.opt.refine and self.global_step in self.opt.refine_steps:
                
                self.log(f'[INFO] refine and decimate mesh at {self.global_step} step')
                short_refine = getattr(self.opt, 'stage1_short_compare', False)
                if short_refine:
                    start_refinement = time.perf_counter()
                    before_faces = len(self.model.triangles)
                    before_vertices = len(self.model.vertices)
                if self.fixed_stage1_policy is not None:
                    if self.global_step < self.opt.stage1_policy_start_step:
                        self.log('[INFO] fixed-policy refinement skipped before configured start step')
                        continue
                    record = self.fixed_stage1_policy.refine(self, loader._data)
                    self.log('[INFO] fixed-policy refinement: {}'.format(None if record is None else {
                        key: record[key] for key in ('global_step', 'faces_before', 'faces_after', 'requested_count', 'budget', 'actual_added_faces')}))
                    if record is None:
                        continue
                    from nerf.refinement_multibranch import _save_json
                    event_dir = os.path.join(self.workspace, 'policy_refinement_events')
                    os.makedirs(event_dir, exist_ok=True)
                    _save_json(os.path.join(event_dir, 'step_{:09d}.json'.format(self.global_step)), record)
                else:
                    os.makedirs(os.path.join(self.workspace, 'mesh_stage0'), exist_ok=True)
                    self.model.refine_and_decimate()
                if self.model.refinement_event is not None:
                    self.model.refinement_event['global_step'] = self.global_step

                if short_refine:
                    elapsed = time.perf_counter() - start_refinement
                    self.short_refinement_seconds += elapsed
                    self.short_refinement_events.append({'global_step': self.global_step,
                        'faces_before': before_faces, 'faces_after': len(self.model.triangles),
                        'vertices_before': before_vertices, 'vertices_after': len(self.model.vertices),
                        'net_face_change': len(self.model.triangles) - before_faces,
                        'actual_added_faces': record['actual_added_faces'] if self.fixed_stage1_policy is not None else None,
                        'requested_count': record['requested_count'] if self.fixed_stage1_policy is not None else None,
                        'refinement_seconds': elapsed})

                # reinit optim since params changed.
                self.optimizer = self.optimizer_fn(self.model)
                self.lr_scheduler = self.lr_scheduler_fn(self.optimizer)
                if short_refine:
                    # Commit the new topology, policy/event state and fresh optimizer
                    # together; do not let normal checkpoint rotation remove it.
                    if hasattr(self, '_short_training_start'):
                        self.training_seconds = self._short_training_previous + time.time() - self._short_training_start
                    self.save_checkpoint(name='{}_ep{:04d}_step{:09d}'.format(self.name, self.epoch, self.global_step),
                                         full=True, best=False, remove_old=False)

        if self.ema is not None:
            self.ema.update()

        average_loss = total_loss / self.local_step
        self.stats["loss"].append(average_loss)

        if self.local_rank == 0:
            pbar.close()
            if self.report_metric_at_train:
                for metric in self.metrics:
                    self.log(metric.report(), style="red")
                    if self.use_tensorboardX:
                        metric.write(self.writer, self.epoch, prefix="train")
                    metric.clear()

        if not self.scheduler_update_every_step:
            if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.lr_scheduler.step(average_loss)
            else:
                self.lr_scheduler.step()

        self.log(f"==> Finished Epoch {self.epoch}.")


    def evaluate_one_epoch(self, loader, name=None):
        self.log(f"++> Evaluate at epoch {self.epoch} ...")

        if name is None:
            name = f'{self.name}_ep{self.epoch:04d}'

        total_loss = 0
        if self.local_rank == 0:
            for metric in self.metrics:
                metric.clear()

        self.model.eval()

        if self.ema is not None:
            self.ema.store()
            self.ema.copy_to()

        if self.local_rank == 0:
            pbar = tqdm.tqdm(total=len(loader) * loader.batch_size, bar_format='{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')

        with torch.no_grad():
            self.local_step = 0

            for data in loader:    
                self.local_step += 1

                preds, preds_depth, truths, loss = self.eval_step(data)

                # all_gather/reduce the statistics (NCCL only support all_*)
                if self.world_size > 1:
                    dist.all_reduce(loss, op=dist.ReduceOp.SUM)
                    loss = loss / self.world_size
                    
                    preds_list = [torch.zeros_like(preds).to(self.device) for _ in range(self.world_size)] # [[B, ...], [B, ...], ...]
                    dist.all_gather(preds_list, preds)
                    preds = torch.cat(preds_list, dim=0)

                    preds_depth_list = [torch.zeros_like(preds_depth).to(self.device) for _ in range(self.world_size)] # [[B, ...], [B, ...], ...]
                    dist.all_gather(preds_depth_list, preds_depth)
                    preds_depth = torch.cat(preds_depth_list, dim=0)

                    truths_list = [torch.zeros_like(truths).to(self.device) for _ in range(self.world_size)] # [[B, ...], [B, ...], ...]
                    dist.all_gather(truths_list, truths)
                    truths = torch.cat(truths_list, dim=0)
                
                loss_val = loss.item()
                total_loss += loss_val

                # only rank = 0 will perform evaluation.
                if self.local_rank == 0:
                    
                    metric_vals = []
                    for metric in self.metrics:
                        metric_val = metric.update(preds, truths)
                        metric_vals.append(metric_val)

                    # save image
                    save_path = os.path.join(self.workspace, 'validation', f'{name}_{self.local_step:04d}_rgb.png')
                    save_path_depth = os.path.join(self.workspace, 'validation', f'{name}_{self.local_step:04d}_depth.png')
                    save_path_error = os.path.join(self.workspace, 'validation', f'{name}_{self.local_step:04d}_error_{metric_vals[0]:.2f}.png') # metric_vals[0] should be the PSNR

                    #self.log(f"==> Saving validation image to {save_path}")
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)

                    if self.opt.color_space == 'linear':
                        preds = linear_to_srgb(preds)

                    pred = preds.detach().cpu().numpy()
                    pred = (pred * 255).astype(np.uint8)

                    pred_depth = preds_depth.detach().cpu().numpy()
                    pred_depth = (pred_depth - pred_depth.min()) / (pred_depth.max() - pred_depth.min() + 1e-6)
                    pred_depth = (pred_depth * 255).astype(np.uint8)

                    truth = truths.detach().cpu().numpy()
                    truth = (truth * 255).astype(np.uint8)
                    error = np.abs(truth.astype(np.float32) - pred.astype(np.float32)).mean(-1).astype(np.uint8)
                    
                    cv2.imwrite(save_path, cv2.cvtColor(pred, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(save_path_depth, pred_depth)
                    cv2.imwrite(save_path_error, error)

                    pbar.set_description(f"loss={loss_val:.6f} ({total_loss/self.local_step:.6f})")
                    pbar.update(loader.batch_size)


        average_loss = total_loss / self.local_step
        self.stats["valid_loss"].append(average_loss)

        if self.local_rank == 0:
            pbar.close()
            if not self.use_loss_as_metric and len(self.metrics) > 0:
                result = self.metrics[0].measure()
                self.stats["results"].append(result if self.best_mode == 'min' else - result) # if max mode, use -result
            else:
                self.stats["results"].append(average_loss) # if no metric, choose best by min loss

            self.last_evaluation_metrics = {}
            for metric in self.metrics:
                value = metric.measure()
                self.last_evaluation_metrics[type(metric).__name__] = float(value.item() if torch.is_tensor(value) else value)
                self.log(metric.report(), style="blue")
                if self.use_tensorboardX:
                    metric.write(self.writer, self.epoch, prefix="evaluate")
                metric.clear()

        if self.ema is not None:
            self.ema.restore()

        self.log(f"++> Evaluate epoch {self.epoch} Finished.")

    def save_checkpoint(self, name=None, full=False, best=False, remove_old=True):

        if name is None:
            name = f'{self.name}_ep{self.epoch:04d}'

        state = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'stats': self.stats,
            'stage': self.opt.stage,
            'training_seconds': getattr(self, 'training_seconds', 0.),
        }

        if self.opt.stage == 1:
            from nerf.stage1_topology_checkpoint import capture_topology
            state['stage1_topology'] = capture_topology(self.model)
            if getattr(self.opt, 'stage1_short_compare', False):
                state['short_refinement_events'] = self.short_refinement_events
                state['short_refinement_seconds'] = self.short_refinement_seconds
            if getattr(self, 'fixed_stage1_policy', None) is not None:
                state['stage1_fixed_policy'] = self.fixed_stage1_policy.snapshot()
            if getattr(self.opt, 'stage1_full_report', False):
                state['stage1_run_identity'] = self.stage1_run_identity
                state['stage1_training_rng'] = {'python': random.getstate(), 'numpy': np.random.get_state(),
                    'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}

        if self.model.cuda_ray:
            state['mean_density'] = self.model.mean_density

        if full:
            state['optimizer'] = self.optimizer.state_dict()
            state['lr_scheduler'] = self.lr_scheduler.state_dict()
            state['scaler'] = self.scaler.state_dict()
            if self.ema is not None:
                state['ema'] = self.ema.state_dict()
        
        if not best:

            state['model'] = self.model.state_dict()

            file_path = f"{name}.pth"

            if remove_old:
                self.stats["checkpoints"].append(file_path)

                if len(self.stats["checkpoints"]) > self.max_keep_ckpt:
                    old_ckpt = os.path.join(self.ckpt_path, self.stats["checkpoints"].pop(0))
                    if os.path.exists(old_ckpt):
                        os.remove(old_ckpt)

            torch.save(state, os.path.join(self.ckpt_path, file_path))

        else:    
            if len(self.stats["results"]) > 0:
                if self.stats["best_result"] is None or self.stats["results"][-1] < self.stats["best_result"]:
                    self.log(f"[INFO] New best result: {self.stats['best_result']} --> {self.stats['results'][-1]}")
                    self.stats["best_result"] = self.stats["results"][-1]

                    # save ema results 
                    if self.ema is not None:
                        self.ema.store()
                        self.ema.copy_to()

                    state['model'] = self.model.state_dict()

                    # we don't consider continued training from the best ckpt, so we discard the unneeded density_grid to save some storage (especially important for dnerf)
                    # if 'density_grid' in state['model']:
                    #     del state['model']['density_grid']

                    if self.ema is not None:
                        self.ema.restore()
                    
                    torch.save(state, self.best_path)
            else:
                self.log(f"[WARN] no evaluated results found, skip saving best checkpoint.")
            
    def load_checkpoint(self, checkpoint=None, model_only=False):

        if checkpoint is None: # load latest
            checkpoint_list = sorted(glob.glob(f'{self.ckpt_path}/*_stage{self.opt.stage}*.pth')) 

            if checkpoint_list:
                checkpoint = checkpoint_list[-1]
                self.log(f"[INFO] Latest checkpoint is {checkpoint}")
            else:
                self.log("[WARN] No checkpoint found, abort loading latest model.")
                return

        checkpoint_dict = torch.load(checkpoint, map_location=self.device)
        if self.opt.stage == 1 and checkpoint_dict.get('stage') == 1:
            self._pending_training_rng = checkpoint_dict.get('stage1_training_rng')
            self._pending_stage1_run_identity = checkpoint_dict.get('stage1_run_identity')
            if getattr(self.opt, 'stage1_fixed_policy', '') and 'stage1_fixed_policy' not in checkpoint_dict:
                raise ValueError('Cannot resume fixed-policy training from a checkpoint without fixed-policy state')
            if not getattr(self.opt, 'stage1_fixed_policy', '') and 'stage1_fixed_policy' in checkpoint_dict:
                raise ValueError('Checkpoint requires its original fixed-policy configuration')
            self._pending_fixed_policy_state = checkpoint_dict.get('stage1_fixed_policy')
        
        if 'model' not in checkpoint_dict:
            self.model.load_state_dict(checkpoint_dict)
            self.log("[INFO] loaded model.")
            return

        if self.opt.stage == 1 and checkpoint_dict.get('stage') == 1 and 'stage1_topology' in checkpoint_dict:
            from nerf.stage1_topology_checkpoint import restore_topology
            offset = checkpoint_dict['model'].get('vertices_offsets')
            if offset is None:
                raise ValueError('Stage 1 checkpoint topology is missing vertex offsets')
            restore_topology(self.model, checkpoint_dict['stage1_topology'], offset, self.device)
            if self.optimizer_fn is not None:
                self.optimizer = self.optimizer_fn(self.model)
                self.lr_scheduler = self.lr_scheduler_fn(self.optimizer)

        missing_keys, unexpected_keys = self.model.load_state_dict(checkpoint_dict['model'], strict=False)
        if 'stage1_topology' in checkpoint_dict and (missing_keys or unexpected_keys):
            raise ValueError('Stage 1 checkpoint network parameters do not match the restored topology/model: '
                             'missing {}, unexpected {}'.format(missing_keys, unexpected_keys))
        self.log("[INFO] loaded model.")
        if len(missing_keys) > 0:
            self.log(f"[WARN] missing keys: {missing_keys}")
        if len(unexpected_keys) > 0:
            self.log(f"[WARN] unexpected keys: {unexpected_keys}")   

        if self.ema is not None and 'ema' in checkpoint_dict:
            try:
                self.ema.load_state_dict(checkpoint_dict['ema'])
                self.log("[INFO] loaded EMA.")
            except:
                self.log("[WARN] failed to loaded EMA.")

        if self.model.cuda_ray:
            if 'mean_density' in checkpoint_dict:
                self.model.mean_density = checkpoint_dict['mean_density']
        
        # only load model if stage is different...
        # if checkpoint_dict['stage'] != self.opt.stage:
        #     return

        if model_only:
            return

        self.stats = checkpoint_dict['stats']
        self.epoch = checkpoint_dict['epoch']
        self.global_step = checkpoint_dict['global_step']
        self.training_seconds = float(checkpoint_dict.get('training_seconds', 0.0))
        if getattr(self.opt, 'stage1_short_compare', False):
            if 'short_refinement_events' not in checkpoint_dict or 'short_refinement_seconds' not in checkpoint_dict:
                raise ValueError('Short comparison checkpoint lacks refinement history and timing')
            self.short_refinement_events = checkpoint_dict['short_refinement_events']
            self.short_refinement_seconds = float(checkpoint_dict['short_refinement_seconds'])
        self.log(f"[INFO] load at epoch {self.epoch}, global step {self.global_step}")
        
        if self.optimizer and 'optimizer' in checkpoint_dict:
            try:
                self.optimizer.load_state_dict(checkpoint_dict['optimizer'])
                self.log("[INFO] loaded optimizer.")
            except Exception:
                if 'stage1_topology' in checkpoint_dict:
                    raise
                self.log("[WARN] Failed to load optimizer.")
        
        if self.lr_scheduler and 'lr_scheduler' in checkpoint_dict:
            try:
                self.lr_scheduler.load_state_dict(checkpoint_dict['lr_scheduler'])
                self.log("[INFO] loaded scheduler.")
            except Exception:
                if 'stage1_topology' in checkpoint_dict:
                    raise
                self.log("[WARN] Failed to load scheduler.")
        
        if self.scaler and 'scaler' in checkpoint_dict:
            try:
                self.scaler.load_state_dict(checkpoint_dict['scaler'])
                self.log("[INFO] loaded scaler.")
            except Exception:
                if 'stage1_topology' in checkpoint_dict:
                    raise
                self.log("[WARN] Failed to load scaler.")
