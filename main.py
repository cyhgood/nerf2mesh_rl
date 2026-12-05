import torch
import argparse
import math
import os
import time

from nerf.gui import NeRFGUI
from nerf.network import NeRFNetwork
from nerf.utils import *

# torch.autograd.set_detect_anomaly(True)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=str)
    parser.add_argument('-O', action='store_true', help="recommended settings")
    '''
        -O =
    --fp16
    --preload
    --mark_untrained
    --random_image_batch
    --adaptive_num_rays
    --refine
    --mesh_visibility_culling
    '''    
    parser.add_argument('--workspace', type=str, default='workspace') #实验结果、checkpoint、网格保存目录
    parser.add_argument('--uv_trajectory_test', default='', help='completed UV PPO trajectory for read-only 200-view test')
    parser.add_argument('--uv_trajectory_test_output', default='', help='new directory for trajectory test results')
    parser.add_argument('--uv_trajectory_test_bootstrap', default='', help='override original bootstrap path; hash must match')
    parser.add_argument('--uv_trajectory_test_export', action='store_true', help='export mesh after saving metrics')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--stage', type=int, default=0, help="training stage") #0 1
    parser.add_argument('--ckpt', type=str, default='latest') #加载最近一次checkpoint --scratch 从当前阶段重新开始
    parser.add_argument('--stage0_checkpoint', type=str, default='', help='explicit Stage 0 network initialization for Stage 1; validates critical weights')
    parser.add_argument('--stage1_full_report', action='store_true', help='record full Stage 1 test metrics and provenance')
    parser.add_argument('--stage1_uv_joint', action='store_true', help='experimental PPO joint UV atlas and geometry training')
    parser.add_argument('--stage1_uv_atlas_size', type=int, default=512)
    parser.add_argument('--uv_bootstrap_repair_input', default='', help='provenance-enabled UV bootstrap to repair without PPO')
    parser.add_argument('--uv_bootstrap_repair_output', default='', help='new directory for the repaired bootstrap and diagnostics')
    parser.add_argument('--uv_bootstrap_repair_views', type=int, nargs='+', default=None, help='fixed validation views for repair render comparison')
    parser.add_argument('--stage1_short_compare', action='store_true', help='run the opt-in 6000-step validation-only comparison schedule')
    parser.add_argument('--stage1_recovery_checkpoint', type=str, default='', help='completed Stage 1 checkpoint to evaluate and export without training')
    parser.add_argument('--stage1_recovery_output', type=str, default='', help='new output directory for recovery evaluation and export')
    parser.add_argument('--stage1_resume_checkpoint', type=str, default='', help='resume interrupted full fixed-policy Stage 1 training with saved options')
    parser.add_argument('--fp16', action='store_true', help="use amp mixed precision training")#使用半精度，降低现存占用

    ### testing options 测试选项
    parser.add_argument('--test', action='store_true', help="test mode")
    parser.add_argument('--test_no_video', action='store_true', help="test mode: do not save video")
    parser.add_argument('--test_no_mesh', action='store_true', help="test mode: do not save mesh")
    parser.add_argument('--camera_traj', type=str, default='', help="nerfstudio compatible json file for camera trajactory")

    ### dataset options 数据集选项
    parser.add_argument('--data_format', type=str, default='nerf', choices=['nerf', 'colmap', 'dtu'])#数据格式
    parser.add_argument('--train_split', type=str, default='train', choices=['train', 'trainval', 'all'])
    parser.add_argument('--preload', action='store_true', help="preload all data into GPU, accelerate training but use more GPU memory")#将图像预加载到GPU
    parser.add_argument('--random_image_batch', action='store_true', help="randomly sample rays from all images per step in training stage 0, incompatible with enable_sparse_depth")
    parser.add_argument('--downscale', type=int, default=1, help="downscale training images")
    parser.add_argument('--bound', type=float, default=2, help="assume the scene is bounded in box[-bound, bound]^3, if > 1, will invoke adaptive ray marching.")
    parser.add_argument('--scale', type=float, default=-1, help="scale camera location into box[-bound, bound]^3, -1 means automatically determine based on camera poses..")
    parser.add_argument('--offset', type=float, nargs='*', default=[0, 0, 0], help="offset of camera location")
    parser.add_argument('--mesh', type=str, default='', help="template mesh for phase 2")
    parser.add_argument('--enable_cam_near_far', action='store_true', help="colmap mode: use the sparse points to estimate camera near far per view.")
    parser.add_argument('--enable_cam_center', action='store_true', help="use camera center instead of sparse point center (colmap dataset only)")
    parser.add_argument('--min_near', type=float, default=0.05, help="minimum near distance for camera")
    parser.add_argument('--enable_sparse_depth', action='store_true', help="use sparse depth from colmap pts3d, only valid if using --data_formt colmap")
    parser.add_argument('--enable_dense_depth', action='store_true', help="use dense depth from omnidepth calibrated to colmap pts3d, only valid if using --data_formt colmap")

    ### training options 训练选项
    parser.add_argument('--iters', type=int, default=30000, help="training iters")
    parser.add_argument('--lr', type=float, default=1e-2, help="initial learning rate")#nerf学习率
    parser.add_argument('--lr_vert', type=float, default=1e-4, help="initial learning rate for vert optimization")# stage 1网格定点偏移学习率
    parser.add_argument('--pos_gradient_boost', type=float, default=1, help="nvdiffrast option")
    parser.add_argument('--cuda_ray', action='store_true', help="use CUDA raymarching instead of pytorch")
    parser.add_argument('--max_steps', type=int, default=1024, help="max num steps sampled per ray (only valid when using --cuda_ray)")
    parser.add_argument('--update_extra_interval', type=int, default=16, help="iter interval to update extra status (only valid when using --cuda_ray)")
    parser.add_argument('--max_ray_batch', type=int, default=4096, help="batch size of rays at inference to avoid OOM (only valid when NOT using --cuda_ray)")
    parser.add_argument('--grid_size', type=int, default=128, help="density grid resolution")
    parser.add_argument('--mark_untrained', action='store_true', help="mark_untrained grid")#标记没被相机观察到的空间区域
    parser.add_argument('--dt_gamma', type=float, default=1/256, help="dt_gamma (>=0) for adaptive ray marching. set to 0 to disable, >0 to accelerate rendering (but usually with worse quality)")
    parser.add_argument('--density_thresh', type=float, default=10, help="threshold for density grid to be occupied")
    parser.add_argument('--diffuse_step', type=int, default=1000, help="training iters that only trains diffuse color for better initialization")
    parser.add_argument('--background', type=str, default='random', choices=['white', 'random'], help="training background mode")
    parser.add_argument('--enable_offset_nerf_grad', action='store_true', help="allow grad to pass through nerf to train vertices offsets in stage 1, only work for small meshes (e.g., synthetic dataset)")
    
    # batch size related
    parser.add_argument('--num_rays', type=int, default=4096, help="num rays sampled per image for each training step")
    parser.add_argument('--adaptive_num_rays', action='store_true', help="adaptive num rays for more efficient training")#自动调整每次采样的射线数量
    parser.add_argument('--num_points', type=int, default=2 ** 18, help="target num points for each training step, only work with adaptive num_rays")

    # stage 0 regularizations stage0正则化
    parser.add_argument('--lambda_density', type=float, default=0, help="loss scale")
    parser.add_argument('--lambda_entropy', type=float, default=0, help="loss scale")#渲染权重 熵正则化
    parser.add_argument('--lambda_tv', type=float, default=1e-8, help="loss scale")
    parser.add_argument('--lambda_depth', type=float, default=0.1, help="loss scale")
    parser.add_argument('--lambda_specular', type=float, default=1e-5, help="loss scale") #镜面反射颜色L2正则化

    # stage 1 regularizations stage1正则化
    parser.add_argument('--wo_smooth', action='store_true', help="disable all smoothness regularizations")
    parser.add_argument('--lambda_lpips', type=float, default=0, help="loss scale")
    parser.add_argument('--lambda_offsets', type=float, default=0.1, help="loss scale")#顶点偏移L2正则化
    parser.add_argument('--lambda_sil', type=float, default=0, help='Stage 1 full-image silhouette L1 loss weight')
    parser.add_argument('--lambda_image_grad', type=float, default=0, help='Stage 1 foreground image Sobel gradient loss weight')
    parser.add_argument('--lambda_texture_weighted_grad', type=float, default=0, help='Stage 1 texture-weighted Sobel loss coefficient')
    parser.add_argument('--texture_gradient_gain', type=float, default=1.0, help='target gradient weight gain')
    parser.add_argument('--texture_gradient_weight_cap', type=float, default=4.0, help='maximum unnormalized texture weight')
    parser.add_argument('--lambda_stage1_depth', type=float, default=0, help='Stage 1 valid surface depth L1 weight (default disabled)')
    parser.add_argument('--stage1_depth_manifest', default='', help='explicit training-view float NPY depth manifest')
    parser.add_argument('--lambda_lap', type=float, default=0.001, help="loss scale")#拉普拉斯平滑损失
    parser.add_argument('--lambda_normal', type=float, default=0, help="loss scale")#法向一致性损失
    parser.add_argument('--lambda_edgelen', type=float, default=0, help="loss scale")

    # unused
    parser.add_argument('--contract', action='store_true', help="apply L-INF ray contraction as in mip-nerf, only work for bound > 1, will override bound to 2.")
    parser.add_argument('--patch_size', type=int, default=1, help="[experimental] render patches in training, so as to apply LPIPS loss. 1 means disabled, use [64, 32, 16] to enable")
    parser.add_argument('--trainable_density_grid', action='store_true', help="update density_grid through loss functions, instead of directly update.")
    parser.add_argument('--color_space', type=str, default='srgb', help="Color space, supports (linear, srgb)")
    parser.add_argument('--ind_dim', type=int, default=0, help="individual code dim, 0 to turn off")
    parser.add_argument('--ind_num', type=int, default=500, help="number of individual codes, should be larger than training dataset size")

    ### mesh options 网格选项
    # stage 0 粗网格提取
    parser.add_argument('--mcubes_reso', type=int, default=512, help="resolution for marching cubes")
    parser.add_argument('--env_reso', type=int, default=256, help="max layers (resolution) for env mesh")
    parser.add_argument('--decimate_target', type=int, default=3e5, help="decimate target for number of triangles, <=0 to disable")
    parser.add_argument('--mesh_visibility_culling', action='store_true', help="cull mesh faces based on visibility in training dataset")
    parser.add_argument('--visibility_mask_dilation', type=int, default=5, help="visibility dilation")
    parser.add_argument('--clean_min_f', type=int, default=8, help="mesh clean: min face count for isolated mesh")#删除面数较少的孤立组件
    parser.add_argument('--clean_min_d', type=int, default=5, help="mesh clean: min diameter for isolated mesh")

    # stage 1
    parser.add_argument('--ssaa', type=int, default=2, help="super sampling anti-aliasing ratio")
    parser.add_argument('--texture_size', type=int, default=4096, help="exported texture resolution")
    parser.add_argument('--refine', action='store_true', help="track face error and do subdivision")#开启自适应网格细化
    parser.add_argument('--refine_mode', choices=['original', 'local'], default='original', help='stage 1 topology refinement mode')
    parser.add_argument('--stage1_fixed_policy', type=str, default='', help='categorical GNN trajectory for full Stage 1 training')
    parser.add_argument('--stage1_policy_views', type=int, nargs='+', default=None, help='training-set view indices for fixed policy observations')
    parser.add_argument('--stage1_policy_round_budget', type=int, default=0, help='maximum added faces per policy refinement')
    parser.add_argument('--stage1_policy_total_budget', type=int, default=0, help='maximum added faces across full training')
    parser.add_argument('--stage1_policy_start_step', type=int, default=0, help='skip policy refinement events before this Stage 1 step')
    parser.add_argument('--stage1_policy_allow_early_mesh', action='store_true', help='experimental: allow policy inference before its training step or face-count range')
    parser.add_argument('--stage1_refine_at_steps', type=int, nargs='+', default=None, help='explicit full-training topology update steps')
    parser.add_argument('--refine_experiment_steps', type=int, default=0, help='run a paired local refinement experiment for this many optimization steps')
    parser.add_argument('--refine_experiment_views', type=int, default=5, help='number of fixed validation views for the refinement experiment')
    parser.add_argument('--refine_selection_views', type=int, nargs='+', default=None, help='zero-based validation view indices for candidate selection')
    parser.add_argument('--refine_evaluation_views', type=int, nargs='+', default=None, help='zero-based validation view indices for evaluation')
    parser.add_argument('--refine_allow_view_overlap', action='store_true', help='allow selection and evaluation view indices to overlap')
    parser.add_argument('--refine_compare_random', action='store_true', help='compare high-error and random selection with matched face budgets')
    parser.add_argument('--refine_face_budget', type=int, default=0, help='maximum actual added faces for each comparison branch')
    parser.add_argument('--refine_total_face_budget', type=int, default=0, help='optional total added-face cap for single-trajectory PPO; 0 disables')
    parser.add_argument('--refine_random_seeds', type=int, nargs='+', default=[0], help='random selection seeds for repeated comparisons')
    parser.add_argument('--refine_rl', action='store_true', help='run the Stage 1 policy-gradient refinement experiment')
    parser.add_argument('--refine_texture_observation', choices=['sobel', 'fft'], default='sobel')
    parser.add_argument('--refine_fft_detail', action='store_true',
                        help='add signed local UV detail recovery error to joint UV FFT PPO observations')
    parser.add_argument('--refine_fft_detail_window', choices=('same_face', 'adjacent', 'paired', 'paired_capacity'), default='same_face',
                        help='detail window acceptance rule; requires --refine_fft_detail for training')
    parser.add_argument('--refine_fft_cutoff', type=float, default=.08)
    parser.add_argument('--refine_policy', choices=['mlp', 'gnn'], default='mlp', help='multi-round shared policy architecture')
    parser.add_argument('--refine_rl_rounds', type=int, default=1, help='policy sampling and update rounds')
    parser.add_argument('--refine_rl_reward_views', type=int, nargs='+', default=None, help='validation view indices for training rewards; defaults to selection views')
    parser.add_argument('--refine_rl_lr', type=float, default=0.001, help='policy optimizer learning rate')
    parser.add_argument('--refine_rl_checkpoint', type=str, default='', help='load policy checkpoint')
    parser.add_argument('--refine_rl_eval', action='store_true', help='evaluate a loaded policy without updates')
    parser.add_argument('--refine_rl_eval_mode', choices=['rank', 'threshold'], default='rank', help='rank all visible faces or request only faces with sigmoid probability >= 0.5')
    parser.add_argument('--refine_multiround', action='store_true', help='run consecutive topology updates with face lineage rewards')
    parser.add_argument('--refine_observation_graph', action='store_true', help='record sparse face graphs in multi-round training and evaluation; policy stays MLP')
    parser.add_argument('--refine_graph_self_loops', action='store_true', help='add explicitly marked self loops to recorded observation graphs')
    parser.add_argument('--refine_stop_after_round', type=int, default=0, help='UV PPO: stop after this global refinement round with an open checkpoint')
    parser.add_argument('--refine_uv_resume_audit', action='store_true',
                        help='record starting, per-round and restored UV PPO states for resume verification')
    parser.add_argument('--refine_multiround_rounds', type=int, default=3, help='maximum topology updates in this invocation')
    parser.add_argument('--refine_multiround_horizon', type=int, default=3, help='number of updates per truncated return segment')
    parser.add_argument('--refine_silhouette_radius', type=float, default=8.0, help='maximum pixel distance for assigning uncovered target silhouette to a face')
    parser.add_argument('--refine_multiround_gamma', type=float, default=0.9, help='lineage return discount')
    parser.add_argument('--refine_multiround_sil_weight', type=float, default=1.0, help='silhouette reward weight')
    parser.add_argument('--refine_multiround_rgb_weight', type=float, default=1.0, help='RGB reward weight')
    parser.add_argument('--refine_multiround_grad_weight', type=float, default=0.0, help='Sobel gradient-improvement reward weight')
    parser.add_argument('--refine_multiround_face_cost', type=float, default=0.001, help='cost per added face')
    parser.add_argument('--refine_paired_reward', action='store_true', help='collect a matched no-refinement control each round')
    parser.add_argument('--refine_ppo_reward_source', choices=('original', 'paired'), default='original')
    parser.add_argument('--refine_multiround_detail_weight', type=float, default=0., help='local signed detail error reward weight')
    parser.add_argument('--refine_advantage_baseline', choices=['none', 'mean'], default='mean', help='baseline applied to considered valid face returns')
    parser.add_argument('--refine_advantage_scale', choices=['none', 'std'], default='std', help='scale considered valid face advantages by their standard deviation')
    parser.add_argument('--refine_advantage_clip', type=float, default=5.0, help='clip absolute processed advantages; 0 disables clipping')
    parser.add_argument('--refine_candidate_fraction', type=float, default=0.5, help='fraction of valid faces selected by area')
    parser.add_argument('--refine_candidate_mode', choices=['area', 'hybrid'], default='area')
    parser.add_argument('--refine_area_fraction', type=float, default=0.4)
    parser.add_argument('--refine_texture_fraction', type=float, default=0.1)
    parser.add_argument('--refine_action_mode', choices=['bernoulli', 'categorical'], default='bernoulli')
    parser.add_argument('--refine_update_method', choices=['policy_gradient', 'ppo'], default='policy_gradient')
    parser.add_argument('--refine_ppo_baseline', choices=('critic', 'leave_one_out'), default='critic',
                        help='PPO value baseline; leave_one_out has no learned critic')
    parser.add_argument('--refine_ppo_clip', type=float, default=.2)
    parser.add_argument('--refine_ppo_epochs', type=int, default=3)
    parser.add_argument('--refine_ppo_value_coef', type=float, default=.5)
    parser.add_argument('--refine_ppo_entropy_coef', type=float, default=.01)
    parser.add_argument('--refine_ppo_init_actor', type=str, default='', help='categorical trajectory used only to initialize a new PPO actor')
    parser.add_argument('--refine_ppo_init_critic', type=str, default='', help='initialize only PPO critic weights from a PPO trajectory')
    parser.add_argument('--refine_ppo_episodes_per_update', type=int, default=1,
                        help='collect this many complete UV episodes before each PPO update')
    parser.add_argument('--refine_ppo_episode_updates', type=int, default=1,
                        help='number of multi-episode PPO update batches for this run')
    parser.add_argument('--refine_ppo_source_manifest', default='', help='verified multi-bootstrap training scene manifest')
    parser.add_argument('--refine_record_dataset_provenance', action='store_true',
                        help='embed Blender train/val file and camera-setting hashes in a new UV bootstrap')
    parser.add_argument('--refine_ppo_bootstrap_steps', type=int, default=0, help='optimize Stage 1 from Stage 0 and initial mesh before PPO collection')
    parser.add_argument('--refine_rank_stop', action='store_true', help='include a learned categorical stop action')
    parser.add_argument('--refine_rank_stop_state', action='store_true', help='use versioned candidate-summary stop policy (PPO only)')
    parser.add_argument('--refine_min_face_area', type=float, default=1e-12, help='minimum valid triangle area')
    parser.add_argument('--refine_gradient_ema_beta', type=float, default=0.9, help='vertex gradient EMA decay')
    parser.add_argument('--refine_gradient_ema_warmup_steps', type=int, default=0, help='optimization steps used to initialize vertex gradient EMA before the first refinement')
    parser.add_argument('--refine_reinitialize_legacy_policy', action='store_true', help='reinitialize incompatible completed legacy policy and vertex EMA')
    parser.add_argument('--refine_multiround_resume', type=str, default='', help='resume a trajectory or start from a saved PPO bootstrap')
    parser.add_argument('--refine_uv_short_eval', action='store_true',
                        help='compare fixed FFT PPO and baselines with joint UV geometry and atlas optimization')
    parser.add_argument('--refine_uv_atlas_compare', nargs=2, type=int, metavar=('SIZE_A', 'SIZE_B'),
                        help='rebuild and evaluate two fixed square UV atlases from the same initial mesh')
    parser.add_argument('--refine_uv_perceptual_metrics', action='store_true',
                        help='include per-view SSIM and VGG LPIPS in the atlas resolution comparison')
    parser.add_argument('--refine_uv_alternate_steps', type=int, default=0,
                        help='experimental UV Adam attempts between geometry/atlas and atlas-only phases')
    parser.add_argument('--refine_uv_pre_steps', type=int, default=5,
                        help='geometry plus atlas steps within each alternating round')
    parser.add_argument('--refine_uv_alternate_lr', type=float, default=1e-4)
    parser.add_argument('--refine_uv_objective', choices=('distortion', 'rgb_distortion'), default='distortion')
    parser.add_argument('--refine_uv_distortion_weight', type=float, default=.01)
    parser.add_argument('--refine_uv_gradient_diagnostics', action='store_true',
                        help='record RGB and weighted distortion UV gradient interactions')
    parser.add_argument('--refine_uv_rgb_nonincrease', action='store_true',
                        help='reject UV candidates that increase training-view RGB loss beyond the tolerance')
    parser.add_argument('--refine_uv_rgb_tolerance', type=float, default=0.)
    parser.add_argument('--refine_uv_rgb_fallback', action='store_true',
                        help='try RGB descent after a candidate is rejected for RGB increase')
    parser.add_argument('--refine_uv_fallback_distortion_max_ratio', type=float, default=1.01)
    parser.add_argument('--refine_uv_solver', choices=('adam', 'lbfgs'), default='adam')
    parser.add_argument('--refine_uv_lbfgs_compare', action='store_true',
                        help='compare fixed RL controls with Adam and L-BFGS UV updates')
    parser.add_argument('--refine_uv_episode_compare', action='store_true',
                        help='compare UV off/on using the final actor from a verified multi-episode campaign')
    parser.add_argument('--refine_uv_rgb_compare', action='store_true',
                        help='compare UV-off, distortion and RGB-distortion controls on a repaired bootstrap')
    parser.add_argument('--refine_uv_alternation_compare', action='store_true',
                        help='run matched RL/no-refine and UV-on/off controls')
    parser.add_argument('--refine_uv_repair_initial', action='store_true',
                        help='re-unwrap and migrate the original UV bootstrap before the four-arm comparison')
    parser.add_argument('--refine_uv_test_view', type=int)
    parser.add_argument('--refine_uv_test_crop', nargs=4, type=int, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'))
    parser.add_argument('--refine_fft_short_eval', action='store_true', help='evaluate FFT policy and baselines from a saved bootstrap')
    parser.add_argument('--refine_fft_no_refine_reference', default='', help='existing FFT comparison directory; run only continuous no-refine control')
    parser.add_argument('--refine_fft_bootstrap', default='', help='matching Stage 1 PPO bootstrap checkpoint')
    parser.add_argument('--refine_multibranch_eval', action='store_true', help='compare RL, high-error and random over consecutive refinement rounds')
    parser.add_argument('--refine_face_gradient_diagnostics', action='store_true', help='save per-face fixed-region gradient diagnostics during multi-branch evaluation')
    parser.add_argument('--refine_loss_gradient_diagnostics', action='store_true', help='compare RGB and image-gradient parameter gradients during multi-branch optimization')
    parser.add_argument('--refine_loss_gradient_interval', type=int, default=10, help='sample training steps 1, 1+interval, ... within each round')
    parser.add_argument('--refine_loss_gradient_max_samples', type=int, default=5, help='maximum diagnostic samples per round and branch')
    parser.add_argument('--refine_multibranch_policy', type=str, default='', help='multi-round trajectory.pt containing the fixed RL policy')
    parser.add_argument('--refine_multibranch_compare_policy', type=str, default='', help='optional second MLP/GNN trajectory for matched policy comparison')
    parser.add_argument('--refine_multibranch_policy_mode', choices=['threshold', 'rank'], default='threshold', help='threshold at 0.5 or rank candidates with current remaining budget')
    parser.add_argument('--refine_multibranch_rounds', type=int, default=3, help='number of consecutive evaluation rounds')
    parser.add_argument('--refine_multibranch_total_budget', type=int, default=0, help='maximum total added faces; 0 means rounds times per-round budget')
    parser.add_argument('--refine_experiment_output', type=str, default='', help='output directory for the refinement experiment')
    parser.add_argument("--refine_steps_ratio", type=float, action="append", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.7])
    parser.add_argument('--refine_size', type=float, default=0.01, help="refine trig length")
    parser.add_argument('--refine_decimate_ratio', type=float, default=0.1, help="refine decimate ratio")
    parser.add_argument('--refine_remesh_size', type=float, default=0.02, help="remesh trig length")

    ### GUI options
    parser.add_argument('--vis_pose', action='store_true', help="visualize the poses")
    parser.add_argument('--gui', action='store_true', help="start a GUI")
    parser.add_argument('--W', type=int, default=1000, help="GUI width")
    parser.add_argument('--H', type=int, default=1000, help="GUI height")
    parser.add_argument('--radius', type=float, default=5, help="default GUI camera radius from center")
    parser.add_argument('--fovy', type=float, default=50, help="default GUI camera fovy")
    parser.add_argument('--max_spp', type=int, default=1, help="GUI rendering max sample per pixel")

    opt = parser.parse_args()
    if opt.uv_trajectory_test:
        from nerf.refinement_uv_final_test import read_trajectory, prepare_options, run_final_test
        if not opt.uv_trajectory_test_output or not opt.stage0_checkpoint or not opt.mesh or os.path.lexists(opt.uv_trajectory_test_output):
            parser.error('Trajectory testing requires Stage 0, initial mesh, and a new output directory')
        trajectory_path, dataset_path = os.path.abspath(opt.uv_trajectory_test), os.path.abspath(opt.path)
        stage0_path, mesh_path = os.path.abspath(opt.stage0_checkpoint), os.path.abspath(opt.mesh)
        output_path = os.path.abspath(opt.uv_trajectory_test_output)
        checkpoint, bootstrap, evidence = read_trajectory(trajectory_path, stage0_path, mesh_path, dataset_path,
                                                          opt.uv_trajectory_test_bootstrap or None)
        opt = prepare_options(opt, checkpoint, stage0_path, mesh_path, dataset_path, output_path)
        seed_everything(int(checkpoint['config']['seed']))
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type != 'cuda':
            raise ValueError('UV PPO trajectory testing requires CUDA and nvdiffrast')
        from nerf.provider import NeRFDataset
        model = NeRFNetwork(opt)
        trainer = Trainer('ngp', opt, model, device=device, workspace=output_path,
                          criterion=torch.nn.SmoothL1Loss(reduction='none'), fp16=opt.fp16, use_checkpoint='scratch')
        dataset = NeRFDataset(opt, device=device, type='test')
        run_final_test(trainer, dataset, checkpoint, bootstrap, evidence, output_path, export=opt.uv_trajectory_test_export)
        raise SystemExit(0)
    if opt.uv_trajectory_test_output or opt.uv_trajectory_test_bootstrap or opt.uv_trajectory_test_export:
        parser.error('Trajectory test options require --uv_trajectory_test')
    if opt.refine_total_face_budget < 0 or (opt.refine_total_face_budget and
            (opt.refine_update_method != 'ppo' or not opt.refine_multiround or not opt.refine_rl or
             opt.refine_ppo_episodes_per_update > 1 or opt.stage1_short_compare)):
        parser.error('--refine_total_face_budget requires single-trajectory multi-round PPO and a nonnegative cap')
    repair_mode = bool(opt.uv_bootstrap_repair_input)
    repair_input_hash = None
    if repair_mode:
        if (not opt.uv_bootstrap_repair_output or not opt.uv_bootstrap_repair_views or
                len(set(opt.uv_bootstrap_repair_views)) != len(opt.uv_bootstrap_repair_views) or
                any(view < 0 for view in opt.uv_bootstrap_repair_views) or opt.stage != 1 or not opt.stage1_uv_joint or
                opt.ckpt != 'scratch' or not opt.stage0_checkpoint or not opt.mesh or opt.bound > 1 or opt.ind_dim != 0 or
                opt.O or opt.test or opt.gui or opt.refine or opt.refine_rl or opt.refine_multiround or opt.refine_multiround_resume or
                opt.refine_experiment_steps or opt.refine_uv_short_eval or opt.refine_fft_short_eval or
                opt.refine_uv_alternation_compare or opt.refine_uv_repair_initial or opt.refine_record_dataset_provenance or
                opt.refine_ppo_source_manifest or opt.refine_ppo_init_actor or opt.refine_ppo_init_critic or
                opt.refine_uv_alternate_steps or opt.refine_compare_random or opt.refine_rl_eval or opt.stage1_fixed_policy or
                opt.stage1_full_report or opt.stage1_short_compare or
                opt.stage1_recovery_checkpoint or opt.stage1_resume_checkpoint):
            parser.error('Standalone UV bootstrap repair requires stage 1 joint UV, scratch, Stage 0, mesh, a new output directory, and fixed validation views; training and PPO modes are unavailable')
        from nerf.refinement_rl import file_sha256
        repair_input_hash = file_sha256(opt.uv_bootstrap_repair_input)
        input_checkpoint = torch.load(opt.uv_bootstrap_repair_input, map_location='cpu')
        if input_checkpoint.get('stage') != 1 or 'bootstrap_steps' not in input_checkpoint:
            parser.error('Repair input must be a Stage 1 bootstrap checkpoint')
        if opt.refine_ppo_bootstrap_steps and opt.refine_ppo_bootstrap_steps != input_checkpoint['bootstrap_steps']:
            parser.error('Bootstrap warmup step count does not match the requested value')
        opt.refine_ppo_bootstrap_steps = input_checkpoint['bootstrap_steps']
        if os.path.lexists(opt.workspace) or os.path.lexists(opt.uv_bootstrap_repair_output):
            parser.error('Standalone repair requires a new workspace and a new output directory')
        workspace_path, repair_path = map(os.path.realpath, (opt.workspace, opt.uv_bootstrap_repair_output))
        if os.path.commonpath([workspace_path, repair_path]) in (workspace_path, repair_path):
            parser.error('Workspace and repair output must be separate directories')
        del input_checkpoint
    elif opt.uv_bootstrap_repair_output or opt.uv_bootstrap_repair_views:
        parser.error('Repair output and views require --uv_bootstrap_repair_input')
    if opt.refine_uv_episode_compare:
        if not opt.refine_ppo_source_manifest or opt.refine_uv_atlas_compare or opt.refine_uv_rgb_compare or opt.refine_uv_lbfgs_compare or opt.refine_uv_repair_initial:
            parser.error('Episode comparison requires a source manifest and excludes other UV comparisons and repair')
        opt.refine_uv_alternation_compare = True
        opt.refine_uv_perceptual_metrics = True
        if not opt.refine_face_budget:
            opt.refine_face_budget = 64
    if opt.refine_uv_lbfgs_compare:
        if opt.refine_uv_rgb_compare:
            parser.error('Choose one UV comparison mode')
        opt.refine_uv_alternation_compare = True
        opt.refine_uv_repair_initial = True
    if opt.refine_uv_solver == 'lbfgs' and (opt.refine_uv_objective != 'distortion' or opt.refine_uv_alternate_steps <= 0):
        parser.error('L-BFGS requires a positive number of distortion-only UV steps')
    if opt.refine_uv_rgb_compare:
        opt.refine_uv_alternation_compare = True
        opt.refine_uv_repair_initial = True
    if not math.isfinite(opt.refine_uv_fallback_distortion_max_ratio) or opt.refine_uv_fallback_distortion_max_ratio < 1:
        parser.error('Fallback distortion ratio must be finite and at least 1')
    if opt.refine_uv_rgb_fallback and not opt.refine_uv_rgb_nonincrease:
        parser.error('RGB fallback requires --refine_uv_rgb_nonincrease')
    if not math.isfinite(opt.refine_uv_rgb_tolerance) or opt.refine_uv_rgb_tolerance < 0:
        parser.error('--refine_uv_rgb_tolerance must be finite and nonnegative')
    if opt.refine_uv_rgb_nonincrease and (opt.refine_uv_alternate_steps <= 0 or
                                          (not opt.refine_uv_rgb_compare and opt.refine_uv_objective != 'rgb_distortion')):
        parser.error('RGB nonincrease requires RGB-distortion UV updates or the RGB comparison')
    if not math.isfinite(opt.refine_uv_distortion_weight) or opt.refine_uv_distortion_weight <= 0:
        parser.error('--refine_uv_distortion_weight must be finite and positive')
    if opt.refine_uv_objective == 'rgb_distortion' and (
            opt.refine_uv_alternate_steps <= 0 or (opt.refine_uv_alternation_compare and not opt.refine_uv_rgb_compare)):
        parser.error('RGB-distortion requires positive UV steps and --refine_uv_rgb_compare for a fixed comparison')
    if opt.refine_uv_repair_initial and not opt.refine_uv_alternation_compare:
        parser.error('--refine_uv_repair_initial requires --refine_uv_alternation_compare')
    if opt.refine_uv_alternation_compare:
        if opt.refine_uv_atlas_compare or opt.refine_uv_alternate_steps <= 0:
            parser.error('UV alternation comparison requires positive UV steps and a single fixed atlas')
        if opt.refine_uv_test_view is None or opt.refine_uv_test_crop is None:
            parser.error('Set the fixed test view and crop before running the comparison')
        opt.refine_uv_short_eval = True
    elif opt.refine_uv_test_view is not None or opt.refine_uv_test_crop is not None:
        parser.error('Fixed test view and crop require --refine_uv_alternation_compare')
    if opt.refine_uv_atlas_compare:
        atlas_started = time.perf_counter()
        if min(opt.refine_uv_atlas_compare) < 2 or len(set(opt.refine_uv_atlas_compare)) != 2:
            parser.error('Provide two distinct UV atlas sizes of at least 2')
        opt.refine_uv_short_eval = True
    elif opt.refine_uv_perceptual_metrics and not opt.refine_uv_episode_compare:
        parser.error('--refine_uv_perceptual_metrics requires --refine_uv_atlas_compare')
    if opt.refine_fft_no_refine_reference and not opt.refine_fft_short_eval:
        parser.error('--refine_fft_no_refine_reference requires --refine_fft_short_eval')
    fft_eval_bootstrap = None
    if opt.refine_uv_short_eval:
        if (opt.refine_fft_short_eval or opt.refine_multiround or opt.refine_rl or opt.test or opt.gui or opt.O or
                opt.stage1_short_compare or opt.stage1_full_report or opt.stage1_fixed_policy or
                opt.stage1_resume_checkpoint or opt.stage1_recovery_checkpoint or opt.stage1_recovery_output or
                opt.refine_multiround_resume or opt.refine_multibranch_compare_policy or opt.refine_compare_random or
                opt.refine_rl_eval or opt.refine_loss_gradient_diagnostics or opt.refine_face_gradient_diagnostics or
                opt.refine_observation_graph or opt.refine_stop_after_round or opt.refine_multibranch_total_budget):
            parser.error('UV short evaluation requires a standalone evaluation run using bootstrap settings and a per-round budget')
        import os
        if (not opt.refine_experiment_output or os.path.lexists(opt.refine_experiment_output) or
                os.path.lexists(opt.workspace) or
                os.path.commonpath([os.path.realpath(opt.workspace), os.path.realpath(opt.refine_experiment_output)]) ==
                os.path.realpath(opt.refine_experiment_output)):
            parser.error('Provide a new --workspace and a distinct new --refine_experiment_output')
    if opt.refine_fft_short_eval or opt.refine_uv_short_eval:
        from nerf.refinement_fft_evaluation import prepare_options
        fft_eval_bootstrap = prepare_options(opt)

    if opt.refine_uv_alternate_steps < 0 or (opt.refine_uv_alternate_steps and (
            not opt.stage1_uv_joint or (opt.refine_uv_short_eval and not opt.refine_uv_alternation_compare) or
            not 0 < opt.refine_uv_pre_steps < opt.refine_experiment_steps or
            not math.isfinite(opt.refine_uv_alternate_lr) or opt.refine_uv_alternate_lr <= 0)):
        parser.error('UV alternation requires joint UV training, positive LR, and both geometry/atlas and atlas-only steps')

    if (opt.stage1_short_compare and opt.refine_update_method == 'ppo' and not opt.refine_multiround_resume
            and os.path.isdir(opt.workspace) and os.listdir(opt.workspace)):
        parser.error('Use a new empty workspace for a new short PPO comparison')

    if opt.stage1_resume_checkpoint:
        if opt.stage1_recovery_checkpoint or opt.stage1_recovery_output:
            parser.error('Training resume and evaluation-only recovery are mutually exclusive')
        from nerf.stage1_resume import fixed_policy_resume_options
        opt, resume_metadata = fixed_policy_resume_options(opt, opt.stage1_resume_checkpoint)
        print('[INFO] Resuming fixed-policy Stage 1 checkpoint {} at step {}, committed refinement steps {}'.format(
            opt.ckpt, resume_metadata['global_step'],
            [event['global_step'] for event in resume_metadata['stage1_fixed_policy'].get('events', [])]))
        del resume_metadata

    recovery_checkpoint = None
    if opt.stage1_recovery_checkpoint or opt.stage1_recovery_output:
        if not opt.stage1_recovery_checkpoint or not opt.stage1_recovery_output:
            parser.error('Recovery requires both --stage1_recovery_checkpoint and --stage1_recovery_output')
        from nerf.stage1_recovery import read_recovery_checkpoint, recovery_options
        recovery_path, recovery_output = opt.stage1_recovery_checkpoint, opt.stage1_recovery_output
        recovery_checkpoint = read_recovery_checkpoint(recovery_path)
        opt = recovery_options(opt, recovery_checkpoint, recovery_path, recovery_output)
        os.makedirs(opt.workspace, exist_ok=False)

    if opt.stage1_full_report:
        import os
        if opt.stage != 1 or not opt.stage0_checkpoint or not opt.mesh:
            parser.error('--stage1_full_report requires --stage 1, --stage0_checkpoint and --mesh')
        if opt.ckpt == 'scratch' and os.path.isdir(opt.workspace) and os.listdir(opt.workspace):
            parser.error('Use a new empty workspace for a scratch full Stage 1 comparison')

    if opt.refine_uv_resume_audit and (not opt.stage1_uv_joint or not opt.refine_multiround_resume):
        parser.error('--refine_uv_resume_audit requires UV PPO and a saved bootstrap or trajectory')
    if opt.refine_stop_after_round and (not opt.stage1_uv_joint or opt.refine_stop_after_round < 1 or
                                        opt.refine_stop_after_round >= opt.refine_multiround_horizon):
        parser.error('--refine_stop_after_round requires UV PPO and must be less than the horizon')
    if opt.stage1_uv_joint and not opt.refine_uv_short_eval and not repair_mode and (opt.stage != 1 or opt.refine_update_method != 'ppo' or not opt.refine_multiround or
                               not opt.refine_rl or opt.refine_mode != 'local' or opt.bound > 1 or opt.ind_dim != 0 or
                               opt.refine_ppo_bootstrap_steps < 1 or opt.stage1_short_compare or opt.ckpt != 'scratch' or
                               opt.stage1_uv_atlas_size < 2 or opt.refine_gradient_ema_warmup_steps != 0):
        parser.error('UV joint mode requires bounded single-cascade Stage 1 PPO bootstrap, local refinement, --ckpt scratch, no extra EMA warmup, atlas size >= 2')
    if opt.refine_ppo_episodes_per_update < 1 or opt.refine_ppo_episode_updates < 1:
        parser.error('PPO episode and update counts must be positive')
    if opt.refine_ppo_episode_updates > 1 and opt.refine_ppo_episodes_per_update == 1:
        parser.error('Multiple episode updates require --refine_ppo_episodes_per_update greater than one')
    if opt.refine_ppo_source_manifest and opt.refine_ppo_episodes_per_update < 2 and not opt.refine_uv_episode_compare:
        parser.error('--refine_ppo_source_manifest requires multi-episode PPO')
    if opt.refine_record_dataset_provenance and (not opt.stage1_uv_joint or opt.refine_multiround_resume or opt.refine_uv_short_eval):
        parser.error('--refine_record_dataset_provenance requires a new joint-UV bootstrap run')
    if opt.refine_ppo_episodes_per_update > 1 and (
            not opt.stage1_uv_joint or not opt.refine_fft_detail or
            opt.refine_fft_detail_window != 'paired_capacity' or not opt.refine_multiround_resume or
            opt.refine_uv_resume_audit or opt.refine_stop_after_round or
            opt.refine_multiround_rounds != opt.refine_multiround_horizon or opt.refine_uv_short_eval):
        parser.error('Multi-episode PPO requires paired_capacity UV training, a bootstrap or episode checkpoint, '
                     'and matching rounds and horizon without audit or controlled stop')
    if opt.refine_fft_detail_window != 'same_face' and not opt.refine_fft_detail:
        parser.error('Alternate --refine_fft_detail_window modes require --refine_fft_detail; evaluation follows the actor checkpoint')
    if opt.refine_fft_detail and (not opt.stage1_uv_joint or opt.refine_texture_observation != 'fft' or opt.refine_uv_short_eval):
        parser.error('--refine_fft_detail requires joint UV FFT PPO training; short evaluation reads the observation version from the actor')
    if opt.refine_texture_observation == 'fft':
        if (opt.refine_update_method != 'ppo' or opt.refine_policy != 'gnn' or opt.refine_action_mode != 'categorical'
                or opt.refine_candidate_mode != 'area' or opt.refine_candidate_fraction != .5
                or opt.lambda_image_grad != 0 or opt.lambda_texture_weighted_grad != 0
                or opt.refine_multiround_grad_weight != 0 or not 0 < opt.refine_fft_cutoff < math.sqrt(.5)):
            parser.error('FFT mode requires categorical GNN PPO, area 0.5, zero gradient losses/reward and a valid FFT cutoff')
    if opt.refine_loss_gradient_diagnostics and (opt.refine_loss_gradient_interval < 1 or opt.refine_loss_gradient_max_samples < 1):
        parser.error('Loss-gradient diagnostic interval and maximum samples must be positive')
    if opt.refine_ppo_baseline != 'critic' and opt.refine_update_method != 'ppo':
        parser.error('--refine_ppo_baseline leave_one_out requires PPO')
    if opt.refine_ppo_init_critic and opt.refine_ppo_baseline != 'critic':
        parser.error('--refine_ppo_init_critic cannot be used without a critic')
    if opt.refine_ppo_init_critic and opt.refine_update_method != 'ppo':
        parser.error('--refine_ppo_init_critic requires --refine_update_method ppo')

    if not math.isfinite(opt.lambda_image_grad) or opt.lambda_image_grad < 0:
        parser.error('--lambda_image_grad must be finite and nonnegative')
    if opt.lambda_image_grad > 0 and opt.stage != 1:
        parser.error('--lambda_image_grad requires --stage 1')
    if (not math.isfinite(opt.lambda_texture_weighted_grad) or opt.lambda_texture_weighted_grad < 0 or
            not math.isfinite(opt.texture_gradient_gain) or opt.texture_gradient_gain < 0 or
            not math.isfinite(opt.texture_gradient_weight_cap) or opt.texture_gradient_weight_cap < 1):
        parser.error('Texture-weighted gradient loss requires nonnegative finite coefficient/gain and cap >= 1')
    if opt.lambda_texture_weighted_grad > 0 and opt.stage != 1:
        parser.error('--lambda_texture_weighted_grad requires --stage 1')

    if not math.isfinite(opt.lambda_stage1_depth) or opt.lambda_stage1_depth < 0:
        parser.error('--lambda_stage1_depth must be finite and nonnegative')
    if opt.lambda_stage1_depth > 0 and (opt.stage != 1 or not opt.stage1_depth_manifest):
        parser.error('Stage 1 depth requires --stage 1 and --stage1_depth_manifest')
    if opt.refine_policy == 'gnn' and not opt.refine_multiround:
        parser.error('--refine_policy gnn requires --refine_multiround; evaluation loads the policy type from its checkpoint')

    opt.cuda_ray = True

    if opt.O:
        opt.fp16 = True
        opt.preload = True
        opt.mark_untrained = True
        opt.random_image_batch = True
        opt.mesh_visibility_culling = True
        opt.adaptive_num_rays = True
        opt.refine = True
    
    if opt.contract:
        # mark untrained is not very correct in contraction mode...
        opt.mark_untrained = False
    
    # best rendering quality at the sacrifice of mesh quality
    if opt.wo_smooth:
        opt.lambda_offsets = 0
        opt.lambda_lap = 0
        opt.lambda_normal = 0
    
    if opt.enable_sparse_depth:
        print(f'[WARN] disable random image batch when depth supervision is used!')
        opt.random_image_batch = False
    
    if opt.patch_size > 1:
        # assert opt.patch_size > 16, "patch_size should > 16 to run LPIPS loss."
        assert opt.num_rays % (opt.patch_size ** 2) == 0, "patch_size ** 2 should be dividable by num_rays."

    if opt.data_format == 'colmap':
        from nerf.colmap_provider import ColmapDataset as NeRFDataset
    elif opt.data_format == 'dtu':
        from nerf.dtu_provider import NeRFDataset
    else: # 'nerf
        from nerf.provider import NeRFDataset
    
    # convert ratio to steps
    opt.refine_steps = [int(round(x * opt.iters)) for x in opt.refine_steps_ratio]
    if opt.stage1_refine_at_steps is not None:
        if (opt.stage != 1 or len(set(opt.stage1_refine_at_steps)) != len(opt.stage1_refine_at_steps) or
                any(step < 1 or step >= opt.iters for step in opt.stage1_refine_at_steps)):
            parser.error('Stage 1 refinement steps must be unique and between 1 and iters-1')
        opt.refine_steps = sorted(opt.stage1_refine_at_steps)
    if opt.stage1_short_compare:
        from nerf.stage1_short_comparison import REFINEMENT_STEPS
        if (opt.stage != 1 or opt.iters != 6000 or tuple(opt.refine_steps) != REFINEMENT_STEPS or
                opt.train_split != 'train' or not opt.refine):
            parser.error('Short comparison requires Stage 1, train split, 6000 steps and refinement at 1000,1500,...,4500')
        if opt.refine_update_method == 'ppo':
            if (opt.refine_ppo_bootstrap_steps != 1000 or opt.refine_experiment_steps != 500 or
                    opt.refine_multiround_horizon != 2 or opt.refine_multiround_rounds != 2 or
                    opt.refine_ppo_epochs != 2 or opt.refine_face_budget != 750 or
                    opt.refine_gradient_ema_warmup_steps != 0):
                parser.error('Short PPO requires 1000 bootstrap steps, 500-step rounds, horizon/rounds/epochs 2, budget 750 and no extra EMA warmup')
        elif not opt.stage1_full_report:
            parser.error('Original and fixed-policy short runs require --stage1_full_report')
        elif opt.stage1_fixed_policy and (opt.stage1_policy_round_budget != 750 or opt.stage1_policy_total_budget != 6000 or
                                          opt.stage1_policy_start_step > 1000):
            parser.error('Short fixed policy requires round budget 750, total budget 6000 and start step <= 1000')

    seed_everything(opt.seed)

    asset_before_loading = None
    if (opt.refine_record_dataset_provenance and not opt.refine_multiround_resume) or repair_mode:
        from nerf.stage0_initialization import sha256_file
        asset_before_loading = {'stage0_sha256': sha256_file(opt.stage0_checkpoint),
                                'initial_mesh_sha256': sha256_file(opt.mesh)}
    model = NeRFNetwork(opt)
    
    # criterion = torch.nn.MSELoss(reduction='none')
    criterion = torch.nn.SmoothL1Loss(reduction='none')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if recovery_checkpoint is not None:
        from nerf.stage1_recovery import run_recovery_evaluation
        trainer = Trainer('ngp', opt, model, device=device, workspace=opt.workspace,
                          criterion=criterion, fp16=opt.fp16, use_checkpoint='scratch')
        trainer.metrics = [PSNRMeter(), SSIMMeter(), LPIPSMeter(device=device)]
        test_loader = NeRFDataset(opt, device=device, type='test').dataloader()
        run_recovery_evaluation(trainer, recovery_checkpoint, opt.stage1_recovery_checkpoint, test_loader)
        raise SystemExit(0)
    
    if opt.test:
        
        trainer = Trainer('ngp', opt, model, device=device, workspace=opt.workspace, criterion=criterion, fp16=opt.fp16, use_checkpoint=opt.ckpt)

        if opt.gui:
            gui = NeRFGUI(opt, trainer)
            gui.render()
        
        else:
            if not opt.test_no_video:
                test_loader = NeRFDataset(opt, device=device, type='test').dataloader()

                if test_loader.has_gt:
                    trainer.metrics = [PSNRMeter(), SSIMMeter(), LPIPSMeter(device=device)] # set up metrics
                    trainer.evaluate(test_loader) # blender has gt, so evaluate it.

                trainer.test(test_loader, write_video=True) # test and save video
            
            if not opt.test_no_mesh:
                if opt.stage == 1:
                    trainer.export_stage1(resolution=opt.texture_size)
                else:
                    # need train loader to get camera poses for visibility test
                    if opt.mesh_visibility_culling:
                        train_loader = NeRFDataset(opt, device=device, type=opt.train_split).dataloader()
                    trainer.save_mesh(resolution=opt.mcubes_reso, decimate_target=opt.decimate_target, dataset=train_loader._data if opt.mesh_visibility_culling else None)
        
    else:
        
        optimizer = lambda model: torch.optim.Adam(model.get_params(opt.lr), eps=1e-15)

        source_before_loading = None
        if (opt.refine_record_dataset_provenance and not opt.refine_multiround_resume) or repair_mode:
            from nerf.refinement_uv_sources import dataset_provenance
            source_before_loading = dataset_provenance(opt, opt.path)
        train_loader = NeRFDataset(opt, device=device, type=opt.train_split).dataloader()

        max_epoch = np.ceil(opt.iters / len(train_loader)).astype(np.int32)
        save_interval = max(1, max_epoch // 50) # save ~50 times during the training
        eval_interval = max(1, max_epoch // 10)
        print(f'[INFO] max_epoch {max_epoch}, eval every {eval_interval}, save every {save_interval}.')

        if opt.ind_dim > 0:
            assert len(train_loader) < opt.ind_num, f"[ERROR] dataset too many frames: {len(train_loader)}, please increase --ind_num to at least this number!"

        # colmap can estimate a more compact AABB
        if opt.data_format == 'colmap':
            model.update_aabb(train_loader._data.pts_aabb)

        # scheduler = lambda optimizer: optim.lr_scheduler.MultiStepLR(optimizer, milestones=[opt.iters // 2, opt.iters * 3 // 4, opt.iters * 9 // 10], gamma=0.33)
        scheduler = lambda optimizer: optim.lr_scheduler.LambdaLR(optimizer, lambda iter: 0.1 ** min(iter / opt.iters, 1))

        trainer = Trainer('ngp', opt, model, device=device, workspace=opt.workspace, optimizer=optimizer, criterion=criterion, ema_decay=0.95 if opt.stage == 0 else None, fp16=opt.fp16, lr_scheduler=scheduler, scheduler_update_every_step=True, use_checkpoint=opt.ckpt, eval_interval=eval_interval, save_interval=save_interval)
        if asset_before_loading is not None:
            current_assets = {'stage0_sha256': sha256_file(opt.stage0_checkpoint), 'initial_mesh_sha256': sha256_file(opt.mesh)}
            if (current_assets != asset_before_loading or
                    (getattr(trainer, 'stage0_initialization', None) or {}).get('sha256') != asset_before_loading['stage0_sha256']):
                raise ValueError('Stage 0 checkpoint or initial mesh changed during model loading')
            trainer._asset_provenance_on_load = asset_before_loading
        if opt.stage1_uv_joint and not opt.refine_uv_short_eval and not opt.refine_multiround_resume and not repair_mode:
            from nerf.uv_refinement import initialize_uv_joint
            trainer.uv_joint_initialization = initialize_uv_joint(trainer.model, opt.stage1_uv_atlas_size)
            trainer.optimizer = trainer.optimizer_fn(trainer.model)
            trainer.lr_scheduler = trainer.lr_scheduler_fn(trainer.optimizer)
            trainer.log('[INFO] UV joint initialization: {}'.format(trainer.uv_joint_initialization))
        if opt.stage1_short_compare and trainer.global_step > 0:
            # A milestone checkpoint can be inside an epoch; continue from its
            # global sample index rather than dropping the remainder.
            max_epoch = trainer.epoch + int(np.ceil(max(opt.iters - trainer.global_step, 0) / len(train_loader)))

        if opt.gui:
            gui = NeRFGUI(opt, trainer, train_loader)
            gui.render()
        
        else:
            valid_loader = NeRFDataset(opt, device=device, type='val').dataloader()
            if source_before_loading is not None:
                if dataset_provenance(opt, opt.path) != source_before_loading:
                    raise ValueError('Train/validation dataset files changed while loading')
                trainer._dataset_provenance_on_load = source_before_loading

            if repair_mode:
                from nerf.refinement_uv_bootstrap_repair import run_bootstrap_repair
                run_bootstrap_repair(trainer, valid_loader._data, opt.uv_bootstrap_repair_input,
                                     opt.uv_bootstrap_repair_output, opt.uv_bootstrap_repair_views,
                                     expected_input_sha256=repair_input_hash)
                raise SystemExit(0)

            if opt.refine_uv_short_eval:
                from nerf.refinement_uv_evaluation import run_uv_comparison
                if opt.refine_uv_atlas_compare:
                    from nerf.refinement_uv_atlas_comparison import run_atlas_comparison
                    run_atlas_comparison(trainer, train_loader._data, valid_loader._data, fft_eval_bootstrap,
                                         started_at=atlas_started)
                else:
                    test_data = (NeRFDataset(opt, device=device, type='test').dataloader()._data
                                 if opt.refine_uv_alternation_compare else None)
                    run_uv_comparison(trainer, train_loader._data, valid_loader._data, fft_eval_bootstrap,
                                      alternation_test_data=test_data)
                raise SystemExit(0)

            if opt.refine_fft_short_eval:
                from nerf.refinement_fft_evaluation import run_fft_comparison
                run_fft_comparison(trainer, train_loader._data, valid_loader._data, fft_eval_bootstrap)
                raise SystemExit(0)

            if opt.refine_experiment_steps:
                if getattr(opt, 'refine_ppo_bootstrap_steps', 0):
                    from nerf.refinement_ppo_bootstrap import run_ppo_bootstrap
                    run_ppo_bootstrap(trainer, train_loader._data, valid_loader._data)
                    raise SystemExit(0)
                from nerf.refinement_experiment import run_refinement_experiment
                run_refinement_experiment(trainer, train_loader._data, valid_loader._data)
                raise SystemExit(0)

            trainer.metrics = [PSNRMeter(),]
            trainer.train(train_loader, valid_loader, max_epoch)
            if opt.stage1_full_report and trainer.fixed_stage1_policy is not None and not trainer.fixed_stage1_policy.events:
                raise RuntimeError('Training ended without any fixed-policy refinement event; check its start step and refinement schedule')
            
            # last validation
            trainer.metrics = [PSNRMeter(), SSIMMeter(), LPIPSMeter(device=device)]
            trainer.evaluate(valid_loader)

            if opt.stage1_short_compare:
                import json
                from nerf.stage0_initialization import sha256_file
                from nerf.stage1_short_comparison import INSPIRATION, REFINEMENT_STEPS, PER_ROUND_BUDGET, TOTAL_BUDGET
                if [event['global_step'] for event in trainer.short_refinement_events] != list(REFINEMENT_STEPS):
                    raise ValueError('Short comparison refinement history does not match the requested schedule')
                if trainer.fixed_stage1_policy is not None and (
                        any(event['actual_added_faces'] > PER_ROUND_BUDGET for event in trainer.short_refinement_events) or
                        sum(event['actual_added_faces'] for event in trainer.short_refinement_events) > TOTAL_BUDGET):
                    raise ValueError('Short fixed-policy refinement exceeded its actual added-face budget')
                report = {'method': 'fixed_gnn' if trainer.fixed_stage1_policy is not None else 'original',
                          'description': INSPIRATION, 'training_steps': trainer.global_step,
                          'stage0_checkpoint': os.path.abspath(opt.stage0_checkpoint),
                          'stage0_sha256': sha256_file(opt.stage0_checkpoint),
                          'initial_mesh': os.path.abspath(opt.mesh), 'initial_mesh_sha256': sha256_file(opt.mesh),
                          'checkpoint': os.path.join(trainer.ckpt_path, trainer.stats['checkpoints'][-1]),
                          'validation_image_count': len(valid_loader._data.poses),
                          'validation_metrics': trainer.last_evaluation_metrics,
                          'metric_definition': 'mean per-image PSNR, torchmetrics SSIM and VGG LPIPS; white background; validation split',
                          'faces': len(trainer.model.triangles), 'vertices': len(trainer.model.vertices),
                          'training_seconds': trainer.training_seconds,
                          'refinement_seconds': trainer.short_refinement_seconds,
                          'policy_seconds': trainer.short_refinement_seconds if trainer.fixed_stage1_policy is not None else 0.,
                          'policy_timing_definition': 'whole selection, topology update and event logging, not policy forward alone',
                          'refinement_events': trainer.short_refinement_events,
                          'fixed_policy': trainer.fixed_stage1_policy.identity if trainer.fixed_stage1_policy is not None else None,
                          'configuration': vars(opt), 'training_sample_order': 'shared seeded 6000-index sequence'}
                with open(os.path.join(opt.workspace, 'short_stage1_report.json'), 'w') as output:
                    json.dump(report, output, indent=2, allow_nan=False)
                trainer.log('[INFO] Short comparison report saved; test split was not used')
                raise SystemExit(0)

            # also test
            test_loader = NeRFDataset(opt, device=device, type='test').dataloader()
            
            if test_loader.has_gt:
                trainer.evaluate(test_loader) # blender has gt, so evaluate it.
                test_metrics = getattr(trainer, 'last_evaluation_metrics', None)
            
            trainer.test(test_loader, write_video=True) # test and save video
            
            if opt.stage == 1:
                trainer.export_stage1(resolution=opt.texture_size)
                if opt.stage1_full_report:
                    import json
                    from nerf.stage0_initialization import sha256_file
                    summary = {'stage0_checkpoint': os.path.abspath(opt.stage0_checkpoint),
                               'stage0_sha256': sha256_file(opt.stage0_checkpoint),
                               'initial_mesh': os.path.abspath(opt.mesh), 'initial_mesh_sha256': sha256_file(opt.mesh),
                               'final_checkpoint': os.path.join(trainer.ckpt_path, trainer.stats['checkpoints'][-1]),
                               'mesh': os.path.join(opt.workspace, 'mesh_stage1', 'mesh_0.obj'),
                               'textures': [os.path.join(opt.workspace, 'mesh_stage1', 'feat{}_0.png'.format(i)) for i in (0, 1)],
                               'faces': len(trainer.model.triangles), 'vertices': len(trainer.model.vertices),
                               'training_seconds': trainer.training_seconds, 'training_steps': trainer.global_step,
                               'test_image_count': len(test_loader._data.poses),
                               'test_metrics': test_metrics if test_loader.has_gt else None,
                               'metric_definition': 'mean per-image PSNR, torchmetrics SSIM, VGG LPIPS; model render on white background, color_space as configured',
                               'configuration': vars(opt),
                               'fixed_policy': trainer.fixed_stage1_policy.identity if trainer.fixed_stage1_policy is not None else None,
                               'early_mesh_experiment': trainer.fixed_stage1_policy.allow_early_mesh if trainer.fixed_stage1_policy is not None else False,
                               'refinement_events': trainer.fixed_stage1_policy.events if trainer.fixed_stage1_policy is not None else None}
                    with open(os.path.join(opt.workspace, 'stage1_comparison_report.json'), 'w') as output:
                        json.dump(summary, output, indent=2, allow_nan=False)
            else:
                trainer.save_mesh(resolution=opt.mcubes_reso, decimate_target=opt.decimate_target, dataset=train_loader._data if opt.mesh_visibility_culling else None)
