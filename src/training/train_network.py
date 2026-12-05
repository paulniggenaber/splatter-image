import glob
import hydra
import os
# Time module, used to measure the training speed for the log.
# ======================================================================
import time
# ======================================================================
import wandb

import numpy as np
import torch
from torch.utils.data import DataLoader

from lightning.fabric import Fabric

from ema_pytorch import EMA
from omegaconf import DictConfig, OmegaConf

from utils.general_utils import safe_state
from utils.loss_utils import l1_loss, l2_loss
import lpips as lpips_lib

# project: this file and eval.py were moved from the repository root into src/ (run with
# python -m src.training.train_network from the root); import path and config path follow.
from src.evaluation.eval import evaluate_dataset
from gaussian_renderer import render_predicted
# Import symmetry on/off check, plane loss and plane errors for training.
# ======================================================================
from scene.gaussian_predictor import GaussianSplatPredictor, symmetry_enabled
from scene.symmetry import plane_loss, plane_errors
# ======================================================================
from datasets.dataset_factory import get_dataset


@hydra.main(version_base=None, config_path='../../configs', config_name="default_config")   # project: was 'configs' (file moved)
def main(cfg: DictConfig):

    torch.set_float32_matmul_precision('high')
    if cfg.general.mixed_precision:
        fabric = Fabric(accelerator="cuda", devices=cfg.general.num_devices, strategy="ddp",
                        precision="16-mixed")
    else:
        fabric = Fabric(accelerator="cuda", devices=cfg.general.num_devices, strategy="ddp")
    fabric.launch()

    if fabric.is_global_zero:
        vis_dir = os.getcwd()

        dict_cfg = OmegaConf.to_container(
            cfg, resolve=True, throw_on_missing=True
        )

        if os.path.isdir(os.path.join(vis_dir, "wandb")):
            run_name_path = glob.glob(os.path.join(vis_dir, "wandb", "latest-run", "run-*"))[0]
            print("Got run name path {}".format(run_name_path))
            run_id = os.path.basename(run_name_path).split("run-")[1].split(".wandb")[0]
            print("Resuming run with id {}".format(run_id))
            wandb_run = wandb.init(project=cfg.wandb.project, resume=True,
                            id = run_id, config=dict_cfg)

        else:
            wandb_run = wandb.init(project=cfg.wandb.project, reinit=True,
                            config=dict_cfg)

    first_iter = 0
    device = safe_state(cfg)

    gaussian_predictor = GaussianSplatPredictor(cfg)
    gaussian_predictor = gaussian_predictor.to(memory_format=torch.channels_last)

    # Optimizer groups: the new symmetry heads get their own learning rate.
    # ======================================================================
    use_symmetry = symmetry_enabled(cfg)

    l = []
    if cfg.model.network_with_offset and use_symmetry:
        # The two symmetry heads start from scratch, so they get their own
        # (higher) learning rate. Everything else trains at base_lr.
        is_head = lambda n: n.startswith("sym_head") or n.startswith("plane_head") or n.startswith("plane_net")
        named = list(gaussian_predictor.network_with_offset.named_parameters())
        l.append({'params': [p for n, p in named if not is_head(n)],
         'lr': cfg.opt.base_lr})
        l.append({'params': [p for n, p in named if is_head(n)],
         'lr': cfg.opt.sym_lr})
    elif cfg.model.network_with_offset:
        l.append({'params': gaussian_predictor.network_with_offset.parameters(),
    # ======================================================================
         'lr': cfg.opt.base_lr})
    if cfg.model.network_without_offset:
        l.append({'params': gaussian_predictor.network_wo_offset.parameters(), 
         'lr': cfg.opt.base_lr})
    optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15, 
                                 betas=cfg.opt.betas)

    # Resuming training
    if fabric.is_global_zero:
        if os.path.isfile(os.path.join(vis_dir, "model_latest.pth")):
            print('Loading an existing model from ', os.path.join(vis_dir, "model_latest.pth"))
            checkpoint = torch.load(os.path.join(vis_dir, "model_latest.pth"),
                                    map_location=device) 
            try:
                gaussian_predictor.load_state_dict(checkpoint["model_state_dict"])
            except RuntimeError:
                gaussian_predictor.load_state_dict(checkpoint["model_state_dict"],
                                                strict=False)
                print("Warning, model mismatch - was this expected?")
            first_iter = checkpoint["iteration"]
            # On resume, also restore the Adam optimizer state from the checkpoint.
            # ======================================================================
            best_PSNR = checkpoint["best_PSNR"]
            # Also continue with the saved optimizer state. Without it Adam starts
            # cold after every resubmitted job, which disturbs the weights for a while.
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                print("Restored the optimizer state")
            except (KeyError, ValueError) as e:
                print("Could not restore the optimizer state, starting it fresh:", e)
            # ======================================================================
            print('Loaded model')
        # Resuming from checkpoint
        elif cfg.opt.pretrained_ckpt is not None:
            pretrained_ckpt_dir = os.path.join(cfg.opt.pretrained_ckpt, "model_latest.pth")
            checkpoint = torch.load(pretrained_ckpt_dir,
                                    map_location=device) 
            try:
                gaussian_predictor.load_state_dict(checkpoint["model_state_dict"])
            except RuntimeError:
                gaussian_predictor.load_state_dict(checkpoint["model_state_dict"],
                                                strict=False)
            # Fine-tuning from a pretrained model: optionally reset best PSNR to zero.
            # ======================================================================
            best_PSNR = checkpoint.get("best_PSNR", 0.0)
            if cfg.opt.get("reset_best_psnr", True):
                best_PSNR = 0.0
            # ======================================================================
            print('Loaded model from a pretrained checkpoint')
        else:
            best_PSNR = 0.0

    if cfg.opt.ema.use and fabric.is_global_zero:
        ema = EMA(gaussian_predictor, 
                  beta=cfg.opt.ema.beta,
                  update_every=cfg.opt.ema.update_every,
                  update_after_step=cfg.opt.ema.update_after_step)
        ema = fabric.to_device(ema)

    if cfg.opt.loss == "l2":
        loss_fn = l2_loss
    elif cfg.opt.loss == "l1":
        loss_fn = l1_loss

    if cfg.opt.lambda_lpips != 0:
        lpips_fn = fabric.to_device(lpips_lib.LPIPS(net='vgg'))
    lambda_lpips = cfg.opt.lambda_lpips
    lambda_l12 = 1.0 - lambda_lpips

    bg_color = [1, 1, 1] if cfg.data.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32)
    background = fabric.to_device(background)

    if cfg.data.category in ["nmr", "objaverse"]:
        num_workers = 12
        persistent_workers = True
    else:
        num_workers = 0
        persistent_workers = False

    dataset = get_dataset(cfg, "train")
    dataloader = DataLoader(dataset, 
                            batch_size=cfg.opt.batch_size,
                            shuffle=True,
                            num_workers=num_workers,
                            persistent_workers=persistent_workers)

    val_dataset = get_dataset(cfg, "val")
    val_dataloader = DataLoader(val_dataset, 
                                batch_size=1,
                                shuffle=False,
                                num_workers=1,
                                persistent_workers=True,
                                pin_memory=True)

    test_dataset = get_dataset(cfg, "vis")
    test_dataloader = DataLoader(test_dataset, 
                                 batch_size=1,
                                 shuffle=True)
    
    # distribute model and training dataset
    gaussian_predictor, optimizer = fabric.setup(
        gaussian_predictor, optimizer
    )
    # Move the restored Adam optimizer state onto the GPU, next to parameters.
    # ======================================================================
    # A restored Adam state was loaded while the model was still on the CPU. Move it
    # to the GPU, next to its parameters (found when testing resume: "two devices").
    for group in optimizer.param_groups:
        for p in group["params"]:
            for key, value in optimizer.state.get(p, {}).items():
                if torch.is_tensor(value):
                    optimizer.state[p][key] = value.to(p.device)
    # ======================================================================
    dataloader = fabric.setup_dataloaders(dataloader)
    
    gaussian_predictor.train()

    print("Beginning training")
    first_iter += 1
    iteration = first_iter
    # State for the compact log line and the plane-angle running mean.
    # ======================================================================
    last_log_time = None
    plane_angle_ema = None   # running mean of the predicted plane angle error (for plane_gate_deg)
    # ======================================================================

    for num_epoch in range((cfg.opt.iterations + 1 - first_iter)// len(dataloader) + 1):
        dataloader.sampler.set_epoch(num_epoch)        

        for data in dataloader:
            iteration += 1

            print("starting iteration {} on process {}".format(iteration, fabric.global_rank))

            # =============== Prepare input ================
            rot_transform_quats = data["source_cv2wT_quat"][:, :cfg.data.input_images]

            if cfg.data.category == "hydrants" or cfg.data.category == "teddybears":
                focals_pixels_pred = data["focals_pixels"][:, :cfg.data.input_images, ...]
                input_images = torch.cat([data["gt_images"][:, :cfg.data.input_images, ...],
                                data["origin_distances"][:, :cfg.data.input_images, ...]],
                                dim=2)
            else:
                focals_pixels_pred = None
                input_images = data["gt_images"][:, :cfg.data.input_images, ...]

            # Warm-up: use the true mirror plane until the plane head is accurate.
            # ======================================================================
            sym_kwargs = {}
            gate = float(cfg.model.symmetry.get("plane_gate_deg", 0.0)) if use_symmetry else 0.0
            plane_not_ready = gate > 0 and (plane_angle_ema is None or plane_angle_ema > gate)
            if use_symmetry and (iteration <= cfg.model.symmetry.gt_plane_iters or plane_not_ready):
                # warm-up: mirror with the TRUE plane, so the twins are correct from
                # step one while the plane head learns from the plane loss alone
                sym_kwargs["sym_plane_override"] = data["sym_plane"]

            # ======================================================================
            gaussian_splats = gaussian_predictor(input_images,
                                                data["view_to_world_transforms"][:, :cfg.data.input_images, ...],
                                                rot_transform_quats,
                                                # Pass the symmetry keyword arguments (e.g. true plane) into the model.
                                                # ======================================================================
                                                focals_pixels_pred,
                                                **sym_kwargs)
                                                # ======================================================================


            if cfg.data.category == "hydrants" or cfg.data.category == "teddybears":
                # regularize very big gaussians
                if len(torch.where(gaussian_splats["scaling"] > 20)[0]) > 0:
                    big_gaussian_reg_loss = torch.mean(
                        gaussian_splats["scaling"][torch.where(gaussian_splats["scaling"] > 20)] * 0.1)
                    print('Regularising {} big Gaussians on iteration {}'.format(
                        len(torch.where(gaussian_splats["scaling"] > 20)[0]), iteration))
                else:
                    big_gaussian_reg_loss = 0.0
                # regularize very small Gaussians
                if len(torch.where(gaussian_splats["scaling"] < 1e-5)[0]) > 0:
                    small_gaussian_reg_loss = torch.mean(
                        -torch.log(gaussian_splats["scaling"][torch.where(gaussian_splats["scaling"] < 1e-5)]) * 0.1)
                    print('Regularising {} small Gaussians on iteration {}'.format(
                        len(torch.where(gaussian_splats["scaling"] < 1e-5)[0]), iteration))
                else:
                    small_gaussian_reg_loss = 0.0
            # Render
            l12_loss_sum = 0.0
            lpips_loss_sum = 0.0
            rendered_images = []
            gt_images = []
            for b_idx in range(data["gt_images"].shape[0]):
                # image at index 0 is training, remaining images are targets
                # Rendering is done sequentially because gaussian rasterization code
                # does not support batching
                gaussian_splat_batch = {k: v[b_idx].contiguous() for k, v in gaussian_splats.items()}
                for r_idx in range(cfg.data.input_images, data["gt_images"].shape[1]):
                    if "focals_pixels" in data.keys():
                        focals_pixels_render = data["focals_pixels"][b_idx, r_idx].cpu()
                    else:
                        focals_pixels_render = None
                    image = render_predicted(gaussian_splat_batch, 
                                        data["world_view_transforms"][b_idx, r_idx],
                                        data["full_proj_transforms"][b_idx, r_idx],
                                        data["camera_centers"][b_idx, r_idx],
                                        background,
                                        cfg,
                                        focals_pixels=focals_pixels_render)["render"]
                    # Put in a list for a later loss computation
                    rendered_images.append(image)
                    gt_image = data["gt_images"][b_idx, r_idx]
                    gt_images.append(gt_image)
            rendered_images = torch.stack(rendered_images, dim=0)
            gt_images = torch.stack(gt_images, dim=0)
            # Loss computation
            l12_loss_sum = loss_fn(rendered_images, gt_images) 
            if cfg.opt.lambda_lpips != 0:
                lpips_loss_sum = torch.mean(
                    lpips_fn(rendered_images * 2 - 1, gt_images * 2 - 1),
                    )

            total_loss = l12_loss_sum * lambda_l12 + lpips_loss_sum * lambda_lpips
            if cfg.data.category == "hydrants" or cfg.data.category == "teddybears":
                total_loss = total_loss + big_gaussian_reg_loss + small_gaussian_reg_loss

            # Add the plane loss, weighted by lambda_plane, to the total loss.
            # ======================================================================
            if use_symmetry:
                # teach the plane head where the true mirror plane is
                plane_loss_value = plane_loss(gaussian_splats["sym_plane"], data["sym_plane"])
                with torch.no_grad():   # running mean of the plane angle error, for the gate
                    a_now, _ = plane_errors(gaussian_splats["sym_plane"], data["sym_plane"])
                    plane_angle_ema = a_now if plane_angle_ema is None else 0.98 * plane_angle_ema + 0.02 * a_now
                total_loss = total_loss + cfg.opt.lambda_plane * plane_loss_value

            # ======================================================================
            assert not total_loss.isnan(), "Found NaN loss!"
            print("finished forward {} on process {}".format(iteration, fabric.global_rank))
            fabric.backward(total_loss)

            # ============ Optimization ===============
            optimizer.step()
            optimizer.zero_grad()
            print("finished opt {} on process {}".format(iteration, fabric.global_rank))

            if cfg.opt.ema.use and fabric.is_global_zero:
                ema.update()

            print("finished iteration {} on process {}".format(iteration, fabric.global_rank))

            gaussian_predictor.eval()

            # ========= Logging =============
            with torch.no_grad():
                # Every 50 steps: one compact log line, symmetry values sent to wandb.
                # ======================================================================
                if iteration % 50 == 0 and fabric.is_global_zero:
                    # one compact line every 50 steps: loss and speed
                    now = time.time()
                    msg = "[it {}] loss {:.5f} l12 {:.5f}".format(iteration, total_loss.item(), l12_loss_sum.item())
                    if last_log_time is not None:
                        msg += " | {:.3f} s/it".format((now - last_log_time) / 50)
                    if torch.cuda.is_available():
                        msg += " | GPU mem {:.1f} GB".format(torch.cuda.max_memory_allocated() / 1e9)
                    if use_symmetry:
                        angle_err, offset_err = plane_errors(gaussian_splats["sym_plane"], data["sym_plane"])
                        msg += " | plane loss {:.4f} angle err {:.1f} deg offset err {:.3f} | switch mean {:.3f}".format(
                            plane_loss_value.item(), angle_err, offset_err,
                            gaussian_splats["sym_switch"].mean().item())
                        if "sym_keep_far" in gaussian_splats:
                            msg += " | far keep {:.3f}".format(gaussian_splats["sym_keep_far"].mean().item())
                    print(msg, flush=True)
                    last_log_time = now

                if iteration % cfg.logging.loss_log == 0 and fabric.is_global_zero:
                    wandb.log({"training_loss": np.log10(total_loss.item() + 1e-8)}, step=iteration)
                    if use_symmetry:
                        angle_err, offset_err = plane_errors(gaussian_splats["sym_plane"], data["sym_plane"])
                        wandb.log({"sym_plane_loss": plane_loss_value.item(),
                                   "sym_plane_angle_err_deg": angle_err,
                                   "sym_plane_offset_err": offset_err,
                                   "sym_switch_mean": gaussian_splats["sym_switch"].mean().item(),
                                   "sym_uses_true_plane": float("sym_plane_override" in sym_kwargs)},
                                  step=iteration)
                # ======================================================================
                    if cfg.opt.lambda_lpips != 0:
                        wandb.log({"training_l12_loss": np.log10(l12_loss_sum.item() + 1e-8)}, step=iteration)
                        wandb.log({"training_lpips_loss": np.log10(lpips_loss_sum.item() + 1e-8)}, step=iteration)
                    if cfg.data.category == "hydrants" or cfg.data.category == "teddybears":
                        if type(big_gaussian_reg_loss) == float:
                            brl_for_log = big_gaussian_reg_loss
                        else:
                            brl_for_log = big_gaussian_reg_loss.item()
                        if type(small_gaussian_reg_loss) == float:
                            srl_for_log = small_gaussian_reg_loss
                        else:
                            srl_for_log = small_gaussian_reg_loss.item()
                        wandb.log({"reg_loss_big": np.log10(brl_for_log + 1e-8)}, step=iteration)
                        wandb.log({"reg_loss_small": np.log10(srl_for_log + 1e-8)}, step=iteration)

                if (iteration % cfg.logging.render_log == 0 or iteration == 1) and fabric.is_global_zero:
                    wandb.log({"render": wandb.Image(image.clamp(0.0, 1.0).permute(1, 2, 0).detach().cpu().numpy())}, step=iteration)
                    wandb.log({"gt": wandb.Image(gt_image.permute(1, 2, 0).detach().cpu().numpy())}, step=iteration)
                if (iteration % cfg.logging.loop_log == 0 or iteration == 1) and fabric.is_global_zero:
                    # torch.cuda.empty_cache()
                    try:
                        vis_data = next(test_iterator)
                    except UnboundLocalError:
                        test_iterator = iter(test_dataloader)
                        vis_data = next(test_iterator)
                    except StopIteration or UnboundLocalError:
                        test_iterator = iter(test_dataloader)
                        vis_data = next(test_iterator)

                    vis_data = {k: fabric.to_device(v) for k, v in vis_data.items()}

                    rot_transform_quats = vis_data["source_cv2wT_quat"][:, :cfg.data.input_images]

                    if cfg.data.category == "hydrants" or cfg.data.category == "teddybears":
                        focals_pixels_pred = vis_data["focals_pixels"][:, :cfg.data.input_images, ...]
                        input_images = torch.cat([vis_data["gt_images"][:, :cfg.data.input_images, ...],
                                                vis_data["origin_distances"][:, :cfg.data.input_images, ...]],
                                                dim=2)
                    else:
                        focals_pixels_pred = None
                        input_images = vis_data["gt_images"][:, :cfg.data.input_images, ...]

                    gaussian_splats_vis = gaussian_predictor(input_images,
                                                        vis_data["view_to_world_transforms"][:, :cfg.data.input_images, ...],
                                                        rot_transform_quats,
                                                        focals_pixels_pred)

                    test_loop = []
                    test_loop_gt = []
                    for r_idx in range(vis_data["gt_images"].shape[1]):
                        # We don't change the input or output of the network, just the rendering cameras
                        if "focals_pixels" in vis_data.keys():
                            focals_pixels_render = vis_data["focals_pixels"][0, r_idx]
                        else:
                            focals_pixels_render = None
                        test_image = render_predicted({k: v[0].contiguous() for k, v in gaussian_splats_vis.items()}, 
                                            vis_data["world_view_transforms"][0, r_idx], 
                                            vis_data["full_proj_transforms"][0, r_idx], 
                                            vis_data["camera_centers"][0, r_idx],
                                            background,
                                            cfg,
                                            focals_pixels=focals_pixels_render)["render"]
                        test_loop_gt.append((np.clip(vis_data["gt_images"][0, r_idx].detach().cpu().numpy(), 0, 1)*255).astype(np.uint8))
                        test_loop.append((np.clip(test_image.detach().cpu().numpy(), 0, 1)*255).astype(np.uint8))
        
                    wandb.log({"rot": wandb.Video(np.asarray(test_loop), fps=20, format="mp4")},
                        step=iteration)
                    wandb.log({"rot_gt": wandb.Video(np.asarray(test_loop_gt), fps=20, format="mp4")},
                        step=iteration)

            fnames_to_save = []
            # Find out which models to save
            if (iteration + 1) % cfg.logging.ckpt_iterations == 0 and fabric.is_global_zero:
                fnames_to_save.append("model_latest.pth")
            if (iteration + 1) % cfg.logging.val_log == 0 and fabric.is_global_zero:
                torch.cuda.empty_cache()
                print("\n[ITER {}] Validating".format(iteration + 1))
                if cfg.opt.ema.use:
                    scores = evaluate_dataset(
                        ema, 
                        val_dataloader, 
                        device=device,
                        model_cfg=cfg)
                else:
                    scores = evaluate_dataset(
                        gaussian_predictor, 
                        val_dataloader, 
                        device=device,
                        model_cfg=cfg)
                wandb.log(scores, step=iteration+1)
                # save models - if the newest psnr is better than the best one,
                # overwrite best_model. Always overwrite the latest model. 
                if scores["PSNR_novel"] > best_PSNR:
                    # Save model_best.pth only if logging.save_best is set (disk quota).
                    # ======================================================================
                    if cfg.logging.get("save_best", False):
                        # off by default: eval.py and resuming only use model_latest.pth,
                        # and every copy costs 0.68 GB of the 50 GB quota
                        fnames_to_save.append("model_best.pth")
                    # ======================================================================
                    best_PSNR = scores["PSNR_novel"]
                    print("\n[ITER {}] Saving new best checkpoint PSNR:{:.2f}".format(
                        iteration + 1, best_PSNR))
                torch.cuda.empty_cache()

            # ============ Model saving =================
            for fname_to_save in fnames_to_save:
                ckpt_save_dict = {
                                "iteration": iteration,
                                "optimizer_state_dict": optimizer.state_dict(),
                                "loss": total_loss.item(),
                                "best_PSNR": best_PSNR
                                }
                if cfg.opt.ema.use:
                    ckpt_save_dict["model_state_dict"] = ema.ema_model.state_dict()                  
                else:
                    ckpt_save_dict["model_state_dict"] = gaussian_predictor.state_dict() 
                # Atomic checkpoint save: write a temporary file, then replace the old.
                # ======================================================================
                # write to a temporary file first, then swap it in: if the disk is full
                # the save fails, but the previous checkpoint stays intact
                final_path = os.path.join(vis_dir, fname_to_save)
                tmp_path = final_path + ".tmp"
                try:
                    torch.save(ckpt_save_dict, tmp_path)
                    os.replace(tmp_path, final_path)
                except (OSError, RuntimeError) as e:
                    print("Checkpoint {} NOT saved ({}); the previous one is kept".format(fname_to_save, e), flush=True)
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                # ======================================================================

            gaussian_predictor.train()

    wandb_run.finish()

if __name__ == "__main__":
    main()