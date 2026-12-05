# project: moved from the repository root into src/evaluation/; run from the root with
# python -m src.evaluation.eval <dataset> (see README.md).
import argparse
import json
import os
import sys
import tqdm
from omegaconf import OmegaConf

from huggingface_hub import hf_hub_download

import lpips as lpips_lib

import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader

from gaussian_renderer import render_predicted
from scene.gaussian_predictor import GaussianSplatPredictor
from datasets.dataset_factory import get_dataset
from utils.loss_utils import ssim as ssim_fn
# project (symmetry): mirroring helpers; _mean is a NaN-safe mean for the side scores
from scene.symmetry import symmetrize_posthoc, is_hidden_side_camera

def _mean(values):
    return sum(values) / len(values) if len(values) > 0 else float("nan")

class Metricator():
    def __init__(self, device):
        self.lpips_net = lpips_lib.LPIPS(net='vgg').to(device)
    def compute_metrics(self, image, target):
        lpips = self.lpips_net( image.unsqueeze(0) * 2 - 1, target.unsqueeze(0) * 2 - 1).item()
        psnr = -10 * torch.log10(torch.mean((image - target) ** 2, dim=[0, 1, 2])).item()
        ssim = ssim_fn(image, target).item()
        return psnr, ssim, lpips

@torch.no_grad()
# project: new arguments sym_mode and per_view_path (see the docstring)
def evaluate_dataset(model, dataloader, device, model_cfg, save_vis=0, out_folder=None,
                     sym_mode="model", per_view_path=None):
    """
    Runs evaluation on the dataset passed in the dataloader.
    Computes, prints and saves PSNR, SSIM, LPIPS.
    Args:
        save_vis: how many examples will have visualisations saved
        sym_mode: how symmetry is used (needs "sym_plane" in the data, i.e. SRN):
            "model"        the model as it is (default). A symmetry model mirrors
                           with its own predicted plane.
            "oracle"       a symmetry model mirrors with the TRUE plane.
            "oracle_on"    as "oracle", and the switch is forced to 1.
            "twins_off"    a symmetry model with the switch forced to 0 (no twins).
            "colour_off"   a symmetry model without the twins' colour correction.
            "twin_all"     training-free: every Gaussian of any model gets a twin
                           across the TRUE plane.
            "replace_far"  training-free: keep the Gaussians on the camera's side
                           of the TRUE plane, build the other half by mirroring.
        per_view_path: if set, mean PSNR per view index is written to this file.

    If the data has "sym_plane", scores are also reported separately for
    near-side views (camera on the same side of the mirror plane as the input
    camera) and hidden-side views (camera on the other side).
    """

    if save_vis > 0:

        os.makedirs(out_folder, exist_ok=True)

    # Per-object scores go to a job-specific file, so evaluations running at the
    # same time in the same folder do not overwrite each other's file.
    per_object_file = os.environ.get("PER_OBJECT_PATH", "scores.txt")
    with open(per_object_file, "w+") as f:
        f.write("")

    bg_color = [1, 1, 1] if model_cfg.data.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # instantiate metricator
    metricator = Metricator(device)

    psnr_all_examples_novel = []
    ssim_all_examples_novel = []
    lpips_all_examples_novel = []

    psnr_all_examples_cond = []
    ssim_all_examples_cond = []
    lpips_all_examples_cond = []

    # symmetry extension: near-side / hidden-side scores, per-view PSNR
    side_examples = {side: {"psnr": [], "ssim": [], "lpips": []} for side in ["near", "hidden"]}
    per_view_psnr_sum = None
    per_view_count = None

    for d_idx, data in enumerate(tqdm.tqdm(dataloader)):
        side_renders = {side: {"psnr": [], "ssim": [], "lpips": []} for side in ["near", "hidden"]}
        psnr_all_renders_novel = []
        ssim_all_renders_novel = []
        lpips_all_renders_novel = []
        psnr_all_renders_cond = []
        ssim_all_renders_cond = []
        lpips_all_renders_cond = []

        data = {k: v.to(device) for k, v in data.items()}

        rot_transform_quats = data["source_cv2wT_quat"][:, :model_cfg.data.input_images]

        if model_cfg.data.category == "hydrants" or model_cfg.data.category == "teddybears":
            focals_pixels_pred = data["focals_pixels"][:, :model_cfg.data.input_images, ...]
        else:
            focals_pixels_pred = None

        if model_cfg.data.origin_distances:
            input_images = torch.cat([data["gt_images"][:, :model_cfg.data.input_images, ...],
                                      data["origin_distances"][:, :model_cfg.data.input_images, ...]],
                                      dim=2)
        else:
            input_images = data["gt_images"][:, :model_cfg.data.input_images, ...]

        example_id = dataloader.dataset.get_example_id(d_idx)
        if d_idx < save_vis:

            out_example_gt = os.path.join(out_folder, "{}_".format(d_idx) + example_id + "_gt")
            out_example = os.path.join(out_folder, "{}_".format(d_idx) + example_id)

            os.makedirs(out_example_gt, exist_ok=True)
            os.makedirs(out_example, exist_ok=True)

        # batch has length 1, the first image is conditioning
        sym_plane_gt = data.get("sym_plane", None)      # (1, 4) true mirror plane, SRN only
        model_kwargs = {}
        if sym_mode in ["oracle", "oracle_on"]:
            model_kwargs["sym_plane_override"] = sym_plane_gt
        if sym_mode == "oracle_on":
            model_kwargs["sym_switch_override"] = 1.0
        if sym_mode == "colour_off":
            # symmetry model as trained, but the twins keep the plain mirrored colour
            # (tells whether the learned colour correction helps)
            # (mirrors with the TRUE plane, so compare it with the "oracle" mode)
            model_kwargs["sym_colour_off"] = True
            model_kwargs["sym_plane_override"] = sym_plane_gt
        if sym_mode == "twins_off":
            # symmetry model with all twins invisible: shows what the fine-tuned
            # network does on its own, without any mirroring
            model_kwargs["sym_switch_override"] = 0.0
        reconstruction = model(input_images,
                               data["view_to_world_transforms"][:, :model_cfg.data.input_images, ...],
                               rot_transform_quats,
                               focals_pixels_pred,
                               **model_kwargs)
        if sym_mode in ["twin_all", "replace_far"]:
            reconstruction = symmetrize_posthoc(reconstruction, sym_plane_gt, sym_mode,
                                                model.transform_SHs)

        if per_view_psnr_sum is None:
            per_view_psnr_sum = [0.0] * data["gt_images"].shape[1]
            per_view_count = [0] * data["gt_images"].shape[1]

        for r_idx in range( data["gt_images"].shape[1]):
            if "focals_pixels" in data.keys():
                focals_pixels_render = data["focals_pixels"][0, r_idx]
            else:
                focals_pixels_render = None
            image = render_predicted({k: v[0].contiguous() for k, v in reconstruction.items()},
                                     data["world_view_transforms"][0, r_idx],
                                     data["full_proj_transforms"][0, r_idx], 
                                     data["camera_centers"][0, r_idx],
                                     background,
                                     model_cfg,
                                     focals_pixels=focals_pixels_render)["render"]

            if d_idx < save_vis:
                # vis_image_preds(reconstruction, out_example)
                torchvision.utils.save_image(image, os.path.join(out_example, '{0:05d}'.format(r_idx) + ".png"))
                torchvision.utils.save_image(data["gt_images"][0, r_idx, ...], os.path.join(out_example_gt, '{0:05d}'.format(r_idx) + ".png"))

            # exclude non-foreground images from metric computation
            if not torch.all(data["gt_images"][0, r_idx, ...] == 0):
                psnr, ssim, lpips = metricator.compute_metrics(image, data["gt_images"][0, r_idx, ...])
                if r_idx < model_cfg.data.input_images:
                    psnr_all_renders_cond.append(psnr)
                    ssim_all_renders_cond.append(ssim)
                    lpips_all_renders_cond.append(lpips)
                else:
                    psnr_all_renders_novel.append(psnr)
                    ssim_all_renders_novel.append(ssim)
                    lpips_all_renders_novel.append(lpips)
                    # project (symmetry): near-/hidden-side scores and per-view PSNR
                    if sym_plane_gt is not None:
                        hidden = is_hidden_side_camera(data["camera_centers"][0, r_idx], sym_plane_gt[0])
                        side = "hidden" if hidden else "near"
                        side_renders[side]["psnr"].append(psnr)
                        side_renders[side]["ssim"].append(ssim)
                        side_renders[side]["lpips"].append(lpips)
                if r_idx < len(per_view_psnr_sum):
                    per_view_psnr_sum[r_idx] += psnr
                    per_view_count[r_idx] += 1

        for side in ["near", "hidden"]:
            for metric in ["psnr", "ssim", "lpips"]:
                if len(side_renders[side][metric]) > 0:
                    side_examples[side][metric].append(_mean(side_renders[side][metric]))

        psnr_all_examples_cond.append(sum(psnr_all_renders_cond) / len(psnr_all_renders_cond))
        ssim_all_examples_cond.append(sum(ssim_all_renders_cond) / len(ssim_all_renders_cond))
        lpips_all_examples_cond.append(sum(lpips_all_renders_cond) / len(lpips_all_renders_cond))

        psnr_all_examples_novel.append(sum(psnr_all_renders_novel) / len(psnr_all_renders_novel))
        ssim_all_examples_novel.append(sum(ssim_all_renders_novel) / len(ssim_all_renders_novel))
        lpips_all_examples_novel.append(sum(lpips_all_renders_novel) / len(lpips_all_renders_novel))

        # project: per-object scores go to the job-specific file (see per_object_file above)
        with open(per_object_file, "a+") as f:
            f.write("{}_".format(d_idx) + example_id + \
                    " " + str(psnr_all_examples_novel[-1]) + \
                    " " + str(ssim_all_examples_novel[-1]) + \
                    " " + str(lpips_all_examples_novel[-1]) + "\n")

    scores = {"PSNR_cond": sum(psnr_all_examples_cond) / len(psnr_all_examples_cond),
              "SSIM_cond": sum(ssim_all_examples_cond) / len(ssim_all_examples_cond),
              "LPIPS_cond": sum(lpips_all_examples_cond) / len(lpips_all_examples_cond),
              "PSNR_novel": sum(psnr_all_examples_novel) / len(psnr_all_examples_novel),
              "SSIM_novel": sum(ssim_all_examples_novel) / len(ssim_all_examples_novel),
              "LPIPS_novel": sum(lpips_all_examples_novel) / len(lpips_all_examples_novel)}

    for side in ["near", "hidden"]:
        if len(side_examples[side]["psnr"]) > 0:
            scores["PSNR_" + side] = _mean(side_examples[side]["psnr"])
            scores["SSIM_" + side] = _mean(side_examples[side]["ssim"])
            scores["LPIPS_" + side] = _mean(side_examples[side]["lpips"])

    if per_view_path is not None and per_view_psnr_sum is not None:
        with open(per_view_path, "w+") as f:
            f.write("# view_index_in_batch mean_PSNR n_objects   (index 0 = input view)\n")
            for r_idx in range(len(per_view_psnr_sum)):
                if per_view_count[r_idx] > 0:
                    f.write("{} {} {}\n".format(r_idx, per_view_psnr_sum[r_idx] / per_view_count[r_idx],
                                                per_view_count[r_idx]))

    return scores

@torch.no_grad()
def eval_robustness(model, dataloader, device, model_cfg, out_folder=None):
    """
    Evaluates robustness to shift and zoom
    """
    os.makedirs(out_folder, exist_ok=True)

    bg_color = [1, 1, 1] if model_cfg.data.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    obj_idx = 98

    data = {k: v.unsqueeze(0) for k, v in dataloader.dataset[obj_idx].items()}
    data = {k: v.to(device) for k, v in data.items()}
    
    rot_transform_quats = data["source_cv2wT_quat"][:, :model_cfg.data.input_images]
    focals_pixels_pred = None

    input_images = data["gt_images"][:, :model_cfg.data.input_images, ...]
    example_id = dataloader.dataset.get_example_id(obj_idx)

    resize_to_128_transform = transforms.Resize(128, 
        interpolation=transforms.InterpolationMode.BILINEAR)

    for test_zoom_idx, crop_size in enumerate([-40, -30, -20, -10, 0, 10, 20, 30, 40]):

        # ================ zoom transforms ===============
        if crop_size >= 0:
            # crop the source images
            input_images = data["gt_images"][
                        0, :model_cfg.data.input_images,  
                        :, crop_size:model_cfg.data.training_resolution-crop_size, crop_size:model_cfg.data.training_resolution-crop_size]
        elif crop_size < 0:
            # pad only the source images
            padding_transform = transforms.Pad(padding=-crop_size,
                                                fill=1.0)
            input_images = padding_transform(data["gt_images"][0, :model_cfg.data.input_images])

        if crop_size != 0:
            input_images = resize_to_128_transform(input_images)
        

        # ================ shift transforms ===============
        x_shift = 0
        y_shift = crop_size
        padding_transform = transforms.Pad(padding=(abs(x_shift), abs(y_shift)),
                                                fill=1.0)

        padded_source  = padding_transform(data["gt_images"][0, :model_cfg.data.input_images])
        y_start = abs(y_shift) + y_shift
        x_start = abs(x_shift) + x_shift
        input_images = padded_source[ :, :, 
                                        y_start : model_cfg.data.training_resolution + y_start,
                                        x_start : model_cfg.data.training_resolution + x_start]

        input_images = input_images.unsqueeze(0)

        out_example_gt = os.path.join(out_folder, "{}_".format(test_zoom_idx) + example_id + "_gt")
        out_example = os.path.join(out_folder, "{}_".format(test_zoom_idx) + example_id)

        os.makedirs(out_example_gt, exist_ok=True)
        os.makedirs(out_example, exist_ok=True)

        # batch has length 1, the first image is conditioning
        reconstruction = model(input_images,
                                data["view_to_world_transforms"][:, :model_cfg.data.input_images, ...],
                                rot_transform_quats,
                                focals_pixels_pred)

        for r_idx in range( data["gt_images"].shape[1]):
            if "focals_pixels" in data.keys():
                focals_pixels_render = data["focals_pixels"][0, r_idx]
            else:
                focals_pixels_render = None
            image = render_predicted({k: v[0].contiguous() for k, v in reconstruction.items()},
                                        data["world_view_transforms"][0, r_idx],
                                        data["full_proj_transforms"][0, r_idx], 
                                        data["camera_centers"][0, r_idx],
                                        background,
                                        model_cfg,
                                        focals_pixels=focals_pixels_render)["render"]

            torchvision.utils.save_image(image, os.path.join(out_example, '{0:05d}'.format(r_idx) + ".png"))
            torchvision.utils.save_image(data["gt_images"][0, r_idx, ...], os.path.join(out_example_gt, '{0:05d}'.format(r_idx) + ".png"))

@torch.no_grad()
def main(dataset_name, experiment_path, device_idx, split='test', save_vis=0, out_folder=None):
    
    # set device and random seed
    device = torch.device("cuda:{}".format(device_idx))
    torch.cuda.set_device(device)

    if args.experiment_path is None:
        cfg_path = hf_hub_download(repo_id="szymanowiczs/splatter-image-v1", 
                                 filename="config_{}.yaml".format(dataset_name))
        if dataset_name in ["gso", "objaverse"]:
            model_name = "latest"
        else:
            model_name = dataset_name
        model_path = hf_hub_download(repo_id="szymanowiczs/splatter-image-v1", 
                            filename="model_{}.pth".format(model_name))
        
    else:
        cfg_path = os.path.join(experiment_path, ".hydra", "config.yaml")
        model_path = os.path.join(experiment_path, "model_latest.pth")
    
    # load cfg
    training_cfg = OmegaConf.load(cfg_path)

    # check that training and testing datasets match if not using official models 
    if args.experiment_path is not None:
        if dataset_name == "gso":
            # GSO model must have been trained on objaverse
            assert training_cfg.data.category == "objaverse", "Model-dataset mismatch"
        else:
            assert training_cfg.data.category == dataset_name, "Model-dataset mismatch"

    # load model
    model = GaussianSplatPredictor(training_cfg)
    ckpt_loaded = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt_loaded["model_state_dict"])
    model = model.to(device)
    model.eval()
    print('Loaded model!')
    if getattr(args, "plane_predictor", None):
        # use a stand-alone plane predictor instead of the model's own plane head
        model.network_with_offset.attach_plane_predictor(args.plane_predictor, getattr(args, 'plane_radius', None))
        print("Using the plane predictor", args.plane_predictor)

    # override dataset in cfg if testing objaverse model
    if training_cfg.data.category == "objaverse" and split in ["test", "vis"]:
        training_cfg.data.category = "gso"
    # optionally evaluate on the first N objects only (quick checks)
    if args.max_examples is not None:
        training_cfg.data.subset = args.max_examples
    # instantiate dataset loader
    dataset = get_dataset(training_cfg, split)
    # optionally keep only / drop some objects by folder name (SRN), e.g. a broken test car
    if (args.only_ids or args.exclude_ids) and hasattr(dataset, "intrins"):
        obj = lambda p: os.path.basename(os.path.dirname(p))
        if args.only_ids:
            keep = set(args.only_ids.split(","))
            dataset.intrins = [p for p in dataset.intrins if obj(p) in keep]
        if args.exclude_ids:
            drop = set(args.exclude_ids.split(","))
            dataset.intrins = [p for p in dataset.intrins if obj(p) not in drop]
        print("Objects after id filter:", len(dataset.intrins))
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False,
                            persistent_workers=True, pin_memory=True, num_workers=1)

    scores = evaluate_dataset(model, dataloader, device, training_cfg, save_vis=save_vis, out_folder=out_folder,
                              sym_mode=args.sym_mode, per_view_path=args.per_view_path)
    if split != 'vis':
        print(scores)
    return scores


def parse_arguments():
    parser = argparse.ArgumentParser(description='Evaluate model')
    parser.add_argument('dataset_name', type=str, help='Dataset to evaluate on', 
                        choices=['cars', 'chairs'])   # project: SRN only (was: + objaverse, gso, hydrants, teddybears, nmr)
    parser.add_argument('--experiment_path', type=str, default=None, help='Path to the parent folder of the model. \
                        If set to None, a pretrained model will be downloaded')
    parser.add_argument('--split', type=str, default='test', choices=['test', 'val', 'vis', 'train'],
                        help='Split to evaluate on (default: test). \
                        Using vis renders loops and does not return scores - to be used for visualisation. \
                        You can also use this to evaluate on the training or validation splits.')
    parser.add_argument('--out_folder', type=str, default='out', help='Output folder to save renders (default: out)')
    parser.add_argument('--save_vis', type=int, default=0, help='Number of examples for which to save renders (default: 0)')
    # project: new options (symmetry modes, object subsets, extra output files)
    parser.add_argument('--sym_mode', type=str, default='model',
                        choices=['model', 'oracle', 'oracle_on', 'twins_off', 'colour_off', 'twin_all', 'replace_far'],
                        help='How symmetry is used, see evaluate_dataset (default: model = the model as it is)')
    parser.add_argument('--max_examples', type=int, default=None,
                        help='Evaluate only the first N objects (default: all)')
    parser.add_argument('--only_ids', type=str, default=None,
                        help='Comma-separated object folder names: evaluate only these')
    parser.add_argument('--exclude_ids', type=str, default=None,
                        help='Comma-separated object folder names to leave out (e.g. the empty test car)')
    parser.add_argument('--per_view_path', type=str, default=None,
                        help='If set, write the mean PSNR per view index to this file')
    parser.add_argument('--plane_radius', type=float, default=None,
                        help='camera distance to the object centre for the plane offset (cars 1.3, chairs 2.0)')
    parser.add_argument('--plane_predictor', type=str, default=None,
                        help='Path to a plane_predictor.pth (train_plane.py): replaces the model plane')
    parser.add_argument('--scores_path', type=str, default=None,
                        help='Where to write the scores json (default: the original locations)')
    return parser.parse_args()

if __name__ == "__main__":

    args = parse_arguments()

    dataset_name = args.dataset_name
    print("Evaluating on dataset {}".format(dataset_name))
    experiment_path = args.experiment_path
    if args.experiment_path is None:
        print("Will load a model released with the paper.")
    else:
        print("Loading a local model according to the experiment path")
    split = args.split
    if split == 'vis':
        print("Will not print or save scores. Use a different --split to return scores.")
    out_folder = args.out_folder
    save_vis = args.save_vis
    if save_vis == 0:
        print("Not saving any renders (only computing scores). To save renders use flag --save_vis")

    scores = main(dataset_name, experiment_path, 0, split=split, save_vis=save_vis, out_folder=out_folder)
    # save scores to json in the experiment folder if appropriate split was used
    if split != "vis":
        if args.scores_path is not None:
            score_out_path = args.scores_path
        elif experiment_path is not None:
            score_out_path = os.path.join(experiment_path,
                                   "{}_scores.json".format(split))
        else:
            score_out_path = "{}_{}_scores.json".format(dataset_name, split)
        with open(score_out_path, "w+") as f:
            json.dump(scores, f, indent=4)
            