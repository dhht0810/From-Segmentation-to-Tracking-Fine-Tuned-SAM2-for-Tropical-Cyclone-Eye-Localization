from sam2.build_sam import build_sam2_video_predictor
import os
import numpy as np
from utils import *
import pandas as pd
from tqdm import tqdm
import torch
def prepare_model(checkpoint_path, config, device='cuda:0'):
    predictor = build_sam2_video_predictor(ckpt_path=checkpoint_path, config_file=config, device=device)
    return predictor

def inference(predictor, images_path, center, delta_pixel = 1, obj_id = 1):
    """
    Perform inference using the SAM model.

    Args:
        predictor: The SAM model predictor.
        images: A list or array of images to perform inference on.
        points: A list of point coordinates for each image.
        labels: A list of labels corresponding to the points.
        multimask_output: Boolean indicating whether to output multiple masks.

    Returns:
        masks: The predicted masks from the model.
        scores: The confidence scores for each mask.
        logits: The raw logits from the model.
    """
    center = lonlat_to_pixels(center[1], center[0]).squeeze().tolist()
    # points = np.array([[center[0]-delta_pixel, center[1]-delta_pixel],
    #           [center[0]-delta_pixel, center[1]+delta_pixel],
    #           [center[0]+delta_pixel, center[1]-delta_pixel],
    #           [center[0]+delta_pixel, center[1]+delta_pixel]])
    # points = np.array([[center[0], center[1]]])
    # labels = [1 for _ in range(points.shape[0])]  # All points
    inference_state = predictor.init_state(video_path=images_path)
    _, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
        inference_state=inference_state,
        frame_idx=0,
        obj_id=obj_id,
        # points=points,
        # labels=labels,
    )
    video_segments = {}
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
        # print(out_frame_idx, out_obj_ids)
        video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }
    return video_segments

def eval(pred_mask, lat, lon):
    x,y = lonlat_to_pixels(lon, lat).squeeze().tolist()
    return get_centroid_and_distance(pred_mask, x, y, lon, lat)

if __name__ == "__main__":
    model = prepare_model(
        checkpoint_path="/sdd/Tung/checkpoints/sam2.1_hiera_large.pt",
        config = "configs/sam2.1/sam2.1_hiera_l.yaml",
        device = "cuda"   
    )
    # state_dict = torch.load("weights/pixel_distance_from_1995_fixed_final.torch")
    # model.load_state_dict(state_dict)
    df = pd.read_csv("/home/student/hoa/SAM/data_filtered.csv")
    id_storm = df["SID"].unique().tolist()
    data = []
    id_storm = os.listdir("/sdd/Tung/organized_storms")
    for id in tqdm(id_storm):
        df_storm = df[df["SID"]==id]
        first_lat = df_storm.iloc[0]["LAT"]
        first_lon = df_storm.iloc[0]["LON"]
        images_paths = f"/sdd/Tung/organized_storms/{id}"
        video_segments = inference(predictor=model, images_path=images_paths, 
                                   center=(first_lat, first_lon), 
                                   delta_pixel=1, obj_id=1)

        for frame_idx in range(1, len(video_segments)):
            frame = video_segments[frame_idx]
            lat_truth = df_storm.iloc[frame_idx]["LAT"]
            lon_truth = df_storm.iloc[frame_idx]["LON"]
            time = df_storm.iloc[frame_idx]["ISO_TIME"]
            mask = frame[1]
            res = eval(mask, lat_truth, lon_truth)
            if res is None:
                print("No mask found")
                # continue
                if len(data) == 0:
                    continue
                res = data[-1]
                for k,_ in res.items():
                    res[k] = None
                data.append(res)
                continue
            res["time"] = time
            res["SID"] = id
            res["lat_truth"] = lat_truth
            res["lon_truth"] = lon_truth
            res["num_mask"] = np.sum(mask.astype(np.uint8))
            data.append(res)
            
    df_res = pd.DataFrame(data)
    order = ["SID", "lat_truth", "lon_truth", "time"] + [col for col in df_res.columns if col not in ["SID", "lat_truth", "lon_truth", "time"]]
    df_res[order].to_csv("/sdd/Tung/results/without_points/large.csv", index=False)