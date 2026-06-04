from torch.utils.data import Dataset, DataLoader
import pandas as pd
from datetime import datetime
import lightning.pytorch as pl
import numpy as np
import cv2
from tqdm import tqdm
from multiprocessing import Pool
import os
def convert_id_to_filename(timestamp):
    timestamp = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S")
    date_str = timestamp.strftime("merra2_%Y%m%d_%H_%M.jpg")
    return date_str

class RGBDataset(Dataset):
    def __init__(self,preload = True, data_path="/home/student/hoa/SAM/data_filtered_sample.csv"):
        self.filter_storm = pd.read_csv(data_path)
        self.events = self.filter_storm['ISO_TIME'].unique().tolist()
        self.preload = preload
        if self.preload:
            self.load_all()
    
    def read_data(self, row):
        timestamp = row['ISO_TIME']
        timestamp = convert_id_to_filename(timestamp)
        image_path = f"/sdd/Tung/finetune_data/images/{timestamp}"
        mask_path = f"/sdd/Tung/finetune_data/gaussian_masks_155/{timestamp.replace('.jpg','_mask.png')}"
        image = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # Resize to 1024x1024
        target_size = (1024, 1024)
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
        # Initialize a single binary mask
        # binary_mask = np.zeros_like(mask, dtype=np.uint8)
        # points = []
        
        # Get binary masks and combine them into a single mask
        # inds = np.unique(mask)[1:] 
        
        # for ind in inds:
            # mask = (mask == ind).astype(np.uint8)  # Create binary mask for each unique index
            # binary_mask = np.maximum(binary_mask, mask)  # Combine with the existing binary mask
        
        # Erode the combined binary mask to avoid boundary points
        # eroded_mask = cv2.erode(binary_mask, np.ones((5, 5), np.uint8), iterations=1)
        # Get all coordinates inside the eroded mask and choose a random point
        # coords = np.argwhere(binary_mask > 0)
        # if len(coords) > 0:
        #     for _ in inds:  # Select as many points as there are unique labels
        #         yx = np.array(coords[np.random.randint(len(coords))])
        #         points.append([yx[1], yx[0]])
            
        # points = np.array(points)
        # return image, mask, points, len(inds)
        return image,mask
    def get_data(self,row):
        a = self.read_data(row)
        # return {
        #     "image": a[0],
        #     "mask": a[1],
        #     "point": a[2],
        #     "label": np.ones((a[3]))
        # }
        return {
            "image": a[0],
            "mask": a[1],
            # "point": a[2],
            # "label": np.ones((a[3]))
        }
        
    def load_all(self):
        print("###### Loading all data into memory ######")
        if self.preload:
            # self.data = []
            with Pool(32) as p:
                self.data = list(tqdm(p.imap(self.get_data, [row for _, row in self.filter_storm.iterrows()]), total=len(self.filter_storm)))
    def __len__(self):
        return len(self.filter_storm)

    def __getitem__(self, idx):
        if self.preload:
            return self.data[idx]
        row = self.filter_storm.iloc[idx]
        a = self.read_data(row)
        return {
            "image": a[0],
            "mask": a[1],
            # "point": a[2],
            # "label": np.ones((a[3]))
        }
    
class FinetuneDataModule(pl.LightningDataModule):
    def __init__(self, train_path = "/home/student/hoa/SAM/data_filtered_sample.csv", 
                 val_path = "/home/student/hoa/SAM/data_filtered_sample.csv", 
                 test_path = "/home/student/hoa/SAM/data_filtered_sample.csv", 
                 batch_size=4, num_workers=2,
                 preload = True ):
        super().__init__()
        self.train_dataset = RGBDataset(data_path=train_path, preload=preload)
        self.val_dataset = RGBDataset(data_path=val_path, preload=False)
        self.test_dataset = RGBDataset(data_path=test_path, preload=False)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.preload = preload
    def train_dataloader(self):
        return DataLoader(self.train_dataset, 
                          batch_size=self.batch_size, 
                          shuffle=True, 
                          num_workers=self.num_workers,
                          pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, 
                          batch_size=self.batch_size, 
                          shuffle=False, 
                          num_workers=self.num_workers,
                          pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, 
                          batch_size=self.batch_size, 
                          shuffle=False, 
                          num_workers=self.num_workers,
                          pin_memory=True)
if __name__ == "__main__":
    dm = FinetuneDataModule(batch_size=8)
    train_loader = dm.train_dataloader()
    print("prepare data finished")
    for batch in train_loader:
        print(batch['image'].shape, batch['mask'].shape, batch['point'].shape, batch['label'].shape)
        breakpoint()