import torch
import torch.nn as nn
import numpy as np
import os
from dataset import FinetuneDataModule
from lightning.pytorch import Trainer, seed_everything, loggers as pl_loggers
from lightning.pytorch.callbacks import (
    Callback, LearningRateMonitor, DeviceStatsMonitor,
    EarlyStopping, ModelCheckpoint, )
from loss import distance_loss,segmentation_loss
from lightning.pytorch.strategies import DDPStrategy
seed_everything(42)
import lightning.pytorch as pl
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

import wandb
os.environ["WANDB_API_KEY"] = 'your-own-api-key'

wandb.login()
class SAMFinetune(pl.LightningModule):
    def __init__(self, predictor, lr = 1e-4,phase = "train", name = "test", project = "SAM_finetune", loss = distance_loss):
        super(SAMFinetune, self).__init__()
        self.predictor = predictor
        self.torch_nn_module = predictor.model
        for param in self.torch_nn_module.parameters():
            param.requires_grad = False
        for param in self.torch_nn_module.sam_mask_decoder.parameters():
            param.requires_grad = True
        for param in self.torch_nn_module.sam_prompt_encoder.parameters():
            param.requires_grad = True
        self.lr = lr
        self.project = project
        self.name = name
        self.save_dirs = f"weights/{self.name}"
        self.phase = phase
        self.loss = loss
        
    def get_input(self, batch):
        image = list(torch.unbind(batch['image'],dim = 0)) 
        mask = list(torch.unbind(batch['mask'],dim = 0)) 
        point = list(torch.unbind(batch['point'],dim = 0)) 
        label = list(torch.unbind(batch['label'],dim = 0)) 
        return image, mask, point, label
    
    def forward(self, batch):
        gt_masks = []
        logits = []
        prd_scores = []
        image, mask, point, label = self.get_input(batch)
        
        
        for i in range(len(image)):
            self.predictor.set_image(image[i].detach().cpu().numpy())
            # print(self.predictor._orig_hw, image[i].shape)
            # breakpoint()
            point_coord = point[i].detach().cpu().numpy()
            point_label = label[i].detach().cpu().numpy()
            # print("pre label shape", point_label.shape,point_coord.shape)
            mask_input, unnorm_coords, lbls, unnorm_box = self.predictor._prep_prompts(
                point_coord, point_label, box=None, mask_logits=None, normalize_coords=True
            )
            # print("post labels shape",lbls.shape, unnorm_coords.shape)
            # print("Point and unnorm coords: ", point_coord, unnorm_coords)
            # print(self.predictor._orig_hw)
            # breakpoint()
            # Get embeddings
            sparse_embeddings, dense_embeddings = self.torch_nn_module.sam_prompt_encoder(
                points=(unnorm_coords, lbls), boxes=None, masks=None
            )
        
            batched_mode = unnorm_coords.shape[0] > 1
            high_res_features = [
                feat_level[-1].unsqueeze(0) for feat_level in self.predictor._features["high_res_feats"]
            ]

            # Generate masks
            low_res_masks, prd_score, _, _ = self.torch_nn_module.sam_mask_decoder(
                image_embeddings=self.predictor._features["image_embed"][-1].unsqueeze(0),
                image_pe=self.torch_nn_module.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=True,
                repeat_image=batched_mode,
                high_res_features=high_res_features,
            )
            
            # Post-process masks
            prd_masks = self.predictor._transforms.postprocess_masks(
                low_res_masks, self.predictor._orig_hw[-1]
            )
            
            # Prepare tensors
            gt_mask = torch.tensor(mask[i]).float()   # [1, H, W]
            logit = prd_masks[:, 0]  # [1, H, W]
            gt_masks.append(gt_mask)
            logits.append(logit)
            prd_scores.append(prd_score)

            # self.predictor.reset_predictor()
        return self.get_loss(logits, gt_masks, torch.stack(prd_scores))
    
    def get_loss(self,logits, gt_masks, prd_scores):
        batch_logits = torch.stack(logits)  # [B, 1, H, W]
        batch_gt_masks = torch.stack(gt_masks)  # [B, 1, H, W]
        # loss = self.loss(batch_logits, batch_gt_masks, accumulation_steps=1, norm_loss = False)
        loss = self.loss(batch_logits, batch_gt_masks, pred_scores=prd_scores)
        return loss
        
    def training_step(self, batch, batch_idx):
        loss = self.forward(batch)
        self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        return loss
    def validation_step(self, batch, batch_idx):
        loss = self.forward(batch)
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        return loss
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        return optimizer
    
    def set_trainer_kwargs(self, **kwargs):
        last_ckpt = ModelCheckpoint(
        dirpath=os.path.join(self.save_dirs, "checkpoints"),
        filename='last',
        save_top_k=1,  
        save_last=True,
        every_n_epochs=1
        )
        checkpoint_callback = ModelCheckpoint(
            monitor="val_loss",
            dirpath=os.path.join(self.save_dirs, "checkpoints"),
            filename="{epoch:03d}",
            auto_insert_metric_name=False,
            save_last=True,
            mode="min",
        )
        callbacks = [last_ckpt,checkpoint_callback]
        callbacks += EarlyStopping(monitor="val_loss",
                                        min_delta=0.0,
                                        patience=15,
                                        verbose=False,
                                        mode="min"), 
        wandb_logger = pl_loggers.WandbLogger(project=self.project,
                                                name = self.name,
                                                save_dir=self.save_dirs)
        log_every_n_steps = 10
        ret = dict(
            callbacks=callbacks,
            # log
            logger=[wandb_logger] if self.phase == "train" else False,
            log_every_n_steps=log_every_n_steps,
            # save
            default_root_dir=self.save_dirs,
            # ddp
            accelerator="cuda",
            strategy=DDPStrategy(find_unused_parameters=True),
            # optimization
            max_epochs=50,
            check_val_every_n_epoch=1,
            accumulate_grad_batches=3,
            # NVIDIA amp
            precision=32,
            # misc
            num_sanity_val_steps=2,
            inference_mode=False,
            devices = [3]
        )
        
        return ret
    
    
if __name__=="__main__":
    config = 'configs/sam2.1/sam2.1_hiera_t.yaml'
    checkpoint = "/home/student/hoa/SAM/checkpoints/sam2.1_hiera_tiny.pt"
    
    sam2_model = build_sam2(config, checkpoint)
    predictor = SAM2ImagePredictor(sam2_model)

    net = SAMFinetune(predictor, lr = 1e-4, phase = "train", name = "5degree_groundtruth_iou", 
                      project="SAM", loss = segmentation_loss)    
    trainer = Trainer(**net.set_trainer_kwargs()) 
    dm = FinetuneDataModule(train_path="/sdd/Tung/dataset/sam_train_2000_2009.csv",
                            val_path = "/sdd/Tung/dataset/sam_val_2010_2011.csv",
                            batch_size=32,num_workers=8,preload = False)
    
    trainer.fit(net, datamodule=dm)