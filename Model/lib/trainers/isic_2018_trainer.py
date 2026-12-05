import os
import time
import numpy as np
import datetime

try:
    import nni
except ImportError:
    nni = None
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import copy

from lib import utils
from lib.metrics.ISIC2018 import ACCSEG, ACCCLS


class ISIC2018Trainer:
    """
    Trainer class for Segmentation-only, Classification-only, and Multitask
    """

    def __init__(self, opt, train_loader, valid_loader, model, optimizer, lr_scheduler, loss_function, metric):

        self.opt = opt
        self.train_data_loader = train_loader
        self.valid_data_loader = valid_loader
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.loss_function = loss_function
        self.metric = metric
        self.metric_train = copy.deepcopy(self.metric)
        self.metric_valid = copy.deepcopy(self.metric) 
        self.best_metric_seg = 0.0
        self.best_metric_cls = 0.0
        self.best_metric_joint = float("-inf")
        self.current_validation = {}
        self.device = opt["device"]
        self.seg_classes = opt.get("seg_classes", 1) if opt.get("segmentation") else 0
        self.cls_classes = opt.get("cls_classes", 7) if opt.get("classification") else 0

        # Segmentation metrics
        if self.opt["segmentation"]:
            if "ACC_SEG" in self.opt["metric_names"]:
                self.metric["ACC_SEG"] = ACCSEG(num_classes=self.seg_classes, sigmoid_normalization=self.opt["sigmoid_normalization"])
            if "IoU" in self.opt["metric_names"]:
                from lib.metrics.ISIC2018 import IoU
                self.metric["IoU"] = IoU()
            if "DSC" in self.opt["metric_names"]:
                from lib.metrics.ISIC2018 import DICE
                self.metric["DSC"] = DICE()
            if "JI" in self.opt["metric_names"]:
                from lib.metrics.ISIC2018 import JI
                self.metric["JI"] = JI()

        # Classification metrics
        if self.opt["classification"]:
            self.cls_loss_function = self.loss_function["classification"]
            if "ACC_CLS" in self.opt["metric_names"]:
                self.metric["ACC_CLS"] = ACCCLS()
            if "F1_MACRO" in self.opt["metric_names"]:
                from lib.metrics.ISIC2018 import F1_MACRO
                self.metric["F1_MACRO"] = F1_MACRO()
            if "AUC_ROC" in self.opt["metric_names"]:
                from lib.metrics.ISIC2018 import AUC_ROC
                self.metric["AUC_ROC"] = AUC_ROC()

        if not self.opt["optimize_params"]:
            if self.opt["resume"] is None:
                experiment_name = opt["model_name"]
                if opt["model_name"] == "LiSANetMT" and opt.get("scaling_version") != "BASIC":
                    experiment_name += "_" + opt["scaling_version"].lower()
                if opt["model_name"] == "LiSANetMT" and opt["classification"]:
                    experiment_name += "_" + opt.get("cls_head_variant", "baseline")
                if opt.get("cls_loss") == "focal":
                    experiment_name += "_focal"
                if opt.get("cv_folds"):
                    experiment_name += "_cv{}_fold{}".format(
                        opt["cv_folds"], opt["cv_fold"] + 1
                    )
                if opt.get("class_weighting") != "none":
                    experiment_name += "_" + opt["class_weighting"]
                if opt.get("minority_augmentation", False):
                    experiment_name += "_minorityaug"
                self.execute_dir = os.path.join(
                    opt["run_dir"], utils.datestr() + "_" + experiment_name + "_" + opt["dataset_name"]
                )
            else:
                self.execute_dir = os.path.dirname(os.path.dirname(self.opt["resume"]))
            self.checkpoint_dir = os.path.join(self.execute_dir, "checkpoints")
            self.tensorboard_dir = os.path.join(self.execute_dir, "board")
            self.log_txt_path = os.path.join(self.execute_dir, "log.txt")
            if self.opt["resume"] is None:
                utils.make_dirs(self.checkpoint_dir)
                utils.make_dirs(self.tensorboard_dir)
            utils.pre_write_txt("Complete the initialization of model:{}, optimizer:{}, and lr_scheduler:{}".format(self.opt["model_name"], self.opt["optimizer_name"], self.opt["lr_scheduler_name"]), self.log_txt_path)
            if self.opt["model_name"] == "LiSANetMT" and self.opt["classification"]:
                utils.pre_write_txt(
                    "LiSANetMT configuration: cls_head_variant={}, seg_guided_cls={}".format(
                        self.opt.get("cls_head_variant", "baseline"),
                        self.opt.get("seg_guided_cls", False)
                    ),
                    self.log_txt_path
                )

        self.start_epoch = self.opt["start_epoch"]
        self.end_epoch = self.opt["end_epoch"]
        self.best_metric = opt["best_metric"]
        self.terminal_show_freq = opt["terminal_show_freq"]
        self.save_epoch_freq = opt["save_epoch_freq"]

        self.statistics_dict = self.init_statistics_dict()

    def training(self):
        for epoch in range(self.start_epoch, self.end_epoch):
            self.reset_statistics_dict()
            self.train_epoch(epoch)
            torch.cuda.empty_cache()
            self.valid_epoch(epoch)

            train_class_IoU = np.nan_to_num(self.statistics_dict["train"].get("total_area_intersect", 0.0) / self.statistics_dict["train"].get("total_area_union", 1.0))
            valid_class_IoU = np.nan_to_num(self.statistics_dict["valid"].get("total_area_intersect", 0.0) / self.statistics_dict["valid"].get("total_area_union", 1.0))

            train_mean_IoU = np.mean(train_class_IoU) if self.opt["segmentation"] else 0
            valid_mean_IoU = np.mean(valid_class_IoU) if self.opt["segmentation"] else 0

            train_ACC_seg = self.statistics_dict["train"].get("ACC_seg_sum", 0.0) / max(1, self.statistics_dict["train"]["count"])
            valid_ACC_seg = self.statistics_dict["valid"].get("ACC_seg_sum", 0.0) / max(1, self.statistics_dict["valid"]["count"])

            train_ACC_cls = self.statistics_dict["train"].get("ACC_cls_sum", 0.0) / max(1, self.statistics_dict["train"]["count"])
            valid_ACC_cls = self.statistics_dict["valid"].get("ACC_cls_sum", 0.0) / max(1, self.statistics_dict["valid"]["count"])

            train_DSC = self.statistics_dict["train"].get("DSC_sum", 0.0) / max(1, self.statistics_dict["train"]["count"])
            valid_DSC = self.statistics_dict["valid"].get("DSC_sum", 0.0) / max(1, self.statistics_dict["valid"]["count"])

            train_JI = self.statistics_dict["train"].get("JI_sum", 0.0) / max(1, self.statistics_dict["train"]["count"])
            valid_JI = self.statistics_dict["valid"].get("JI_sum", 0.0) / max(1, self.statistics_dict["valid"]["count"])

            train_F1 = self.metric_train["F1_MACRO"].compute() if "F1_MACRO" in self.metric_train else 0.0
            valid_F1 = self.metric_valid["F1_MACRO"].compute() if "F1_MACRO" in self.metric_valid else 0.0

            valid_AUC = self.metric_valid["AUC_ROC"].compute() if "AUC_ROC" in self.metric_valid else 0.0

            seg_loss = self.statistics_dict["train"].get("seg_loss", 0.0) / max(1, self.statistics_dict["train"]["count"])
            cls_loss = self.statistics_dict["train"].get("cls_loss", 0.0) / max(1, self.statistics_dict["train"]["count"])

            if isinstance(self.lr_scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.lr_scheduler.step(valid_JI)
            else:
                self.lr_scheduler.step()

            best_JI = self.best_metric_seg
            best_AUC = self.best_metric_cls

            if self.opt["segmentation"] and self.opt["classification"]:
                log_items = [
                    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    epoch, self.end_epoch - 1,
                    self.optimizer.param_groups[0]['lr'],
                    self.statistics_dict["train"]["loss"] / self.statistics_dict["train"]["count"],
                    seg_loss,
                    cls_loss,
                    train_ACC_seg,
                    train_DSC,
                    train_mean_IoU,
                    train_ACC_cls,
                    train_F1,
                    train_JI,
                    valid_ACC_seg,
                    valid_DSC,
                    valid_mean_IoU,
                    valid_ACC_cls,
                    valid_F1,
                    valid_AUC,
                    valid_JI,
                    best_JI,
                    best_AUC
                ]

                log_fmt = "[{}]  epoch:[{:05d}/{:05d}]  lr:{:.6f}  total_loss:{:.6f}  seg_loss:{:.6f}  cls_loss:{:.6f}  train_ACC_seg:{:.6f}  train_DSC:{:.6f}  train_IoU:{:.6f}  train_ACC_cls:{:.6f}  train_F1:{:.6f}  train_JI:{:.6f}  valid_ACC_seg:{:.6f}  valid_DSC:{:.6f}  valid_IoU:{:.6f}  valid_ACC_cls:{:.6f}  valid_F1:{:.6f}  valid_AUC:{:.6f}  valid_JI:{:.6f}  best_JI:{:.6f} best_AUC:{:.6f}"

            elif self.opt["classification"]:
                log_items = [
                    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    epoch, self.end_epoch - 1,
                    self.optimizer.param_groups[0]['lr'],
                    self.statistics_dict["train"]["loss"] / self.statistics_dict["train"]["count"],
                    train_ACC_cls,
                    train_F1,
                    valid_ACC_cls,
                    valid_F1,
                    valid_AUC,
                    best_AUC
                ]

                log_fmt = "[{}]  epoch:[{:05d}/{:05d}]  lr:{:.6f}  train_loss:{:.6f}  train_ACC_cls:{:.6f}  train_F1:{:.6f}  valid_ACC_cls:{:.6f}  valid_F1:{:.6f}  valid_AUC:{:.6f}  best_AUC:{:.6f}"
            else:
                log_items = [
                    datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    epoch, self.end_epoch - 1,
                    self.optimizer.param_groups[0]['lr'],
                    self.statistics_dict["train"]["loss"] / self.statistics_dict["train"]["count"],
                    train_DSC,
                    train_mean_IoU,
                    train_ACC_seg,
                    train_JI,
                    valid_DSC,
                    valid_mean_IoU,
                    valid_ACC_seg,
                    valid_JI,
                    best_JI
                ]

                log_fmt = "[{}]  epoch:[{:05d}/{:05d}]  lr:{:.6f}  train_loss:{:.6f}  train_ACC_seg:{:.6f}  train_DSC:{:.6f}  train_IoU:{:.6f}  train_JI:{:.6f}  valid_ACC_seg:{:.6f} valid_DSC:{:.6f}  valid_IoU:{:.6f}   valid_JI:{:.6f}  best_JI:{:.6f}"
            
            log_str = log_fmt.format(*log_items)
            print(log_str)
            # save checkpoint every N epochs
            if (epoch + 1) % self.save_epoch_freq == 0 and not self.opt["optimize_params"]:
                self.save(epoch, valid_AUC if self.opt["classification"] else valid_JI,
                        self.best_metric_cls if self.opt["classification"] else self.best_metric_seg,
              type="normal")
            # always save last epoch
            if epoch == self.end_epoch - 1 and not self.opt["optimize_params"]:
                self.save(epoch, valid_AUC if self.opt["classification"] else valid_JI,
                        self.best_metric_cls if self.opt["classification"] else self.best_metric_seg,
                        type="last")
                
            if not self.opt["optimize_params"]:
                utils.pre_write_txt(log_str, self.log_txt_path)

            if self.opt["optimize_params"]:
                nni.report_intermediate_result(valid_JI)

        if self.opt["optimize_params"]:
            nni.report_final_result(self.best_metric_cls if self.opt["classification"] else self.best_metric_seg)

    def train_epoch(self, epoch):

        self.model.train()
        
        if "AUC_ROC" in self.metric_train:
            self.metric_train["AUC_ROC"].reset()
        if "F1_MACRO" in self.metric_train:
            self.metric_train["F1_MACRO"].reset()

        for batch_idx, batch in enumerate(self.train_data_loader):

            input_tensor = seg_target = cls_target = None
            if len(batch) == 3:
                input_tensor, seg_target, cls_target = batch
            elif len(batch) == 2:
                if self.opt["segmentation"]:
                    input_tensor, seg_target = batch
                else:
                    input_tensor, cls_target = batch
            elif len(batch) == 1:
                input_tensor = batch[0]

            input_tensor = input_tensor.to(self.device)
            if seg_target is not None:
                seg_target = seg_target.to(self.device, dtype=torch.float32)
            if cls_target is not None:
                cls_target = cls_target.to(self.device)

            if torch.isnan(input_tensor).any():
                print("NaN in input image")
                continue
            if seg_target is not None and torch.isnan(seg_target.float()).any():
                print("NaN in mask")
                continue

            self.statistics_dict["train"]["count"] += len(input_tensor)

            output = self.model(input_tensor)
            seg_out = None
            cls_out = None

            if isinstance(output, dict):
                seg_out = output.get("segmentation")
                cls_out = output.get("classification")
            elif isinstance(output, tuple):
                if self.opt["segmentation"]:
                    seg_out = output[0] if len(output) > 0 else None
                if self.opt["classification"]:
                    cls_out = output[1] if len(output) > 1 else None
            else:
                if self.opt["segmentation"]:
                    seg_out = output
                elif self.opt["classification"]:
                    cls_out = output

            # compute loss
            seg_loss_value = None
            cls_loss_value = None

            if seg_out is not None and seg_target is not None and "segmentation" in self.loss_function:
                seg_target = seg_target.float()
                seg_loss = self.loss_function["segmentation"](seg_out, seg_target)
                seg_loss_value = seg_loss.item()
            else:
                seg_loss = None

            cls_target_idx = cls_target.long() if cls_target is not None else None

            if cls_out is not None and cls_target_idx is not None and "classification" in self.loss_function:
                cls_loss = self.cls_loss_function(cls_out, cls_target_idx)
                cls_loss_value = cls_loss.item()
            else:
                cls_loss = None

            total_loss = None
            if seg_loss is not None and cls_loss is not None:
                total_loss = 0.5 * seg_loss + 0.5 * cls_loss
            elif seg_loss is not None:
                total_loss = seg_loss
            elif cls_loss is not None:
                total_loss = cls_loss

            if seg_loss_value is not None:
                self.statistics_dict["train"]["seg_loss"] += seg_loss_value * len(input_tensor)
            if cls_loss_value is not None:
                self.statistics_dict["train"]["cls_loss"] += cls_loss_value * len(input_tensor)

            # only backward if total_loss is a tensor
            if total_loss is not None:
                self.statistics_dict["train"]["loss"] += total_loss.item() * len(input_tensor)
                self.optimizer.zero_grad()
                total_loss.backward()
                # check for NaN or Inf gradients
                for name, param in self.model.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            print("BAD GRAD:", name)
                            break
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
            else:
                print("WARNING: no loss computed for this batch!")

            # update metrics
            if seg_out is not None and seg_target is not None:
                self.calculate_metric_and_update_statistcs(
                    seg_out.detach().cpu().float(),
                    seg_target.detach().cpu().float(),
                    len(input_tensor),
                    mode="train"
                )

            if cls_out is not None and cls_target is not None:
                cls_prob = torch.softmax(cls_out.detach(), dim=1)
                cls_pred = torch.argmax(cls_out.detach(), dim=1)

                self.metric_train["F1_MACRO"].update(cls_out.detach().cpu(), cls_target_idx.detach().cpu())
                self.metric_train["AUC_ROC"].update(cls_prob.detach().cpu(), cls_target_idx.detach().cpu())

                self.calculate_metric_and_update_statistcs(
                    cls_pred.cpu(),
                    cls_target_idx.detach().cpu(),
                    len(input_tensor),
                    mode="train"
                )

            if (batch_idx + 1) % self.terminal_show_freq == 0:
                self.log_training_progress(epoch, batch_idx)

    def valid_epoch(self, epoch):

        self.model.eval()
        cur_AUC = 0.0

        if "AUC_ROC" in self.metric_valid:
            self.metric_valid["AUC_ROC"].reset()
        if "F1_MACRO" in self.metric_valid:
            self.metric_valid["F1_MACRO"].reset()

        with torch.no_grad():

            for batch_idx, batch in enumerate(self.valid_data_loader):

                if self.opt["segmentation"] and self.opt["classification"]:
                    input_tensor, seg_target, cls_target = batch
                elif self.opt["segmentation"]:
                    input_tensor, seg_target = batch
                    cls_target = None
                elif self.opt["classification"]:
                    input_tensor, cls_target = batch
                    seg_target = None

                input_tensor = input_tensor.to(self.device)
                if seg_target is not None:
                    seg_target = seg_target.to(self.device, dtype=torch.float32)
                if cls_target is not None:
                    cls_target = cls_target.to(self.device)
                self.statistics_dict["valid"]["count"] += len(input_tensor)

                output = self.model(input_tensor)

                seg_out = None
                cls_out = None
                
                if isinstance(output, dict):
                    seg_out = output.get("segmentation")
                    cls_out = output.get("classification")
                elif isinstance(output, tuple):
                    if self.opt["segmentation"]:
                        seg_out = output[0] if len(output) > 0 else None
                    if self.opt["classification"]:
                        cls_out = output[1] if len(output) > 1 else None
                else:
                    if self.opt["segmentation"]:
                        seg_out = output
                    elif self.opt["classification"]:
                        cls_out = output

                if seg_out is not None and seg_target is not None:
                    if self.seg_classes == 1:
                        pred_prob = torch.sigmoid(seg_out)
                    else:
                        pred_prob = torch.softmax(seg_out, dim=1)

                    self.calculate_metric_and_update_statistcs(
                        pred_prob.detach().cpu().float(),
                        seg_target.detach().cpu().float(),
                        len(input_tensor),
                        loss=None,
                        mode="valid"
                    )

                if cls_out is not None and cls_target is not None:
                    cls_target_idx = cls_target.long()

                    cls_prob = torch.softmax(cls_out, dim=1)
                    cls_pred = torch.argmax(cls_out, dim=1)

                    self.metric_valid["AUC_ROC"].update(cls_prob.detach().cpu(), cls_target_idx.detach().cpu())
                    self.metric_valid["F1_MACRO"].update(cls_out.detach().cpu(), cls_target_idx.detach().cpu())

                    self.calculate_metric_and_update_statistcs(
                        cls_pred.detach().cpu(),
                        cls_target_idx.detach().cpu(),
                        len(input_tensor),
                        loss=None,
                        mode="valid"
                    )
            valid_count = self.statistics_dict["valid"]["count"]
            cur_JI = self.statistics_dict["valid"]["JI_sum"] / valid_count if valid_count > 0 else 0.0
            cur_AUC = self.metric_valid["AUC_ROC"].compute() if self.opt["classification"] else 0.0

            self.save_best_checkpoints(epoch, cur_JI, cur_AUC)

    def save_best_checkpoints(self, epoch, cur_JI, cur_AUC):
        # selecting the best complete model for each validation criterion
        #  - best_seg uses JI; best_cls uses AUC; best uses their average
        #  *note: each checkpoint contains one whole model from one epoch
        #  *note: equal scores keep the earlier selected checkpoint
        self.current_validation = {}
        if self.opt["segmentation"]: self.current_validation["ji"] = float(cur_JI)
        if self.opt["classification"]: self.current_validation["auc"] = float(cur_AUC)
        if self.opt["optimize_params"]: return

        save_seg = self.opt["segmentation"] and np.isfinite(cur_JI) and cur_JI > self.best_metric_seg
        save_cls = self.opt["classification"] and np.isfinite(cur_AUC) and cur_AUC > self.best_metric_cls
        save_joint = False
        if self.opt["segmentation"] and self.opt["classification"]:
            joint_score = (float(cur_JI) + float(cur_AUC)) / 2
            self.current_validation["joint_score"] = joint_score
            save_joint = np.isfinite(cur_JI) and np.isfinite(cur_AUC) and joint_score > self.best_metric_joint
            if save_joint: self.best_metric_joint = joint_score

        if save_seg: self.best_metric_seg = float(cur_JI)
        if save_cls: self.best_metric_cls = float(cur_AUC)
        if save_seg: self.save(epoch, cur_JI, self.best_metric_seg, type="best_seg")
        if save_cls: self.save(epoch, cur_AUC, self.best_metric_cls, type="best_cls")
        if save_joint: self.save(epoch, joint_score, self.best_metric_joint, type="best")

    def calculate_metric_and_update_statistcs(self, output, target, cur_batch_size, loss=None, mode="train"):
        output = output.detach().cpu()
        target = target.detach().cpu()
        is_seg_output = self.opt["segmentation"] and output.ndim == 4
        # check which task
        if is_seg_output:
            mask = torch.zeros(self.seg_classes)
        elif self.opt["classification"]:
            mask = torch.zeros(self.cls_classes)
        else:
            mask = torch.zeros(1)
        unique_index = torch.unique(target).int()
        for index in unique_index:
            if index < len(mask):
                mask[index] = 1
        for i, class_name in self.opt["index_to_class_dict"].items():
            if i < len(mask) and mask[i] == 1:
                self.statistics_dict[mode]["class_count"][class_name] += cur_batch_size
        for metric_name, metric_func in self.metric.items():
            if is_seg_output and metric_name in ["ACC_CLS", "F1_MACRO", "AUC_ROC"]:
                continue
            if (not is_seg_output) and metric_name in ["ACC_SEG", "DSC", "IoU", "JI"]:
                continue

            # segmentation metrics
            if metric_name == "IoU":
                area_intersect, area_union, _, _ = metric_func(output, target)
                area_intersect_np = area_intersect.numpy()
                area_union_np = area_union.numpy()

                if area_intersect_np.shape[0] != self.seg_classes:
                    tmp_intersect = np.zeros((self.seg_classes,), dtype=np.float32)
                    tmp_union = np.zeros((self.seg_classes,), dtype=np.float32)
                    length = min(area_intersect_np.shape[0], self.seg_classes)
                    tmp_intersect[:length] = area_intersect_np[:length]
                    tmp_union[:length] = area_union_np[:length]
                    area_intersect_np = tmp_intersect
                    area_union_np = tmp_union

                self.statistics_dict[mode]["total_area_intersect"] += area_intersect_np
                self.statistics_dict[mode]["total_area_union"] += area_union_np
            elif metric_name == "ACC_SEG":
                self.statistics_dict[mode]["ACC_seg_sum"] += metric_func(output, target) * cur_batch_size
            elif metric_name == "JI":
                batch_mean_JI = metric_func(output, target)
                self.statistics_dict[mode]["JI_sum"] += batch_mean_JI * cur_batch_size
            elif metric_name == "DSC":
                batch_mean_DSC = metric_func(output, target)
                self.statistics_dict[mode]["DSC_sum"] += batch_mean_DSC * cur_batch_size
            # classification metrics
            elif metric_name == "ACC_CLS":
                self.statistics_dict[mode]["ACC_cls_sum"] += metric_func(output, target) * cur_batch_size
            elif metric_name == "F1_MACRO":
                continue
            elif metric_name == "AUC_ROC":
                continue
            else:
                per_class_metric = metric_func(output, target)

                if not torch.is_tensor(per_class_metric):
                    per_class_metric = torch.tensor(per_class_metric)

                if per_class_metric.ndim == 0:
                    value = per_class_metric.item()
                    self.statistics_dict[mode][metric_name]["avg"] += value * cur_batch_size

                mask = mask[:len(per_class_metric)]
                valid_indices = (mask == 1).nonzero(as_tuple=True)[0]
                per_class_metric = per_class_metric[valid_indices] 
                
                self.statistics_dict[mode][metric_name]["avg"] += (torch.sum(per_class_metric) / torch.sum(mask)).item() * cur_batch_size

                for j, class_name in self.opt["index_to_class_dict"].items():
                    self.statistics_dict[mode][metric_name][class_name] += per_class_metric[j].item() * cur_batch_size

    def init_statistics_dict(self):
        statistics_dict = {
            "train": {
                metric_name: {class_name: 0.0 for _, class_name in self.opt["index_to_class_dict"].items()}
                for metric_name in self.opt["metric_names"]
            },
            "valid": {
                metric_name: {class_name: 0.0 for _, class_name in self.opt["index_to_class_dict"].items()}
                for metric_name in self.opt["metric_names"]
            }
        }
        seg_stat_classes = self.seg_classes if (self.opt["segmentation"] and self.seg_classes is not None) else 0
        statistics_dict["train"]["total_area_intersect"] = np.zeros((seg_stat_classes,))
        statistics_dict["train"]["total_area_union"] = np.zeros((seg_stat_classes,))
        statistics_dict["valid"]["total_area_intersect"] = np.zeros((seg_stat_classes,))
        statistics_dict["valid"]["total_area_union"] = np.zeros((seg_stat_classes,))
        statistics_dict["train"]["JI_sum"] = 0.0
        statistics_dict["valid"]["JI_sum"] = 0.0
        statistics_dict["train"]["ACC_seg_sum"] = 0.0
        statistics_dict["train"]["ACC_cls_sum"] = 0.0
        statistics_dict["valid"]["ACC_seg_sum"] = 0.0
        statistics_dict["valid"]["ACC_cls_sum"] = 0.0
        statistics_dict["train"]["DSC_sum"] = 0.0
        statistics_dict["valid"]["DSC_sum"] = 0.0
        for metric_name in self.opt["metric_names"]:
            statistics_dict["train"][metric_name]["avg"] = 0.0
            statistics_dict["valid"][metric_name]["avg"] = 0.0
        statistics_dict["train"]["loss"] = 0.0
        statistics_dict["train"]["seg_loss"] = 0.0
        statistics_dict["train"]["cls_loss"] = 0.0
        statistics_dict["train"]["class_count"] = {class_name: 0 for _, class_name in self.opt["index_to_class_dict"].items()}
        statistics_dict["valid"]["class_count"] = {class_name: 0 for _, class_name in self.opt["index_to_class_dict"].items()}
        statistics_dict["train"]["count"] = 0
        statistics_dict["valid"]["count"] = 0

        return statistics_dict

    def reset_statistics_dict(self):
        seg_stat_classes = self.seg_classes if (self.opt["segmentation"] and self.seg_classes is not None) else 0
        for phase in ["train", "valid"]:
            self.statistics_dict[phase]["count"] = 0
            self.statistics_dict[phase]["total_area_intersect"] = np.zeros((seg_stat_classes,))
            self.statistics_dict[phase]["total_area_union"] = np.zeros((seg_stat_classes,))
            self.statistics_dict[phase]["JI_sum"] = 0.0
            self.statistics_dict[phase]["ACC_seg_sum"] = 0.0
            self.statistics_dict[phase]["ACC_cls_sum"] = 0.0
            self.statistics_dict[phase]["DSC_sum"] = 0.0
            for _, class_name in self.opt["index_to_class_dict"].items():
                self.statistics_dict[phase]["class_count"][class_name] = 0
            if phase == "train":
                self.statistics_dict[phase]["loss"] = 0.0
                self.statistics_dict[phase]["seg_loss"] = 0.0
                self.statistics_dict[phase]["cls_loss"] = 0.0
            for metric_name in self.opt["metric_names"]:
                self.statistics_dict[phase][metric_name]["avg"] = 0.0
                for _, class_name in self.opt["index_to_class_dict"].items():
                    self.statistics_dict[phase][metric_name][class_name] = 0.0

    def save(self, epoch, metric, best_metric, type="normal"):
        state = {
            "epoch": epoch,
            "best_metric_seg": self.best_metric_seg,
            "best_metric_cls": self.best_metric_cls,
            "best_metric_joint": self.best_metric_joint,
            "validation": dict(self.current_validation),
            "checkpoint_selection": "whole_model_mean_validation_ji_auc_v1",
            "model_configuration": {
                "task": self.opt.get("task"),
                "classification_data_source": self.opt.get("classification_data_source", "classification"),
                "cls_loss": self.opt.get("cls_loss", "cross_entropy"),
                "cv_folds": self.opt.get("cv_folds", 0),
                "cv_fold": self.opt.get("cv_fold"),
                "class_weighting": self.opt.get("class_weighting", "none"),
                "minority_augmentation": self.opt.get("minority_augmentation", False),
                "class_weight": self.opt.get("class_weight"),
                "dimension": self.opt.get("dimension"),
                "scaling_version": self.opt.get("scaling_version"),
                "seg_guided_cls": self.opt.get("seg_guided_cls", False),
                "cls_head_variant": self.opt.get("cls_head_variant", "baseline")
            },
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict()
        }
        if type == "normal":
            save_filename = "{:04d}_{}_{:.4f}.state".format(epoch, self.opt["model_name"], metric)
        else:
            save_filename = '{}_{}.state'.format(type, self.opt["model_name"])
        save_path = os.path.join(self.checkpoint_dir, save_filename)
        torch.save(state, save_path)
        if type == "normal":
            save_filename = "{:04d}_{}_{:.4f}.pth".format(epoch, self.opt["model_name"], metric)
        else:
            save_filename = '{}_{}.pth'.format(type, self.opt["model_name"])
        save_path = os.path.join(self.checkpoint_dir, save_filename)
        torch.save(self.model.state_dict(), save_path)

    def load(self):
        if self.opt["resume"] is not None:
            checkpoint = torch.load(self.opt["resume"],map_location=self.device, weights_only=False)
            self.start_epoch = checkpoint["epoch"] + 1
            self.best_metric_seg = checkpoint.get("best_metric_seg", 0.0)
            self.best_metric_cls = checkpoint.get("best_metric_cls", 0.0)
            self.best_metric_joint = checkpoint.get("best_metric_joint", float("-inf"))
            self.current_validation = checkpoint.get("validation", {})
            if "best_metric_joint" not in checkpoint and self.opt["segmentation"] and self.opt["classification"]:
                print("Legacy checkpoint: joint-best selection starts with the resumed epochs; earlier epochs are not ranked.")
            self.model.load_state_dict(checkpoint["model"], strict=True)
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
            print(
                f"Resumed training from epoch {self.start_epoch}, "
                f"best_seg={self.best_metric_seg:.4f}, best_cls={self.best_metric_cls:.4f}"
            )
            return
        
        if self.opt["pretrain"] is not None:
            pretrain_state_dict = torch.load(self.opt["pretrain"], map_location=self.device, weights_only=False)
            if isinstance(pretrain_state_dict, dict):
                pretrain_state_dict = pretrain_state_dict.get("model", pretrain_state_dict)
            model_state_dict = self.model.state_dict()
            load_count = 0
            for param_name in model_state_dict.keys():
                if (param_name in pretrain_state_dict) and (model_state_dict[param_name].shape == pretrain_state_dict[param_name].shape):
                    model_state_dict[param_name].copy_(pretrain_state_dict[param_name])
                    load_count += 1
            self.model.load_state_dict(model_state_dict, strict=True)
            print("{:.2f}% of model parameters successfully loaded with training weights".format(100 * load_count / len(model_state_dict)))
            if not self.opt["optimize_params"]:
                utils.pre_write_txt("{:.2f}% of model parameters successfully loaded with training weights".format(100 * load_count / len(model_state_dict)), self.log_txt_path)
            return

    def log_training_progress(self, epoch, batch_idx):
        avg_total_loss = self.statistics_dict['train']['loss'] / max(1, self.statistics_dict['train']['count'])
        avg_seg_loss = self.statistics_dict['train'].get('seg_loss', 0.0) / max(1, self.statistics_dict['train']['count'])
        avg_cls_loss = self.statistics_dict['train'].get('cls_loss', 0.0) / max(1, self.statistics_dict['train']['count'])

        if self.opt["segmentation"] and self.opt["classification"]:
            log_str = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]  epoch:[{epoch:05d}/{self.end_epoch-1:05d}]  step:[{batch_idx+1:04d}/{len(self.train_data_loader):04d}]  lr:{self.optimizer.param_groups[0]['lr']:.6f}  total_loss:{avg_total_loss:.6f}  seg_loss:{avg_seg_loss:.6f}  cls_loss:{avg_cls_loss:.6f}"
        else:
            log_str = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]  epoch:[{epoch:05d}/{self.end_epoch-1:05d}]  step:[{batch_idx+1:04d}/{len(self.train_data_loader):04d}]  lr:{self.optimizer.param_groups[0]['lr']:.6f}  loss:{avg_total_loss:.6f}"

        print(log_str)
        if not self.opt["optimize_params"]:
            utils.pre_write_txt(log_str, self.log_txt_path)