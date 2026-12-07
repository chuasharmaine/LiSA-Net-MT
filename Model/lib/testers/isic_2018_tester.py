# -*- encoding: utf-8 -*-
"""
@author   :   yykzjh    
@Contact  :   1378453948@qq.com
@DateTime :   2024/01/01 00:33
@Version  :   1.0
@License  :   (C)Copyright 2024
"""
import os
import csv
import cv2
import numpy as np
from sklearn.metrics import roc_auc_score
from PIL import Image
from tqdm import tqdm

import torch

from torchvision import transforms
from lib.explainability.gradcam import GradCam


class ISIC2018Tester:
    """
    Tester class
    """

    def __init__(self, opt, model, metrics=None):
        self.opt = opt
        self.model = model
        self.metrics = metrics
        self.device = self.opt["device"]

        self.statistics_dict = self.init_statistics_dict()

    def inference(self, image_path, output_path):
        test_transforms = transforms.Compose([
            transforms.Resize(self.opt["resize_shape"]),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.opt["normalize_means"], std=self.opt["normalize_stds"])
        ])

        image_pil = Image.open(image_path).convert("RGB")
        w, h = image_pil.size
        image = test_transforms(image_pil)

        self.model.eval()
        with torch.no_grad():
            image = torch.unsqueeze(image, dim=0)
            image = image.to(self.device)
            output = self.model(image)

        # gradcam
        if not hasattr(self, "gradcam"):
            self.gradcam = GradCam(self.model)
        
        gradcam_img = image.clone().requires_grad_(True)
        raw_cam, vis_cam = self.gradcam(gradcam_img)
        gradcam = vis_cam[0]

        if isinstance(output, dict):
            seg_out = output.get("segmentation") if self.opt.get("segmentation") else None
            cls_out = output.get("classification") if self.opt.get("classification") else None
        elif isinstance(output, tuple):
            if self.opt.get("segmentation") and len(output) > 0:
                seg_out = output[0]
            if self.opt.get("classification") and len(output) > 1:
                cls_out = output[1]
        else:
            if self.opt.get("segmentation"):
                seg_out = output
            elif self.opt.get("classification"):
                cls_out = output

        # Segmentation output
        if seg_out is not None and output_path is not None:
            segmented_image = torch.argmax(seg_out, dim=1).squeeze(0).to(dtype=torch.uint8).cpu().numpy()
            segmented_image = cv2.resize(segmented_image, (w, h), interpolation=cv2.INTER_AREA)
            segmented_image[segmented_image == 1] = 255
            cv2.imwrite(output_path, segmented_image)
            print("Save segmented image to {}".format(output_path))

        # Classification output
        if cls_out is not None:
            pred_class = torch.argmax(cls_out, dim=1).item()
            print("Predicted class:", self.opt["index_to_class_dict"][pred_class])

    def evaluation(self, dataloader):
        self.reset_statistics_dict()

        if "AUC_ROC" in self.metrics:
            self.metrics["AUC_ROC"].reset()
        if "F1_MACRO" in self.metrics:
            self.metrics["F1_MACRO"].reset()

        self.model.eval()

        with torch.no_grad():
            for batch in tqdm(dataloader, leave=True):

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
                    seg_target = seg_target.to(self.device)

                if cls_target is not None:
                    cls_target = cls_target.to(self.device)

                output = self.model(input_tensor)

                seg_out, cls_out = None, None
                if isinstance(output, dict):
                    seg_out = output.get("segmentation") if self.opt.get("segmentation") else None
                    cls_out = output.get("classification") if self.opt.get("classification") else None
                elif isinstance(output, tuple):
                    if self.opt.get("segmentation") and len(output) > 0:
                        seg_out = output[0]
                    if self.opt.get("classification") and len(output) > 1:
                        cls_out = output[1]
                else:
                    if self.opt.get("segmentation"):
                        seg_out = output
                    elif self.opt.get("classification"):
                        cls_out = output

                if seg_out is not None:
                    self.calculate_metric_and_update_statistcs(
                        seg_out.cpu(),
                        seg_target.cpu(),
                        len(seg_target),
                        task="segmentation"
                    )

                if cls_out is not None:
                    self.calculate_metric_and_update_statistcs(
                        cls_out.cpu(),
                        cls_target.cpu(),
                        len(cls_target),
                        task="classification"
                    )

        if self.opt["segmentation"]:
            class_IoU = self.statistics_dict["total_area_intersect"] / self.statistics_dict["total_area_union"]
            class_IoU = np.nan_to_num(class_IoU)
            seg_count = max(1, self.statistics_dict["seg_count"])
            dsc = self.statistics_dict["DSC_sum"] / seg_count
            JI = self.statistics_dict["JI_sum"] / seg_count
            ACC_seg = self.statistics_dict["ACC_seg_sum"] / seg_count if "ACC_SEG" in self.statistics_dict else 0
            print("valid_DSC:{:.6f}  valid_IoU:{:.6f}  valid_ACC:{:.6f}  valid_JI:{:.6f}".format(dsc, class_IoU[1], ACC_seg, JI))
        if self.opt["classification"]:
            ACC_cls = self.statistics_dict.get("ACC_cls_sum", 0) / max(1, self.statistics_dict["cls_count"])
            AUC_ROC = self.metrics["AUC_ROC"].compute()
            F1_MACRO = self.metrics["F1_MACRO"].compute()
            
            print("valid_ACC_cls:{:.6f}  valid_AUC_ROC:{:.6f}  valid_F1_MACRO:{:.6f}".format(ACC_cls, AUC_ROC, F1_MACRO))
            if self.opt.get("three_group_report", False):
                self.write_three_group_report()
            else:
                self.write_classification_report()

    def report_stem(self):
        stem = os.path.splitext(self.opt["pretrain"])[0]
        tag = self.opt.get("output_tag")
        return f"{stem}_{tag}" if tag else stem

    def write_three_group_report(self):
        """Evaluate grouped predictions without changing the seven-class checkpoint."""
        class_names = [self.opt["index_to_class_dict"][i] for i in range(self.opt["cls_classes"])]
        groups = {
            "Malignant": ("MEL", "BCC"),
            "Premalignant": ("AKIEC",),
            "Benign": ("NV", "BKL", "DF", "VASC"),
        }
        if set(class_names) != {name for members in groups.values() for name in members}:
            raise ValueError("Three-group report requires the seven ISIC classes")

        probabilities = np.asarray(self.classification_probabilities, dtype=np.float64)
        targets = np.asarray(self.classification_targets, dtype=np.int64)
        group_names = list(groups)
        grouped_probabilities = np.column_stack([
            probabilities[:, [class_names.index(name) for name in groups[group]]].sum(axis=1)
            for group in group_names
        ])
        class_to_group = {
            class_names.index(name): group_index
            for group_index, group in enumerate(group_names)
            for name in groups[group]
        }
        grouped_targets = np.asarray([class_to_group[int(target)] for target in targets])
        grouped_predictions = np.argmax(grouped_probabilities, axis=1)
        confusion = np.zeros((3, 3), dtype=np.int64)
        np.add.at(confusion, (grouped_targets, grouped_predictions), 1)

        rows = []
        for index, name in enumerate(group_names):
            tp = int(confusion[index, index])
            support = int(confusion[index].sum())
            predicted = int(confusion[:, index].sum())
            precision = tp / predicted if predicted else 0.0
            recall = tp / support if support else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            rows.append([name, support, predicted, precision, recall, f1])

        accuracy = float(np.trace(confusion) / len(targets))
        macro_f1 = float(np.mean([row[5] for row in rows]))
        # Match the original report's macro one-vs-rest AUC convention.
        auc = float(roc_auc_score(
            np.eye(3, dtype=np.int64)[grouped_targets], grouped_probabilities,
            average="macro", multi_class="ovr"
        ))
        print("THREE-GROUP (post-hoc, no retraining): "
              f"ACC={accuracy:.6f} AUC_ROC={auc:.6f} F1_MACRO={macro_f1:.6f}")
        for name, support, _, precision, recall, f1 in rows:
            print(f"{name}: support={support} precision={precision:.6f} "
                  f"recall={recall:.6f} f1={f1:.6f}")

        stem = self.report_stem()
        summary_path = stem + "_three_group_summary.csv"
        report_path = stem + "_three_group_per_class.csv"
        confusion_path = stem + "_three_group_confusion_matrix.csv"
        with open(summary_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["grouping", "accuracy", "auc_roc_macro_ovr", "macro_f1", "samples"])
            writer.writerow(["MEL+BCC / AKIEC / NV+BKL+DF+VASC", accuracy, auc, macro_f1, len(targets)])
        with open(report_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["group", "support", "predicted", "precision", "recall", "f1"])
            writer.writerows(rows)
        with open(confusion_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["actual / predicted"] + group_names)
            for index, name in enumerate(group_names):
                writer.writerow([name] + confusion[index].tolist())
        print(f"Saved three-group reports: {summary_path}, {report_path}, {confusion_path}")

    # write per-class classification report and confusion matrix to CSV files 
    # for each class: support, predicted, precision, recall, F1 score
    def write_classification_report(self):
        targets = np.asarray(self.classification_targets, dtype=int)
        predictions = np.asarray(self.classification_predictions, dtype=int)
        num_classes = self.opt["cls_classes"]
        confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
        np.add.at(confusion, (targets, predictions), 1)

        rows = []
        recalls = []
        for class_index in range(num_classes):
            true_positive = confusion[class_index, class_index]
            support = confusion[class_index].sum()
            predicted = confusion[:, class_index].sum()
            precision = true_positive / predicted if predicted else 0.0
            recall = true_positive / support if support else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            recalls.append(recall)
            rows.append([
                self.opt["index_to_class_dict"][class_index], int(support), int(predicted),
                precision, recall, f1
            ])

        print("valid_BALANCED_ACC:{:.6f}".format(float(np.mean(recalls))))
        for class_name, support, _, precision, recall, f1 in rows:
            print(
                f"{class_name}: support={support} precision={precision:.6f} "
                f"recall={recall:.6f} f1={f1:.6f}"
            )

        checkpoint_stem = self.report_stem()
        report_path = checkpoint_stem + "_per_class.csv"
        confusion_path = checkpoint_stem + "_confusion_matrix.csv"
        with open(report_path, "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["class", "support", "predicted", "precision", "recall", "f1"])
            writer.writerows(rows)
        with open(confusion_path, "w", newline="") as file:
            writer = csv.writer(file)
            class_names = [self.opt["index_to_class_dict"][i] for i in range(num_classes)]
            writer.writerow(["actual / predicted"] + class_names)
            for class_index, class_name in enumerate(class_names):
                writer.writerow([class_name] + confusion[class_index].tolist())
        print(f"Saved per-class report: {report_path}")
        print(f"Saved confusion matrix: {confusion_path}")

    def calculate_metric_and_update_statistcs(self, output, target, cur_batch_size, task="segmentation"):
        
        num_classes = (
            self.opt["seg_classes"] if task == "segmentation"
            else self.opt["cls_classes"]
        )

        unique_index = torch.unique(target).int()
        mask = torch.zeros(num_classes, dtype=torch.float32)
        for index in unique_index:
            if 0 <= index < num_classes:
                mask[index] = 1

        if task == "segmentation":
            self.statistics_dict["seg_count"] += cur_batch_size
        else:
            self.statistics_dict["cls_count"] += cur_batch_size
            self.classification_predictions.extend(torch.argmax(output, dim=1).tolist())
            self.classification_targets.extend(target.tolist())
            if self.opt.get("three_group_report", False):
                self.classification_probabilities.extend(torch.softmax(output, dim=1).tolist())
        for i, class_name in self.opt["index_to_class_dict"].items():
            if i >= num_classes:
                continue

            if i in unique_index:
                self.statistics_dict["class_count"][class_name] += cur_batch_size

        for metric_name, metric_func in self.metrics.items():
            if task == "segmentation":
                if metric_name in {"ACC_CLS", "AUC_ROC", "F1_MACRO"}:
                    continue
                if metric_name == "IoU":
                    area_intersect, area_union, _, _ = metric_func(output, target)
                    self.statistics_dict["total_area_intersect"] += area_intersect.numpy()
                    self.statistics_dict["total_area_union"] += area_union.numpy()
                elif metric_name == "ACC_SEG":
                    self.statistics_dict["ACC_seg_sum"] += metric_func(output, target) * cur_batch_size
                elif metric_name == "JI":
                    batch_mean_JI = metric_func(output, target)
                    self.statistics_dict["JI_sum"] += batch_mean_JI * cur_batch_size
                elif metric_name == "DSC":
                    batch_mean_DSC = metric_func(output, target)
                    self.statistics_dict["DSC_sum"] += batch_mean_DSC * cur_batch_size
                else:
                    per_class_metric = metric_func(output, target)
                    per_class_metric = per_class_metric * mask
                    self.statistics_dict[metric_name]["avg"] += (torch.sum(per_class_metric) / torch.sum(mask)).item() * cur_batch_size
                    for j, class_name in self.opt["index_to_class_dict"].items():
                        self.statistics_dict[metric_name][class_name] += per_class_metric[j].item() * cur_batch_size
            elif task == "classification":
                if metric_name in {"ACC_SEG", "DSC", "IoU", "JI"}:
                    continue
                if metric_name == "ACC_CLS":
                    self.statistics_dict["ACC_cls_sum"] += metric_func(output, target) * cur_batch_size
                elif metric_name == "AUC_ROC":
                    probs = torch.softmax(output, dim=1)
                    self.metrics["AUC_ROC"].update(probs.cpu(), target.cpu())

                elif metric_name == "F1_MACRO":
                    self.metrics["F1_MACRO"].update(output.cpu(), target.cpu())

    def init_statistics_dict(self):
        statistics_dict = {
            metric_name: {class_name: 0.0 for _, class_name in self.opt["index_to_class_dict"].items()}
            for metric_name in self.opt["metric_names"]
        }
        num_classes = self.opt.get("seg_classes", 2) if self.opt.get("segmentation") else self.opt.get("cls_classes", 7)
        statistics_dict["total_area_intersect"] = np.zeros((num_classes,))
        statistics_dict["total_area_union"] = np.zeros((num_classes,))
        statistics_dict["JI_sum"] = 0.0
        statistics_dict["ACC_seg_sum"] = 0.0
        statistics_dict["ACC_cls_sum"] = 0.0
        statistics_dict["DSC_sum"] = 0.0
        for metric_name in self.opt["metric_names"]:
            statistics_dict[metric_name]["avg"] = 0.0
        statistics_dict["class_count"] = {class_name: 0 for _, class_name in self.opt["index_to_class_dict"].items()}
        statistics_dict["seg_count"] = 0
        statistics_dict["cls_count"] = 0

        return statistics_dict

    def reset_statistics_dict(self):
        self.classification_predictions = []
        self.classification_targets = []
        self.classification_probabilities = []
        self.statistics_dict["seg_count"] = 0
        self.statistics_dict["cls_count"] = 0
        num_classes = (
            self.opt["seg_classes"] if self.opt.get("segmentation") 
            else self.opt["cls_classes"]
        )
        self.statistics_dict["total_area_intersect"] = np.zeros((num_classes,))
        self.statistics_dict["total_area_union"] = np.zeros((num_classes,))
        self.statistics_dict["JI_sum"] = 0.0
        self.statistics_dict["ACC_seg_sum"] = 0.0
        self.statistics_dict["ACC_cls_sum"] = 0.0
        self.statistics_dict["DSC_sum"] = 0.0
        for _, class_name in self.opt["index_to_class_dict"].items():
            self.statistics_dict["class_count"][class_name] = 0
        for metric_name in self.opt["metric_names"]:
            self.statistics_dict[metric_name]["avg"] = 0.0
            for _, class_name in self.opt["index_to_class_dict"].items():
                self.statistics_dict[metric_name][class_name] = 0.0

    def load(self):
        checkpoint = torch.load(self.opt["pretrain"], map_location=self.device, weights_only=False)
        pretrain_state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(pretrain_state_dict, dict):
            raise TypeError("Checkpoint must be a model state_dict or contain one under 'model' or 'state_dict'.")
        model_state_dict = self.model.state_dict()
        # checking checkpoint compatibility before evaluation
        #  - every model entry must be present and have the expected shape
        #  - reject extra entries that may belong to a different model setup
        #  *note: check everything before changing any of the model weights
        missing_keys = []
        unexpected_keys = []
        incompatible_keys = []
        for name, value in model_state_dict.items():
            if name not in pretrain_state_dict:
                missing_keys.append(name)
            elif not isinstance(pretrain_state_dict[name], torch.Tensor):
                incompatible_keys.append(name + " (not a tensor)")
            elif value.shape != pretrain_state_dict[name].shape:
                incompatible_keys.append(
                    f"{name}: expected {tuple(value.shape)}, got {tuple(pretrain_state_dict[name].shape)}"
                )
        for name in pretrain_state_dict:
            if name not in model_state_dict:
                unexpected_keys.append(str(name))

        if missing_keys or unexpected_keys or incompatible_keys:
            raise RuntimeError(
                "Checkpoint does not match the model; evaluation stopped. "
                "Check the model, task, scaling version, class counts, and guidance toggle.\n"
                f"Missing keys: {missing_keys}\n"
                f"Unexpected keys: {unexpected_keys}\n"
                f"Incompatible entries: {incompatible_keys}"
            )

        self.model.load_state_dict(pretrain_state_dict, strict=True)
        print("100.00% of model state entries successfully loaded with training weights")