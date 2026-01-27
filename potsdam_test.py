import ttach as tta
import multiprocessing.pool as mpp
import multiprocessing as mp
import time
from train import *
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

classes = ('ImSurf', 'Building', 'LowVeg', 'Tree', 'Car', 'Clutter')


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def label2rgb(mask):
    h, w = mask.shape[0], mask.shape[1]
    mask_rgb = np.zeros(shape=(h, w, 3), dtype=np.uint8)
    mask_convert = mask[np.newaxis, :, :]
    mask_rgb[np.all(mask_convert == 3, axis=0)] = [0, 255, 0]
    mask_rgb[np.all(mask_convert == 0, axis=0)] = [255, 255, 255]
    mask_rgb[np.all(mask_convert == 1, axis=0)] = [255, 0, 0]
    mask_rgb[np.all(mask_convert == 2, axis=0)] = [255, 255, 0]
    mask_rgb[np.all(mask_convert == 4, axis=0)] = [0, 204, 255]
    mask_rgb[np.all(mask_convert == 5, axis=0)] = [0, 0, 255]
    return mask_rgb


def img_writer(inp):
    (mask, mask_id, rgb) = inp
    if rgb:
        mask_name_tif = mask_id + '.png'
        mask_tif = label2rgb(mask)
        cv2.imwrite(mask_name_tif, mask_tif)
    else:
        mask_png = mask.astype(np.uint8)
        mask_name_png = mask_id + '.png'
        cv2.imwrite(mask_name_png, mask_png)


def get_args():
    parser = argparse.ArgumentParser()
    arg = parser.add_argument
    arg("-c", "--config_path", type=Path, required=True, help="Path to  config")
    arg("-o", "--output_path", type=Path, help="Path where to save resulting masks.", required=True)
    arg("-t", "--tta", help="Test time augmentation.", default=None, choices=[None, "d4", "lr"])
    arg("--rgb", help="whether output rgb images", action='store_true')
    return parser.parse_args()


def main():
    seed_everything(42)
    args = get_args()
    config = py2cfg(args.config_path)
    args.output_path.mkdir(exist_ok=True, parents=True)
    model = Supervision_Train.load_from_checkpoint(
        os.path.join(config.weights_path, config.test_weights_name + '.ckpt'), config=config)
    model.cuda()
    model.eval()
    evaluator = Evaluator(num_class=config.num_classes)
    evaluator.reset()
    if args.tta == "lr":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip()
            ]
        )
        model = tta.SegmentationTTAWrapper(model, transforms)
    elif args.tta == "d4":
        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip(),
                tta.Rotate90(angles=[90]),
                tta.Scale(scales=[0.5, 0.75, 1.0, 1.25, 1.5], interpolation='bicubic', align_corners=False)
            ]
        )
        model = tta.SegmentationTTAWrapper(model, transforms)

    test_dataset = config.test_dataset

    bf_list = []
    bf_per_cls_list = []

    cd_list = []
    cd_per_cls_list = []
    tprec_per_cls_list = []
    trec_per_cls_list = []

    with torch.no_grad():
        test_loader = DataLoader(
            test_dataset,
            batch_size=2,
            num_workers=4,
            pin_memory=True,
            drop_last=False,
        )
        results = []
        for input in tqdm(test_loader):
            raw_predictions = model(input['img'].cuda())  # NxCxHxW

            image_ids = input["img_id"]
            masks_true = input['gt_semantic_seg']  # NxHxW

            raw_predictions = nn.Softmax(dim=1)(raw_predictions)
            predictions = raw_predictions.argmax(dim=1)  # NxHxW (torch)

            for i in range(raw_predictions.shape[0]):
                mask_pred = predictions[i].cpu().numpy().astype(np.int32)
                mask_gt = masks_true[i].cpu().numpy().astype(np.int32)
                evaluator.add_batch(pre_image=mask_pred, gt_image=mask_gt)

                bf_macro, bf_per_cls = evaluator.BFScore(
                    gt=mask_gt,
                    pred=mask_pred,
                    tolerance=1,
                    ignore_index=len(classes),
                    average="macro"
                )
                bf_list.append(bf_macro)
                bf_per_cls_list.append(bf_per_cls)

                # >>> clDice:
                cd_macro, cd_per_cls, tprec_per_cls, trec_per_cls = evaluator.clDice(
                    gt=mask_gt,
                    pred=mask_pred,
                    ignore_index=len(classes),
                    average="macro"
                )

                cd_list.append(cd_macro)
                cd_per_cls_list.append(np.asarray(cd_per_cls))
                tprec_per_cls_list.append(np.asarray(tprec_per_cls))
                trec_per_cls_list.append(np.asarray(trec_per_cls))

                mask_name = image_ids[i]
                results.append((mask_pred, str(args.output_path / mask_name), args.rgb))

    iou_per_class = evaluator.Intersection_over_Union()
    f1_per_class = evaluator.F1()
    OA = evaluator.OA()

    for class_name, class_iou, class_f1 in zip(config.classes, iou_per_class, f1_per_class):
        print('F1_{}:{}, IOU_{}:{}'.format(class_name, class_f1, class_name, class_iou))

    print('F1:{}, mIOU:{}, OA:{}'.format(np.nanmean(f1_per_class[:-1]), np.nanmean(iou_per_class[:-1]), OA))

    # >>> BFScore: final report
    bf_macro_mean = float(np.mean(bf_list[:-1])) if len(bf_list) else 0.0
    bf_per_cls_mean = np.mean(np.stack(bf_per_cls_list, axis=0), axis=0) if len(bf_per_cls_list) else None

    print('BFScore@1px (macro): {}'.format(bf_macro_mean))
    if bf_per_cls_mean is not None:
        for class_name, bf_c in zip(config.classes, bf_per_cls_mean):
            print('BF_{}: {}'.format(class_name, float(bf_c)))

    cd_macro_mean = float(np.mean(cd_list)) if len(cd_list) else 0.0
    cd_per_cls_mean = np.mean(np.stack(cd_per_cls_list, axis=0), axis=0) if len(cd_per_cls_list) else None
    tprec_per_cls_mean = np.mean(np.stack(tprec_per_cls_list, axis=0), axis=0) if len(tprec_per_cls_list) else None
    trec_per_cls_mean = np.mean(np.stack(trec_per_cls_list, axis=0), axis=0) if len(trec_per_cls_list) else None

    print('clDice (macro): {}'.format(cd_macro_mean))
    if cd_per_cls_mean is not None:
        for class_name, cd_c in zip(config.classes, cd_per_cls_mean):
            print('clDice_{}: {}'.format(class_name, float(cd_c)))

    if tprec_per_cls_mean is not None and trec_per_cls_mean is not None:
        for class_name, tp_c, tr_c in zip(config.classes, tprec_per_cls_mean, trec_per_cls_mean):
            print('tprec_{}: {}, trec_{}: {}'.format(class_name, float(tp_c), class_name, float(tr_c)))


if __name__ == "__main__":
    main()
