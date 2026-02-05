import argparse
import logging
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn import BCEWithLogitsLoss
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import make_grid
from tqdm import tqdm
from itertools import cycle
import numpy as np
import cv2 

from dataloaders.dataset_C249 import (CovidDataSets, RandomGenerator)
from networks.net_factory import net_factory
from utils import losses, metrics, ramps
from utils.test_metric import get_model_metric


parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default='/home/comp/code/MaskLab/', help='Name of Experiment')
parser.add_argument('--dataset_name', type=str, default='COVID249', help='Name of dataset')
parser.add_argument('--excel_file_name', type=str, default='train_slice.xlsx', help='Name of dataset')
parser.add_argument('--exp', type=str, default='b6_e20_unet_real', help='experiment_name')

parser.add_argument('--model', type=str, default='unet', help='model_name')
parser.add_argument('--max_epoch', type=int, default=20, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=6, help='batch_size per gpu')
parser.add_argument('--deterministic', type=int,  default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float,  default=1e-2, help='segmentation network learning rate')
parser.add_argument('--patch_size', type=list,  default=[512, 512], help='patch size of network input')
parser.add_argument('--num_classes', type=int,  default=2, help='output channel of network')

args = parser.parse_args()



def train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    batch_size = args.batch_size
    max_epoch = args.max_epoch
    excel_file_name = args.excel_file_name

    # Define the dataset
    model = net_factory(net_type=args.model)
    real_train_dataset = CovidDataSets(root_path=args.root_path, dataset_name=args.dataset_name, file_name = excel_file_name, aug = True)
    real_dataloader = DataLoader(real_train_dataset, batch_size = batch_size, shuffle = True, num_workers = 4, pin_memory = True) 

    # start training    
    model.train()
    ce_loss = CrossEntropyLoss()
    dice_loss = losses.DiceLoss(num_classes)
    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    # define useful attributes
    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("{} iterations per epoch".format(len(real_dataloader)))

    iter_num = 0
    best_performance = 0.0
    max_iterations = max_epoch * len(real_dataloader)

    tbar = tqdm(range(max_iterations), ncols=70)
    real_dataloader_iter = iter(real_dataloader)
    for batch_idx in tbar:
        # load real data
        try:
            input_r, target_r, file_name_r , lung_r, _ = real_dataloader_iter.next()
        except StopIteration:
            real_dataloader_iter = iter(real_dataloader)
            input_r, target_r, file_name_r , lung_r, _ = real_dataloader_iter.next()

        # send to cuda
        input_r, target_r, lung_r = input_r.cuda(non_blocking=True), target_r.cuda(non_blocking=True), lung_r.cuda(non_blocking=True)        
        # form input batch
        volume_batch = input_r
        label_batch = target_r
        # send to model
        outputs = model(volume_batch)
        
        # calculate loss
        outputs_soft = torch.softmax(outputs, dim=1)
        loss_ce = ce_loss(outputs, label_batch[:].long())
        loss_dice = dice_loss(outputs_soft, label_batch.unsqueeze(1))
        loss = 0.5 * (loss_dice + loss_ce)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Update the learning rate using a decay formula based on the current iteration number
        lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_
        iter_num = iter_num + 1

        # write loss
        writer.add_scalar('info/lr', lr_, iter_num)
        writer.add_scalar('info/total_loss', loss, iter_num)
        writer.add_scalar('info/loss_ce', loss_ce, iter_num)
        writer.add_scalar('info/loss_dice', loss_dice, iter_num)
        logging.info('iteration %d : loss : %f, loss_ce: %f, loss_dice: %f' %(iter_num, loss.item(), loss_ce.item(), loss_dice.item()))


        # evaluation
        if iter_num % 2000 == 0:
            # evaluate model 
            model.eval()
            nsd, dice, hau = get_model_metric(args = args, model = model, snapshot_path=snapshot_path, model_name='model_iter_{}'.format(iter_num))
            # write metric
            writer.add_scalar('info/model_val_mean_nsd', nsd, iter_num)
            writer.add_scalar('info/model_val_mean_dice', dice, iter_num)
            writer.add_scalar('info/model_val_mean_hau', dice, iter_num)
            # save model
            if dice > best_performance:
                best_performance = dice
                save_mode_path = os.path.join(snapshot_path, 'model_iter_{}_{}_{}.pth'.format(iter_num, round(nsd, 4), round(dice, 4)))
                save_best = os.path.join(snapshot_path,'{}_best_model.pth'.format(args.model))
                torch.save(model.state_dict(), save_mode_path)
                torch.save(model.state_dict(), save_best)
            logging.info('iter %d model : nsd : %f dice : %f hau : %f' % (iter_num, nsd, dice, hau))
            model.train()

    writer.close()


if __name__ == "__main__":
    # fix random seed
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    seed = 66
    print("[ Using Seed : ", seed, " ]")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

    snapshot_path = "{}/exp_real/{}/exp_{}".format(args.root_path, args.dataset_name, args.exp)
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)

    logging.basicConfig(filename=snapshot_path+"/log.txt", level=logging.INFO, format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
