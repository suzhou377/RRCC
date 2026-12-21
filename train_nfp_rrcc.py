from __future__ import print_function
import os
import copy
import torch
import argparse
import numpy as np
from torch import nn
import torch.optim as optim
from torchvision import transforms
from model.resnet import ResNet18
from utils.function import ProtoCrossAttn, dual_mlp, ConfidenceLabelLoss, PrototypeSupConLoss, EMAModel
from loss.nfp_rrcc import rrcc_loss
from utils.dataset import CIFAR10
parser = argparse.ArgumentParser(description='Adversarial Training')
parser.add_argument('--train-batch-size', type=int, default=128, metavar='N', help='training batch size')
parser.add_argument('--test-batch-size', type=int, default=100, metavar='N', help='testing batch size')
parser.add_argument('--epochs', type=int, default=120, metavar='N', help='epochs')
parser.add_argument('--weight-decay', default=5e-4, type=float, metavar='W')
parser.add_argument('--lr', type=float, default=0.1, metavar='LR', help='learning rate')
parser.add_argument('--momentum', type=float, default=0.9, metavar='M', help='SGD momentum')
parser.add_argument('--epsilon', default=8/255, help='radii of perturbation')
parser.add_argument('--size', default=2/255, help='perturb step size')
parser.add_argument('--steps', default=10, help='perturb number of steps')
parser.add_argument('--theta1', type=int, default=8, metavar='S', help='adapter loss')
parser.add_argument('--theta2', type=int, default=16, metavar='S', help='adapter loss')
parser.add_argument('--temp', default=0.2, help='temperature')
parser.add_argument('--num-classes', type=float, default=10, metavar='M', help='class number')
parser.add_argument('--feat-dim', type=float, default=512, metavar='M', help='prototype dim')
parser.add_argument('--hidden-dim', type=float, default=64, metavar='M', help='prototype dim')
parser.add_argument('--proto-num', type=float, default=10, metavar='M', help='prototype number')
parser.add_argument('--proto-dim', type=float, default=512, metavar='M', help='prototype dim')
parser.add_argument('--proto-momentum', type=float, default=0.9, metavar='M', help='prototype momentum')
parser.add_argument('--head', type=float, default=8, metavar='M', help='prototype dim')
parser.add_argument('--ema-end', default=41, type=int, help='end epoch of move_average training')
parser.add_argument('--tau', default=1, help='exponential move average')
parser.add_argument('--seed', type=int, default=0, metavar='S', help='random seed')
parser.add_argument('--no-cuda', action='store_true', default=False, help='disables CUDA training')
parser.add_argument('--model-dir', default='./nfp_rrcc', help='directory of model for saving checkpoint')
args = parser.parse_args()
def makedir(path):
    if not os.path.exists(path):
        os.makedirs(path)
makedir(args.model_dir)
use_cuda = not args.no_cuda and torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")
kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {}
def set_seed(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
set_seed(args)
def adjust_learning_rate(args, optimizer, epoch):
    lr = args.lr
    if epoch >= 40:
        lr = args.lr * 0.1
    if epoch >= 80:
        lr = args.lr * 0.01
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
transform_train = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()])
transform_test = transforms.Compose([transforms.ToTensor()])
train_dataset = CIFAR10(root='./cifar10_data', train=True, download=False, transform=transform_train)
test_dataset = CIFAR10(root='./cifar10_data', train=False, download=False, transform=transform_test)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.train_batch_size, shuffle=True, **kwargs)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.test_batch_size, shuffle=False, **kwargs)
def train(args, model, move_average, cross_fusion, confidence_mlp, task_mlp_one, task_mlp_two,
          train_loader, optimizer, prototype_contrastive, natural_proto_pool, robust_proto_pool, proto_momentum,
          unique_label, epoch, criterion_nll, criterion_kl):
    model.train()
    for batch_idx, (data, target, index) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss, robust_accuracy, natural_accuracy, previous_natural_pool, previous_robust_pool = rrcc_loss(model=model,
                                                           move_average=move_average,
                                                           cross_fusion=cross_fusion,
                                                           confidence_mlp=confidence_mlp,
                                                           task_mlp_one=task_mlp_one,
                                                           task_mlp_two=task_mlp_two,
                                                           x_nat=data,
                                                           y=target,
                                                           optimizer=optimizer,
                                                           prototype_contrastive=prototype_contrastive,
                                                           natural_proto_pool=natural_proto_pool,
                                                           robust_proto_pool=robust_proto_pool,
                                                           proto_momentum=proto_momentum,
                                                           unique_label=unique_label,
                                                           criterion_nll=criterion_nll,
                                                           criterion_kl=criterion_kl,
                                                           step_size=args.pgd_step_size,
                                                           epsilon=args.epsilon,
                                                           theta1=args.theta1,
                                                           theta2=args.theta2,
                                                           num_classes=args.classes,
                                                           epoch=epoch)
        natural_proto_pool, robust_proto_pool = previous_natural_pool, previous_robust_pool
        loss.backward()
        optimizer.step()
        move_average.update(epoch, ema_epoch=args.ema_end, decay=args.tau)
def main(args):
    model = ResNet18(num_classes=args.num_classes).to(device)
    task_mlp_one, task_mlp_two = dual_mlp(input_size=args.feat_dim, output_size=args.num_classes).to(device), dual_mlp(input_size=args.feat_dim, output_size=args.num_classes).to(device)
    confidence_mlp = ConfidenceLabelLoss(emb_dim=args.feat_dim, hidden=args.hidden_dim, temp=args.temp).to(device)
    cross_fusion = ProtoCrossAttn(D=args.feat_dim, n_head=args.head).to(device)
    ema_model = copy.deepcopy(model)
    move_average = EMAModel(model=model, ema_model=ema_model, update_bn=True)
    natural_proto_pool = torch.zeros(args.proto_num, args.proto_dim).to(device)
    robust_proto_pool = torch.zeros(args.proto_num, args.proto_dim).to(device)
    all_params = [
        {'params': model.parameters(), 'lr': args.lr},
        {'params': confidence_mlp.parameters(), 'lr': args.lr},
        {'params': task_mlp_one.parameters(), 'lr': args.lr},
        {'params': task_mlp_two.parameters(), 'lr': args.lr},
        {'params': cross_fusion.parameters(), 'lr': args.lr},
    ]
    optimizer = optim.SGD(all_params, momentum=args.momentum, weight_decay=args.weight_decay)
    for module in [confidence_mlp, task_mlp_one, task_mlp_two, cross_fusion]:
        for p in module.parameters():
            p.requires_grad = False
        module.eval()
    unique_label = torch.arange(0, args.proto_num)
    prototype_contrastive = PrototypeSupConLoss()
    criterion_nll = nn.NLLLoss()
    criterion_kl = nn.KLDivLoss(reduction='batchmean')
    for epoch in range(41, args.epochs + 1):
        if epoch == 41:
            for module in [confidence_mlp, task_mlp_one, task_mlp_two, cross_fusion]:
                for p in module.parameters():
                    p.requires_grad = True
                module.train()
        if epoch >= 41:
            for p in model.linear.parameters():
                p.requires_grad = False
        if epoch <= 40:
            proto_momentum = args.proto_momentum
        else:
            proto_momentum = 1.
        adjust_learning_rate(args, optimizer, epoch)
        print('=============================Training Epoch {}================================='.format(epoch))
        train(args, model, move_average,
          cross_fusion, confidence_mlp, task_mlp_one, task_mlp_two, train_loader, optimizer, prototype_contrastive, natural_proto_pool, robust_proto_pool, proto_momentum,
          unique_label, epoch, criterion_nll, criterion_kl)
    return

if __name__ == '__main__':
    main(args)

