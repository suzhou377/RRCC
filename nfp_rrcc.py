import torch
import torch.nn.functional as F
from torch.autograd import Variable
from utils.kmeans import kmeans
from utils.function import encode_onehot, calculate_prototype
def rrcc_loss(model,
             move_average,
             cross_fusion,
             confidence_mlp,
             task_mlp_one,
             task_mlp_two,
             x_nat,
             y,
             optimizer,
             prototype_contrastive,
             natural_proto_pool,
             robust_proto_pool,
             proto_momentum,
             unique_label,
             criterion_nll,
             criterion_kl,
             step_size=2/255,
             epsilon=8/255,
             theta1=1,
             theta2=1,
             num_classes=10,
             epoch=0):
    model.eval()
    if epoch <= 40:  
        perturb_steps = 0
    elif epoch <= 80: 
        perturb_steps = 1
        step_size = epsilon
    else:  
        perturb_steps = 10
    if perturb_steps > 0:
        x_adv = x_nat.detach() + torch.FloatTensor(*x_nat.shape).uniform_(-epsilon, epsilon).to(x_nat.device)
        for _ in range(perturb_steps):
            x_adv.requires_grad_()
            with torch.enable_grad():
                loss_pgd = F.cross_entropy(model(x_adv)[0], y)
            grad = torch.autograd.grad(loss_pgd, [x_adv])[0]
            x_adv = x_adv.detach() + step_size * torch.sign(grad.detach())
            x_adv = torch.min(torch.max(x_adv, x_nat - epsilon), x_nat + epsilon)
            x_adv = torch.clamp(x_adv, 0.0, 1.0)
    else:
        x_adv = x_nat.detach() + torch.FloatTensor(*x_nat.shape).uniform_(-epsilon, epsilon).to(x_nat.device)
    x_adv = Variable(torch.clamp(x_adv, 0.0, 1.0), requires_grad=False)
    model.train()
    optimizer.zero_grad()
    nat_logit, nat_emb = model(x_nat)
    adv_logit, adv_emb = model(x_adv)
    classifier = model.linear
    adv_logit = classifier(adv_emb)
    adv_logit_one = task_mlp_one(adv_emb)
    adv_logit_two = task_mlp_two(adv_emb)
    with torch.no_grad():
        move_nat_logit, move_nat_emb = move_average(x_nat)
        _, move_adv_emb = move_average(x_adv)
    labels_onehot = encode_onehot(y, n_classes=10)
    if epoch <= 40:
        ce_loss = F.cross_entropy(adv_logit, y)
    else:
        ce_loss = (F.cross_entropy(adv_logit, y) + F.cross_entropy(adv_logit_one, y) + F.cross_entropy(adv_logit_two,  y) +
                   confidence_mlp(emb=adv_emb, logit=adv_logit, labels=y, labels_onehot=labels_onehot, criterion=criterion_nll) +
                   confidence_mlp(emb=adv_emb, logit=adv_logit_one, labels=y, labels_onehot=labels_onehot, criterion=criterion_nll) +
                   confidence_mlp(emb=adv_emb, logit=adv_logit_two, labels=y, labels_onehot=labels_onehot, criterion=criterion_nll)) / 6
    if epoch <= 40:
        nat_prototype = calculate_prototype(nat_emb.detach(), y, unique_label, y)
        adv_prototype = calculate_prototype(adv_emb.detach(), y, unique_label, y)
    else:
        move_nat_emb = cross_fusion(move_nat_emb.detach(), natural_proto_pool)
        nat_cluster, nat_prototype = kmeans(move_nat_emb.detach(), num_clusters=num_classes, unique_label=unique_label, y=y, distance='cosine')
        move_adv_emb = cross_fusion(move_adv_emb.detach(), robust_proto_pool)
        adv_cluster, adv_prototype = kmeans(move_adv_emb.detach(), num_clusters=num_classes, unique_label=unique_label, y=y, distance='cosine')
        cld_loss = (prototype_contrastive(nat_emb, nat_prototype, labels=nat_cluster) +
                    prototype_contrastive(adv_emb, adv_prototype, labels=adv_cluster)) / 2
        align_loss = criterion_kl(F.log_softmax(adv_logit, dim=1), F.softmax(move_nat_logit.detach(), dim=1))
    if epoch <= 40:
        loss = ce_loss
    else:
        loss = ce_loss + theta1 * cld_loss + theta2 * align_loss
    if epoch <= 40:
        natural_proto_pool = proto_momentum * natural_proto_pool + (1 - proto_momentum) * nat_prototype
        robust_proto_pool = proto_momentum * robust_proto_pool + (1 - proto_momentum) * adv_prototype
    else:
        pass
    return loss, natural_proto_pool.detach(), robust_proto_pool.detach()
