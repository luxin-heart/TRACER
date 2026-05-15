import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
import math

class ClusterLoss(nn.Module):
    def __init__(
            self,
            n_classes,
            device=torch.device("cuda:0"),
            temperature=0.5,
    ):
        super(ClusterLoss, self).__init__()
        self.n_classes = n_classes
        self.temperature = temperature
        self.device = device

        self.mask = self.mask_correlated_clusters(n_classes)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.similarity_f = nn.CosineSimilarity(dim=2)

    def mask_correlated_clusters(self, n_classes):
        N = 2 * n_classes
        mask = torch.ones(N, N)
        mask.fill_diagonal_(0)
        for i in range(n_classes):
            mask[i, i + n_classes] = 0
            mask[i + n_classes, i] = 0
        mask = mask.bool()
        return mask

    def normalizeLabel(self, c_i, c_j):
        c_i = torch.square(c_i)
        c_j = torch.square(c_j)
        p_i = c_i.sum(dim=0).view(-1)
        c_i /= p_i
        p_i = c_i.sum(dim=1).view(-1)
        c_i /= p_i.unsqueeze(1)
        p_j = c_j.sum(dim=0).view(-1)
        c_j /= p_j
        p_j = c_j.sum(dim=1).view(-1)
        c_j /= p_j.unsqueeze(1)
        return c_i, c_j

    def forward(self, c_i, c_j):
        p_i = c_i.sum(dim=0).view(-1)
        p_i /= p_i.sum()
        neg_entropy_i = math.log(p_i.size(0)) + (p_i * torch.log(p_i)).sum()
        p_j = c_j.sum(0).view(-1)
        p_j /= p_j.sum()
        neg_entropy_j = math.log(p_j.size(0)) + (p_j * torch.log(p_j)).sum()
        neg_entropy_loss = neg_entropy_i + neg_entropy_j

        c_i = c_i.t()
        c_j = c_j.t()
        N = 2 * self.n_classes
        c = torch.cat((c_i, c_j), dim=0)

        sim = self.similarity_f(c.unsqueeze(1),
                                c.unsqueeze(0)) / self.temperature

        sim_i_j = torch.diag(sim, self.n_classes)
        sim_j_i = torch.diag(sim, -self.n_classes)

        positive_clusters = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_clusters = sim[self.mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_clusters.device).long()
        logits = torch.cat((positive_clusters, negative_clusters), dim=-1)
        loss = self.criterion(logits, labels)
        loss /= N

        return loss + 1. * neg_entropy_loss

class Encoder(Module):
    def __init__(self, in_features, out_features, n_clusters, dropout=0.0, act=nn.LeakyReLU(0.2), tau = 0.2,alpha = 1.0):
        super(Encoder, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.act = act
        self.tau = tau
        self.weight1 = Parameter(torch.FloatTensor(self.in_features, self.out_features))
        self.weight2 = Parameter(torch.FloatTensor(self.out_features, self.in_features))
        self.reset_parameters()
        self.sigm = nn.Sigmoid()
        self.n_clusters = n_clusters
        self.emb_norm = nn.LayerNorm(self.out_features)
        ##############################################################
        ##############################################################

        self.Instance_projector = nn.Sequential(
            nn.Linear(self.out_features, self.out_features),
            nn.LayerNorm(self.out_features),
            nn.ReLU(inplace=True),
            nn.Linear(self.out_features, self.out_features),
        )

        self.Cluster_projector = nn.Sequential(
            nn.Linear(self.out_features, self.out_features),
            nn.LayerNorm(self.out_features),
            nn.ReLU(inplace=True),
            nn.Linear(self.out_features, self.n_clusters),
            nn.Softmax(dim=1)

        )

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight1)
        torch.nn.init.xavier_uniform_(self.weight2)


    def forward(self, feat, feat_a, adj):
        z = F.dropout(feat, self.dropout, self.training)
        z = torch.mm(z, self.weight1)
        z = torch.mm(adj, z)

        hiden_emb = z

        h = torch.mm(z, self.weight2)
        h = torch.mm(adj, h)

        z_a = F.dropout(feat_a, self.dropout, self.training)
        z_a = torch.mm(z_a, self.weight1)
        z_a = torch.mm(adj, z_a)

        emb = self.emb_norm(self.act(z))
        emb_a = self.emb_norm(self.act(z_a))

        dec = F.normalize(self.Instance_projector(emb), dim=1)
        dec_a = F.normalize(self.Instance_projector(emb_a), dim=1)

        label = self.Cluster_projector(emb)
        label_a = self.Cluster_projector(emb_a)


        return hiden_emb, emb ,h, dec, dec_a, label, label_a

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def semi_loss_without_negtive(self,z1: torch.Tensor, z2: torch.Tensor):
        f = lambda x: torch.exp(x / self.tau)

        between_sim = f(self.sim(z1, z2))
        refl_sim = f(self.sim(z1, z1))

        return -torch.log(between_sim.diag()/
                          between_sim.sum(1))

    def semi_loss(self, z1: torch.Tensor, z2: torch.Tensor):
        f = lambda x: torch.exp(x / 0.5)
        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))

        return -torch.log(
            between_sim.diag()
            / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))


    def contrastive_loss(self, z, z_a):
        l1 = self.semi_loss(z, z_a)
        l2 = self.semi_loss(z_a, z)

        ret = (l1 + l2) * 0.5
        ret = ret.mean()
        return ret

    def contrastive_loss_without_negtive(self, z, z_a):
        l1 = self.semi_loss_without_negtive(z, z_a)
        l2 = self.semi_loss_without_negtive(z_a, z)
        ret = (l1 + l2) * 0.5
        ret = ret.mean()
        return ret

    def nei_con_loss(self, z1: torch.Tensor, z2: torch.Tensor, adj):
        adj  = adj - torch.diag_embed(adj.diag())

        adj[adj > 0] = 1  # Convert to binary: 1 if probability >= 0.5, 0 otherwise
        nei_count = torch.sum(adj, 1) * 2 + 1  # intra-view nei+inter-view nei+self inter-view
        nei_count = torch.squeeze(torch.tensor(nei_count))

        f = lambda x: torch.exp(x / self.tau)
        intra_view_sim = f(self.sim(z1, z1))
        inter_view_sim = f(self.sim(z1, z2))

        loss = (inter_view_sim.diag() + (intra_view_sim.mul(adj)).sum(1) + (inter_view_sim.mul(adj)).sum(1)) / (
                intra_view_sim.sum(1))

        loss = loss / nei_count

        return -torch.log(loss)

    def nei_contrastive_loss(self, z1: torch.Tensor, z2: torch.Tensor, adj,
                         mean: bool = True):
        l1 = self.nei_con_loss(z1, z2, adj)
        l2 = self.nei_con_loss(z2, z1, adj)
        ret = (l1 + l2) * 0.5
        ret = ret.mean() if mean else ret.sum()

        return ret






