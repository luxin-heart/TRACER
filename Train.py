import torch
import time
import random
import numpy as np
import sys
import random
import copy
from preprocess import *
from model import *
from tqdm import tqdm
from torch import nn
import torch.nn.functional as F
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc
from sklearn.cluster import KMeans
import datetime

class TRACER_Model():
    def __init__(self,
                 adata,
                 device=torch.device('cuda'),
                 learning_rate=0.001,
                 weight_decay=0.000,
                 epochs=500,
                 n_top_genes=3000,
                 dim_output = 128,
                 random_seed=2025,
                 n_neighbors=3,
                 n_clusters = 10,
                 alpha=10,
                 beta=0.2,
                 gama=0.5,
                 ):
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.n_top_genes = n_top_genes
        self.alpha = alpha
        self.beta = beta
        self.gama = gama
        self.random_seed = random_seed
        self.n_neighbors = n_neighbors
        self.adata = adata
        self.n_clusters = n_clusters


        fix_seed(self.random_seed)

        if 'highly_variable' not in adata.var.keys():
            preprocess(self.adata, self.n_top_genes)

        if 'feat' not in adata.obsm.keys():
            get_feature(self.adata)

        if 'adj' not in adata.obsm.keys():
            construct_interaction(self.adata, self.n_neighbors)

        self.features = torch.FloatTensor(self.adata.obsm['feat'].copy()).to(self.device)

        self.adj = self.adata.obsm['graph_neigh']

        self.dim_input = self.features.shape[1]

        self.dim_output = dim_output

        self.adj = preprocess_adj(self.adj)
        self.adj = torch.FloatTensor(self.adj).to(self.device)


    def train(self):
        self.model = Encoder(self.dim_input, self.dim_output,self.n_clusters).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), self.learning_rate,
                                          weight_decay=self.weight_decay)

        self.cluster_loss = ClusterLoss(self.n_clusters,self.device)

        print('Begin to train ST data...')



        loss_list = []
        for epoch in tqdm(range(self.epochs)):
            self.model.train()

            self.features_a = permutation(self.features).to(self.device)

            self.hidden_feat, self.emb,self.h, self.dec,self.dec_a, label, label_a = self.model(self.features,
                                                                       self.features_a,
                                                                       self.adj)

            # ===== pretrain losses =====

            loss_rec = F.mse_loss(self.features, self.h)

            loss_ins = self.model.nei_contrastive_loss(self.dec,self.dec_a,self.adj)

            loss_clu = self.cluster_loss(label,label_a)

            loss = self.alpha * loss_rec + self.beta * loss_ins + self.gama * loss_clu

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            loss_list.append(loss.item())

            tqdm.write(
                f"Epoch [{epoch + 1}/{self.epochs}] "
                f"Loss_rec: {loss_rec.item():.4f}, "
                f"Loss_ins: {loss_ins.item():.4f}, "
                f"Loss_clu: {loss_clu.item():.4f}, "
                f"Loss_total: {loss.item():.4f}"
            )

        plt.figure(figsize=(10, 5))
        plt.plot(loss_list, label='Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss Over Epochs')
        plt.legend()
        plt.show()

        print("Optimization finished for ST data!")
        with torch.no_grad():
            self.emb = self.model(self.features, self.features_a, self.adj)[0].detach().cpu().numpy()
            self.h = self.model(self.features, self.features_a, self.adj)[2].detach().cpu().numpy()
            self.adata.obsm['emb'] = self.emb
            self.adata.obsm['rec'] = self.h
            return self.adata

