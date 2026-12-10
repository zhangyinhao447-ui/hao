 # -*- coding: utf-8 -*-
"""
Created on Mon Nov 21 08:59:04 2024

@author: hjl


ACGAN for signal
Add coral loss for transferlearning 
2024.10.28

main1 

"""

import argparse
import os
import random
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data

from torch.nn import functional as F
from torch.nn.utils import spectral_norm

import torchvision
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
# from IPython.display import HTML
from torch.utils.data import Dataset,DataLoader,TensorDataset
from sklearn.metrics import accuracy_score
import datetime
import scipy.io as sio#read mat
from sklearn.model_selection import train_test_split

#%%
parser = argparse.ArgumentParser(description='Pytorch DCGAN Example')
parser.add_argument('--FileName', type=str, default='FeaData2_True512.mat', metavar='N')
parser.add_argument('--LoadPath', type=str, default="./", metavar='N')
parser.add_argument('--SavePath', type=str, default="./out/", metavar='N')
parser.add_argument('--lr', type=float, default=0.001, metavar='LR')
parser.add_argument('--epochs', type=int, default=100, metavar='N')
parser.add_argument('--batch_size', type=int, default=64, metavar='N')
parser.add_argument('--latent_dim', type=int, default=100, metavar='N')
parser.add_argument('--SizeGenerator', type=int, default=64, metavar='N')
parser.add_argument('--n_classes', type=int, default=3, metavar='N')

args = parser.parse_args()


#%%
# torch.cuda.set_device(0)
# torch.backends.cudnn.enable =True
# torch.backends.cudnn.benchmark = True
manualSeed = 999
print("Random Seed: ", manualSeed)
random.seed(manualSeed)
torch.manual_seed(manualSeed)

CUDA=True  # False True
# device = torch.device("cuda" if CUDA else "cpu")
# Number of GPUs available. Use 0 for CPU mode.
ngpu = 1
device = torch.device("cuda" if (CUDA and torch.cuda.is_available() and ngpu > 0) else "cpu")

if CUDA:
    torch.cuda.manual_seed(manualSeed)
#%%
def datanorm(x,Xyuan):
    lb=0
    ub=1
    n=x.shape[1]
    sca=np.zeros((n,1))
    mina=np.zeros((n,1))
    maxa=np.zeros((n,1))
    for i in np.arange(n):
        mina[i]=np.min(Xyuan[:,i])
        maxa[i]=np.max(Xyuan[:,i])
        sca[i] = maxa[i] - mina[i]
    A=np.zeros((n,1))
    B=np.zeros((n,1))
    xscaled=np.zeros((x.shape[0],n))
    
    for i in np.arange(n):
        if sca[i]:
             A[i] = (ub - lb)/sca[i]
             B[i] = lb - A[i]*mina[i]
             xscaled[:,i] = A[i]*x[:,i] + B[i]
    return xscaled

def coral(source, target):

    d = source.size(1)  # dim vector

    source_c = compute_covariance(source)
    target_c = compute_covariance(target)

    loss = torch.sum(torch.mul((source_c - target_c), (source_c - target_c)))

    loss = loss / (4 * d * d)
    return loss

def compute_covariance(input_data):
    """
    Compute Covariance matrix of the input data
    """
    n = input_data.size(0)  # batch_size

    # Check if using gpu or cpu
    if input_data.is_cuda:
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    id_row = torch.ones(n).reshape(1, n).to(device=device)
    sum_column = torch.mm(id_row, input_data)
    mean_column = torch.div(sum_column, n)
    term_mul_2 = torch.mm(mean_column.t(), mean_column)
    d_t_d = torch.mm(input_data.t(), input_data)
    c = torch.add(d_t_d, (-1 * term_mul_2)) * 1 / (n - 1)

    return c
#%%
ClassType=[0,1,2]
TASKNUM = 3  # number of tasks

batch_size = args.batch_size

latent_dim = args.latent_dim
lr = args.lr
n_classes=TASKNUM

LoadFilePath="..\\Data\\"
SaveFilePath="..\\Data\\"
# SaveFilePath=".\\out1\\"

FileRollSpeed=['2000','2600','3200']

Xtr=[0 for _ in range(TASKNUM)]
Ytr=[0 for _ in range(TASKNUM)]
Xts=[0 for _ in range(TASKNUM)]
Yts=[0 for _ in range(TASKNUM)]

#different work condition ,same type
for NumSpeed in range(TASKNUM):
    #print(NumSpeed)
    speedTag=FileRollSpeed[NumSpeed]
    loadFileName='Data_512_'+speedTag+'.mat'#  
    loadIndexFileName='Data_SelectIndex_'+speedTag+'.mat'
    
    #load data
    DataTemp5=sio.loadmat(LoadFilePath+loadFileName)['fftMat_X']
    selectIndexTemp5=sio.loadmat(LoadFilePath+loadIndexFileName)['selectInd_X']
    LabelTemp5=sio.loadmat(LoadFilePath+loadFileName)['labMat_X']
    
    BoolIndex=[selectIndexTemp5[0,FaultTag]==1 for FaultTag in ClassType]
    #data=np.vstack([DataTemp5[0,FaultTag][selectIndexTemp5[0,FaultTag],:] for FaultTag in ClassType])
    dataList=[DataTemp5[0,FaultTag] for FaultTag in ClassType]
    dataListNorm=[datanorm(i.T,i.T).T for i in dataList]
    labelList=[LabelTemp5[0,FaultTag] for FaultTag in ClassType]
    
    data=np.vstack([dataListNorm[FaultTag][BoolIndex[FaultTag].flatten(),:] for FaultTag in ClassType])
    label=np.vstack([labelList[FaultTag][BoolIndex[FaultTag].flatten(),:] for FaultTag in ClassType])
    #data=np.hstack([data,np.zeros([data.shape[0],2])])# hht add two dim
    
    Xtr[NumSpeed],Xts[NumSpeed],Ytr_temp,Yts_temp=train_test_split(data,label,test_size = 0.3,random_state=7,shuffle=True)
    Ytr[NumSpeed]=Ytr_temp.flatten()
    Yts[NumSpeed]=Yts_temp.flatten() 
    
dataloader_tr = [DataLoader(TensorDataset(torch.tensor(Xtr[i]).reshape(-1,1,512).float(),torch.tensor(Ytr[i]).long()),
                      shuffle = True, drop_last=True,batch_size = batch_size) for i in range(TASKNUM)]
dataloader_ts = [DataLoader(TensorDataset(torch.tensor(Xts[i]).reshape(-1,1,512).float(),torch.tensor(Yts[i]).long()),
                      shuffle = True, drop_last=True,batch_size = batch_size)for i in range(TASKNUM)]

#%% define function 
class Hinge(nn.Module):
    def forward(self, pred_real, pred_fake=None):
        if pred_fake is not None:
            loss_real = F.relu(1 - pred_real).mean()
            loss_fake = F.relu(1 + pred_fake).mean()
            return loss_real + loss_fake
        else:
            loss = -pred_real.mean()
            return loss
class Wasserstein(nn.Module):
    def forward(self, pred_real, pred_fake=None):
        if pred_fake is not None:
            loss_real = -pred_real.mean()
            loss_fake = pred_fake.mean()
            loss = loss_real + loss_fake
            return loss
        else:
            loss = -pred_real.mean()
            return loss
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Lin') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        nn.init.constant_(m.bias.data, 1)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)

def accuracy(y_pred,y_true):
    #accracy1 = np.mean((torch.argmax(y_pred,1)==torch.argmax(y_true,1)).numpy())
    y_pred_cls = torch.argmax(y_pred,dim=1).data
    return accuracy_score(y_true,y_pred_cls)

metric_func = accuracy
#%% Att layer
class selfattention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels
        self.query = nn.Conv1d(in_channels, in_channels // 2, kernel_size = 1, stride = 1)
        self.key   = nn.Conv1d(in_channels, in_channels // 2, kernel_size = 1, stride = 1)
        self.value = nn.Conv1d(in_channels, in_channels, kernel_size = 1, stride = 1)
        self.gamma = nn.Parameter(torch.zeros(1))  #gamma为一个衰减参数，由torch.zero生成，nn.Parameter的作用是将其转化成为可以训练的参数.
        self.softmax = nn.Softmax(dim = -1)
    def forward(self, input):
        batch_size, channels, width = input.shape
        q = self.query(input).permute(0, 2, 1)
        k = self.key(input)
        v = self.value(input)
        #print(q.shape)
        #print(k.shape)
        #q: B, H * W, C // 8 x k: B, C // 8, H * W -> attn_matrix: B, H * W, H * W
        attn_matrix = torch.bmm(q, k)  #torch.bmm进行tensor矩阵乘法,q与k相乘得到的值为attn_matrix.
        #print(attn_matrix.shape)
        #q[32, 1024,1] k[32, 1, 1024] ->[32, 1024,1024]     a(b,h,w) b(b,w,m)  torch.bmm(a,b)(b,h,m)
        attn_matrix = self.softmax(attn_matrix)#经过一个softmax进行缩放权重大小.
        self.out = torch.bmm(v, attn_matrix.permute(0, 2, 1))# v and input !!!  #tensor.permute将矩阵的指定维进行换位.这里将1于2进行换位。
        #V[32, 8, 1024] attn_matrix[32,1024,1024]  ->  out[32,8,1024]
        #[a,b,c][a,c,d]->bmm->[a,b,d]
        self.w=attn_matrix.permute(0, 2, 1)
        return self.out * self.gamma + input
    
#%% Generator
class Generator(nn.Module):
    def __init__(self,ngpu):
        super(Generator, self).__init__()
        self.ngpu = ngpu
        self.label_class = nn.Embedding(n_classes, latent_dim) #latent_dim=100
        #self.label_domain = nn.Embedding(TASKNUM, 512) #latent_dim=100
        
        self.l1 = nn.Sequential(
            spectral_norm(nn.ConvTranspose1d(in_channels = 100, out_channels = 256, kernel_size = 8)),
            nn.LayerNorm([256, 8]),
            nn.ReLU()
        )
        self.l2 = nn.Sequential(
            spectral_norm(nn.ConvTranspose1d(256, 128, 8, 4, 2)),
            nn.LayerNorm([128, 32]),
            nn.ReLU()
        )
        self.l3 = nn.Sequential(
            spectral_norm(nn.ConvTranspose1d(128, 64, 8, 4, 2)),
            nn.LayerNorm([64, 128]),
            nn.ReLU()
        )
        self.last = nn.Sequential(
            spectral_norm(nn.ConvTranspose1d(64, 3, 8, 4, 2)),
            nn.Sigmoid(),
        )
        self.attn0 = selfattention(256)
        self.attn1 = selfattention(128)
        self.attn2 = selfattention(64)
        
    def forward(self, noise, labels, domainLabel):
        out = torch.mul(self.label_class(labels), noise)
        out = out.view(out.shape[0],100,1)
        
        #print(out.shape)
        out = self.l1(out)
        #out = self.attn0(out)
        #print(out.shape)
        out = self.l2(out)
        #print(out.shape)
        #out = self.attn1(out)
        out = self.l3(out)
        #out = self.attn2(out)
        out = self.last(out)
        return out

model = Generator(ngpu)
print(model)
x = torch.rand(10, 100)
l= torch.randint(0,3,[10])
d= torch.randint(0,3,[10])
out = model(x,l,d)
print(out.shape)

#%% Discriminator Att with weight
class Discriminator(nn.Module):
    def __init__(self,ngpu):
        super(Discriminator, self).__init__()
        self.ngpu = ngpu
        def discriminator_block(in_filters, out_filters, bn=True):
            """Returns layers of each discriminator block"""
            block = [nn.Conv1d(in_filters, out_filters, 3, 2, 1), nn.LeakyReLU(0.2, inplace=True), nn.Dropout(0.25)]
            if bn:
                block.append(nn.BatchNorm1d(out_filters, 0.8))
            return block
        
        self.linearIn1 = nn.Linear(1,32)
        self.linearIn2 = nn.Linear(1,32)
        self.linearIn3 = nn.Linear(1,32)
        self.attn_w = selfattention(32)
        
        #self.linearIn4 = nn.Linear(20,1)
        # Output layers
        self.conv_blocks1 = nn.Sequential(
            *discriminator_block(32, 32, bn=False),
            *discriminator_block(32, 32),
            *discriminator_block(32, 32),
        )
        
        self.adv_layer1 = nn.Sequential(nn.Linear(2048, 1), nn.Sigmoid())  # 2048 10240
        self.adv_layer2 = nn.Sequential(nn.Linear(2048, 50), nn.Sigmoid())  # 2048 10240
        self.aux_layer = nn.Sequential(nn.Linear(2048, n_classes), nn.Softmax(dim=1))
        
    def forward(self, img):
        #print(img[0].shape)
        self.Input = [img[i].permute(0,2,1)for i in range(TASKNUM)]
        out1 = self.linearIn1(self.Input[0])
        out2 = self.linearIn2(self.Input[1])
        out3 = self.linearIn3(self.Input[2])
        # #print(out3.shape)
        out=[out1,out2,out3]
        out = [out[i].permute(0,2,1)for i in range(TASKNUM)]
        self.x1=out
        
        out = [self.attn_w(out[i])for i in range(TASKNUM)]
        self.w1=self.attn_w.w
        
        out=[self.conv_blocks1(out[i]) for i in range(TASKNUM)]
        
        outF = [out[i].view(out[i].shape[0], -1) for i in range(TASKNUM)]
        #print(out[0].shape)
        validity_class = [self.adv_layer1(outF[i])for i in range(TASKNUM)]
        validity_domain = [self.adv_layer2(outF[i])for i in range(TASKNUM)]
        label = [self.aux_layer(outF[i])for i in range(TASKNUM)]
        
        return validity_class,validity_domain,label

model = Discriminator(ngpu)
print(model)
d = [torch.rand(10, 1, 512),torch.rand(10, 1, 512),torch.rand(10, 1, 512)]
validity_class,validity_domain, label = model(d)
print(validity_class[0].shape)
print(label[0].shape)

#print("Att")
#print(model.w1.shape)
# print(model.w2.shape)


#%%
netG = Generator(ngpu).to(device)
netG.apply(weights_init)
#print(netG)

# Create the Discriminator
netD = Discriminator(ngpu).to(device)
netD.apply(weights_init)
#print(netD)

criterion = nn.BCELoss()

adversarial_loss = torch.nn.BCELoss()
auxiliary_loss = torch.nn.CrossEntropyLoss()

real_label = 1.
fake_label = 0.

optimizerD = optim.Adam(netD.parameters(), lr=lr, betas=(0.5, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=lr, betas=(0.5, 0.999))

# Training Loop
fake_list = []
noise_list =[]
noiseLabel_list =[]

G_losses = []
D_losses = []
PredAcc = []
TrueAcc = []
FakeAcc = []
iters = 0

num_epochs=args.epochs
NoiseGenAndSaveTimes=8

#%% train is over, now input test data.

Ts_G_losses = []
Ts_D_losses = []
Ts_PredAcc = []
Ts_TrueAcc = []
Ts_FakeAcc = []

print("Starting Test Loop...")
def TestProcess():
    with torch.no_grad():

        
        noise =torch.tensor(np.random.normal(0, 1, (batch_size, latent_dim)), dtype=torch.float,device=device)
        gen_labels=torch.tensor(np.random.randint(0,n_classes, batch_size),dtype=torch.int64, device=device)
        domainLabel = torch.cat([torch.full((batch_size,),0, dtype=torch.int32, device=device),
                                    torch.full((batch_size,),1, dtype=torch.int32, device=device),
                                    torch.full((batch_size,),2, dtype=torch.int32, device=device)])
        
        ts_correct_sum=0
        ts_true_sum=0
        ts_fake_sum=0
        
        DataZip=zip(*dataloader_ts)
        for i, data in enumerate(DataZip):
            imgs=[xy[0].to(device) for xy in data]  #xy[0] 是x，xy[1]是y
            labels=[xy[1].to(device) for xy in data]
            real_imgs = imgs
            real_labels = labels
            b_size = batch_size
            
            valid_3dim = torch.full((b_size,TASKNUM), real_label, dtype=torch.float, device=device)
            valid = torch.cat([valid_3dim[:,i].view(valid_3dim.shape[0],1)for i in range(valid_3dim.shape[1])],dim=0)
            
            fake_3dim = torch.full((b_size,TASKNUM), fake_label, dtype=torch.float, device=device)
            fake = torch.cat([fake_3dim[:,i].view(fake_3dim.shape[0],1)for i in range(fake_3dim.shape[1])],dim=0)
            with torch.no_grad():
                gen_imgs = netG(noise,gen_labels,domainLabel)
            gen_imgs_list=[gen_imgs[:,i,:].view(gen_imgs.shape[0],1,gen_imgs.shape[2]) for i in range(0,gen_imgs.shape[1])]
            with torch.no_grad():
                validity_list,validity_list_domain, pred_label_list = netD(gen_imgs_list)
            validity=torch.cat([validity_list[i]for i in range(len(validity_list))],dim=0)
            
            pred_label=torch.cat([pred_label_list[i]for i in range(len(pred_label_list))],dim=0)
            gen_labels_3dim=torch.cat([gen_labels for _ in range(len(pred_label_list))],dim=0)
            
            ts_g_loss = 0.5 * (adversarial_loss(validity, valid) + auxiliary_loss(pred_label, gen_labels_3dim))
            with torch.no_grad():
                gen_imgs = netG(noise,gen_labels,domainLabel)
            
            real_imgs_list=[real_imgs[i].view(real_imgs[i].shape[0],1,real_imgs[i].shape[2]) for i in range(len(real_imgs))]
            with torch.no_grad():
                real_pred_list,real_pred_domain, real_aux_list = netD(real_imgs_list)
            real_pred=torch.cat([real_pred_list[i]for i in range(len(real_pred_list))],dim=0)
            
            real_aux=torch.cat([real_aux_list[i]for i in range(len(real_aux_list))],dim=0)
            
            real_labels_3dim=torch.cat([real_labels[i] for i in range(len(real_labels))],dim=0)
            
            d_real_loss = (adversarial_loss(real_pred, valid)+ auxiliary_loss(real_aux,real_labels_3dim)) / 2
            
            gen_imgs_list=[gen_imgs[:,i,:].view(gen_imgs.shape[0],1,gen_imgs.shape[2]) for i in range(0,gen_imgs.shape[1])]
            with torch.no_grad():
                fake_pred_list,fake_pred_domain, fake_aux_list = netD(gen_imgs_list)
            fake_pred=torch.cat([fake_pred_list[i]for i in range(len(fake_pred_list))],dim=0)
            
            fake_aux=torch.cat([fake_aux_list[i]for i in range(len(fake_aux_list))],dim=0)
            
            d_fake_loss = (adversarial_loss(fake_pred, fake) + auxiliary_loss(fake_aux, gen_labels_3dim)) / 2
            
            ts_d_loss = (d_real_loss + d_fake_loss) / 2 #+ 0.1*loss_F + 0.001*loss_F1 #+0.01*loss_F
            
            labels_3dim=torch.cat([labels[i] for i in range(len(labels))],dim=0)
            
            pred = np.concatenate([real_aux.data.cpu().numpy(), fake_aux.data.cpu().numpy()], axis=0)
            gt = np.concatenate([labels_3dim.data.cpu().numpy(), gen_labels_3dim.data.cpu().numpy()], axis=0)
            ts_d_acc = np.mean(np.argmax(pred, axis=1) == gt)
            
            predT = real_aux.data.cpu().numpy()
            gtT = labels_3dim.data.cpu().numpy()
            ts_d_accT = np.mean(np.argmax(predT, axis=1) == gtT)
            
            predF = fake_aux.data.cpu().numpy()
            gtF = gen_labels_3dim.data.cpu().numpy()
            ts_d_accF = np.mean(np.argmax(predF, axis=1) == gtF)
            
            
            ts_correct_sum = ts_correct_sum+ts_d_acc
            ts_true_sum = ts_true_sum+ts_d_accT
            ts_fake_sum = ts_fake_sum+ts_d_accF
            
        Ts_G_losses.append(ts_g_loss.item())
        Ts_D_losses.append(ts_d_loss.item())
        Ts_PredAcc.append(ts_correct_sum/(i+1))
        Ts_TrueAcc.append(ts_true_sum/(i+1))
        Ts_FakeAcc.append(ts_fake_sum/(i+1))
        
        print("Test: [D loss: %.4f] [G loss: %.4f] [AccT: %.4f] [AccF: %.4f],[Acc: %.4f]" % 
              (ts_d_loss.item(),ts_g_loss.item(),ts_true_sum/(i+1),ts_fake_sum/(i+1),ts_correct_sum/(i+1)))
#%% 
print("Starting Training Loop...")
for epoch in range(num_epochs):
    if epoch % NoiseGenAndSaveTimes == 0:
        noise =torch.tensor(np.random.normal(0, 1, (batch_size, latent_dim)), dtype=torch.float,device=device)
        gen_labels=torch.tensor(np.random.randint(0,n_classes, batch_size),dtype=torch.int64, device=device)
        #domain_labels=torch.tensor(np.random.randint(0,n_classes, batch_size),dtype=torch.int64, device=device)
        domainLabel = torch.cat([torch.full((batch_size,),0, dtype=torch.int32, device=device),
                                    torch.full((batch_size,),1, dtype=torch.int32, device=device),
                                    torch.full((batch_size,),2, dtype=torch.int32, device=device)])
        
        noise_list.append(noise.detach().cpu().numpy())
        noiseLabel_list.append(gen_labels.detach().cpu().numpy())
    correct_sum=0
    true_sum=0
    fake_sum=0
    DataZip=zip(*dataloader_tr)
    for i, data in enumerate(DataZip):
        imgs=[xy[0].to(device) for xy in data]  #xy[0] 是x，xy[1]是y
        labels=[xy[1].to(device) for xy in data]
        
        real_imgs = imgs
        real_labels = labels
        b_size = batch_size
        
        valid_3dim = torch.full((b_size,TASKNUM), real_label, dtype=torch.float, device=device)
        valid = torch.cat([valid_3dim[:,i].view(valid_3dim.shape[0],1)for i in range(valid_3dim.shape[1])],dim=0)
        
        fake_3dim = torch.full((b_size,TASKNUM), fake_label, dtype=torch.float, device=device)
        fake = torch.cat([fake_3dim[:,i].view(fake_3dim.shape[0],1)for i in range(fake_3dim.shape[1])],dim=0)
        
        # (1) Update G network  class/domain
        optimizerG.zero_grad()
        
        gen_imgs = netG(noise,gen_labels,domainLabel)
        gen_imgs_list=[gen_imgs[:,i,:].view(gen_imgs.shape[0],1,gen_imgs.shape[2]) for i in range(0,gen_imgs.shape[1])]
        
        validity_list,validity_list_domain, pred_label_list = netD(gen_imgs_list)
        validity=torch.cat([validity_list[i]for i in range(len(validity_list))],dim=0)
        validity_domain=torch.cat([validity_list_domain[i]for i in range(len(validity_list_domain))],dim=0)
        
        pred_label=torch.cat([pred_label_list[i]for i in range(len(pred_label_list))],dim=0)
        
        gen_labels_3dim=torch.cat([gen_labels for _ in range(len(pred_label_list))],dim=0)
        #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
        g_loss = 0.5 * (adversarial_loss(validity, valid) + auxiliary_loss(pred_label, gen_labels_3dim))
        #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
        g_loss.backward(retain_graph=True)#retain_graph=True
        optimizerG.step()
        
        metric = metric_func(pred_label.cpu(),gen_labels_3dim.cpu())
        
        # (2) Update D network: 
        optimizerD.zero_grad()
        gen_imgs = netG(noise,gen_labels,domainLabel)
        
        real_imgs_list=[real_imgs[i].view(real_imgs[i].shape[0],1,real_imgs[i].shape[2]) for i in range(len(real_imgs))]
        real_pred_list,real_pred_domain, real_aux_list = netD(real_imgs_list)
        real_pred=torch.cat([real_pred_list[i]for i in range(len(real_pred_list))],dim=0)
        real_domain=torch.cat([real_pred_domain[i]for i in range(len(real_pred_domain))],dim=0)
        real_aux=torch.cat([real_aux_list[i]for i in range(len(real_aux_list))],dim=0)
        
        real_labels_3dim=torch.cat([real_labels[i] for i in range(len(real_labels))],dim=0)
        d_real_loss = (adversarial_loss(real_pred, valid)+ auxiliary_loss(real_aux,real_labels_3dim)) / 2
        
        gen_imgs_list=[gen_imgs[:,i,:].view(gen_imgs.shape[0],1,gen_imgs.shape[2]) for i in range(0,gen_imgs.shape[1])]
        fake_pred_list,fake_pred_domain, fake_aux_list = netD(gen_imgs_list)
        fake_pred=torch.cat([fake_pred_list[i]for i in range(len(fake_pred_list))],dim=0)
        fake_domain=torch.cat([fake_pred_domain[i]for i in range(len(fake_pred_domain))],dim=0)
        fake_aux=torch.cat([fake_aux_list[i]for i in range(len(fake_aux_list))],dim=0)

        ######################################################################
        Domain0=[netD.x1[0][labels[0]==i] for i in range(3)]
        Domain1=[netD.x1[1][labels[1]==i] for i in range(3)]
        Domain2=[netD.x1[2][labels[2]==i] for i in range(3)]
        D01=[(torch.sum(Domain0[i],0)-torch.sum(Domain1[i],0))**2 for i in range(3)] #torch.Size([512, 32])
        D21=[(torch.sum(Domain2[i],0)-torch.sum(Domain1[i],0))**2 for i in range(3)] #torch.Size([512, 32])
        D02=[(torch.sum(Domain0[i],0)-torch.sum(Domain2[i],0))**2 for i in range(3)] #torch.Size([512, 32])
        Dis012=D01+D21+D02
        lossFD = torch.mean(sum(Dis012))/9
        ######################################################################
        gen_labels_3dim=torch.cat([gen_labels for _ in range(len(pred_label_list))],dim=0)
        #d_fake_loss = (adversarial_loss(fake_pred, fake)-adversarial_loss(fake_domain, domainLabel_G) + auxiliary_loss(fake_aux, gen_labels_3dim)) / 2
        d_fake_loss = (adversarial_loss(fake_pred, fake) + auxiliary_loss(fake_aux, gen_labels_3dim)) / 2
        
        
        xdim1=netD.x1[0].shape[0]
        xdim2=netD.x1[0].shape[1]
        coral_loss1 = coral(netD.x1[0].reshape(xdim1*xdim2, -1), netD.x1[1].reshape(xdim1*xdim2, -1))
        coral_loss2 = coral(netD.x1[0].reshape(xdim1*xdim2, -1), netD.x1[2].reshape(xdim1*xdim2, -1))
        coral_loss3 = coral(netD.x1[1].reshape(xdim1*xdim2, -1), netD.x1[2].reshape(xdim1*xdim2, -1))
        
        coral_loss=(coral_loss1+coral_loss2+coral_loss3)/3
        #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
        #d_loss = (d_real_loss + d_fake_loss) / 2 #+ 10*lossFD# + 0.00478*loss_F #+0.01*loss_F
        d_loss = (d_real_loss + d_fake_loss) / 2 + 1000 * coral_loss #+ 10*lossFD# + 0.00478*loss_F #+0.01*loss_F
        #@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
        labels_3dim=torch.cat([labels[i] for i in range(len(labels))],dim=0)
        
        pred = np.concatenate([real_aux.data.cpu().numpy(), fake_aux.data.cpu().numpy()], axis=0)
        gt = np.concatenate([labels_3dim.data.cpu().numpy(), gen_labels_3dim.data.cpu().numpy()], axis=0)
        d_acc = np.mean(np.argmax(pred, axis=1) == gt)
        
        predT = real_aux.data.cpu().numpy()
        gtT = labels_3dim.data.cpu().numpy()
        d_accT = np.mean(np.argmax(predT, axis=1) == gtT)
        
        predF = fake_aux.data.cpu().numpy()
        gtF = gen_labels_3dim.data.cpu().numpy()
        d_accF = np.mean(np.argmax(predF, axis=1) == gtF)
        
        d_loss.backward()
        optimizerD.step()
        
        correct_sum = correct_sum+d_acc
        true_sum = true_sum+d_accT
        fake_sum = fake_sum+d_accF
    if epoch % NoiseGenAndSaveTimes == 0:
        with torch.no_grad():
            gen_imgs_times = netG(noise,gen_labels,domainLabel).detach().cpu().numpy()
        fake_list.append(gen_imgs_times)
    
    G_losses.append(g_loss.item())
    D_losses.append(d_loss.item())
    PredAcc.append(correct_sum/(i+1))
    TrueAcc.append(true_sum/(i+1))
    FakeAcc.append(fake_sum/(i+1))
    print("[Epoch %d/%d] [Batch %d/%d] [D loss: %.4f] [G loss: %.4f] [AccT: %.4f] [AccF: %.4f],[Acc: %.4f]" % 
          (epoch+1, num_epochs, i, len(dataloader_tr[0]), d_loss.item(),g_loss.item(),true_sum/(i+1),fake_sum/(i+1),correct_sum/(i+1)))
    TestProcess()
    
#%% generateData
GenSampleNum=300
Gen_batch_size=10

genNoise_list =[]
genNoiseLabel_list =[]
genImage_list =[]


print("Starting Training Loop...")
for GenEpoch in range(GenSampleNum):
    #print(GenEpoch)
    noise =torch.tensor(np.random.normal(0, 1, (Gen_batch_size, latent_dim)), dtype=torch.float,device=device)
    gen_labels=torch.tensor(np.random.randint(0,n_classes, Gen_batch_size),dtype=torch.int64, device=device)
    domainLabel = torch.cat([torch.full((Gen_batch_size,),0, dtype=torch.int32, device=device),
                                torch.full((Gen_batch_size,),1, dtype=torch.int32, device=device),
                                torch.full((Gen_batch_size,),2, dtype=torch.int32, device=device)])

    genNoise_list.append(noise.detach().cpu().numpy())
    genNoiseLabel_list.append(gen_labels.detach().cpu().numpy())
    
    with torch.no_grad():
        gen_imgs_times = netG(noise,gen_labels,domainLabel).detach().cpu().numpy()
    genImage_list.append(gen_imgs_times)
    
DataMat=np.vstack(genImage_list)
label=np.hstack(genNoiseLabel_list)

GenDataFFT_D1=DataMat[:,0,:]
GenDataFFT_D2=DataMat[:,1,:]
GenDataFFT_D3=DataMat[:,2,:]
GenLabel_D1=label
GenLabel_D2=label
GenLabel_D3=label

#############################################################################
TureImage_list =[]
TureLabel_list =[]

DataZip=zip(*dataloader_tr)
for i, data in enumerate(DataZip):
    imgs=[xy[0].detach().cpu().numpy() for xy in data]  #xy[0] 是x，xy[1]是y
    labels=[xy[1].detach().cpu().numpy() for xy in data]
    
    TureImage_list.append(np.hstack(imgs))
    TureLabel_list.append(np.vstack(labels))
    
TrueDataMat=np.vstack(TureImage_list)
Truelabel=np.hstack(TureLabel_list)

TrueDataFFT_D1=TrueDataMat[:,0,:]
TrueDataFFT_D2=TrueDataMat[:,1,:]
TrueDataFFT_D3=TrueDataMat[:,2,:]
TrueLabel_D1=Truelabel[0]
TrueLabel_D2=Truelabel[1]
TrueLabel_D3=Truelabel[2]
############################################################################
now = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
print(now) # 2021_11_09_15_56_10

SaveFile=SaveFilePath+"Data_gen_CD4.mat"
# sio.savemat(SaveFile,{
#         'GenDataFFT_D1':np.double(GenDataFFT_D1),
#         'GenDataFFT_D2':np.double(GenDataFFT_D2),
#         'GenDataFFT_D3':np.double(GenDataFFT_D3),
#         'GenLabel_D1':np.double(GenLabel_D1),
#         'GenLabel_D2':np.double(GenLabel_D2),
#         'GenLabel_D3':np.double(GenLabel_D3),
#         'TrueDataFFT_D1':np.double(TrueDataFFT_D1),
#         'TrueDataFFT_D2':np.double(TrueDataFFT_D2),
#         'TrueDataFFT_D3':np.double(TrueDataFFT_D3),
#         'TrueLabel_D1':np.double(TrueLabel_D1),
#         'TrueLabel_D2':np.double(TrueLabel_D2),
#         'TrueLabel_D3':np.double(TrueLabel_D3),
#         })


#%%
now = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
print(now) # 2021_11_09_15_56_10


# SaveFile=SaveFilePath+"Data_ACGAN.mat"
# sio.savemat(SaveFile,{
#         'TrueData':np.double(Xtr[0]),
#         'TrueLabel':np.double(Ytr[0]),
#         'FakeLabel':np.double(np.hstack(noiseLabel_list)),
#         'FakeData':np.double(np.vstack(fake_list)),
#         })


#%%
plt.figure(figsize=(10,5))
plt.title("Generator and Discriminator Loss During Training")
plt.plot(G_losses,label="Generators ")
plt.plot(D_losses,label="Discriminator")
plt.plot(PredAcc,label="Accuracy")
plt.xlabel("iterations")
plt.ylabel("Loss")
plt.legend()
plt.show()

plt.figure(figsize=(10,5))
plt.title("Generator and Discriminator Loss During Testing")
plt.plot(Ts_G_losses,label="Generators ")
plt.plot(Ts_D_losses,label="Discriminator")
plt.plot(PredAcc,label="Accuracy")
plt.xlabel("iterations")
plt.ylabel("Loss")
plt.legend()
plt.show()

real_batch = next(iter(dataloader_tr[0]))[0].numpy()
real_batch_label = next(iter(dataloader_tr[0]))[1].numpy()
img_list1=fake_list[-1]
img_list_Lab=noiseLabel_list[-1]

print(real_batch_label)
print(img_list_Lab)


#%%
plt.figure(figsize=(10,5))
plt.title("Generator and Discriminator Loss During Training")
plt.plot(real_batch[8][0],label="R")
plt.plot(img_list1[2][0],label="G")
plt.xlabel("iterations")
plt.ylabel("Loss")
plt.legend()
plt.show()

#%%


w1=netD.w1.detach().cpu().numpy()
w11=np.mean(w1,0)
w111=np.mean(w11,1)

plt.figure(figsize=(10,5))
plt.title("W")
# plt.bar(np.arange(len(w111)),w111,color='r',width=4.3)
plt.plot(w111,label="R")
plt.xlabel("iterations")
plt.ylabel("Loss")
plt.legend()
plt.show()






