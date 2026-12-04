import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv3x3BNGELU(nn.Module):


    def __init__(self, in_channels, out_channels, dropout=0.5):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.layer(x)


class DConv3x3(nn.Module):


    def __init__(self, in_channels):
        super().__init__()
        self.dconv = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=3, padding=1,
            groups=in_channels
        )

    def forward(self, x):
        return self.dconv(x)


class Conv1x1(nn.Module):


    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class SEBlock(nn.Module):


    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        y = torch.mean(x, dim=(2, 3), keepdim=True)

        y = F.relu(self.fc1(y))
        y = self.fc2(y)
        return x * self.sigmoid(y)  #


class TRM(nn.Module):


    def __init__(self, in_channels, use_dw: bool = False):
        super(TRM, self).__init__()
        groups = in_channels if use_dw else 1


        self.conv_green = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1,
                      bias=False, groups=groups),
            nn.BatchNorm2d(in_channels)
        )


        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)


        self.gate_avg = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1,
                                  bias=True, groups=groups)
        self.gate_max = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1,
                                  bias=True, groups=groups)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_conv = self.conv_green(x)


        avg_branch = self.gate_avg(self.avg_pool(x_conv))
        max_branch = self.gate_max(self.max_pool(x_conv))
        alpha = self.sigmoid(avg_branch + max_branch)


        out = torch.lerp(x, x_conv, alpha)
        return out


class BranchBlock(nn.Module):


    def __init__(self, mid_channels):
        super().__init__()

        self.feat_conv1x1 = Conv1x1(mid_channels, mid_channels)
        self.feat_dconv3x3 = DConv3x3(mid_channels)


        self.gate_conv1x1 = Conv1x1(mid_channels, mid_channels)
        self.gate_dconv3x3 = DConv3x3(mid_channels)
        self.gate_sigmoid = nn.Sigmoid()


        self.out_conv1x1 = Conv1x1(mid_channels, mid_channels)
        self.se_block = SEBlock(mid_channels)

    def forward(self, x):

        feat = self.feat_conv1x1(x)
        feat = F.relu(self.feat_dconv3x3(feat))


        gate = self.gate_conv1x1(x)
        gate = self.gate_dconv3x3(gate)
        gate = self.gate_sigmoid(gate)


        gated_feat = feat * gate
        out = self.out_conv1x1(gated_feat)
        out += x
        out = self.se_block(out)

        return out


class Network(nn.Module):


    def __init__(self, in_channels, mid_channels, use_dw=False):
        super().__init__()

        self.conv_fi = Conv3x3BNGELU(in_channels, mid_channels)
        self.conv_f1 = Conv3x3BNGELU(in_channels, mid_channels)


        self.fuse_fi = Conv1x1(mid_channels * 2, mid_channels)
        self.fuse_f1 = Conv1x1(mid_channels * 2, mid_channels)


        self.trm_fi = TRM(mid_channels, use_dw=use_dw)
        self.trm_f1 = TRM(mid_channels, use_dw=use_dw)


        self.branch_fi = BranchBlock(mid_channels)
        self.branch_f1 = BranchBlock(mid_channels)


        self.final_conv_fi = Conv3x3BNGELU(mid_channels, mid_channels)
        self.final_conv_f1 = Conv3x3BNGELU(mid_channels, mid_channels)
        self.combine_conv = Conv3x3BNGELU(mid_channels * 2, mid_channels)

    def forward(self, F_i, F_1):

        fi_conv = self.conv_fi(F_i)
        f1_conv = self.conv_f1(F_1)


        fi_combined = self.fuse_fi(torch.cat([fi_conv, f1_conv], dim=1))
        f1_combined = self.fuse_f1(torch.cat([f1_conv, fi_conv], dim=1))


        fi_enhanced = self.trm_fi(fi_combined)
        f1_enhanced = self.trm_f1(f1_combined)


        fi_out = self.branch_fi(fi_enhanced)
        f1_out = self.branch_f1(f1_enhanced)


        fi_final = self.final_conv_fi(fi_out)
        f1_final = self.final_conv_f1(f1_out)
        concat = torch.cat([fi_final, f1_final], dim=1)  #

        return self.combine_conv(concat)

# watch -n 1 nvidia-smi