import torch
import torch.nn as nn
import torch.nn.functional as F
from models.PConv import Pinwheel_shaped_Convolution

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.avg_pool(x)
        out = self.conv(out)
        out = self.sigmoid(out)
        return x * out


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(out)
        out = self.sigmoid(out)
        return x * out

class MB(nn.Module):
    # 适配64通道：fi=64, fi_1=32, mid=32, out=64
    def __init__(self, in_channels_fi=64, in_channels_fi1=32, mid_channels=32, out_channels=64):
        super(MB, self).__init__()
        self.sigmoid1 = nn.Sigmoid()
        self.conv3x3 = nn.Conv2d(in_channels_fi, mid_channels, kernel_size=3, padding=1)
        self.gelu = nn.ReLU(inplace=True)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1x1 = nn.Conv2d(mid_channels, mid_channels, kernel_size=1)
        self.sigmoid2 = nn.Sigmoid()
        self.final_conv = nn.Conv2d(mid_channels + in_channels_fi1, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(mid_channels)
        self.bn_0 = nn.BatchNorm2d(out_channels)

        self.fi1_down_conv = nn.Conv2d(64, 32, kernel_size=1)

    def forward(self, fi, fc, fi_1):
        batch_size, _, height, width = fi.size()
        fc_compress = torch.mean(fc, dim=1, keepdim=True)  # 64→1
        fc_sigmoid = self.sigmoid1(fc_compress)
        fi_mul = fi * fc_sigmoid
        fi_add = fi + fi_mul

        x_conv = self.bn(self.conv3x3(fi_add))  # 64→32
        x_relu = self.gelu(x_conv)

        x_pool = self.avg_pool(x_relu)
        x_conv1x1 = self.conv1x1(x_pool)
        x_sigmoid2 = self.sigmoid2(x_conv1x1)
        x_att = x_relu * x_sigmoid2.expand_as(x_relu)  # 32通道

        fi_1_down = self.fi1_down_conv(fi_1)
        x_with_fi1 = torch.cat([x_att, fi_1_down], dim=1)  # 32+32=64
        out = self.final_conv(x_with_fi1)  # 64→64
        out = self.bn_0(out)
        out = self.gelu(out)
        return out


class MB_0(nn.Module):
    # 适配64通道：fi=64, mid=32, out=64
    def __init__(self, in_channels_fi=64, mid_channels=32, out_channels=64):
        super(MB_0, self).__init__()
        self.sigmoid1 = nn.Sigmoid()
        self.conv3x3 = nn.Conv2d(in_channels_fi, mid_channels, kernel_size=3, padding=1)
        self.gelu = nn.ReLU(inplace=True)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1x1 = nn.Conv2d(mid_channels, mid_channels, kernel_size=1)
        self.sigmoid2 = nn.Sigmoid()
        self.final_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(mid_channels)
        self.bn_0 = nn.BatchNorm2d(out_channels)

    def forward(self, fi, fc):
        batch_size, _, height, width = fi.size()
        # fc为64通道，压缩为1通道
        fc_compress = torch.mean(fc, dim=1, keepdim=True)  # 64→1
        fc_sigmoid = self.sigmoid1(fc_compress)
        fi_mul = fi * fc_sigmoid
        fi_add = fi + fi_mul

        x_conv = self.bn(self.conv3x3(fi_add))  # 64→32
        x_relu = self.gelu(x_conv)

        x_pool = self.avg_pool(x_relu)
        x_conv1x1 = self.conv1x1(x_pool)
        x_sigmoid2 = self.sigmoid2(x_conv1x1)
        x_att = x_relu * x_sigmoid2.expand_as(x_relu)

        out = self.final_conv(x_att)  # 32→64
        out = self.bn_0(out)
        out = self.gelu(out)
        return out



class DilatedBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DilatedBlock, self).__init__()
        self.dilated1 = BasicConv2d(in_channels, out_channels, 1)

        self.dilated3 = nn.Sequential(
            BasicConv2d(out_channels, out_channels, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channels, out_channels, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channels, out_channels, 3, padding=3, dilation=3)
        )

        self.dilated5 = nn.Sequential(
            BasicConv2d(out_channels, out_channels, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channels, out_channels, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channels, out_channels, 3, padding=5, dilation=5)
        )

        self.dilated7 = nn.Sequential(
            BasicConv2d(out_channels, out_channels, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channels, out_channels, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(out_channels, out_channels, 3, padding=7, dilation=7)
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out1 = self.dilated1(x)
        out3 = self.dilated3(x)
        out5 = self.dilated5(x)
        out7 = self.dilated7(x)
        out = out1 + out3 + out5 + out7
        return out

class MainNetwork(nn.Module):
    def __init__(self):
        super(MainNetwork, self).__init__()
        self.mb = MB(in_channels_fi=64, in_channels_fi1=32, mid_channels=32, out_channels=64)
        self.mb_0 = MB_0(in_channels_fi=64, mid_channels=32, out_channels=64)
        self.conv3x3_1 = BasicConv2d(64, 64, 3, padding=1)
        self.conv3x3_2 = BasicConv2d(64, 64, 3, padding=1)
        self.dilated_block = DilatedBlock(in_channels=64, out_channels=64)
        # 适配64通道的PConv
        # self.pconv = Pinwheel_shaped_Convolution(c1=64, c2=64, k=3, s=1)
        self.ca = ChannelAttention(channels=64)
        self.sa = SpatialAttention()
        self.conv1x1 = BasicConv2d(64, 64, 1)
        self.conv3x3_3 =BasicConv2d(64, 64, 3, padding=1)

    def forward(self, fi, fc, fi_1=None):
        if fi_1 is None:
            x_mb = self.mb_0(fi, fc)  # 输出64通道
        else:
            x_mb = self.mb(fi, fc, fi_1)  # 输出64通道

        x_conv1 = self.conv3x3_1(x_mb)
        x_conv2 = self.conv3x3_2(x_conv1)
        x_dilated = self.dilated_block(x_conv2)
        # x_pconv = self.pconv(x_dilated)
        x_ab = x_dilated + x_conv2
        x_conv3 = self.conv1x1(x_ab)

        out_ca = self.ca(x_conv3)
        xa = out_ca * x_conv3
        xb = xa + x_conv3
        out_sa = self.sa(xb)
        ya = out_sa * xb
        out_zz = ya + xb

        out = self.conv3x3_3(out_zz)
        return out
