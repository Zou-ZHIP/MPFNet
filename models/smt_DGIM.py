import torch
import torch.nn.functional as F
from torch import nn


def conv3x3_bn_relu(in_planes, out_planes, k=3, s=1, p=1, b=False):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=k, stride=s, padding=p, bias=b),
        nn.BatchNorm2d(out_planes),
        nn.ReLU(inplace=True),
    )


def conv1x1_bn_relu(in_planes, out_planes, k=1, s=1, p=0, b=False):
    return nn.Sequential(
        nn.Conv2d(in_planes, out_planes, kernel_size=k, stride=s, padding=p, bias=b),
        nn.BatchNorm2d(out_planes),
        nn.ReLU(inplace=True),
    )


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


class AttentionModule(nn.Module):
    def __init__(self, in_channels_qk, in_channels_v, out_channels):
        super(AttentionModule, self).__init__()

        self.conv_q = nn.Conv2d(in_channels_qk, out_channels, kernel_size=1)
        self.conv_k = nn.Conv2d(in_channels_qk, out_channels, kernel_size=1)
        self.conv_v = nn.Conv2d(in_channels_v, out_channels, kernel_size=1)
        self.conv3x3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, qk_input, v_input):
        q = self.conv_q(qk_input)
        k = self.conv_k(qk_input)
        v = self.conv_v(v_input)

        attn = F.softmax(
            torch.matmul(q.flatten(2), k.flatten(2).transpose(1, 2)) /
            torch.sqrt(torch.tensor(q.shape[1], dtype=torch.float32)),
            dim=-1
        )
        out = torch.matmul(attn, v.flatten(2)).reshape(v.shape)
        out = self.conv3x3(out)
        return out


class CustomNetwork(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels):
        super(CustomNetwork, self).__init__()

        self.conv1x1_top = conv1x1_bn_relu(in_channels, mid_channels)
        self.conv1x1_bottom = conv1x1_bn_relu(in_channels, mid_channels)


        self.conv3x3_top = conv3x3_bn_relu(mid_channels, mid_channels)
        self.conv3x3_bottom = conv3x3_bn_relu(mid_channels, mid_channels)


        self.conv_block = BasicConv2d(mid_channels * 2, mid_channels * 2, kernel_size=1)


        self.attention = AttentionModule(
            in_channels_qk=mid_channels * 2,
            in_channels_v=mid_channels,
            out_channels=out_channels
        )


        self.residual_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1)


        self.final_conv = conv1x1_bn_relu(out_channels, out_channels)

    def forward(self, x,y):

        top = self.conv1x1_top(x)
        bottom = self.conv1x1_bottom(y)


        tb_sum = top + bottom


        top_3x3 = self.conv3x3_top(top * tb_sum)
        bottom_3x3 = self.conv3x3_bottom(bottom * tb_sum)


        concat = torch.cat([top_3x3, bottom_3x3], dim=1)


        conv_block_out = self.conv_block(concat)


        attn_out = self.attention(conv_block_out, bottom_3x3)


        residual = self.residual_conv(bottom_3x3)


        out = attn_out + residual


        out = self.final_conv(out)

        return out
