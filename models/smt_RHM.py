import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile
from typing import List


class TRM(nn.Module):

    def __init__(self, in_channels, use_dw: bool = False):
        super(TRM, self).__init__()
        groups = in_channels if use_dw else 1

        self.conv_green = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1,
                      bias=False, groups=groups),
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


class Network(nn.Module):

    def __init__(self, in_channels, mid_channels=64, out_channels=64, trm_use_dw: bool = False):
        super(Network, self).__init__()


        self.conv_orange1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.trm1 = TRM(mid_channels, use_dw=trm_use_dw)

        self.conv_orange2 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.trm2 = TRM(mid_channels, use_dw=trm_use_dw)


        self.conv_green_mid = nn.Sequential(
            nn.Conv2d(mid_channels * 2, mid_channels, kernel_size=1, stride=1, padding=0, bias=True),
        )

        nn.init.constant_(self.conv_green_mid[0].bias, 0.1)

        self.sigmoid = nn.Sigmoid()


        self.conv_orange_final = nn.Conv2d(mid_channels * 2, out_channels, kernel_size=3, stride=1, padding=1, bias=True)


        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):

                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None and m is not self.conv_green_mid[0]:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, f_i_prime, f_i):

        x1 = self.conv_orange1(f_i_prime)
        x1 = self.trm1(x1)

        x2 = self.conv_orange2(f_i)
        x2 = self.trm2(x2)


        concat1 = torch.cat([x1, x2], dim=1)
        conv_green = self.conv_green_mid(concat1)
        gate = self.sigmoid(conv_green)


        x1_attn = x1 * gate
        x2_attn = x2 * gate


        concat2 = torch.cat([x1_attn, x2_attn], dim=1)
        out = self.conv_orange_final(concat2)
        out = out + f_i_prime

        return out