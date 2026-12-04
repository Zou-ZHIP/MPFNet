import torch
import torch.nn as nn
import torch.nn.functional as F
from models.smt import smt_t
from models.smt_DGIM import CustomNetwork
from models.smt_ZKPM import MainNetwork
from thop import profile
from torch import Tensor
from typing import List

def conv3x3_bn_relu(in_planes, out_planes, k=3, s=1, p=1, b=False):
    return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=k, stride=s, padding=p, bias=b),
            nn.BatchNorm2d(out_planes),
            # nn.ReLU(inplace=True),
            nn.GELU(),
            )


class PRNet(nn.Module):
    def __init__(self, norm_layer = nn.LayerNorm):
        super(PRNet, self).__init__()

        self.smt = smt_t()

        self.dgim = CustomNetwork(128,64,64)

        self.dwc1 = conv3x3_bn_relu(512, 64)
        self.dwc2 = conv3x3_bn_relu(256, 64)
        self.dwc3 = conv3x3_bn_relu(128, 64)
        self.dwc4 = conv3x3_bn_relu(64, 64)

        self.predtrans1 = nn.Conv2d(64, 1, kernel_size=3, padding=1)
        self.predtrans2 = nn.Conv2d(64, 1, kernel_size=3, padding=1)
        self.predtrans3 = nn.Conv2d(64, 1, kernel_size=3, padding=1)
        self.predtrans4 = nn.Conv2d(64, 1, kernel_size=3, padding=1)

        self.ZKPM1 = MainNetwork()
        self.ZKPM2 = MainNetwork()
        self.ZKPM3 = MainNetwork()
        self.ZKPM4 = MainNetwork()

    def forward(self,x):
        #print('01', datetime.now())
        rgb_list = self.smt(x)

        r1 = rgb_list[3]  # 512,12
        r2 = rgb_list[2]  # 320,24
        r3 = rgb_list[1]  # 128,48
        r4 = rgb_list[0]  # 64,96,96

        r1_d = self.dwc1(r1)
        r2_d = self.dwc2(r2)
        r3_d = self.dwc3(r3)
        r4_d = self.dwc4(r4)


        r1_d_up = F.interpolate(r1_d, size=r4_d.shape[2:], mode='bilinear', align_corners=True)
        r_ronghe = self.dgim([r1_d_up, r4_d])

        r1_d_up2_64 = F.interpolate(r1_d, size=r_ronghe.shape[2:], mode='bilinear', align_corners=True)
        r2_d_up_64 = F.interpolate(r2_d, size=r_ronghe.shape[2:], mode='bilinear', align_corners=True)
        r3_d_up_64 = F.interpolate(r3_d, size=r_ronghe.shape[2:], mode='bilinear', align_corners=True)

        r1_sum = self.ZKPM1(r_ronghe, r1_d_up2_64)  # 无fi_1  1.64.96.96； 1.64.96.96
        r2_sum = self.ZKPM2(r_ronghe, r2_d_up_64, r1_sum)  # 带fi_1
        r3_sum = self.ZKPM3(r_ronghe, r3_d_up_64, r2_sum)
        r4_sum = self.ZKPM4(r_ronghe, r4_d, r3_sum)


        r1_out = self.predtrans1(r1_sum)
        r2_out = self.predtrans2(r2_sum)
        r3_out = self.predtrans3(r3_sum)
        r4_out = self.predtrans4(r4_sum)


        y4 = F.interpolate(r4_out, size=384, mode='bilinear', align_corners=True)
        y3 = F.interpolate(r3_out, size=384, mode='bilinear', align_corners=True)
        y2 = F.interpolate(r2_out, size=384, mode='bilinear', align_corners=True)
        y1 = F.interpolate(r1_out, size=384, mode='bilinear', align_corners=True)

        return y4, y3, y2, y1

    def load_pre(self, pre_model):
        self.smt.load_state_dict(torch.load(pre_model)['model'])
        print(f"loading pre_model {pre_model}")




if __name__ == '__main__':
    x = torch.randn(1, 3, 384, 384)
    model = PRNet()
    flops, params = profile(model, (x,))
    print('flops: %.2f G, parms: %.2f M' % (flops / 1000000000.0, params / 1000000.0))
