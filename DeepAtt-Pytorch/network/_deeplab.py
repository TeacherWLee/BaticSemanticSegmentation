import torch
from torch import nn
from torch.nn import functional as F

from .utils import _SimpleSegmentationModel

from .fourierUnit import *
from .DimensionalityReduction_Attention import *
from .DimensionalityReduction_MLP import *
__all__ = ["DeepLabV3"]




'''DAAttention'''
import torch
from torch.nn import Module, Sequential, Conv2d, ReLU,AdaptiveMaxPool2d, AdaptiveAvgPool2d, \
    NLLLoss, BCELoss, CrossEntropyLoss, AvgPool2d, MaxPool2d, Parameter, Linear, Sigmoid, Softmax, Dropout, Embedding
from torch.nn import functional as F
class PAM_Module(Module):
    """ Position attention module"""
    #Ref from SAGAN
    def __init__(self, in_dim):
        super(PAM_Module, self).__init__()
        self.chanel_in = in_dim

        self.query_conv = Conv2d(in_channels=in_dim, out_channels=in_dim//8, kernel_size=1)
        self.key_conv = Conv2d(in_channels=in_dim, out_channels=in_dim//8, kernel_size=1)
        self.value_conv = Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1)
        self.gamma = Parameter(torch.zeros(1))
        # self.gamma = 2

        self.softmax = Softmax(dim=-1)

        # initialize_weights(self)

    def forward(self, x):
        """
            inputs :
                x : input feature maps( B X C X H X W)
            returns :
                out : attention value + input feature
                attention: B X (HxW) X (HxW)
        """
        # 从输入张量x中获取了批次大小（m_batchsize）、通道数（C）、高度（height）和宽度（width）
        m_batchsize, C, height, width = x.size()
        '''
        通过将输入张量x传递给self.query_conv模块，生成查询（query）的投影。然后，使用.view方法将投影重新排列成形状为
        (m_batchsize, -1, width * height)的张量，其中 - 1表示自动计算维度。接着，使用.permute方法对维度进行排列(矩阵转置)，
        得到形状为(m_batchsize, width * height, -1)的张量，准备进行后续计算。
        '''
        proj_query = self.query_conv(x).view(m_batchsize, -1, width*height).permute(0, 2, 1)
        # 输入张量x传递给self.key_conv模块，生成键（key）的投影。将投影重新排列成与查询相同的形状，即(m_batchsize, -1, width * height)
        proj_key = self.key_conv(x).view(m_batchsize, -1, width*height)
        '''
        使用批次矩阵乘法（torch.bmm）计算查询投影与键投影之间的能量（energy）。这将生成一个形状为(m_batchsize, width * height, width * height)
        的张量，其中每个元素表示不同位置之间的相关性
        '''
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        # 张量x传递给self.value_conv模块，生成值（value）的投影。将投影重新排列成与查询和键相同的形状，即(m_batchsize, -1, width * height)。
        proj_value = self.value_conv(x).view(m_batchsize, -1, width*height)
        '''
        使用投影后的值（proj_value）与注意力分布的转置（由attention.permute(0, 2, 1)得到）进行矩阵乘法（torch.bmm）。
        这将产生一个形状为(m_batchsize, -1, width*height)的张量，其中每个位置的值表示对应位置的加权和。
        '''
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        '''
        对上述计算结果进行形状重塑，以使其与输入x的形状相匹配，即(m_batchsize, C, height, width)。
        '''
        out = out.view(m_batchsize, C, height, width)
        '''
        将之前计算得到的加权和张量（out）与输入x相加，并乘以一个缩放因子Gamma。
        这一操作可以看作是对加权和的结果进行加权叠加，并且通过引入Gamma值可以调整该叠加的强度。
        最终，得到的out即为自注意力机制的输出。
        '''

        out = self.gamma*out+x
        return out


class CAM_Module(Module):
    """ Channel attention module"""
    def __init__(self, in_dim):
        super(CAM_Module, self).__init__()
        self.chanel_in = in_dim
        # self.gamma = Parameter(torch.zeros(1))
        self.gamma = 2
        self.softmax  = Softmax(dim=-1)

        # initialize_weights(self)

    def forward(self,x):
        """
            inputs :
                x : input feature maps( B X C X H X W)
            returns :
                out : attention value + input feature
                attention: B X C X C
        """
        m_batchsize, C, height, width = x.size()
        proj_query = x.view(m_batchsize, C, -1)
        proj_key = x.view(m_batchsize, C, -1).permute(0, 2, 1)
        energy = torch.bmm(proj_query, proj_key)
        energy_new = torch.max(energy, -1, keepdim=True)[0].expand_as(energy)-energy
        attention = self.softmax(energy_new)
        proj_value = x.view(m_batchsize, C, -1)

        out = torch.bmm(attention, proj_value)
        out = out.view(m_batchsize, C, height, width)

        out = self.gamma*out + x
        return out



class DeepLabV3(_SimpleSegmentationModel):
    """
    Implements DeepLabV3 model from
    `"Rethinking Atrous Convolution for Semantic Image Segmentation"
    <https://arxiv.org/abs/1706.05587>`_.

    Arguments:
        backbone (nn.Module): the network used to compute the features for the model.
            The backbone should return an OrderedDict[Tensor], with the key being
            "out" for the last feature map used, and "aux" if an auxiliary classifier
            is used.
        classifier (nn.Module): module that takes the "out" element returned from
            the backbone and returns a dense prediction.
        aux_classifier (nn.Module, optional): auxiliary classifier used during training
    """
    pass

class DeepLabHeadV3Plus(nn.Module):
    def __init__(self, in_channels, low_level_channels, num_classes, aspp_dilate=[12, 24, 36]):
        super(DeepLabHeadV3Plus, self).__init__()
        self.project = nn.Sequential(
            nn.Conv2d(low_level_channels, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        #DualAttention  2048
        self.PAM1= PAM_Module(in_dim=2048)
        self.CAM1= CAM_Module(in_dim=2048)
        #最佳2048
        self.PAM2= PAM_Module(in_dim=2048)
        self.CAM2= CAM_Module(in_dim=2048)

        self.PAM3= PAM_Module(in_dim=2048)
        self.CAM3= CAM_Module(in_dim=2048)

        self.PAM4= PAM_Module(in_dim=2048*2*2*2)#不用
        self.CAM4= CAM_Module(in_dim=2048*2*2*2)

        self.conv1 = nn.Conv2d(4096, 2048, 1, bias=False)

        #in_channels 2048
        # self.aspp = ASPP(in_channels, aspp_dilate)
        self.aspp = ASPP(2048, aspp_dilate)

        self.classifier = nn.Sequential(
            #256+48
            nn.Conv2d(304, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, 1)
        )
        self._init_weight()
        #####卷积池操作
        self.da_x = nn.Sequential(nn.Conv2d(2048*2, 2048, 3,stride=2,padding=1, bias=False), nn.BatchNorm2d(2048), nn.ReLU(inplace=True))
        #self.da_x1 = nn.Sequential(nn.Conv2d(2048*2, 2048, 3,stride=2,padding=1, bias=False), nn.BatchNorm2d(2048), nn.ReLU(inplace=True),nn.Conv2d(2048, num_classes, 1))
        self.output_feature = nn.Sequential(nn.Conv2d(2048, 256,1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),nn.Dropout(0.1))
        self.pamcam_feature = nn.Sequential(nn.Conv2d(2048, 2048, 1, bias=False), nn.BatchNorm2d(2048),
                                            nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.pamcam_feature_dilation_1 = nn.Sequential(nn.Conv2d(2048, 2048, 3,padding=8,dilation=8, bias=False), nn.BatchNorm2d(2048),
                                            nn.ReLU(inplace=True), nn.Dropout(0.1))
        #最佳out_channels 2048
        self.pamcam_feature_dilation_2 = nn.Sequential(nn.Conv2d(2048, 2048, 3,padding=16,dilation=16, bias=False), nn.BatchNorm2d(2048),
                                            nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.pamcam_feature_dilation_3 = nn.Sequential(nn.Conv2d(2048, 2048, 3,padding=24,dilation=24, bias=False), nn.BatchNorm2d(2048),
                                            nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.pamcam_pooling = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2048, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True))
        #####以下两个需要一起使用
        self.flatten = nn.Flatten(start_dim=1)
        self.cls = nn.Sequential(nn.Linear(256*33*33, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Linear(256, num_classes))

    #池化层会升高维度 解码器降维
    def DAPooling (self,da_feature):

        #pam1 torch.Size([8, 2048, 24, 24])
        pam1 = self.PAM1(da_feature)
        #cam1 torch.Size([8, 2048, 24, 24])
        cam1 = self.CAM1(da_feature)
        #DA_x 2048*2 24*24
        # DA_x1 = torch.cat([pam1, cam1], dim=1)
        DA_x1 = pam1 + cam1
        DA_x1 = self.pamcam_feature_dilation_1(DA_x1)
        # print(DA_x1.shape)
        # DA_x 2048
        # DA_x1=self.da_x(DA_x1)
        assert torch.isnan(DA_x1).sum() == 0, print("DA_x1 has nan")
        #
        pam2 = self.PAM2(DA_x1)
        cam2 = self.CAM2(DA_x1)
        # DA_x 2048*2*2 24*24
        # DA_x2 = torch.cat([pam2, cam2], dim=1)
        DA_x2 = pam2 + cam2
        DA_x2 = self.pamcam_feature_dilation_2(DA_x2)
        # print(DA_x2.shape)
        # DA_x 2048
        # DA_x2=self.da_x(DA_x2)
        assert torch.isnan(DA_x2).sum() == 0, print("DA_x2 has nan")
        #
        pam3 = self.PAM3(DA_x2)
        cam3 = self.CAM3(DA_x2)
        # DA_x 2048*2*2*2
        # DA_x3 = torch.cat([pam3, cam3], dim=1)
        DA_x3 = pam3 + cam3
        DA_x3 = self.pamcam_feature_dilation_3(DA_x3)
        # print(DA_x3.shape)
        # DA_x3=self.da_x(DA_x3)
        assert torch.isnan(DA_x3).sum() == 0, print("DA_x3 has nan")
        #
        # pam4 = self.PAM4(DA_x3)
        # cam4 = self.CAM4(DA_x3)
        #DA_x 2048*2*2*2*2
        # DA_x4 = torch.cat([pam4, cam4], dim=1)
        # print(DA_x4.shape)
        #
        return DA_x1, DA_x2, DA_x3

    def forward(self, feature):
        # low_level_feature 256
        low_level_feature = self.project( feature['low_level'] )

        # feature['out'] torch.Size([8, 2048, 33, 33])
        # F+DA pooling gpu
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # print("Device: %s" % device)
        ###########################带ffcm#######################################################
        ffcm = Fused_Fourier_Conv_Mixer(2048).to(device)
        # ffcm_output 2048*33*33
        ffcm_output = ffcm(feature['out'])
        # assert torch.isnan(ffcm_output).sum()==0,print("ffcm_output has nan")
        ##################################带da_pooling##########################################
        # da_pooling  （2048*2*2*2）*33*33
        # DA_x1, DA_x2, DA_x3 = self.DAPooling(ffcm_output)
        DA_x1, DA_x2, DA_x3 = self.DAPooling(feature['out'])
        # print(DA_x1.shape)
        # print(DA_x2.shape)
        # print(DA_x3.shape)
        da_pooling = DA_x3 + ffcm_output#暂时取消
        # da_pooling = DA_x3
        assert torch.isnan(da_pooling).sum()==0,print("da_pooling has nan")
        ###原始######
        # output_feature 256  torch.Size([8, 256, 33, 33])
        # output_feature = self.aspp(feature['out'])
        ##################################带aspp##########################################
        aspp_feature = self.aspp(feature['out'])
        #
        ##################################使用attention降维 3层##############################
        # oreduction_model_attention = DimensionalityReduction(in_channels=2048 * 2 * 2 * 2, out_channels=256).to(device)
        # torch.Size([2, 2048, 33, 33])
        # output_feature = oreduction_model_attention(da_pooling)
        #############################MLP 降维 ###########################################
        ######带da_pooling
        # mlp = MLP(in_channels=2048, out_channels=256,DA_x1=DA_x1, DA_x2= DA_x2, DA_x3= DA_x3).to(device)
        # mlp_feature = mlp(da_pooling)
        # assert torch.isnan(mlp_feature).sum()==0,print("MLP has nan")
        #####不带da_pooling
        # mlp = MLP(in_channels=2048, out_channels=256).to(device)
        # torch.Size([2, 256, 33, 33])
        # output_feature = mlp(ffcm_output)
        # print(output_feature.shape)
        ################引入cls#######################
        # output_feature = self.flatten(output_feature)
        # output_feature=self.cls(output_feature)
        #
        # interpolate 上采样

        # print(aspp_feature.shape)
        output_feature = self.output_feature(da_pooling) + aspp_feature
        # output_feature = self.pamcam_pooling (da_pooling)+self.output_feature(ffcm_output) + aspp_feature
        # output_feature = self.output_feature(da_pooling)
        # output_feature = self.output_feature(ffcm_output) + mlp_feature + aspp_feature
        # output_feature = mlp_feature + aspp_feature
        output_feature = F.interpolate(output_feature, size=low_level_feature.shape[2:], mode='bilinear', align_corners=False)
        # print(output_feature.shape)
        return self.classifier( torch.cat( [ low_level_feature, output_feature ], dim=1 ) )

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

class DeepLabHead(nn.Module):
    def __init__(self, in_channels, num_classes, aspp_dilate=[12, 24, 36]):
        super(DeepLabHead, self).__init__()
        self.classifier = nn.Sequential(
            ASPP(in_channels, aspp_dilate),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_classes, 1)
        )
        self._init_weight()

    def forward(self, feature):
        return self.classifier( feature['out'] )

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

class AtrousSeparableConvolution(nn.Module):
    """ Atrous Separable Convolution
    """
    def __init__(self, in_channels, out_channels, kernel_size,
                            stride=1, padding=0, dilation=1, bias=True):
        super(AtrousSeparableConvolution, self).__init__()
        self.body = nn.Sequential(
            # Separable Conv
            nn.Conv2d( in_channels, in_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias, groups=in_channels ),
            # PointWise Conv
            nn.Conv2d( in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=bias),
        )

        self._init_weight()

    def forward(self, x):
        return self.body(x)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        modules = [
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        super(ASPPConv, self).__init__(*modules)

class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super(ASPPPooling, self).__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True))

    def forward(self, x):
        size = x.shape[-2:]
        x = super(ASPPPooling, self).forward(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

class ASPP(nn.Module):
    def __init__(self, in_channels, atrous_rates):
        super(ASPP, self).__init__()
        out_channels = 256
        modules = []
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)))

        rate1, rate2, rate3 = tuple(atrous_rates)
        modules.append(ASPPConv(in_channels, out_channels, rate1))
        modules.append(ASPPConv(in_channels, out_channels, rate2))
        modules.append(ASPPConv(in_channels, out_channels, rate3))
        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)

        self.project = nn.Sequential(
            nn.Conv2d(5 * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),)

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)

def convert_to_separable_conv(module):
    new_module = module
    if isinstance(module, nn.Conv2d) and module.kernel_size[0]>1:
        new_module = AtrousSeparableConvolution(module.in_channels,
                                      module.out_channels,
                                      module.kernel_size,
                                      module.stride,
                                      module.padding,
                                      module.dilation,
                                      module.bias)
    for name, child in module.named_children():
        new_module.add_module(name, convert_to_separable_conv(child))
    return new_module