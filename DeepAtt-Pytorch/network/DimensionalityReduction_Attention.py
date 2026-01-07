import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(SelfAttention, self).__init__()
        self.query = nn.Conv2d(in_channels, out_channels // 8, kernel_size=1)
        self.key = nn.Conv2d(in_channels, out_channels // 8, kernel_size=1)
        self.value = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        batch, channels, height, width = x.size()
        proj_query = self.query(x).view(batch, -1, width * height).permute(0, 2, 1)
        proj_key = self.key(x).view(batch, -1, width * height)
        energy = torch.bmm(proj_query, proj_key)
        attention = torch.softmax(energy, dim=-1)
        proj_value = self.value(x).view(batch, -1, width * height)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(batch, -1, height, width)
        # print(out.size())
        # print(x.size())
        #带aspp
        # out = self.gamma * out + x[:, :2048, :, :]
        #不带aspp
        out = self.gamma * out + x[:, :256, :, :]
        # out = self.gamma * out + x
        return out

#2048*2*2*2*2
class DimensionalityReduction(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DimensionalityReduction, self).__init__()
        self.sa1 = SelfAttention(in_channels, out_channels)
        self.sa2 = SelfAttention(out_channels, out_channels)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.sa1(x)  # 降维到 2048 24*24
        x = self.sa2(x)  # 保持 2048 24*24
        return x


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



class duaPoolingTest(Module):
    def __init__(self, da_feature):
        super(duaPoolingTest, self).__init__()
        #DualAttention  2048
        self.PAM1= PAM_Module(in_dim=2048)
        self.CAM1= CAM_Module(in_dim=2048)

        self.PAM2= PAM_Module(in_dim=2048*2)
        self.CAM2= CAM_Module(in_dim=2048*2)

        self.PAM3= PAM_Module(in_dim=2048*2*2)
        self.CAM3= CAM_Module(in_dim=2048*2*2)

        self.PAM4= PAM_Module(in_dim=2048*2*2*2)
        self.CAM4= CAM_Module(in_dim=2048*2*2*2)


    #池化层会升高维度 解码器降维
    def DAPooling (self,da_feature):

        #pam1 torch.Size([8, 2048, 24, 24])
        pam1 = self.PAM1(da_feature)
        #cam1 torch.Size([8, 2048, 24, 24])
        cam1 = self.CAM1(da_feature)
        #DA_x 2048*2 24*24
        DA_x1 = torch.cat([pam1, cam1], dim=1)
        print(DA_x1.shape)

        pam2 = self.PAM2(DA_x1)
        cam2 = self.CAM2(DA_x1)
        #DA_x 2048*2*2 24*24
        DA_x2 = torch.cat([pam2, cam2], dim=1)
        print(DA_x2.shape)

        pam3 = self.PAM3(DA_x2)
        cam3 = self.CAM3(DA_x2)
        #DA_x 2048*2*2*2
        DA_x3 = torch.cat([pam3, cam3], dim=1)
        print(DA_x3.shape)

        pam4 = self.PAM4(DA_x3)
        cam4 = self.CAM4(DA_x3)
        #DA_x 2048*2*2*2*2
        DA_x4 = torch.cat([pam4, cam4], dim=1)
        print(DA_x4.shape)

        return DA_x4


if __name__ == '__main__':

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    # 示例输入
    input_tensor = torch.rand(1, 2048, 24, 24)
    print(input_tensor.shape)
    my_instance = duaPoolingTest(input_tensor)
    input_tensor = my_instance.DAPooling(input_tensor)
    print(input_tensor.shape)

    # 展平到 2048*2*2*2*2
    #input_tensor = input_tensor.view(1, 2048, 33, 33)

    # 降维
    #test
    test = SelfAttention(2048*2*2*2*2,2048)
    testout = test(input_tensor)
    print(testout.shape)

    reduction_model = DimensionalityReduction(in_channels=2048*2*2*2*2, out_channels=2048)
    output_tensor = reduction_model(input_tensor)

    print(output_tensor.shape)  # 输出: torch.Size([1, 2048])
    print(f"\nInput shape: {output_tensor.size()}")
