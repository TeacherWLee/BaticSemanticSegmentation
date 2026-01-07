import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, in_channels, out_channels,DA_x1, DA_x2, DA_x3):
        super(MLP, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels // 2)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(in_channels // 2, in_channels // 4, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(in_channels // 4)
        self.relu2 = nn.ReLU(inplace=True)
        
        self.conv3 = nn.Conv2d(in_channels // 4, in_channels // 8, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(in_channels // 8)
        self.relu3 = nn.ReLU(inplace=True)
        
        self.conv4 = nn.Conv2d(in_channels // 8, out_channels, kernel_size=1, bias=False)
        self.bn4 = nn.BatchNorm2d(out_channels)
        self.relu4 = nn.ReLU(inplace=True)

        self.DA_x1 = DA_x1
        self.DA_x2 = DA_x2
        self.DA_x3 = DA_x3

    def forward(self, x):#torch.Size([2,2048*2*2*2, 33, 33])

        # print(x.shape)
        # x = x + self.DA_x3 #跳跃连接
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)

        # print(x.shape)
        # x = x + self.DA_x2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)

        # print(x.shape)
        # x = x + self.DA_x1
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu3(x)

        # print(x.shape)
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu4(x)
        
        return x

if __name__ == '__main__':

    # 示例输入
    input_tensor = torch.randn(1, 2048, 33, 33)
    mlp = MLP(in_channels=2048, out_channels=256, DA_x1=torch.randn(1, 512, 33, 33), DA_x2=torch.randn(1, 1024, 33, 33), DA_x3=torch.randn(1, 2048, 33, 33))
    output_tensor = mlp(input_tensor)

    print(output_tensor.shape)  # 输出: torch.Size([1, 2048, 24, 24])
