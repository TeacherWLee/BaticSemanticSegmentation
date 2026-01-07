import torch.nn as nn
import torch.nn.functional as F
import torch 

class FocalLoss(nn.Module):
    #原始为普通交叉熵损失
    def __init__(self, alpha=1, gamma=0, size_average=True, ignore_index=255):
    # def __init__(self, alpha=1, gamma=1.2, size_average=True, ignore_index=255):
        super(FocalLoss, self).__init__()
        self.alpha = alpha # alpha参数，用于控制少数类别的权重，增大更关注少数类别
        self.gamma = gamma # gamma参数增大，提高对难分类样本关注
        self.ignore_index = ignore_index
        self.size_average = size_average

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs, targets, reduction='none', ignore_index=self.ignore_index)
        #原始
        # pt = torch.exp(-ce_loss)
        pt = torch.exp(-ce_loss)+1e-8
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        if self.size_average:
            return focal_loss.mean()
        else:
            return focal_loss.sum()


class FocalDiceLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, size_average=True, ignore_index=255):
        super(FocalDiceLoss, self).__init__()
        self.alpha = alpha  # alpha parameter, used to control the weight of minority class
        self.gamma = gamma  # gamma parameter, increases the focus on difficult-to-classify samples
        self.ignore_index = ignore_index
        self.size_average = size_average

    def forward(self, inputs, targets):
        # Ensure inputs and targets are on the same device
        device = inputs.device
        targets = targets.to(device)

        # Cross-Entropy Loss (CE)
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', ignore_index=self.ignore_index)

        # Check for invalid values in ce_loss
        if torch.isnan(ce_loss).any() or torch.isinf(ce_loss).any():
            raise ValueError("CE loss contains NaN or Inf values.")

        # Focal Loss component
        pt = torch.exp(-ce_loss) + 1e-8  # Avoid numerical instability by adding a small epsilon
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        # Check for invalid values in focal_loss
        if torch.isnan(focal_loss).any() or torch.isinf(focal_loss).any():
            raise ValueError("Focal loss contains NaN or Inf values.")

        # Convert targets to one-hot encoding
        num_classes = inputs.shape[1]
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float().to(device)

        # Ignore specified index if needed
        mask = (targets != self.ignore_index).unsqueeze(1).expand_as(inputs).to(device)
        inputs = inputs * mask
        targets_one_hot = targets_one_hot * mask

        # Check for invalid values in inputs and targets_one_hot
        if torch.isnan(inputs).any() or torch.isinf(inputs).any():
            raise ValueError("Inputs contain NaN or Inf values.")
        if torch.isnan(targets_one_hot).any() or torch.isinf(targets_one_hot).any():
            raise ValueError("Targets_one_hot contain NaN or Inf values.")

        # Dice Loss component
        smooth = 1e-6  # Small value to avoid division by zero
        intersection = torch.sum(inputs * targets_one_hot, dim=(2, 3))
        union = torch.sum(inputs, dim=(2, 3)) + torch.sum(targets_one_hot, dim=(2, 3))

        # Debugging prints
        print("Intersection:", intersection)
        print("Union:", union)

        dice = (2 * intersection + smooth) / (union + smooth)

        # Check for invalid values in dice
        if torch.isnan(dice).any() or torch.isinf(dice).any():
            raise ValueError("Dice contains NaN or Inf values.")

        dice_loss = 1 - dice.mean(dim=1)

        # Combining Focal Loss and Dice Loss
        combined_loss = focal_loss + dice_loss.unsqueeze(1).expand_as(focal_loss)

        # Return the mean or sum of the combined loss
        if self.size_average:
            return combined_loss.mean()
        else:
            return combined_loss.sum()


# Example of usage
# model = YourModel()
# loss_fn = FocalDiceLoss(alpha=1, gamma=2)
# loss = loss_fn(model_output, target)


