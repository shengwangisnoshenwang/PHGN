import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.video as models


class TICHabitatPartitioner(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, D, H, W = x.shape
        eps = 1e-8

        p1 = x[:, 0]
        p2 = x[:, 1]
        p4 = x[:, 3]

        early_enhancement = (p2 - p1) / (torch.abs(p1) + eps)
        washout = (p2 - p4) / (torch.abs(p2) + eps)

        ee_flat = early_enhancement.view(B, -1)
        ee_high = torch.quantile(ee_flat, 0.75, dim=1)
        ee_low = torch.quantile(ee_flat, 0.25, dim=1)

        wo_flat = washout.view(B, -1)
        wo_mid = torch.quantile(wo_flat, 0.50, dim=1)

        ee_high = ee_high.view(B, 1, 1, 1)
        ee_low = ee_low.view(B, 1, 1, 1)
        wo_mid = wo_mid.view(B, 1, 1, 1)

        mask1 = (early_enhancement >= ee_high) & (washout >= wo_mid)
        mask2 = (early_enhancement >= ee_high) & (washout < wo_mid)
        mask3 = (early_enhancement >= ee_low) & (early_enhancement < ee_high)
        mask4 = (early_enhancement < ee_low)

        masks = torch.stack([mask1, mask2, mask3, mask4], dim=1).float()

        regions = []
        for i in range(4):
            mask_i = masks[:, i:i+1]
            region_vol = x[:, 2:3] * mask_i

            region_sum = mask_i.view(B, -1).sum(dim=1)
            empty = (region_sum == 0)

            if empty.any():
                global_mean = x[:, 2:3].mean(dim=[2, 3, 4], keepdim=True)
                fallback = global_mean.expand_as(region_vol)
                region_vol = torch.where(
                    empty.view(B, 1, 1, 1, 1).expand_as(region_vol),
                    fallback,
                    region_vol
                )

            regions.append(region_vol)

        regions = torch.stack(regions, dim=1)

        return regions, masks


class SimpleGCN(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adj):
        out = torch.bmm(adj, x)
        out = self.linear(out)
        return F.relu(out)


class GraphAttentionLayer(nn.Module):
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads

        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.fc_out = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, _ = x.shape
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)
        adj_matrix = attn_weights.mean(dim=1)

        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, N, -1)
        out = self.fc_out(out)

        return out, adj_matrix


class TICCurveAwareExtractor(nn.Module):
    def __init__(self, in_channels=512):
        super().__init__()
        self.temporal_weight_generator = nn.Sequential(
            nn.Linear(3, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, spatial_features, tic_params):
        temporal_weights = self.temporal_weight_generator(tic_params)
        temporal_weights = torch.sigmoid(temporal_weights)
        weighted_features = spatial_features * temporal_weights
        return weighted_features


class DualPathGCNResNet(nn.Module):
    def __init__(self, pretrained=True, num_classes=2, dropout_rate=0.5):
        super().__init__()

        def _build_single_branch(pretrained):
            resnet = models.r3d_18(pretrained=pretrained)
            original_conv = resnet.stem[0]
            resnet.stem[0] = nn.Conv3d(
                in_channels=1, out_channels=original_conv.out_channels,
                kernel_size=original_conv.kernel_size, stride=original_conv.stride,
                padding=original_conv.padding, bias=original_conv.bias is not None
            )
            with torch.no_grad():
                new_weight = original_conv.weight.mean(dim=1, keepdim=True)
                resnet.stem[0].weight.copy_(new_weight)
                if original_conv.bias is not None:
                    resnet.stem[0].bias.copy_(original_conv.bias)
            resnet.fc = nn.Identity()
            return resnet

        self.habitat_partitioner = TICHabitatPartitioner()
        self.spatial_branches = nn.ModuleList([
            _build_single_branch(pretrained) for _ in range(4)
        ])
        self.spatial_gcn1 = SimpleGCN(512, 512)
        self.spatial_gcn2 = SimpleGCN(512, 512)
        self.spatial_adj_attention = GraphAttentionLayer(512, num_heads=4)

        self.resnet3d = _build_single_branch(pretrained)
        self.tic_curve_aware = TICCurveAwareExtractor(in_channels=512)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512 * 2, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(256, num_classes)
        )

        self.last_spatial_adj = None
        self.last_habitat_masks = None

    def forward(self, x, tic_params):
        regions, habitat_masks = self.habitat_partitioner(x)
        self.last_habitat_masks = habitat_masks

        spatial_features = []
        for i in range(4):
            region_vol = regions[:, i]
            feat = self.spatial_branches[i](region_vol)
            feat = feat.view(feat.size(0), -1)
            spatial_features.append(feat)

        spatial_node_features = torch.stack(spatial_features, dim=1)
        _, spatial_adj = self.spatial_adj_attention(spatial_node_features)
        self.last_spatial_adj = spatial_adj

        spatial_gcn_out = self.spatial_gcn1(spatial_node_features, spatial_adj)
        spatial_gcn_out = self.spatial_gcn2(spatial_gcn_out, spatial_adj)
        spatial_output = spatial_gcn_out.mean(dim=1)

        f_bb = self.resnet3d(x[:, 2:3])
        f_bb = f_bb.view(f_bb.size(0), -1)
        temporal_output = self.tic_curve_aware(f_bb, tic_params)

        fused = torch.cat([temporal_output, spatial_output], dim=1)
        logits = self.classifier(fused)

        return logits

    def get_adjacency_matrices(self):
        return self.last_spatial_adj, None

    def get_habitat_masks(self):
        return self.last_habitat_masks
