import torch
import torch.nn.functional as F

try:
    from .deformable_aggregation import DeformableAggregationFunction

    _HAS_CUDA_DAF = True
except Exception:
    DeformableAggregationFunction = None
    _HAS_CUDA_DAF = False

# Always expose a callable; CUDA ext preferred, else pytorch grid_sample fallback.
DAF_VALID = True


def _pytorch_deformable_aggregation(
    mc_ms_feat,
    spatial_shape,
    scale_start_index,
    sampling_location,
    weights,
):
    """Pure-pytorch fallback for missing deformable_aggregation CUDA ext.

    Args mirror the CUDA op used by SparseDrive/DiffusionDrive:
      mc_ms_feat: (B, sum_hw, C)
      spatial_shape: (n_cams, n_levels, 2)
      sampling_location: (B, n_anchor, n_pts, n_cams, 2) in [0, 1]
      weights: (B, n_anchor, n_pts, n_cams, n_levels, n_groups)
    Returns:
      (B, n_anchor, C)
    """
    feature_maps = feature_maps_format(
        [mc_ms_feat, spatial_shape, scale_start_index], inverse=True
    )
    # Phenikaa / nuScenes: one camera group covering all cams
    levels = feature_maps[0]  # list[n_levels] of (B, n_cams, C, H, W)
    bs, n_anchor, n_pts, n_cams, _ = sampling_location.shape
    n_levels = len(levels)
    embed_dims = levels[0].shape[2]
    n_groups = weights.shape[-1]
    group_dims = embed_dims // n_groups

    # points → grid_sample coords in [-1, 1]
    pts = sampling_location * 2.0 - 1.0  # B, na, npt, ncam, 2
    pts = pts.permute(0, 3, 1, 2, 4).reshape(bs * n_cams, n_anchor * n_pts, 1, 2)

    sampled = []
    for lvl in range(n_levels):
        fm = levels[lvl].flatten(end_dim=1)  # B*ncam, C, H, W
        out = F.grid_sample(fm, pts, align_corners=False)  # B*ncam, C, na*npt, 1
        out = out.squeeze(-1).reshape(bs, n_cams, embed_dims, n_anchor, n_pts)
        sampled.append(out)
    # stack levels: B, ncam, nlevel, C, na, npt
    feats = torch.stack(sampled, dim=2)
    feats = feats.permute(0, 4, 5, 1, 2, 3)  # B, na, npt, ncam, nlevel, C
    feats = feats.reshape(bs, n_anchor, n_pts, n_cams, n_levels, n_groups, group_dims)

    w = weights[..., None]  # B, na, npt, ncam, nlevel, ng, 1
    feats = (feats * w).sum(dim=(2, 3, 4, 5))  # B, na, group_dims? wait sum ng too
    # Actually sum over pts, cams, levels, groups → B, na, group_dims — wrong.
    # weights already softmax over one dim; fuse groups by concatenation:
    # Correct: sum over pts/cams/levels only, keep groups then flatten.
    feats = torch.stack(sampled, dim=2)  # B, ncam, nlevel, C, na, npt
    feats = feats.permute(0, 4, 5, 1, 2, 3)  # B, na, npt, ncam, nlevel, C
    feats = feats.reshape(
        bs, n_anchor, n_pts, n_cams, n_levels, n_groups, group_dims
    )
    feats = (feats * weights[..., None]).sum(dim=2).sum(dim=2).sum(dim=2)
    # B, na, ng, group_dims
    feats = feats.reshape(bs, n_anchor, embed_dims)
    return feats


def deformable_aggregation_function(
    feature_maps,
    spatial_shape,
    scale_start_index,
    sampling_location,
    weights,
):
    if _HAS_CUDA_DAF and DeformableAggregationFunction is not None:
        return DeformableAggregationFunction.apply(
            feature_maps,
            spatial_shape,
            scale_start_index,
            sampling_location,
            weights,
        )
    return _pytorch_deformable_aggregation(
        feature_maps,
        spatial_shape,
        scale_start_index,
        sampling_location,
        weights,
    )


def feature_maps_format(feature_maps, inverse=False):
    if inverse:
        col_feats, spatial_shape, scale_start_index = feature_maps
        num_cams, num_levels = spatial_shape.shape[:2]

        split_size = spatial_shape[..., 0] * spatial_shape[..., 1]
        split_size = split_size.cpu().numpy().tolist()

        cam_split = [1]
        cam_split_size = [sum(split_size[0])]
        for i in range(num_cams - 1):
            if not torch.all(spatial_shape[i] == spatial_shape[i + 1]):
                cam_split.append(0)
                cam_split_size.append(0)
            cam_split[-1] += 1
            cam_split_size[-1] += sum(split_size[i + 1])
        mc_feat = [
            x.unflatten(1, (cam_split[i], -1))
            for i, x in enumerate(col_feats.split(cam_split_size, dim=1))
        ]

        spatial_shape = spatial_shape.cpu().numpy().tolist()
        mc_ms_feat = []
        shape_index = 0
        for i, feat in enumerate(mc_feat):
            feat = list(feat.split(split_size[shape_index], dim=2))
            for j, f in enumerate(feat):
                feat[j] = f.unflatten(2, spatial_shape[shape_index][j])
                feat[j] = feat[j].permute(0, 1, 4, 2, 3)
            mc_ms_feat.append(feat)
            shape_index += cam_split[i]
        return mc_ms_feat

    if isinstance(feature_maps[0], (list, tuple)):
        formated = [feature_maps_format(x) for x in feature_maps]
        col_feats = torch.cat([x[0] for x in formated], dim=1)
        spatial_shape = torch.cat([x[1] for x in formated], dim=0)
        scale_start_index = torch.cat([x[2] for x in formated], dim=0)
        return [col_feats, spatial_shape, scale_start_index]

    bs, num_cams = feature_maps[0].shape[:2]
    spatial_shape = []

    col_feats = []
    for i, feat in enumerate(feature_maps):
        spatial_shape.append(feat.shape[-2:])
        col_feats.append(
            torch.reshape(feat, (bs, num_cams, feat.shape[2], -1))
        )

    col_feats = torch.cat(col_feats, dim=-1).permute(0, 1, 3, 2).flatten(1, 2)
    spatial_shape = [spatial_shape] * num_cams
    spatial_shape = torch.tensor(
        spatial_shape,
        dtype=torch.int64,
        device=col_feats.device,
    )
    scale_start_index = spatial_shape[..., 0] * spatial_shape[..., 1]
    scale_start_index = scale_start_index.flatten().cumsum(dim=0)
    scale_start_index = torch.cat(
        [torch.tensor([0]).to(scale_start_index), scale_start_index[:-1]]
    )
    scale_start_index = scale_start_index.reshape(num_cams, -1)

    feature_maps = [
        col_feats,
        spatial_shape,
        scale_start_index,
    ]
    return feature_maps
