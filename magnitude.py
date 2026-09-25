# import magnitude
import torch


# Basic matrix inversion approach

def similarity_matrix(points, t= 1):
    # Compute the pairwise distance matrix
    dist = torch.cdist(points, points, p=2).to(torch.float64)
    dist = dist * t  # Apply the scaling factor t
    # Compute the similarity matrix
    sim = torch.exp(-dist)
    return sim

def similarity_vector(points, x, t = 1):
    # Compute the pairwise distance vector
    dist = torch.cdist(points, x, p=2).to(torch.float64)
    dist = dist * t  # Apply the scaling factor t
    # Compute the similarity vector
    sim = torch.exp(-dist)
    return sim

def magnitude(points, device, t = 1):
    S = similarity_matrix(points, t = t)
    S = S.to(device).to(torch.float64)
    # inverse = conjugate_gradient(S)
    inverse = torch.inverse(S) 
    return torch.sum(inverse)


def __inverse(S, eps=1e-5):
    S = S.to(torch.float64)
    S = S + eps * torch.eye(S.size(0), device=S.device, dtype=torch.float64)
    try:
        return torch.inverse(S)
    except RuntimeError:
        return torch.linalg.pinv(S)

def weight(S, device):
    S = S.to(device).to(torch.float64)
    inverse = __inverse(S)
    return torch.sum(inverse, dim=1, dtype=torch.float64)

def magnitudeof_points(points, device):
    S = similarity_matrix(points).to(device)
    return magnitude(S, device)

def weightof_points(points, device, t=1):
    S = similarity_matrix(points, t=t).to(device)
    return weight(S, device)

def similarity_inverse(points, device, t=1):
    """
    Inverse of the similarity matrix S for a set of points.

    Returns the regularised float64 inverse — the same computation used
    internally by weightof_points, exposed so callers can reuse the full
    matrix (e.g. for the fast LOO formula).
    """
    S = similarity_matrix(points, t=t).to(device)
    return __inverse(S)


# ── float32 variants (safe for t ≤ 1, use half the VRAM of the float64 originals) ──

def similarity_vector_fp32(points, x, t=1):
    """float32 version of similarity_vector."""
    dist = torch.cdist(points.float(), x.float(), p=2) * t
    return torch.exp(-dist)

def weightof_points_fp32(points, device, t=1):
    """
    float32 version of weightof_points.
    Recommended for t ≤ 1 where MNIST similarity entries stay above ~1e-5.
    Uses 4 bytes/element instead of 8 → halves peak VRAM during inversion.
    """
    points = points.to(device).float()
    dist   = torch.cdist(points, points, p=2) * t
    S      = torch.exp(-dist)
    eps    = 1e-4   # slightly larger than float64 variant to account for reduced precision
    S      = S + eps * torch.eye(S.size(0), device=device, dtype=torch.float32)
    try:
        inverse = torch.inverse(S)
    except RuntimeError:
        inverse = torch.linalg.pinv(S)
    return torch.sum(inverse, dim=1)


#Computing the difference between Magnitudes.

def diff_magnitude_distance(points0, points1, device, points_all = None, t = 1):
    if points_all is None:
        points_all = torch.cat((points0, points1), dim=0)
    magnitude_all = magnitude(points_all, device, t = t)
    magnitude0 = magnitude(points0, device, t = t)
    magnitude1 = magnitude(points1, device, t = t)
    diff_magnitude = magnitude0 + magnitude1 - magnitude_all
    return diff_magnitude.item()  # Return as a Python float



def norm_diff_magnitude_distance(points0, points1, device, points_all=None, t=1, normalize=False, eps = 1e-5):
    points0 = points0.to(torch.float64)
    points1 = points1.to(torch.float64)
    
    if points_all is None:
        points_all = torch.cat((points0, points1), dim=0)

    if torch.equal(points0, points1):
        return torch.tensor(0.0, device=device, requires_grad=True, dtype=torch.float64)
    
    dist_all = torch.cdist(points_all, points_all, p=2) * t
    dist0 = torch.cdist(points0, points0, p=2) * t
    dist1 = torch.cdist(points1, points1, p=2) * t
    S_all = torch.exp(-dist_all)
    S0 = torch.exp(-dist0)
    S1 = torch.exp(-dist1)

    inverse_all = __inverse(S_all, eps=eps)
    inverse0 = __inverse(S0, eps=eps)
    inverse1 = __inverse(S1, eps=eps)

    magnitude_all = torch.sum(inverse_all)
    magnitude0 = torch.sum(inverse0)
    magnitude1 = torch.sum(inverse1)

    # diff_magnitude = magnitude_all - (magnitude0 + magnitude1)
    diff_magnitude = 2 * magnitude_all - (magnitude0 + magnitude1)
    if normalize:
        diff_magnitude = diff_magnitude / magnitude_all
    return diff_magnitude




# *********************** Magnitude Overlap **************************************

def norm_magnitude_overlap_grad(points0, points1, device, points_all=None, t = 1, normalize=False, eps = 1e-5):
    points0 = points0.to(torch.float64)
    points1 = points1.to(torch.float64)
    
    if points_all is None:
        points_all = torch.cat((points0, points1), dim=0)

    if torch.equal(points0, points1):
        return torch.tensor(0.0, device=device, requires_grad=True, dtype=torch.float64)
 
    dist_all = torch.cdist(points_all, points_all, p=2) * t
    dist0 = torch.cdist(points0, points0, p=2) * t
    dist1 = torch.cdist(points1, points1, p=2) * t
    
    S_all = torch.exp(-dist_all)
    S0 = torch.exp(-dist0)
    S1 = torch.exp(-dist1)

    inverse_all = __inverse(S_all, eps=eps)
    inverse0 = __inverse(S0, eps=eps)
    inverse1 = __inverse(S1, eps=eps)

    magnitude_all = torch.sum(inverse_all)
    magnitude0 = torch.sum(inverse0)
    magnitude1 = torch.sum(inverse1)

    overlap_magnitude = (magnitude0 + magnitude1) - magnitude_all
    if normalize:
        overlap_magnitude = overlap_magnitude / magnitude_all
    
    return overlap_magnitude


def norm_max_magnitude_overlap_grad(points0, points1, device, points_all=None, normalize=False, eps=1e-5, steps=10, max_t=50, min_t=0):
    a = min_t
    b = max_t
    
    for step in range(steps):
        # Compute three points
        mid = (a + b) / 2
        
        overlap_a = norm_magnitude_overlap_grad(
            points0, points1, device, 
            points_all=points_all, 
            t=a, 
            normalize=normalize, 
            eps=eps
        )
        
        overlap_mid = norm_magnitude_overlap_grad(
            points0, points1, device, 
            points_all=points_all, 
            t=mid, 
            normalize=normalize, 
            eps=eps
        )
        
        overlap_b = norm_magnitude_overlap_grad(
            points0, points1, device, 
            points_all=points_all, 
            t=b, 
            normalize=normalize, 
            eps=eps
        )
        
        # Find which is largest and update interval
        if overlap_a >= overlap_mid and overlap_a >= overlap_b:
            # Maximum is in [a, mid]
            b = mid
            max_overlap = overlap_a
            t_arg_max = a
        elif overlap_b >= overlap_mid and overlap_b >= overlap_a:
            # Maximum is in [mid, b]
            a = mid
            max_overlap = overlap_b
            t_arg_max = b
        else:
            # overlap_mid is largest, maximum could be in either half
            # Use ternary search: check which interval to keep
            left_third = a + (mid - a) / 2
            right_third = mid + (b - mid) / 2
            
            overlap_left = norm_magnitude_overlap_grad(
                points0, points1, device, 
                points_all=points_all, 
                t=left_third, 
                normalize=normalize, 
                eps=eps
            )
            
            overlap_right = norm_magnitude_overlap_grad(
                points0, points1, device, 
                points_all=points_all, 
                t=right_third, 
                normalize=normalize, 
                eps=eps
            )
            
            if overlap_left > overlap_right:
                # Maximum is in [a, mid]
                b = mid
            else:
                # Maximum is in [mid, b]
                a = mid
            
            max_overlap = overlap_mid
            t_arg_max = mid
    
    return max_overlap, t_arg_max


