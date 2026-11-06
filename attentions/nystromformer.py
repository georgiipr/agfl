"""Segment-landmark Nystrom attention (Xiong et al., 2021)."""
import torch

from .mha import ProjectedMixer


DEFAULTS = {'heads': 2, 'landmarks': 8, 'pinv_rtol': 1e-5}


class Nystromformer(ProjectedMixer):
    routing_kind = 'nystrom_effective_value_operator'

    def __init__(self, dim, heads=2, tokens=None, landmarks=8, pinv_rtol=1e-5):
        super().__init__(dim, heads, tokens)
        if type(landmarks) is not int or landmarks < 1:
            raise ValueError('landmarks must be a positive integer')
        if isinstance(pinv_rtol, bool) or not isinstance(pinv_rtol, (int, float)) or not 0 < pinv_rtol < 1:
            raise ValueError('pinv_rtol must lie in (0,1)')
        self.landmarks, self.pinv_rtol = landmarks, pinv_rtol

    def forward(self, x):
        q, k, v = self.project(x)
        original_dtype = v.dtype
        compute_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            q, k, v = q.to(compute_dtype), k.to(compute_dtype), v.to(compute_dtype)
            q, k = q * self.head_dim ** -.25, k * self.head_dim ** -.25
            landmarks = min(q.shape[-2], self.landmarks)
            if landmarks == q.shape[-2]:
                weights = (q @ k.transpose(-1, -2)).softmax(-1)
                self.record_routing(weights)
                result = weights @ v
            else:
                q_land = torch.stack([part.mean(-2) for part in torch.tensor_split(q, landmarks, dim=-2)], dim=-2)
                k_land = torch.stack([part.mean(-2) for part in torch.tensor_split(k, landmarks, dim=-2)], dim=-2)
                left = (q @ k_land.transpose(-1, -2)).softmax(-1)
                middle = (q_land @ k_land.transpose(-1, -2)).softmax(-1)
                right = (q_land @ k.transpose(-1, -2)).softmax(-1)
                inverse = torch.linalg.pinv(middle, rtol=self.pinv_rtol)
                result = left @ (inverse @ (right @ v))
                if self.diagnostics_enabled:
                    self.record_routing(left @ inverse @ right)
        return self.combine(result.to(original_dtype))
