"""Explicit attention selection; implementations each live in one file."""
from copy import deepcopy

from .agfl import AGFL, DEFAULTS as AGFL_DEFAULTS
from .mha import MultiHeadAttention, DEFAULTS as MHA_DEFAULTS
from .performer import Performer, DEFAULTS as PERFORMER_DEFAULTS
from .linformer import Linformer, DEFAULTS as LINFORMER_DEFAULTS
from .nystromformer import Nystromformer, DEFAULTS as NYSTROMFORMER_DEFAULTS


ATTENTION_DEFAULTS = {
    'agfl': AGFL_DEFAULTS, 'mha': MHA_DEFAULTS,
    'performer': PERFORMER_DEFAULTS, 'linformer': LINFORMER_DEFAULTS,
    'nystromformer': NYSTROMFORMER_DEFAULTS,
}


def build_attention(name, dim, tokens, options=None):
    if name not in ATTENTION_DEFAULTS:
        raise ValueError(f'Unknown attention {name!r}; choose {", ".join(ATTENTION_DEFAULTS)}')
    configuration = deepcopy(ATTENTION_DEFAULTS[name])
    supplied = {} if options is None else dict(options)
    unknown = set(supplied) - set(configuration)
    if unknown:
        raise ValueError(f'Unsupported {name} options: {sorted(unknown)}')
    configuration.update(supplied)
    if name == 'agfl':
        return AGFL(dim, tokens=tokens, **configuration)
    if name == 'mha':
        return MultiHeadAttention(dim, tokens=tokens, **configuration)
    if name == 'performer':
        return Performer(dim, tokens=tokens, **configuration)
    if name == 'linformer':
        return Linformer(dim, tokens=tokens, **configuration)
    return Nystromformer(dim, tokens=tokens, **configuration)
