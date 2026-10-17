"""Pretrained ATCNet backbone with the selected electrode-attention layer."""

from .._shared import ModelSpec
from .config import EEG_DEFAULTS
from .eeg import EEGModel


def build_eeg(options, metadata, attention):
    return EEGModel(options, metadata, attention)


class PretrainedATCNetSpec(ModelSpec):
    def run(self, config, bundle, split, run_dir):
        if config['dataset'] != 'bci_atcnet' or config['data']['normalization'] != 'none':
            raise ValueError('Pretrained ATCNet training requires the native bci_atcnet input contract')
        if config['training'].get('ema_decay', 0) != 0:
            raise ValueError('Pretrained ATCNet prohibits EMA and frozen-BatchNorm recalibration')
        subject = f"A{config['model_options']['pretrained_subject']:02d}"
        if config.get('subject_id') != subject or set(bundle.groups) != {subject}:
            raise ValueError('Pretrained checkpoint and individual recording subject must match')
        if split['protocol'] != 'session':
            raise ValueError('This pretrained ATCNet experiment requires T-adaptation/E-evaluation session splits')
        from agfl.engine import run_training
        return run_training(config, bundle, split, run_dir, initial_checkpoint=True)


SPEC = PretrainedATCNetSpec(
    'atcnet', EEG_DEFAULTS, {'eeg': build_eeg},
    {'eeg': EEG_DEFAULTS}, comparison_family='atcnet_pretrained_spatial_v1',
)
