"""Spatial-attention adaptation of the pinned, pretrained EEG-ATCNet."""

EEG_DEFAULTS = {
    'attention_axis': 'electrode',
    # The experiment resolves these separately for every individual subject.
    'pretrained_path': '',
    'pretrained_subject': 0,
    'pretrained_sha256': '',
    # Reused convolutions, TCNs and normalization statistics always stay frozen.
    # The optional classifier adaptation is identical in both attention arms.
    'train_classifier': False,
    'attention_scale': 0.05,
    'attention_chunk_size': 2048,
    'attention_dropout': 0.0,
}
