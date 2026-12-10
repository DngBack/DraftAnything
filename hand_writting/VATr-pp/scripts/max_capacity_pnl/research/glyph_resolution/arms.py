"""Encoder x resolution matrix (plan 261117_plan_03, section 5): arm -> (glyph arm in v4 artifacts, encoder)."""
ENCODER_ARMS = {
    'L-U16': ('U16', 'linear'),
    'L-V128': ('V128', 'linear'),
    'C-U16': ('U16', 'cnn'),
    'C-V128': ('V128', 'cnn'),
    'C-V128_to_16': ('V128_to_16', 'cnn'),
}
