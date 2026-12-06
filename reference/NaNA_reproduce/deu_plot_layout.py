"""Shared layout for experiment figures with an English reading guide."""


def add_reading_guide(fig, bullets):
    """Reserve figure space below the axes and draw one bullet per line."""
    width, height = fig.get_size_inches()
    footer_inches = 0.38 + 0.26 * len(bullets)
    total_height = height + footer_inches
    footer_fraction = footer_inches / total_height
    fig.set_size_inches(width, total_height)
    fig.set_layout_engine('constrained', rect=(0, footer_fraction, 1, 1 - footer_fraction))
    for index, text in enumerate(bullets):
        y = (footer_inches - 0.18 - 0.26 * index) / total_height
        fig.text(0.035, y, f'•  {text}', fontsize=10, va='top', ha='left')
