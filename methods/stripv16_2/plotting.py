"""ARC-C allocation only; three adjacent final-count panels, no initial panel."""
def plot_allocation(result, directory):
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    rows = result['layers']; x = [row['layer'] for row in rows]
    fig = Figure(figsize=(19, 5), layout='constrained'); axes = fig.subplots(1, 3)
    for axis, key, name, width in zip(axes, ('lowbit_count', 'qk_count', 'vo_count'),
                                     ('MLP neurons', 'QK coordinates', 'VO coordinates'),
                                     (rows[0]['lowbit_count'] + rows[0]['bf16_count'],
                                      rows[0]['attention_coordinate_width'], rows[0]['attention_coordinate_width'])):
        axis.bar(x, [row[key] for row in rows], color='#3477B8')
        axis.set(title=name, xlabel='Decoder layer (zero-based)', ylabel='Selected binary structures', ylim=(0, width * 1.08))
        axis.axhline(width, color='#777777', linestyle=':', linewidth=.8)
        axis.grid(axis='y', alpha=.2)
    fig.suptitle(f"V16.2 | ARC-C | INT1 | {result['settings']['savings']:.0%} whole-model saving | Final allocation")
    fig.savefig(directory / 'allocation.png', dpi=180); fig.savefig(directory / 'allocation.pdf')
    (directory / 'allocation.md').write_text('# V16.2 final ARC-C allocation\n\n![Final MLP/QK/VO counts](allocation.png)\n')
