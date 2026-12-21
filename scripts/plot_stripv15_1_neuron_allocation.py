"""Compatibility entry: export the requested V15.1 dataset only (ARC-C by default)."""
if __package__:
    from .plot_mlp_neuron_allocation import main
else:
    from plot_mlp_neuron_allocation import main

if __name__=='__main__':main()
