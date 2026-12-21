"""Execute upstream GISP score and zero-mask functions without quantization."""
import ast
import logging
import time

import torch

from methods.gisp_2bit.runtime import Trajectory as Qwen3CalibrationAdapter, SOURCE, projections


class _SaveHelper:
    def __init__(self):
        self.values = {}

    def append(self, name, value):
        self.values[name] = value


class Trajectory(Qwen3CalibrationAdapter):
    """Share calibration compatibility, execute actual upstream prune_oneshot."""
    def __init__(self, model, records, emit):
        if model.config.num_key_value_heads >= model.config.num_attention_heads:
            raise ValueError('This adapter is specifically for Qwen3 GQA')
        super().__init__(model, records, emit)
        # Zero masking is irreversible along a trajectory; no original master
        # copies or low-bit modules are needed for pruning or mask restoration.
        del self.original
        self.config.task.prune.prune_skip = True
        for block, names in [('attn', ('q', 'k', 'v', 'o')), ('mlp', ('u', 'g', 'd'))]:
            for name in names:
                self.layer_mapping[block][name + '_name'] = self.layer_mapping[block][name].split('.')[-1]
        self.save_helper = _SaveHelper()
        self.gqa_mask_record = {i: torch.ones(self.heads, device=next(model.parameters()).device,
                                            dtype=torch.bfloat16) for i in range(len(self.layers))}
        tree = ast.parse(SOURCE.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'grad_sp_global')
        main = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'global_grad_sp')
        function = next(node for node in main.body if isinstance(node, ast.FunctionDef) and node.name == 'prune_oneshot')
        self.env.update(time=time, logger=logging.getLogger('gisp_pruning'), head_num=self.heads, metric_target='new_1st')
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), 'exec'), self.env)
        self.prune_fn = self.env['prune_oneshot']
        self.decoder_parameters = sum(parameter.numel() for layer in self.layers for parameter in layer.parameters())

    def before_pruning_step(self):
        pass

    def during_pruning_step(self, *args):
        pass

    @torch.no_grad()
    def prune(self, scores, ratio):
        old = {key: value.clone() for key, value in self.masks.items()}
        self.env.update(self=self, layers=self.layers, is_gqa=True, head_dim=self.hd,
                        head_num=self.heads, intermediate_size=self.width,
                        hidden_dim=self.model.config.hidden_size,
                        find_layers=lambda layer: {name: module for name, module in layer.named_modules()
                                                   if isinstance(module, torch.nn.Linear)})
        self.prune_fn(scores, None, ratio, [])
        actual = self.save_helper.values['actual_mask']
        for key in self.masks:
            i, block = key
            self.masks[key] = actual[f'{i}.{block}'].detach().cpu().bool()
            if torch.any(old[key] & ~self.masks[key]):
                raise AssertionError('Upstream pruning unexpectedly restored a selected structure')
        self.verify_zero_masks()

    @torch.no_grad()
    def apply(self, packed=False):
        """Restore a committed native zero-mask checkpoint, never quantize."""
        if packed:
            raise ValueError('GISP pruning has no packed or quantized mode')
        for i, block, name, module in projections(self.model):
            mask = self.selected(i, block, name)
            if mask is None or not mask.any():
                continue
            axis = 1 if name in ('down_proj', 'o_proj') else 0
            ids = mask.nonzero().flatten().to(module.weight.device)
            module.weight.index_fill_(axis, ids, 0)
        for i in range(len(self.layers)):
            self.gqa_mask_record[i].copy_((~self.masks[i, 'self_attn']).to(self.gqa_mask_record[i]))
        self.verify_zero_masks()

    @torch.no_grad()
    def verify_zero_masks(self):
        for i, block, name, module in projections(self.model):
            assert isinstance(module, torch.nn.Linear), 'Unexpected packed/replacement projection'
            mask = self.selected(i, block, name)
            if mask is not None and mask.any():
                axis = 1 if name in ('down_proj', 'o_proj') else 0
                selected = module.weight.index_select(axis, mask.nonzero().flatten().to(module.weight.device))
                if torch.count_nonzero(selected):
                    raise AssertionError('Selected GISP weights are not exactly zero')

    @torch.no_grad()
    def sparsity(self):
        nonzero = sum(int(torch.count_nonzero(module.weight)) for _, _, _, module in projections(self.model))
        linear_weights = sum(module.weight.numel() for _, _, _, module in projections(self.model))
        selected = self.selected_fraction() * self.decoder_parameters
        full_weights = sum(parameter.numel() for parameter in self.model.parameters())
        return dict(upstream_decoder_sparsity=1 - nonzero / self.decoder_parameters,
                    selected_decoder_weight_fraction=selected / self.decoder_parameters,
                    selected_whole_model_weight_fraction=selected / full_weights,
                    zero_linear_weights=linear_weights - nonzero,
                    decoder_parameter_count=self.decoder_parameters,
                    selected_heads=sum(int(mask.sum()) for (i, block), mask in self.masks.items() if block == 'self_attn'),
                    selected_mlp_channels=sum(int(mask.sum()) for (i, block), mask in self.masks.items() if block == 'mlp'))
