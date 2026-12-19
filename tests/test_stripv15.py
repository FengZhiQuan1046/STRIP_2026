"""V15 MLP-only storage, unchanged attention, and whole-model budget checks."""
import unittest

import torch
from transformers import Qwen3Config,Qwen3ForCausalLM

from methods.stripv11.stripv11_layers import tensor_bytes
from methods.stripv15.runtime import MixedMLP,Settings,compress,savings_table


def model():
    c=Qwen3Config(vocab_size=128,hidden_size=64,intermediate_size=256,
                  num_hidden_layers=2,num_attention_heads=4,
                  num_key_value_heads=2,head_dim=16,tie_word_embeddings=True)
    c._attn_implementation='sdpa'
    return Qwen3ForCausalLM(c).bfloat16().eval().requires_grad_(False)


class V15Tests(unittest.TestCase):
    def test_exact_storage_at_down_group_boundaries(self):
        source=model().model.layers[0].mlp
        table=savings_table(source)
        for count in (0,1,63,64,65,128,255,256):
            candidate=MixedMLP(source,range(count)) if count else source
            self.assertEqual(tensor_bytes(source)-tensor_bytes(candidate),table[count])
            self.assertEqual(candidate(torch.randn(2,64).bfloat16()).shape,(2,64))

    def test_budget_and_attention_identity(self):
        torch.manual_seed(4)
        for target in (.2,.5):
            with self.subTest(target=target):
                base=model()
                attention=[(layer.self_attn,{k:v.clone() for k,v in layer.self_attn.state_dict().items()})
                           for layer in base.model.layers]
                guide=[dict(input_ids=torch.randint(1,128,(1,12)),
                            attention_mask=torch.ones((1,12),dtype=torch.long)) for _ in range(3)]
                result=compress(base,guide,Settings(target,max_positions=16,probe_examples=2))
                self.assertGreaterEqual(result['actual_savings'],target)
                self.assertLessEqual(result['actual_savings'],target+.005)
                self.assertEqual(result['attention_saved_bytes'],0)
                for layer,(original,state) in zip(base.model.layers,attention):
                    self.assertIs(layer.self_attn,original)
                    for name,value in state.items():
                        self.assertTrue(torch.equal(layer.self_attn.state_dict()[name],value))
                self.assertTrue(all(row['original_channels']==256 for row in result['layers']))


if __name__=='__main__':unittest.main()
