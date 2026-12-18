"""DEU projection selects real coordinates; action loss is measured after each action."""
import copy,unittest
import torch
from test_stripv14 import make,guide
from methods.stripv14.calibration import capture
from methods.stripv14.deu_projection import attention_projection, mlp_projection
from methods.stripv14.progressive import full_specs
from methods.stripv14.allocation import compile_attention
from methods.stripv14.hybrid_policy import quantization_order, semantic_reference, semantic_damage, attention_damage
from methods.stripv14.runtime import compress, CompressionSettings
from methods.stripv14.gisp_obqa import Guide


class DeuPolicyTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(42)

    def test_projected_deus_choose_original_rows_and_columns(self):
        model=make(layers=1).bfloat16();layer=model.model.layers[0];a=layer.self_attn
        # Make coordinate 0 dominate each head's singular contributions.
        for name,n in [('q_proj',4),('k_proj',2),('v_proj',2)]:
            w=getattr(a,name).weight;w.zero_()
            for h in range(n):w[h*16:(h+1)*16,:16]=torch.diag(torch.tensor([32.]+[1.]*15)).bfloat16()
        a.o_proj.weight.zero_()
        for h in range(4):a.o_proj.weight[:16,h*16:(h+1)*16]=torch.eye(16,dtype=torch.bfloat16)
        data=guide();r=capture(model,data,max_positions=16,probes=2)[0]
        selection=attention_projection(a,r)
        self.assertEqual(int(selection['qk_scores'].argmax()),0)
        for d in selection['diagnostics']:
            self.assertTrue(torch.all(d['high_projection']+d['low_projection']>=0))
        reduced,meta=compile_attention(a,r,full_specs(a,0),score_dim=12,value_dim=12,couple=False,
            min_dim=4,alignment=4,temperature=False,coordinate_selection=selection)
        coords=meta['retained_qk_coordinates'];self.assertIn(0,coords);self.assertIn(8,coords)
        for h in range(4):torch.testing.assert_close(reduced.q_proj.weight[h*12:(h+1)*12],a.q_proj.weight[h*16+torch.tensor(coords)],rtol=0,atol=0)
        for g,ids in enumerate(meta['retained_vo_coordinates']):
            torch.testing.assert_close(reduced.v_proj.weight[g*12:(g+1)*12],a.v_proj.weight[g*16+torch.tensor(ids)],rtol=0,atol=0)
            for h in range(g*2,g*2+2):torch.testing.assert_close(reduced.o_proj.weight[:,h*12:(h+1)*12],a.o_proj.weight[:,h*16+torch.tensor(ids)],rtol=0,atol=0)
        layer.self_attn=reduced
        self.assertTrue(torch.isfinite(model(data[0]['input_ids']).logits).all())

    def test_important_channels_can_have_zero_quantization_noise(self):
        model=make(layers=1).bfloat16();mlp=model.model.layers[0].mlp
        for p in (mlp.gate_proj,mlp.up_proj,mlp.down_proj):
            p.weight.copy_(torch.randint(-7,8,p.weight.shape).bfloat16())
            # Ensure every 64-weight group has scale exactly one.
            p.weight[:,::64]=7
        x=torch.randn(8,64).bfloat16();z=mlp.act_fn(mlp.gate_proj(x))*mlp.up_proj(x)
        r=dict(mlp_x=x,z=z,weights=torch.ones(8)/8)
        importance,_=mlp_projection(mlp,r);_,error=quantization_order(mlp,r)
        self.assertGreater(float(importance.sum()),0)
        torch.testing.assert_close(error,torch.zeros_like(error),rtol=0,atol=0)

    def test_shared_suffix_metric_and_attention_identity(self):
        model=make().bfloat16();data=guide();r=capture(model,data,indices=[0],max_positions=16,probes=2)[0]
        ref=semantic_reference(model,0,r);same=semantic_damage(model,0,r,ref)
        self.assertLess(same['teacher_response_kl'],1e-7)
        source=copy.deepcopy(model.model.layers[0].self_attn)
        damage=attention_damage(model.model.layers[0],source,model.model.layers[0].self_attn,r)
        self.assertLess(damage['attention_output_error'],1e-7);self.assertLess(damage['attention_map_kl'],1e-7)
        model.model.layers[0].mlp.down_proj.weight.mul_(3)
        changed=semantic_damage(model,0,r,ref)
        self.assertGreater(changed['teacher_response_kl'],same['teacher_response_kl'])

    def test_quantization_order_matches_measured_channel_output_error(self):
        from methods.stripv11.stripv11_layers import PackedW4Linear
        from torch.nn import functional as F
        model=make(layers=1).bfloat16();mlp=model.model.layers[0].mlp
        x=torch.randn(9,64).bfloat16();weights=torch.arange(1,10).float();weights/=weights.sum()
        record=dict(mlp_x=x,weights=weights)
        order,error=quantization_order(mlp,record)
        qg=PackedW4Linear(mlp.gate_proj.weight,64).weight(x.dtype)
        qu=PackedW4Linear(mlp.up_proj.weight,64).weight(x.dtype)
        dq=PackedW4Linear(mlp.down_proj.weight,64).weight(x.dtype).float()
        z=(mlp.act_fn(mlp.gate_proj(x))*mlp.up_proj(x)).float()
        zq=(mlp.act_fn(F.linear(x,qg,mlp.gate_proj.bias))*F.linear(x,qu,mlp.up_proj.bias)).float()
        d=mlp.down_proj.weight.float()
        # Independently form the output vector for each channel, before summing.
        delta=z[:,:,None]*d.T[None]-zq[:,:,None]*dq.T[None]
        measured=(delta.square().sum(-1)*weights[:,None]).sum(0)
        torch.testing.assert_close(error,measured,rtol=.002,atol=1e-8)
        selected=order[-7:]
        self.assertEqual(set(selected.tolist()),set(measured.argsort()[:7].tolist()))
        self.assertLessEqual(float(error[selected].max()),float(error[order[:-7]].min()))

    def test_local_mse_can_rank_actions_opposite_to_final_response(self):
        from methods.stripv14.calibration import probe_error
        model=make(layers=1).bfloat16();data=guide();r=capture(model,data,indices=[0],max_positions=16,probes=2)[0]
        reference=semantic_reference(model,0,r);original=model.model.layers[0]
        class ChangedBlock(torch.nn.Module):
            def __init__(self,base,scale=1.,offset=0.):super().__init__();self.base=base;self.scale=scale;self.offset=offset
            def forward(self,*args,**kwargs):
                value=self.base(*args,**kwargs);hidden=value[0] if isinstance(value,tuple) else value
                hidden=hidden*self.scale
                if self.offset:
                    hidden=hidden.clone();hidden[...,0]+=self.offset
                return (hidden,*value[1:]) if isinstance(value,tuple) else hidden
        model.model.layers[0]=ChangedBlock(original,scale=2.)
        scale_mse=probe_error(model.model.layers[0],r);scale_kl=semantic_damage(model,0,r,reference)['teacher_response_kl']
        model.model.layers[0]=ChangedBlock(original,offset=.005)
        offset_mse=probe_error(model.model.layers[0],r);offset_kl=semantic_damage(model,0,r,reference)['teacher_response_kl']
        self.assertGreater(scale_mse,offset_mse)
        self.assertLess(scale_kl,offset_kl)

    def test_saved_bytes_never_change_action_ranking(self):
        from methods.stripv14.hybrid_policy import action_key
        less_loss=dict(teacher_response_kl_increase=.001,teacher_correct_margin_drop=0.,saved_bytes=1)
        more_loss=dict(teacher_response_kl_increase=.002,teacher_correct_margin_drop=0.,saved_bytes=10**9)
        self.assertLess(action_key(less_loss,.01),action_key(more_loss,.01))
        much_more_storage=dict(less_loss,saved_bytes=10**12)
        self.assertEqual(action_key(less_loss,.01),action_key(much_more_storage,.01))

    def test_complete_option_groups_use_choice_kl(self):
        model=make().bfloat16();records=[]
        for i in range(8):
            ids=torch.randint(1,128,(1,12));labels=ids.clone();labels[:,:8]=-100
            records.append((ids,labels,i%4==0))
        native=Guide(records);r=capture(model,native,indices=[0],max_positions=1,probes=8)[0]
        ref=semantic_reference(model,0,r);self.assertTrue(ref['choice'])
        score=semantic_damage(model,0,r,ref)
        self.assertEqual(score['semantic_metric'],'suffix multiple-choice posterior KL')
        self.assertLess(score['teacher_response_kl'],1e-7)

    def test_protection_budget_and_actual_pruning(self):
        model=make().bfloat16();b=compress(model,guide(),CompressionSettings(savings=.55,hybrid_precision=True,
            min_head_dim=4,head_alignment=4,max_positions=16,probe_examples=2,attention_extra_budget_fraction=.15))
        self.assertGreaterEqual(b['actual_savings'],.55);self.assertLessEqual(b['actual_savings'],.555)
        self.assertLessEqual(b['attention_protection']['actual_attention_saved_bytes'],b['attention_protection']['maximum_attention_saved_bytes'])
        self.assertGreater(b['attention_coordinates_removed'],0)
        self.assertEqual(b['source_deu_components_removed'],0)
        for diag,membership in zip(b['channel_proposal_diagnostics'],b['mixed_memberships']):
            torch.testing.assert_close(diag['proposal_score'],diag['quantization_error'],rtol=0,atol=0)
            selected=membership['indices'];count=len(selected)
            if count:
                expected=torch.argsort(diag['quantization_error'],descending=True,stable=True)[-count:].tolist()
                self.assertEqual(set(selected),set(expected))
        for l in b['layers']:
            self.assertGreaterEqual(l['score_dim'],12);self.assertGreaterEqual(l['value_dim'],12)
            self.assertIn('teacher_response_kl',l);self.assertIn('mlp_quantization_error',l)

if __name__=='__main__':unittest.main(verbosity=2)
