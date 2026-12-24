"""V17 precision budgets, INT4-to-INT1 scores, packed derivatives and recovery."""
import copy
import os
import tempfile
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F
from core.lowbit import PackedLowBitLinear
from methods.stripv11.stripv11_layers import PackedW4Linear
from methods.stripv14.runtime import sections
from methods.stripv17 import ALGORITHM
from methods.stripv17.lowbit import (FORMAT,MixedMLP,MixedProjection,PackedINT4,initialize,install_attention,
                                    protected_digest,restore_checkpoint,nonpersistent_buffers,PROJECTIONS,geometry)
from methods.stripv17.autograd import packed_input_gradients
from methods.stripv17.statistics import decompose,current_statistics,original_targets
from methods.stripv17.mlp import channel_scores as mlp_scores
from methods.stripv17.attention import channel_scores as attention_scores
from methods.stripv17.allocation import make_tables,select_increment
from methods.stripv17.runtime import compress,Settings
from tests.test_stripv16 import model,originals,explicit_deltas
from tests.test_stripv15_5 import calibration
from run_stripv15_1 import save_checkpoint,cpu_state_dict


def payload(student,**extra):
    return dict(algorithm=ALGORITHM,quantization_format=FORMAT,model_config=student.config.to_dict(),
        state_dict=cpu_state_dict(student),nonpersistent_buffers=nonpersistent_buffers(student),**extra)


class V17Tests(unittest.TestCase):
    def setUp(self):torch.manual_seed(31);torch.set_num_threads(2)

    def test_all_int4_and_mixed_geometry_exact_byte_curves(self):
        base=model(True);source=originals(base);before=sections(base)['total_bytes'];params=sum(p.numel() for p in base.parameters())
        tables=make_tables(source,base.config,before,params);digest=protected_digest(base)
        for index in (0,1,2,62,63,64,65,len(tables['counts'])-1):
            student=copy.deepcopy(base);m,q,v=map(int,tables['counts'][index])
            for i,layer in enumerate(student.model.layers):
                layer.mlp=MixedMLP(source[i]['mlp'],list(range(m)))
                install_attention(layer.self_attn,source[i]['attention'],set(range(q)),set(range(v)),base.config)
                self.assertIsNone(layer.mlp.int4_gate if m==base.config.intermediate_size else layer.mlp.int1_gate if m==0 else None)
            self.assertEqual(sections(student)['total_bytes'],int(tables['curve'][index]))
            self.assertEqual(protected_digest(student),digest)
        self.assertEqual(float(tables['nominal_bits'][0]),4.)
        self.assertEqual(float(tables['nominal_bits'][-1]),1.)

    def test_both_packed_precisions_input_gradients(self):
        for cls in (PackedINT4,lambda w:PackedLowBitLinear(w,1)):
            module=cls(torch.randn(17,65).bfloat16())
            x=torch.randn(3,65).bfloat16().requires_grad_();reference=x.detach().clone().requires_grad_()
            expected=F.linear(reference,module.weight(reference.dtype));expected.float().square().mean().backward()
            with packed_input_gradients(module):
                actual=module(x);actual.float().square().mean().backward()
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            torch.testing.assert_close(x.grad,reference.grad,rtol=0,atol=0)
            self.assertFalse(any(p.requires_grad for p in module.parameters()))

    def test_shared_current_int4_statistics_and_mlp_explicit_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=model();source=originals(base);guide=calibration();factors=decompose(base,tmp,4)
            initialize(base,source)
            base.model.layers[0].mlp=MixedMLP(source[0]['mlp'],[0,2,4])
            statistics,meta=current_statistics(base,guide,factors)
            self.assertEqual(meta['model_forward_calls'],2*guide.fit_count)
            self.assertEqual(meta['model_backward_calls'],guide.fit_count)
            row=statistics[0]['mlp'];factor=torch.load(factors[0]['mlp'],weights_only=True)
            x=torch.cat(row['inputs']);relevance=row['relevance'];r=relevance/relevance.sum().clamp_min(1e-30)
            current=base.model.layers[0].mlp;src=source[0]['mlp']
            _,scores=mlp_scores(current,src,dict(mlp_x=x),factor,dict(relevance=relevance))
            self.assertEqual(set(scores),{'base','spectral','score'})
            def gated(packer):
                return (src.act_fn(F.linear(x,packer(src.gate_proj.weight).weight(x.dtype)))*F.linear(x,packer(src.up_proj.weight).weight(x.dtype))).float()
            z4=gated(PackedW4Linear);z1=gated(lambda w:PackedLowBitLinear(w,1))
            down=current.down_weight().float();binary=PackedLowBitLinear(src.down_proj.weight,1).weight(x.dtype).float()
            for j in (1,3,7,91):
                dy=z4[:,j,None]*down[:,j]-z1[:,j,None]*binary[:,j]
                expected=dy.square().sum(-1).mean()+base.config.hidden_size*((dy@factor['u']).square()*r).sum(-1).mean()
                torch.testing.assert_close(scores['score'][j],expected,rtol=1e-4,atol=2e-8)
            self.assertGreater(float((z4-gated(lambda w:type('Raw',(),{'weight':lambda self,dtype:w.to(dtype)})())).abs().max()),0.)

    def test_attention_uses_current_int4_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=model();source=originals(base);guide=calibration();factors=decompose(base,tmp,4)
            initialize(base,source)
            install_attention(base.model.layers[0].self_attn,source[0]['attention'],{0},{1},base.config)
            stats,_=current_statistics(base,guide,factors);row=stats[0]['attn'];factor=torch.load(factors[0]['attn'],weights_only=True)
            attention=base.model.layers[0].self_attn
            scores=attention_scores(attention,source[0]['attention'],row['records'],factor,row['relevance'],base.config,batch_size=3)
            # Independent full-vector reference from the V16 derivative test,
            # replacing only its original-to-binary weight-difference function.
            import inspect
            code=inspect.getsource(explicit_deltas)
            code=code.replace('def explicit_deltas(', 'def reference(')
            code=code.replace(' - weight.double()', " - dense_weight(getattr(attention, name)).double()")
            from methods.stripv16.lowbit import dense_weight,query_coordinates
            from methods.stripv16.attention import rope
            namespace=dict(torch=torch,F=F,dense_weight=dense_weight,query_coordinates=query_coordinates,rope=rope)
            exec(code,namespace)
            r=row['relevance'].double()/row['relevance'].double().sum().clamp_min(1e-30)
            for family in ('qk','vo'):
                for j in (2,7,9,15):
                    expected=[]
                    for record in row['records']:
                        dy=namespace['reference'](attention,source[0]['attention'],record,base.config,family,j)
                        expected.append(dy.square().sum()+base.config.hidden_size*((dy@factor['u'].double()).square()*r).sum())
                    torch.testing.assert_close(scores[family]['score'][j],torch.stack(expected).mean().float(),rtol=1e-3,atol=3e-7)

    def recovery(self,device):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=model(True).to(device);guide=calibration();factors=decompose(base,root/'svd',4)
            teacher=original_targets(base,guide);digest=protected_digest(base)
            for target in (3.,2.):
                settings=Settings(target,rounds=2,tolerance=.1,score_batch=3)
                student=copy.deepcopy(base);result=compress(student,guide,factors,teacher,settings)
                self.assertTrue(target-.1<=result['nominal_avg_bits']<=target)
                self.assertAlmostEqual(result['nominal_avg_bits'],4-3*result['binary_weight_fraction'])
                self.assertEqual(result['importance_refreshes'],2)
                for row in result['rounds']:
                    self.assertEqual(row['model_forward_calls'],2*guide.fit_count)
                    self.assertEqual(row['model_backward_calls'],guide.fit_count)
                self.assertEqual(protected_digest(student),digest)
                latest=root/f'latest_{target}.pt';fingerprints={'fixture':'v17'}
                def pause(number,current,record,state):
                    save_checkpoint(latest,payload(current,v17_state=state,source_fingerprints=fingerprints))
                    raise InterruptedError('test interruption')
                with self.assertRaises(InterruptedError):compress(copy.deepcopy(base),guide,factors,teacher,settings,save_round=pause)
                resumed=copy.deepcopy(base)
                resumed_result=compress(resumed,guide,factors,teacher,settings,resume_checkpoint=latest,expected_fingerprints=fingerprints)
                self.assertEqual(result['memberships'],resumed_result['memberships'])
                ids=guide.records[0][0].to(device)
                torch.testing.assert_close(student(ids).logits,resumed(ids).logits,rtol=0,atol=0)
                save_checkpoint(latest,payload(student));restored=restore_checkpoint(latest,device)
                torch.testing.assert_close(student(ids).logits,restored(ids).logits,rtol=0,atol=0)
                self.assertEqual(restored.model.rotary_emb.inv_freq.dtype,torch.float32)
                self.assertEqual(protected_digest(restored),digest)
            # The zero-binary all-INT4 endpoint also survives a strict reload.
            initialize(base,originals_for_base:=originals(model(True)))
            path=root/'int4.pt';save_checkpoint(path,payload(base));restored=restore_checkpoint(path,device)
            ids=guide.records[0][0].to(device)
            torch.testing.assert_close(base(ids).logits,restored(ids).logits,rtol=0,atol=0)

    def test_cpu_precision_targets_resume_and_reload(self):self.recovery('cpu')

    @unittest.skipUnless(os.environ.get('RUN_V17_CUDA_TEST')=='1' and torch.cuda.is_available(),'Explicit GPU1 check')
    def test_cuda_native_packed_kernels_and_frozen_input_derivatives(self):
        for cls in (PackedINT4,lambda w:PackedLowBitLinear(w,1)):
            for zero in (False,True):
                weight=torch.zeros(17,65,device='cuda',dtype=torch.bfloat16) if zero else (torch.randn(17,65,device='cuda')*.1).bfloat16()
                module=cls(weight);x=torch.randn(3,65,device='cuda').bfloat16().requires_grad_()
                reference=x.detach().clone().requires_grad_();cotangent=torch.randn(3,17,device='cuda').bfloat16()
                expected=F.linear(reference,module.weight(reference.dtype));expected.backward(cotangent)
                with packed_input_gradients(module):
                    actual=module(x);actual.backward(cotangent)
                torch.testing.assert_close(actual,expected,rtol=.02,atol=.02)
                torch.testing.assert_close(x.grad,reference.grad,rtol=0,atol=0)

    @unittest.skipUnless(os.environ.get('RUN_V17_CUDA_TEST')=='1' and torch.cuda.is_available(),'Explicit GPU1 check')
    def test_cuda_precision_targets_resume_and_reload(self):self.recovery('cuda')


if __name__=='__main__':unittest.main()
