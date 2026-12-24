"""Joint packing costs, discrete budgets, shared-pass identity and recovery."""
import copy
import itertools
import os
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F
from methods.stripv14.runtime import sections
from methods.stripv15_1.runtime import MixedMLP151
from methods.stripv16.statistics import current_statistics as v16_statistics
from methods.stripv16.lowbit import install_attention, dense_weight, query_coordinates
from methods.stripv16.attention import rope
from methods.stripv16_1.statistics import current_statistics, decompose, original_targets
from methods.stripv16_1.packages import LayerPackages, effective
from methods.stripv16_1.allocation import solve_options, InfeasibleOptions, limits, make_tables
from methods.stripv16_1.lowbit import protected_digest, restore_checkpoint, FORMAT, ALGORITHM, nonpersistent_buffers
from methods.stripv16_1.runtime import compress, Settings
from tests.test_stripv16 import model, originals
from tests.test_stripv15_5 import calibration


def scalar_cost(deltas, gradients, factor, relevance, width):
    relevance=relevance.double()/relevance.double().sum().clamp_min(1e-30)
    samples=[]
    for dy,g in zip(deltas,gradients):
        dy=dy.double();g=g.double()
        samples.append(float(dy.square().sum()+width*((dy@factor.double()).square()*relevance).sum()
                             +(g@dy).square()/g.square().sum().clamp_min(1e-30)))
    return sum(samples)/len(samples)


class PackageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23);torch.set_num_threads(2)

    def test_shared_capture_preserves_signal_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=model();guide=calibration();factors=decompose(base,tmp,4)
            old,meta=v16_statistics(base,guide,factors)
            new,newmeta=current_statistics(base,guide,factors)
            self.assertEqual(newmeta['model_forward_calls'],2*guide.fit_count)
            self.assertEqual(newmeta['model_backward_calls'],guide.fit_count)
            self.assertEqual(meta['gradient_sha256'],newmeta['gradient_sha256'])
            for i,row in enumerate(new):
                torch.testing.assert_close(row['mlp']['relevance'],old[i]['mlp']['relevance'],rtol=0,atol=0)
                x=torch.cat(row['mlp']['inputs'])
                a=base.model.layers[i].mlp.gate_proj(x);u=base.model.layers[i].mlp.up_proj(x)
                torch.testing.assert_close(torch.cat(row['mlp']['gate']),a,rtol=0,atol=0)
                torch.testing.assert_close(torch.cat(row['mlp']['up']),u,rtol=0,atol=0)
                torch.testing.assert_close(torch.cat(row['mlp']['z']),(F.silu(a)*u).float(),rtol=0,atol=0)

    def test_mlp_joint_repacking_matches_explicit_local_algebra(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=model();guide=calibration();source=originals(base)
            old=set(range(2,128,2));new=old|{1,3}
            base.model.layers[0].mlp=MixedMLP151(source[0]['mlp'],sorted(old),bits=1)
            factors=decompose(model(),tmp,4)
            stats,_=current_statistics(base,guide,factors)
            masks=dict(mlp=old,qk=set(),vo=set())
            evaluator=LayerPackages(base.model.layers[0],source[0],masks,stats[0],factors[0],base.config)
            scored=evaluator.mlp(new,batch=3)
            self.assertGreater(scored['regrouped_old_l2'],0)
            r=stats[0]['mlp'];x=torch.cat(r['inputs']).float();z=torch.cat(r['z']).float()
            a=torch.cat(r['gate']).float();u=torch.cat(r['up']).float();ids=sorted(new-old)
            next_mlp=MixedMLP151(source[0]['mlp'],sorted(new),bits=1)
            next_down=effective(source[0]['mlp'].down_proj.weight,new,1)
            old_down=effective(source[0]['mlp'].down_proj.weight,old,1)
            for name,values in [('gate',a),('up',u)]:
                w=getattr(source[0]['mlp'],name+'_proj').weight
                quant=effective(w,new,0)
                values[:,ids]+=F.linear(x,quant[ids]-w[ids].float())
            znew=z.clone();znew[:,ids]=(F.silu(a)*u)[:,ids]
            dy=F.linear(znew,next_down)-F.linear(z,old_down)
            expected=scalar_cost(dy,torch.cat(r['gradients']),evaluator.factors['mlp'],r['relevance'],base.config.hidden_size)
            self.assertAlmostEqual(scored['cost']/expected,1.,places=5)
            self.assertEqual(evaluator.mlp(old)['cost'],0.)

    def test_joint_attention_proxy_and_cross_terms(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=model();source=originals(base);guide=calibration();factors=decompose(base,tmp,4)
            old=dict(mlp=set(),qk={0},vo={3,5,7})
            install_attention(base.model.layers[0].self_attn,source[0]['attention'],old['qk'],old['vo'],base.config)
            stats,_=current_statistics(base,guide,factors)
            evaluator=LayerPackages(base.model.layers[0],source[0],old,stats[0],factors[0],base.config)
            qk=old['qk']|{1,10};vo=old['vo']|{1,8}
            joint=evaluator.attention(qk,vo,batch=3)
            self.assertEqual(evaluator.attention(old['qk'],old['vo'])['cost'],0.)
            separate=evaluator.attention(qk,old['vo'])['cost']+evaluator.attention(old['qk'],vo)['cost']
            self.assertGreater(abs(joint['cost']-separate),1e-9)
            self.assertGreater(joint['regrouped_old_l2'],0.)
            proposal=copy.deepcopy(base.model.layers[0].self_attn)
            install_attention(proposal,source[0]['attention'],qk,vo,base.config)
            att=base.model.layers[0].self_attn;cfg=base.config
            weights={n:dense_weight(getattr(proposal,n)).double() for n in source[0]['attention']}
            delta={n:weights[n]-dense_weight(getattr(att,n)).double() for n in weights}
            deltas=[];gs=[]
            for r in stats[0]['attn']['records']:
                x=r['x'].double();T=len(x);H=cfg.num_attention_heads;G=cfg.num_key_value_heads;D=cfg.head_dim;repeat=H//G
                q=rope(r['qn'],r['cos'][-1],r['sin'][-1]).double()
                k=rope(r['kn'].permute(1,0,2),r['cos'][None],r['sin'][None]).double().repeat_interleave(repeat,0)
                p=((q[:,None]*k).sum(-1)*att.scaling+r['bias'].double()[None]).softmax(-1)
                def direction(raw,dw,norm,c,s):
                    denom=(raw.square().mean(-1,keepdim=True)+norm.variance_epsilon).sqrt()
                    j=norm.weight.double()*(dw/denom-raw*(raw*dw).mean(-1,keepdim=True)/denom.pow(3))
                    return rope(j,c.double(),s.double())
                dq0=F.linear(x[-1],delta['q_proj']).reshape(H,D)
                dk0=F.linear(x,delta['k_proj']).reshape(T,G,D).permute(1,0,2)
                dq=direction(r['qr'].double(),dq0,att.q_norm,r['cos'][-1],r['sin'][-1])
                dk=direction(r['kr'].double().permute(1,0,2),dk0,att.k_norm,r['cos'][None],r['sin'][None]).repeat_interleave(repeat,0)
                dl=((dq[:,None]*k).sum(-1)+(q[:,None]*dk).sum(-1))*att.scaling
                da=p*(dl-(p*dl).sum(-1,keepdim=True))
                v=r['v'].double().permute(1,0,2).repeat_interleave(repeat,0)
                dv=F.linear(x,delta['v_proj']).reshape(T,G,D).permute(1,0,2).repeat_interleave(repeat,0)
                dz=(da[...,None]*v+p[...,None]*dv+da[...,None]*dv).sum(1).flatten()
                dy=dense_weight(att.o_proj).double()@dz+delta['o_proj']@(r['z'].double()+dz)
                deltas.append(dy);gs.append(r['g'])
            expected=scalar_cost(deltas,gs,evaluator.factors['attn'],stats[0]['attn']['relevance'],cfg.hidden_size)
            self.assertAlmostEqual(joint['cost']/expected,1.,places=5)

    def test_two_sided_discrete_allocation_against_exhaustive(self):
        groups=[[dict(bytes=b,cost=c) for b,c in [(1000,0.),(760,2.),(700,1.)]],
                [dict(bytes=b,cost=c) for b,c in [(1000,0.),(710,8.),(600,2.)]]]
        # The cost-dominated 760-byte option is needed to avoid oversaving.
        chosen,record=solve_options(groups,0,2000,.10,.03)
        lo,hi=limits(2000,.10,.03)
        feasible=[combo for combo in itertools.product(*groups) if lo<=sum(o['bytes'] for o in combo)<=hi]
        self.assertEqual(record['objective'],min(sum(o['cost'] for o in combo) for combo in feasible))
        self.assertEqual(sum(o['bytes'] for o in chosen),record['bytes'])
        self.assertEqual(chosen[0]['bytes'],760)
        with self.assertRaises(InfeasibleOptions):solve_options(groups,0,2000,.8,.001)

    def test_real_wrapper_bytes_with_nonuniform_counts(self):
        base=model(True);source=originals(base);before=sections(base)['total_bytes'];tables=make_tables(source,base.config,before)
        fixed=before-sum(int(t[f][0]) for t in tables['layers'] for f in ('mlp','qk','vo'))
        expected=fixed
        for i,layer in enumerate(base.model.layers):
            m,q,v=(63,1,16) if i==0 else (65,17,0)
            layer.mlp=MixedMLP151(source[i]['mlp'],list(range(m)),bits=1)
            install_attention(layer.self_attn,source[i]['attention'],set(range(q)),set(range(v)),base.config)
            expected+=sum(int(tables['layers'][i][f][k]) for f,k in zip(('mlp','qk','vo'),(m,q,v)))
        self.assertEqual(expected,sections(base)['total_bytes'])

    def recovery(self,device):
        from run_stripv15_1 import save_checkpoint,cpu_state_dict
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=model(True).to(device);guide=calibration();factors=decompose(base,root/'svd',4)
            teacher=original_targets(base,guide);digest=protected_digest(base)
            settings=Settings(.3,rounds=2,tolerance=.08,score_batch=3)
            final=copy.deepcopy(base);result=compress(final,guide,factors,teacher,settings)
            self.assertTrue(.3<=result['actual_savings']<=.38)
            self.assertEqual(protected_digest(final),digest)
            for r in result['rounds']:
                self.assertEqual(r['model_forward_calls'],2*guide.fit_count)
                self.assertEqual(r['model_backward_calls'],guide.fit_count)
            path=root/'latest.pt'
            def payload(current,**extra):
                return dict(algorithm=ALGORITHM,quantization_format=FORMAT,bits=1,model_config=current.config.to_dict(),
                    state_dict=cpu_state_dict(current),nonpersistent_buffers=nonpersistent_buffers(current),**extra)
            def pause(number,current,record,state):
                save_checkpoint(path,payload(current,v16_1_state=state,source_fingerprints={'fixture':'v161'}))
                raise InterruptedError('fixture interruption')
            with self.assertRaises(InterruptedError):compress(copy.deepcopy(base),guide,factors,teacher,settings,save_round=pause)
            resumed=copy.deepcopy(base)
            recovered=compress(resumed,guide,factors,teacher,settings,resume_checkpoint=path,expected_fingerprints={'fixture':'v161'})
            self.assertEqual(result['memberships'],recovered['memberships'])
            ids=guide.records[0][0].to(device)
            torch.testing.assert_close(resumed(ids).logits,final(ids).logits,rtol=0,atol=0)
            save_checkpoint(path,payload(final))
            loaded=restore_checkpoint(path,device)
            torch.testing.assert_close(loaded(ids).logits,final(ids).logits,rtol=0,atol=0)
            self.assertEqual(loaded.model.rotary_emb.inv_freq.dtype,torch.float32)
            self.assertEqual(protected_digest(loaded),digest)

    def test_cpu_two_round_resume_and_strict_reload(self):self.recovery('cpu')

    @unittest.skipUnless(os.environ.get('RUN_V161_CUDA_TEST')=='1' and torch.cuda.is_available(),'Explicit GPU0 check')
    def test_cuda_two_round_resume_and_strict_reload(self):self.recovery('cuda')


if __name__=='__main__':unittest.main()
