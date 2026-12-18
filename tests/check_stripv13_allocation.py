"""End-to-end CPU checks of reused allocation policies with GISP evaluation."""
import sys,json,tempfile,logging
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoTokenizer,LlamaConfig,LlamaForCausalLM
from methods.stripv13.stripv13_eval import CACHE, Loader, evaluate
from run_stripv13 import CalibrationModel,calibration
from run_reasoning import parse_args
import methods.stripv11.stripv11_runtime as v11
import methods.stripv12.stripv12_runtime as v12

torch.set_num_threads(4);torch.manual_seed(42)
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-4B',cache_dir=str(CACHE),local_files_only=True)
if tok.pad_token_id is None:tok.pad_token=tok.eos_token
tok.padding_side='left'
logger=logging.getLogger('v13-check');logger.addHandler(logging.StreamHandler());logger.setLevel(logging.WARNING)
with tempfile.TemporaryDirectory(prefix='v13-allocation-') as tmp:
 for mode in ['stripv11',*v12.MODES]:
  root=Path(tmp)/mode;root.mkdir()
  base=LlamaForCausalLM(LlamaConfig(vocab_size=len(tok),hidden_size=32,intermediate_size=128,num_hidden_layers=1,
      num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512)).bfloat16().eval().requires_grad_(False)
  model=CalibrationModel(base)
  official=Loader('arcc',tok);official.dataset=official.dataset.select(range(2));official.accel=False
  guide=calibration(official.task,tok,2,25252,128)
  argv=['--mode',mode,'--task_name','arcc','--model_name_or_path','Qwen/Qwen3-4B','--torch_dtype','bfloat16',
      '--output_dir',str(root),'--log_dir',str(root),'--statistics_dir',str(root),'--stripv12_run','test',
      '--stripv11_min_int4_channels','8','--stripv11_final_eval_only','--stripv11_round_global_budget',
      '--stripv11_vocab_reference_samples','16','--stripv11_calibration_positions','8',
      '--stripv11_positions_per_example','2','--stripv11_quant_clips','1.0']
  args=parse_args(argv);args.experiment_version='v13'
  if mode=='stripv11':
   search=Loader('arcc',tok,role='search',size=2);search.accel=False
   verify=Loader('arcc',tok,role='verify',size=2);verify.accel=False
   result=v11.run(model,guide,official,args,logger,search_loader=search,verify_loader=verify,evaluator=evaluate,tokenizer=tok)
   assert result['selected']['samples']==2
  else:
   v12.evaluate=evaluate
   result=v12.run(model,guide,official,args,logger,tokenizer=tok,symbols=list('ABCDE'))
   assert result['samples']==2
  print('PASS',mode,flush=True)
