import sys, os, importlib
# Run any trainer or eval script with the linear-attention model (model/linear.py) in place of model/llm.py:
#   python scripts/llm/run_linear.py trainer/llm/train_pretrain.py --save_weight pretrain_linear
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.modules['model.llm'] = importlib.import_module('model.linear')
target = os.path.abspath(sys.argv.pop(1))
os.chdir(os.path.dirname(target))
__file__ = target
exec(open(target).read())
