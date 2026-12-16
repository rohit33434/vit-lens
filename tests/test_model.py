import pytest
torch=pytest.importorskip("torch")
from vitlens.model import VisionTransformer
def test_classifier_shape(): assert tuple(VisionTransformer()(torch.randn(3,3,32,32)).shape)==(3,10)
