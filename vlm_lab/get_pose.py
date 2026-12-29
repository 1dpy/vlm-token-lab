"""Install an optional official TorchVision COCO person/keypoint detector locally."""
from pathlib import Path
import hashlib

MODEL=Path("models/pose/keypointrcnn_resnet50_fpn_coco-fc266e95.pth")
EXPECTED="fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926"


def available():
    return MODEL.is_file()


def install():
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights
    from torch.hub import download_url_to_file
    url=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT.url
    assert url.endswith("/"+MODEL.name)
    MODEL.parent.mkdir(exist_ok=True,parents=True)
    if not available():
        download_url_to_file(url,str(MODEL),hash_prefix=EXPECTED,progress=False)
    with MODEL.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=EXPECTED:
        raise ValueError("Invalid TorchVision checkpoint")
    print(MODEL,digest)


if __name__=="__main__":
    install()
